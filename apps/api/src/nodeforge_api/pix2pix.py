"""Paired image translation: U-Net + conditional 70×70 PatchGAN + GAN/L1 losses."""

import csv
import json
import math
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from nodeforge_api.images import MAX_PIXELS, image_file, paired_images
from nodeforge_api.localization import message
from nodeforge_api.models import Graph
from nodeforge_api.storage import Store, now


class Worker(Protocol):
    store: Store

    def checkpoint(self, identifier: str) -> None: ...
    def step(self, identifier: str, node_id: str, message: str) -> None: ...
    def update(self, identifier: str, **values: Any) -> dict[str, Any]: ...


class UNet(nn.Module):
    """Depth follows the image size; encoder/decoder skip connections stay aligned."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        size: int,
        base: int,
        normalized: bool = True,
        segmentation: bool = False,
    ):
        super().__init__()
        depth = int(math.log2(size))
        channels = [min(base * 2**i, base * 8) for i in range(depth)]
        down: list[nn.Module] = []
        previous = input_channels
        for i, channel in enumerate(channels):
            layers: list[nn.Module] = []
            if i:
                layers.append(nn.LeakyReLU(0.2))
            layers.append(
                nn.Conv2d(previous, channel, 4, 2, 1, bias=i in (0, depth - 1))
            )
            if 0 < i < depth - 1:
                layers.append(nn.BatchNorm2d(channel))
            down.append(nn.Sequential(*layers))
            previous = channel
        self.down = nn.ModuleList(down)
        up: list[nn.Module] = []
        previous = channels[-1]
        for i, channel in enumerate(reversed(channels[:-1])):
            layers = [
                nn.ReLU(),
                nn.ConvTranspose2d(previous, channel, 4, 2, 1, bias=False),
                nn.BatchNorm2d(channel),
            ]
            if i < 3:
                layers.append(nn.Dropout(0.5))
            up.append(nn.Sequential(*layers))
            previous = channel * 2
        self.up = nn.ModuleList(up)
        self.output = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose2d(previous, output_channels, 4, 2, 1),
            nn.Tanh() if normalized and not segmentation else nn.Identity(),
        )

    def forward(self, value: Tensor) -> Tensor:
        skips = []
        for layer in self.down:
            value = layer(value)
            skips.append(value)
        for layer, skip in zip(self.up, reversed(skips[:-1]), strict=True):
            value = torch.cat((layer(value), skip), dim=1)
        return cast(Tensor, self.output(value))


class PatchGAN(nn.Module):
    def __init__(self, channels: int, base: int):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(channels, base, 4, 2, 1),
            nn.LeakyReLU(0.2),
        ]
        previous = base
        for multiplier, stride in ((2, 2), (4, 2), (8, 1)):
            channel = base * multiplier
            layers.extend(
                [
                    nn.Conv2d(previous, channel, 4, stride, 1, bias=False),
                    nn.BatchNorm2d(channel),
                    nn.LeakyReLU(0.2),
                ]
            )
            previous = channel
        layers.append(nn.Conv2d(previous, 1, 4, 1, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, source: Tensor, target: Tensor) -> Tensor:
        return cast(Tensor, self.layers(torch.cat((source, target), dim=1)))


def initialize(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)


class ImagePairs(Dataset[tuple[Tensor, Tensor]]):
    def __init__(
        self,
        directory: Path,
        pairs: Sequence[dict[str, Any]],
        config: dict[str, Any],
        augment: bool = False,
        dataset: dict[str, Any] | None = None,
    ):
        self.directory, self.pairs, self.config = directory, pairs, config
        self.augment = augment
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        pair = self.pairs[index]
        images: list[Image.Image] = []
        for role in ("input", "output"):
            with Image.open(
                image_file(self.directory, self.dataset, pair[role])
            ) as raw:
                if raw.width * raw.height > MAX_PIXELS:
                    raise ValueError(
                        message("pix2pix.image_exceeds_the_decoded_pixel_limit_fd5622")
                    )
                image = ImageOps.exif_transpose(raw)
                if pair.get("side_by_side"):
                    half = image.width // 2
                    left = (
                        pair["input_half"] == "left"
                        if role == "input"
                        else pair["input_half"] != "left"
                    )
                    image = image.crop(
                        (
                            0 if left else half,
                            0,
                            half if left else image.width,
                            image.height,
                        )
                    )
                image = image.convert(
                    "L" if self.config[f"{role}_channels"] == 1 else "RGB"
                )
                interpolation = (
                    Image.Resampling.NEAREST
                    if role == "output"
                    and self.config["output_interpolation"] == "nearest"
                    else Image.Resampling.BICUBIC
                )
                image = image.resize(
                    (self.config["image_size"], self.config["image_size"]),
                    interpolation,
                )
                images.append(image)
        if self.augment and bool(torch.rand(()) < 0.5):
            images = [ImageOps.mirror(image) for image in images]
        tensors = []
        for image in images:
            array = np.array(image, dtype=np.float32)
            if array.ndim == 2:
                array = array[:, :, None]
            tensor = torch.from_numpy(array.transpose(2, 0, 1).copy())
            tensors.append(
                tensor / 127.5 - 1
                if self.config.get("pixel_normalized", True)
                else tensor
            )
        return tensors[0], tensors[1]


def as_image(tensor: Tensor, normalized: bool = True) -> Image.Image:
    pixels = (
        (tensor.detach().cpu() + 1) * 127.5 if normalized else tensor.detach().cpu()
    )
    array = pixels.clamp(0, 255).round().to(torch.uint8).numpy().transpose(1, 2, 0)
    if array.shape[2] == 1:
        return Image.fromarray(array[:, :, 0]).convert("RGB")
    return Image.fromarray(array)


def train(
    worker: Worker,
    run: dict[str, Any],
    graph: Graph,
    started: float,
    plan: dict[str, Any] | None = None,
) -> None:
    identifier = run["id"]
    nodes = {node.kind: node for node in graph.nodes}
    config = {kind: node.params.model_dump() for kind, node in nodes.items()}
    params, prepare = config["model"], config["preprocess"]
    segmentation = params["task"] == "image_segmentation"
    use_adversarial = params["task"] == "image_translation"
    if segmentation and (
        prepare["output_channels"] != 1 or prepare["output_interpolation"] != "nearest"
    ):
        raise ValueError(message("image_tasks.mask_configuration"))
    seed = config["split"]["seed"]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    requested = params["device"]
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            message("pix2pix.cuda_is_unavailable_in_this_pytorch_installat_4d44d2")
        )
    device = torch.device(
        "cuda" if requested in ("auto", "cuda") and torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    worker.update(identifier, versions={**run["versions"], "torch": torch.__version__})
    worker.step(
        identifier,
        nodes["dataset"].id,
        message("pix2pix.reading_matched_image_pairs_from_the_imported_d690db"),
    )
    dataset = run.get("dataset_snapshots", {}).get(
        config["dataset"]["dataset_id"]
    ) or worker.store.get("datasets", config["dataset"]["dataset_id"])
    pairs = paired_images(
        dataset,
        config["dataset"]["input_dir"],
        config["dataset"]["output_dir"],
        config["dataset"]["pairing_layout"],
        config["dataset"]["input_half"],
        min_pairs=1 if plan is not None else 5,
    )
    worker.step(
        identifier,
        nodes["split"].id,
        message("pix2pix.splitting_complete_pairs_into_training_and_he_7abd71"),
    )
    if plan is None:
        training, testing = train_test_split(
            pairs, test_size=config["split"]["test_size"], random_state=seed
        )
    else:
        training, testing = plan["training"], plan["testing"]
    directory = worker.store.directory / "images" / dataset["id"]
    worker.step(
        identifier,
        nodes["preprocess"].id,
        message(
            "pix2pix.resizing_aligned_pairs_to_valuepx_and_normali_51a98c",
            value1=f"{prepare['image_size']}",
        ),
    )
    train_data = ImagePairs(
        directory, training, prepare, prepare["horizontal_flip"], dataset=dataset
    )
    test_data = ImagePairs(directory, testing, prepare, dataset=dataset)
    shuffle_generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        train_data,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=shuffle_generator,
    )
    generator = UNet(
        prepare["input_channels"],
        prepare["output_channels"],
        prepare["image_size"],
        params["base_filters"],
        normalized=prepare.get("pixel_normalized", True),
        segmentation=segmentation,
    ).to(device)
    discriminator = PatchGAN(
        prepare["input_channels"] + prepare["output_channels"], params["base_filters"]
    ).to(device)
    generator.apply(initialize)
    discriminator.apply(initialize)
    optim_g = torch.optim.Adam(
        generator.parameters(), lr=params["learning_rate"], betas=(0.5, 0.999)
    )
    optim_d = torch.optim.Adam(
        discriminator.parameters(), lr=params["learning_rate"], betas=(0.5, 0.999)
    )
    history: list[dict[str, Any]] = []
    completed_epochs = 0
    if params["resume_checkpoint_id"]:
        from nodeforge_api.checkpoints import model_path

        record, saved_path = model_path(worker.store, params["resume_checkpoint_id"])
        if record["format"] != "pix2pix" or not record.get("resumable"):
            raise ValueError(
                message("pix2pix.training_resumption_requires_a_pix2pix_checkp_2cab87")
            )
        saved = torch.load(saved_path, map_location=device, weights_only=True)
        if (
            saved["model"].get("task", "image_translation") != params["task"]
            or saved["model"].get("algorithm", "pix2pix") != params["algorithm"]
        ):
            raise ValueError(message("image_tasks.resume_task"))
        for key in (
            "image_size",
            "input_channels",
            "output_channels",
            "pixel_normalized",
        ):
            if saved["preprocess"].get(key, True) != prepare.get(key, True):
                raise ValueError(
                    message(
                        "pix2pix.checkpoint_value_does_not_match_this_pipeline_6f258c",
                        value1=f"{key}",
                    )
                )
        if saved["model"]["base_filters"] != params["base_filters"]:
            raise ValueError(
                message("pix2pix.checkpoint_base_filters_do_not_match_this_pip_10e9fe")
            )
        generator.load_state_dict(saved["generator"])
        discriminator.load_state_dict(saved["discriminator"])
        optim_g.load_state_dict(saved["generator_optimizer"])
        optim_d.load_state_dict(saved["discriminator_optimizer"])
        completed_epochs = saved["epochs_completed"]
        history = saved.get("history", [])
        torch.set_rng_state(saved["torch_rng"].cpu())
        shuffle_generator.set_state(saved["shuffle_rng"].cpu())
        if device.type == "cuda" and saved.get("cuda_rng"):
            torch.cuda.set_rng_state_all([state.cpu() for state in saved["cuda_rng"]])
    artifacts_dir = (
        plan["directory"]
        if plan is not None
        else worker.store.directory / "artifacts" / identifier
    )
    artifacts_dir.mkdir(exist_ok=True)

    def save_checkpoint(epoch: int, final: bool) -> None:
        from nodeforge_api.checkpoints import provenance, register

        current = worker.store.get("runs", identifier)
        checkpoint = dict(
            generator=generator.state_dict(),
            discriminator=discriminator.state_dict(),
            generator_optimizer=optim_g.state_dict(),
            discriminator_optimizer=optim_d.state_dict(),
            model=params,
            preprocess=prepare,
            dataset=config["dataset"],
            seed=seed,
            epochs_completed=epoch,
            history=history,
            torch_rng=torch.get_rng_state(),
            shuffle_rng=shuffle_generator.get_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            provenance=provenance(current, nodes["model"].id),
        )
        temporary = artifacts_dir / "pix2pix.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(artifacts_dir / "pix2pix.pt")
        registered = register(
            worker.store,
            current,
            nodes["model"].id,
            artifacts_dir / "pix2pix.pt",
            "pix2pix",
            epoch=epoch,
            final=final,
            signature={
                "task": params["task"],
                "preprocess": prepare,
                "base_filters": params["base_filters"],
            },
            parent=params["resume_checkpoint_id"],
            details={
                "training_pairs": [p["key"] for p in training],
                "testing_pairs": [p["key"] for p in testing],
            },
        )
        worker.update(
            identifier,
            logs=[
                *current["logs"],
                {
                    "time": now(),
                    "message": message(
                        "pix2pix.saved_value_checkpoint_value_at_epoch_value_68f7d3",
                        value1=f"{('final' if final else 'periodic')}",
                        value2=f"{registered['id']}",
                        value3=f"{epoch}",
                    ),
                },
            ],
        )

    adversarial, reconstruction = nn.BCEWithLogitsLoss(), nn.L1Loss()
    worker.step(
        identifier,
        nodes["model"].id,
        message(
            "image_tasks.training",
            algorithm=params["algorithm"],
            value1=f"{len(training)}",
            value2=f"{device.type.upper()}",
        ),
    )
    batches = len(loader)
    for epoch in range(completed_epochs, completed_epochs + params["epochs"]):
        sums = {"generator": 0.0, "discriminator": 0.0, "l1": 0.0, "adversarial": 0.0}
        seen = 0
        for batch, (source, target) in enumerate(loader):
            worker.checkpoint(identifier)
            source, target = source.to(device), target.to(device)
            generated = generator(source)
            loss_l1 = reconstruction(generated, target)
            if use_adversarial:
                discriminator.requires_grad_(True)
                optim_d.zero_grad(set_to_none=True)
                real = discriminator(source, target)
                fake = discriminator(source, generated.detach())
                loss_d = (
                    adversarial(real, torch.ones_like(real))
                    + adversarial(fake, torch.zeros_like(fake))
                ) * 0.5
                loss_d.backward()
                optim_d.step()
                discriminator.requires_grad_(False)
                prediction = discriminator(source, generated)
                loss_adv = adversarial(prediction, torch.ones_like(prediction))
                loss_g = loss_adv + params["l1_weight"] * loss_l1
            else:
                loss_d = loss_adv = torch.zeros((), device=device)
                if segmentation:
                    target_mask = target > (
                        0 if prepare.get("pixel_normalized", True) else 127.5
                    )
                    loss_g = adversarial(generated, target_mask.float())
                    probabilities = torch.sigmoid(generated)
                    expected = (
                        (target + 1) / 2
                        if prepare.get("pixel_normalized", True)
                        else target / 255
                    )
                    loss_l1 = reconstruction(probabilities, expected)
                else:
                    loss_g = loss_l1
            optim_g.zero_grad(set_to_none=True)
            if not bool(torch.isfinite(loss_g)) or not bool(torch.isfinite(loss_d)):
                raise ValueError(
                    message(
                        "pix2pix.training_diverged_reduce_the_learning_rate_an_e60d2b"
                    )
                )
            loss_g.backward()
            optim_g.step()
            count = source.shape[0]
            seen += count
            for key, loss in (
                ("generator", loss_g),
                ("discriminator", loss_d),
                ("l1", loss_l1),
                ("adversarial", loss_adv),
            ):
                sums[key] += float(loss.detach()) * count
            worker.update(
                identifier,
                training={
                    "epoch": epoch + 1,
                    "epochs": completed_epochs + params["epochs"],
                    "batch": batch + 1,
                    "batches": batches,
                    "history": history,
                    "device": device.type,
                },
            )
        losses = {key: value / seen for key, value in sums.items()}
        history.append({"epoch": epoch + 1, **losses})
        current = worker.store.get("runs", identifier)
        worker.update(
            identifier,
            training={
                "epoch": epoch + 1,
                "epochs": completed_epochs + params["epochs"],
                "batch": batches,
                "batches": batches,
                "history": history,
                "device": device.type,
            },
            logs=[
                *current["logs"],
                {
                    "time": now(),
                    "message": (
                        message(
                            "pix2pix.epoch_value_value_g_value_d_value_l1_value_f29adc",
                            value1=f"{epoch + 1}",
                            value2=f"{completed_epochs + params['epochs']}",
                            value3=f"{losses['generator']:.4f}",
                            value4=f"{losses['discriminator']:.4f}",
                            value5=f"{losses['l1']:.4f}",
                        )
                    ),
                },
            ],
        )
        last = epoch + 1 == completed_epochs + params["epochs"]
        if (epoch + 1) % params["checkpoint_interval"] == 0 or last:
            save_checkpoint(epoch + 1, final=last)
    worker.step(
        identifier,
        nodes["evaluate"].id,
        message(
            "pix2pix.generating_outputs_for_value_unseen_pairs_91a1bc",
            value1=f"{len(testing)}",
        ),
    )
    generator.eval()
    artifacts_dir = (
        plan["directory"]
        if plan is not None
        else worker.store.directory / "artifacts" / identifier
    )
    artifacts_dir.mkdir(exist_ok=True)
    previews: list[dict[str, str]] = []
    prediction_rows: list[dict[str, Any]] = []
    mae_sum, mse_sum = 0.0, 0.0
    channel_mae = np.zeros(prepare["output_channels"])
    channel_mse = np.zeros(prepare["output_channels"])
    intersection = union = positives = correct_pixels = total_pixels = 0
    with (
        zipfile.ZipFile(
            artifacts_dir / "raw_predictions.zip", "w", compression=zipfile.ZIP_DEFLATED
        ) as raw_archive,
        zipfile.ZipFile(
            artifacts_dir / "generated_images.zip",
            "w",
            compression=zipfile.ZIP_DEFLATED,
        ) as archive,
    ):
        with torch.no_grad():
            for index in range(len(test_data)):
                worker.checkpoint(identifier)
                source, target = test_data[index]
                prediction = generator(source.unsqueeze(0).to(device))[0].cpu()
                if segmentation:
                    foreground = torch.sigmoid(prediction) >= 0.5
                    expected = target > (
                        0 if prepare.get("pixel_normalized", True) else 127.5
                    )
                    intersection += int((foreground & expected).sum())
                    union += int((foreground | expected).sum())
                    positives += int(foreground.sum() + expected.sum())
                    correct_pixels += int((foreground == expected).sum())
                    total_pixels += expected.numel()
                    prediction = foreground.float() * (
                        2 if prepare.get("pixel_normalized", True) else 255
                    ) - (1 if prepare.get("pixel_normalized", True) else 0)
                difference = (prediction - target) / (
                    2 if prepare.get("pixel_normalized", True) else 255
                )
                from io import BytesIO

                raw_buffer = BytesIO()
                np.savez(
                    raw_buffer,
                    input=source.numpy(),
                    target=target.numpy(),
                    predicted=prediction.numpy(),
                )
                raw_archive.writestr(f"{index:05d}.npz", raw_buffer.getvalue())
                mae = float(difference.abs().mean())
                mse = float(difference.square().mean())
                channel_mae += difference.abs().mean(dim=(1, 2)).numpy()
                channel_mse += difference.square().mean(dim=(1, 2)).numpy()
                mae_sum += mae
                mse_sum += mse
                prediction_rows.append(
                    {
                        "pair": testing[index]["key"],
                        "input": testing[index]["input"]["path"],
                        "target": testing[index]["output"]["path"],
                        "mae": mae,
                        "psnr": -10 * math.log10(max(mse, 1e-10)),
                    }
                )
                image = as_image(prediction, prepare.get("pixel_normalized", True))
                from io import BytesIO

                buffer = BytesIO()
                image.save(buffer, format="PNG")
                archive.writestr(f"{index:05d}.png", buffer.getvalue())
                if index < 6:
                    size = prepare["image_size"]
                    triptych = Image.new("RGB", (size * 3, size))
                    for column, visual in enumerate(
                        (
                            as_image(source, prepare.get("pixel_normalized", True)),
                            image,
                            as_image(target, prepare.get("pixel_normalized", True)),
                        )
                    ):
                        triptych.paste(visual, (size * column, 0))
                    filename = f"preview-{index}.png"
                    triptych.save(artifacts_dir / filename)
                    previews.append(
                        {"name": testing[index]["key"], "artifact": filename}
                    )
    metrics = (
        {
            "mae": mae_sum / len(testing),
            "psnr": -10 * math.log10(max(mse_sum / len(testing), 1e-10)),
        }
        if testing
        else {}
    )
    if segmentation and testing:
        metrics = {
            "iou": intersection / union if union else 1.0,
            "dice": 2 * intersection / positives if positives else 1.0,
            "pixel_accuracy": correct_pixels / total_pixels,
        }
    with (artifacts_dir / "predictions.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=["pair", "input", "target", "mae", "psnr"]
        )
        writer.writeheader()
        writer.writerows(prediction_rows)
    split_manifest = {
        "train": [p["key"] for p in training],
        "test": [p["key"] for p in testing],
    }
    (artifacts_dir / "pairs.json").write_text(json.dumps(split_manifest, indent=2))
    result = {
        "task": params["task"],
        "algorithm": params["algorithm"],
        "target": config["dataset"]["output_dir"],
        "features": [config["dataset"]["input_dir"]],
        "train_rows": len(training),
        "test_rows": len(testing),
        "seed": seed,
        "duration_seconds": round(time.monotonic() - started, 3),
        "warnings": [],
        "predictions": [],
        "image_previews": previews,
        "channel_metrics": [
            {
                "channel": name,
                "mae": float(channel_mae[i] / len(testing)),
                "rmse": float(np.sqrt(channel_mse[i] / len(testing))),
            }
            for i, name in enumerate(
                ["gray"] if prepare["output_channels"] == 1 else ["R", "G", "B"]
            )
        ]
        if testing
        else [],
        "loss_history": history,
        "image_size": prepare["image_size"],
        "device": device.type,
    }
    versions = worker.store.get("runs", identifier)["versions"]
    (artifacts_dir / "report.json").write_text(
        json.dumps(
            {
                "metrics": metrics,
                "result": result,
                "graph": run["snapshot"],
                "dataset": run["dataset"],
                "versions": versions,
            },
            indent=2,
            allow_nan=False,
        )
    )
    worker.checkpoint(identifier)
    current = worker.store.get("runs", identifier)
    worker.update(
        identifier,
        status="succeeded",
        finished_at=now(),
        metrics=metrics,
        result=result,
        artifacts=[
            "report.json",
            "predictions.csv",
            "pix2pix.pt",
            "pairs.json",
            "generated_images.zip",
            "raw_predictions.zip",
            *[p["artifact"] for p in previews],
        ],
        node_states={node.id: "completed" for node in graph.nodes},
        logs=[
            *current["logs"],
            {
                "time": now(),
                "message": (
                    message(
                        "pix2pix.pix2pix_completed_checkpoint_generated_images_dc3fc8"
                    )
                ),
            },
        ],
    )
