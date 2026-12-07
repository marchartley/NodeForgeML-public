"""Bounded model imports and portable checkpoint bundles."""

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import joblib
import torch
from pydantic import Field
from sklearn.base import is_classifier, is_regressor
from sklearn.utils.validation import check_is_fitted

from nodeforge_api.checkpoints import fingerprint, provenance, register
from nodeforge_api.localization import message
from nodeforge_api.model_families import CATALOG, CLASSIFICATION, IMAGE_TASKS
from nodeforge_api.models import Contract, Graph, ModelParams, NormalizeParams
from nodeforge_api.pix2pix import PatchGAN, UNet
from nodeforge_api.storage import Store, now

MAX_MODEL_BYTES = 512 * 1024 * 1024
MAX_MANIFEST_BYTES = 32 * 1024 * 1024


class ImportManifest(Contract):
    version: Literal[1] = 1
    name: str = Field(
        default=message("model_imports.imported_model_211519"),
        min_length=1,
        max_length=100,
    )
    format: Literal["pix2pix", "sklearn"]
    task: Literal["image_translation", "classification", "regression"]
    architecture: Literal["nodeforge_pix2pix_unet_v1"] | None = None
    preprocess: NormalizeParams | None = None
    base_filters: Literal[8, 16, 32, 64] = 16
    features: list[str] = Field(default_factory=list, max_length=100)
    versions: dict[str, str] = Field(default_factory=dict)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(
    path: Path, filename: str, directory: Path
) -> tuple[Path, dict[str, Any] | None]:
    if Path(filename).suffix.lower() != ".zip":
        return path, None
    try:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != 2 or len(set(names)) != 2 or "manifest.json" not in names:
                raise ValueError(
                    message(
                        "model_imports.bundles_must_contain_only_manifest_json_and_o_36c270"
                    )
                )
            if archive.getinfo("manifest.json").file_size > MAX_MANIFEST_BYTES:
                raise ValueError(
                    message("model_imports.bundle_manifest_is_too_large_92dc3b")
                )
            manifest = json.loads(archive.read("manifest.json"))
            if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
                raise ValueError(
                    message("model_imports.unsupported_bundle_manifest_version_1d4712")
                )
            name = manifest.get("model_file")
            if name not in ("model.pt", "model.joblib") or set(names) != {
                "manifest.json",
                name,
            }:
                raise ValueError(
                    message("model_imports.bundle_model_filename_is_invalid_8eb287")
                )
            if archive.getinfo(name).file_size > MAX_MODEL_BYTES:
                raise ValueError(
                    message("model_imports.bundle_model_exceeds_512_mib_1bc6d6")
                )
            destination = directory / name
            with archive.open(name) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target, 1024 * 1024)
            record = manifest.get("checkpoint")
            if (
                not isinstance(record, dict)
                or record.get("format") not in ("pix2pix", "sklearn")
                or record.get("filename") != name
            ):
                raise ValueError(
                    message(
                        "model_imports.bundle_checkpoint_metadata_is_invalid_fafd7e"
                    )
                )
            if digest(destination) != record.get("sha256"):
                raise ValueError(
                    message(
                        "model_imports.bundle_model_checksum_does_not_match_its_mani_f5fcc7"
                    )
                )
            return destination, record
    except (OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError(
            message("model_imports.choose_a_valid_nodeforge_checkpoint_bundle_68c38b")
        ) from exc


def inspect_file(
    path: Path, filename: str, metadata: str, directory: Path
) -> tuple[dict[str, Any], Path, dict[str, Any] | None, ImportManifest | None]:
    model, original = unpack(path, filename, directory)
    extension = Path(model.name if original else filename).suffix.lower()
    if extension not in (".pt", ".pth", ".joblib", ".pkl", ".pickle"):
        raise ValueError(
            message(
                "model_imports.choose_pt_pth_joblib_pkl_pickle_or_a_nodeforg_b8280f"
            )
        )
    manifest = (
        ImportManifest.model_validate_json(metadata) if metadata.strip() else None
    )
    if original and manifest:
        raise ValueError(
            message(
                "model_imports.a_bundle_contains_its_own_manifest_leave_exte_a2166f"
            )
        )
    format = (
        original["format"]
        if original
        else manifest.format
        if manifest
        else "pix2pix"
        if extension in (".pt", ".pth")
        else "sklearn"
    )
    if (format == "pix2pix") != (extension in (".pt", ".pth")):
        raise ValueError(
            message("model_imports.model_extension_and_declared_format_disagree_c7214c")
        )
    result = dict(
        filename=filename,
        format=format,
        sha256=digest(path),
        size_bytes=path.stat().st_size,
        model_sha256=digest(model),
        requires_trust=format == "sklearn",
        metadata=manifest.model_dump() if manifest else original,
        inspection=message(
            "model_imports.metadata_checksum_inspection_only_no_model_de_5ee6f7"
        ),
    )
    return result, model, original, manifest


def image_model(
    model: Path, manifest: ImportManifest | None
) -> tuple[dict[str, Any], bool]:
    torch.set_num_threads(1)
    try:
        saved = torch.load(model, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(
            message(
                "model_imports.could_not_load_restricted_pytorch_weights_use_2c44d3"
            )
        ) from exc
    if not isinstance(saved, dict):
        raise ValueError(
            message(
                "model_imports.pytorch_imports_require_a_state_dictionary_or_98c779"
            )
        )
    if "generator" in saved and "preprocess" in saved and "model" in saved:
        config = NormalizeParams.model_validate(saved["preprocess"]).model_dump()
        params = ModelParams.model_validate(saved["model"]).model_dump()
        if manifest and (
            manifest.format != "pix2pix"
            or manifest.preprocess is None
            or config != manifest.preprocess.model_dump()
            or params["base_filters"] != manifest.base_filters
        ):
            raise ValueError(
                message(
                    "model_imports.declared_preprocessing_architecture_conflicts_d1d30d"
                )
            )
        weights = saved["generator"]
    else:
        if (
            manifest is None
            or manifest.architecture != "nodeforge_pix2pix_unet_v1"
            or manifest.preprocess is None
            or manifest.task != "image_translation"
        ):
            raise ValueError(
                message(
                    "model_imports.raw_weights_require_architecture_preprocessin_7b9a22"
                )
            )
        config = manifest.preprocess.model_dump()
        params = ModelParams(
            task="image_translation",
            algorithm="pix2pix",
            base_filters=manifest.base_filters,
        ).model_dump()
        weights = saved.get("generator", saved.get("state_dict", saved))
    generator = UNet(
        config["input_channels"],
        config["output_channels"],
        config["image_size"],
        params["base_filters"],
        normalized=config["pixel_normalized"],
        segmentation=params["task"] == "image_segmentation",
    )
    try:
        generator.load_state_dict(weights, strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(
            message(
                "model_imports.generator_weights_do_not_match_the_declared_a_c114f1",
                value1=f"{exc}",
            )
        ) from exc
    generator.eval()
    with torch.no_grad():
        prediction = generator(
            torch.zeros(
                1, config["input_channels"], config["image_size"], config["image_size"]
            )
        )
    if not bool(torch.isfinite(prediction).all()):
        raise ValueError(
            message(
                "model_imports.the_imported_generator_produced_non_finite_va_e67182"
            )
        )
    required = {
        "discriminator",
        "generator_optimizer",
        "discriminator_optimizer",
        "torch_rng",
        "shuffle_rng",
        "epochs_completed",
    }
    resumable = required <= saved.keys()
    if resumable:
        discriminator = PatchGAN(
            config["input_channels"] + config["output_channels"], params["base_filters"]
        )
        try:
            discriminator.load_state_dict(saved["discriminator"], strict=True)
            for network, key in (
                (generator, "generator_optimizer"),
                (discriminator, "discriminator_optimizer"),
            ):
                optimizer = torch.optim.Adam(network.parameters())
                optimizer.load_state_dict(saved[key])
            probe = torch.Generator()
            probe.set_state(saved["torch_rng"])
            probe.set_state(saved["shuffle_rng"])
        except (ValueError, RuntimeError, TypeError, KeyError) as exc:
            raise ValueError(
                message(
                    "model_imports.checkpoint_training_state_is_incompatible_d199b6"
                )
            ) from exc
        if (
            not isinstance(saved["epochs_completed"], int)
            or saved["epochs_completed"] < 0
        ):
            raise ValueError(
                message(
                    "model_imports.completed_epoch_count_must_be_a_nonnegative_i_cf8f62"
                )
            )
    normalized = {**saved, "generator": weights, "preprocess": config, "model": params}
    return normalized, resumable


def import_model(
    store: Store,
    path: Path,
    filename: str,
    metadata: str,
    trusted: bool,
    directory: Path,
) -> dict[str, Any]:
    inspection, source, original, manifest = inspect_file(
        path, filename, metadata, directory
    )
    if inspection["requires_trust"] and not trusted:
        raise ValueError(
            message(
                "model_imports.approve_trust_before_loading_pickle_based_mod_7925e2"
            )
        )
    original_provenance = original.get("provenance", {}) if original else {}
    saved_provenance: dict[str, Any] = {}
    epoch, resumable = 0, False
    if inspection["format"] == "pix2pix":
        saved, resumable = image_model(source, manifest)
        signature = dict(
            task=saved["model"]["task"],
            preprocess=saved["preprocess"],
            base_filters=saved["model"]["base_filters"],
        )
        epoch = saved.get("epochs_completed", 0)
        saved_provenance = saved.get("provenance", {})
        normalized = directory / "normalized.pt"
        torch.save(saved, normalized)
    else:
        if manifest is None and original is None:
            raise ValueError(
                message(
                    "model_imports.scikit_learn_imports_require_task_and_feature_33c1ea"
                )
            )
        try:
            loaded = joblib.load(source)
            estimator = loaded["estimator"] if isinstance(loaded, dict) else loaded
            check_is_fitted(estimator)
        except Exception as exc:
            raise ValueError(
                message(
                    "model_imports.could_not_load_a_fitted_compatible_scikit_lea_f9969c"
                )
            ) from exc
        if not callable(getattr(estimator, "predict", None)) and not (
            original
            and original["signature"].get("task") == "dimensionality_reduction"
            and callable(getattr(estimator, "transform", None))
        ):
            raise ValueError(
                message(
                    "model_imports.the_imported_estimator_must_implement_predict_1c5acc"
                )
            )
        signature = (
            original["signature"]
            if original
            else dict(task=manifest.task, features=manifest.features)
            if manifest
            else {}
        )
        features = signature.get("features", [])
        if (
            signature.get("task")
            not in (
                set(CATALOG) - IMAGE_TASKS
                if original
                else {"classification", "regression"}
            )
            or not features
            or len(set(features)) != len(features)
            or any(not isinstance(name, str) or not name for name in features)
        ):
            raise ValueError(
                message(
                    "model_imports.declare_a_tabular_task_and_unique_nonempty_fe_ec8862"
                )
            )
        if (
            is_classifier(estimator)
            and signature["task"] not in CLASSIFICATION
            or is_regressor(estimator)
            and signature["task"] not in ("regression", "forecasting")
        ):
            raise ValueError(
                message(
                    "model_imports.declared_task_does_not_match_the_fitted_estim_a451ea"
                )
            )
        if isinstance(loaded, dict) and "inference_graph" in loaded:
            Graph.model_validate(loaded["inference_graph"])
            graph = loaded["inference_graph"]
            saved_provenance = {**original_provenance, "graph": graph}
        else:
            names = getattr(estimator, "feature_names_in_", None)
            count = getattr(estimator, "n_features_in_", None)
            if (
                names is not None
                and list(names) != features
                or count is not None
                and count != len(features)
            ):
                raise ValueError(
                    message(
                        "model_imports.manifest_feature_names_order_count_do_not_mat_4b41fe"
                    )
                )
            # Normalize an external estimator into the application inference contract.
            if not isinstance(loaded, dict):
                loaded = {
                    "estimator": estimator,
                    "features": features,
                    "normalization": None,
                }
            else:
                loaded["features"] = features
        normalized = directory / "normalized.joblib"
        joblib.dump(loaded, normalized)
    source_provenance = saved_provenance or original_provenance
    if not isinstance(source_provenance, dict):
        raise ValueError(message("model_imports.invalid_checkpoint_provenance_e1db69"))
    graph = source_provenance.get("graph", {"version": 2, "nodes": [], "edges": []})
    Graph.model_validate(graph)
    if (
        original_provenance.get("graph_sha256")
        and fingerprint(graph) != original_provenance["graph_sha256"]
    ):
        raise ValueError(
            message(
                "model_imports.bundle_graph_fingerprint_does_not_match_its_p_238c37"
            )
        )
    identifier = "import-" + uuid4().hex
    name = (
        manifest.name
        if manifest
        else original.get("pipeline_name", Path(filename).stem)
        if original
        else Path(filename).stem
    )
    run = dict(
        id=identifier,
        pipeline_id=source_provenance.get("pipeline_id", identifier),
        pipeline_name=name,
        snapshot=graph,
        pipeline_revision=source_provenance.get(
            "pipeline_revision", fingerprint(graph)
        ),
        pipeline_revision_sha256=source_provenance.get("pipeline_revision_sha256"),
        dataset_snapshots=source_provenance.get("datasets", {}),
        versions=source_provenance.get(
            "versions", manifest.versions if manifest else {}
        ),
    )
    node_id = source_provenance.get("model_node_id", "imported-model")
    imported_provenance = {**source_provenance, **provenance(run, node_id)}
    details = dict(
        imported_at=now(),
        source_filename=filename,
        source_sha256=inspection["sha256"],
        source_checkpoint_id=original.get("id") if original else None,
        source_provenance=source_provenance,
        declared_manifest=manifest.model_dump() if manifest else None,
        trusted_pickle=trusted,
        weight_loading="restricted"
        if inspection["format"] == "pix2pix"
        else "trusted_pickle",
    )
    return register(
        store,
        run,
        node_id,
        normalized,
        inspection["format"],
        epoch=epoch,
        signature=signature,
        details=details,
        resumable=resumable,
        provenance_data=imported_provenance,
    )


def export_bundle(store: Store, identifier: str) -> Path:
    from nodeforge_api.checkpoints import model_path

    record, model = model_path(store, identifier)
    handle, filename = tempfile.mkstemp(prefix="nodeforge-bundle-", suffix=".zip")
    import os

    os.close(handle)
    destination = Path(filename)
    try:
        with zipfile.ZipFile(
            destination, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.write(model, record["filename"])
            archive.writestr(
                "manifest.json",
                json.dumps(
                    dict(
                        schema_version=1,
                        model_file=record["filename"],
                        checkpoint=record,
                    ),
                    allow_nan=False,
                ),
            )
        return destination
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
