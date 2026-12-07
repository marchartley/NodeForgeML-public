"""Immutable directory uploads and deterministic paired-image selection."""

import hashlib
import io
import json
import os
import shutil
import warnings
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from nodeforge_api.localization import message
from nodeforge_api.models import ImagePathInput
from nodeforge_api.storage import Store, now

MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_DIRECTORY_BYTES = 256 * 1024 * 1024
MAX_IMAGES = 1000
MAX_PIXELS = 16_000_000
FORMATS = {"PNG", "JPEG", "WEBP", "BMP", "TIFF"}


def safe_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or path.is_absolute()
        or any(part in ("", ".", "..") for part in value.split("/"))
        or len(value) > 500
    ):
        raise ValueError(
            message("images.image_paths_must_be_relative_without_traversa_47d208")
        )
    return path.as_posix()


async def ingest_directory(
    store: Store,
    files: list[UploadFile],
    paths_json: str,
    name: str,
    pairing_layout: str = "side_by_side",
    input_half: str = "left",
) -> dict[str, Any]:
    try:
        paths = json.loads(paths_json)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            message("images.provide_a_json_list_of_relative_image_paths_375696")
        ) from exc
    if not isinstance(paths, list) or not all(isinstance(p, str) for p in paths):
        raise ValueError(message("images.image_paths_must_be_a_list_of_strings_ef4403"))
    if len(files) != len(paths) or not 1 <= len(files) <= MAX_IMAGES:
        raise ValueError(
            message("images.select_a_directory_with_1_1_000_supported_ima_c0159d")
        )
    normalized = [safe_path(p) for p in paths]
    if len(set(normalized)) != len(normalized):
        raise ValueError(message("images.duplicate_image_paths_are_not_allowed_007b5c"))
    # A browser directory picker includes the selected root directory name.
    roots = {p.split("/")[0] for p in normalized}
    if len(roots) == 1 and all("/" in p for p in normalized):
        normalized = [p.split("/", 1)[1] for p in normalized]
    identifier = uuid4().hex
    directory = store.directory / "images" / identifier
    directory.mkdir(parents=True)
    entries: list[dict[str, Any]] = []
    total = 0
    digest = hashlib.sha256()
    try:
        for index, (path, file) in enumerate(
            sorted(zip(normalized, files, strict=True))
        ):
            content = await file.read(MAX_IMAGE_BYTES + 1)
            total += len(content)
            if len(content) > MAX_IMAGE_BYTES or total > MAX_DIRECTORY_BYTES:
                raise ValueError(
                    message(
                        "images.images_must_be_under_20_mb_each_and_256_mb_pe_b24008"
                    )
                )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(io.BytesIO(content)) as image:
                        if image.format not in FORMATS:
                            raise ValueError(
                                message(
                                    "images.unsupported_image_format_value_1c540b",
                                    value1=f"{path}",
                                )
                            )
                        if image.width * image.height > MAX_PIXELS:
                            raise ValueError(
                                message(
                                    "images.image_exceeds_16_million_pixels_value_e5a678",
                                    value1=f"{path}",
                                )
                            )
                        image.seek(0)
                        image.load()
                        oriented = ImageOps.exif_transpose(image)
                        width, height = oriented.size
                        mode = oriented.mode
                        thumb = oriented.convert("RGB")
                        thumb.thumbnail((256, 256))
                        thumb.save(directory / f"{index}.png", format="PNG")
            except (
                UnidentifiedImageError,
                OSError,
                Image.DecompressionBombError,
                Image.DecompressionBombWarning,
            ) as exc:
                raise ValueError(
                    message(
                        "images.invalid_or_unsafe_image_value_9e3911", value1=f"{path}"
                    )
                ) from exc
            (directory / f"{index}.image").write_bytes(content)
            fingerprint = hashlib.sha256(content).hexdigest()
            digest.update(json.dumps([path, fingerprint]).encode())
            entries.append(
                {
                    "index": index,
                    "path": path,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "sha256": fingerprint,
                }
            )
        folders = sorted(
            {
                str(parent)
                for entry in entries
                for parent in PurePosixPath(entry["path"]).parents
                if str(parent) != "."
            }
        )
        document = {
            "id": identifier,
            "type": "images",
            "source_mode": "upload",
            "fingerprint_method": "content_sha256",
            "image_config": {
                "pairing_layout": pairing_layout,
                "input_half": input_half,
                "input_dir": "."
                if pairing_layout == "side_by_side"
                else ("input" if "input" in folders else ""),
                "output_dir": "output"
                if pairing_layout == "folders" and "output" in folders
                else "",
            },
            "name": name.strip()[:150] or message("images.image_directory_73ec32"),
            "created_at": now(),
            "rows": len(entries),
            "size_bytes": total,
            "sha256": digest.hexdigest(),
            "columns": [],
            "preview": [],
            "images": entries,
            "folders": folders,
        }
        store.put("datasets", document, b"")
        return document
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise


def paired_images(
    dataset: dict[str, Any],
    input_dir: str,
    output_dir: str,
    layout: str = "folders",
    input_half: str = "left",
    min_pairs: int = 5,
) -> list[dict[str, Any]]:
    if dataset.get("type") != "images":
        raise ValueError(
            message("images.pix2pix_requires_an_image_directory_dataset_eb61fa")
        )
    if layout == "side_by_side":
        folder = "." if input_dir == "." else safe_path(input_dir)
        selected = [
            entry
            for entry in dataset["images"]
            if folder == "." or entry["path"].startswith(folder + "/")
        ]
        if len(selected) < min_pairs:
            raise ValueError(
                message(
                    "images.pix2pix_needs_at_least_value_side_by_side_ima_813543",
                    value1=f"{min_pairs}",
                )
            )
        pairs = []
        for entry in selected:
            if entry["width"] < 2 or entry["width"] % 2:
                raise ValueError(
                    message(
                        "images.side_by_side_image_needs_an_even_width_value_0e78d0",
                        value1=f"{entry['path']}",
                    )
                )
            pairs.append(
                {
                    "key": entry["path"],
                    "input": entry,
                    "output": entry,
                    "side_by_side": True,
                    "input_half": input_half,
                }
            )
        return sorted(pairs, key=lambda pair: pair["key"])
    source, target = safe_path(input_dir), safe_path(output_dir)
    if source == target:
        raise ValueError(
            message("images.select_different_input_and_output_image_folde_7df117")
        )

    def collect(folder: str) -> dict[str, dict[str, Any]]:
        found: dict[str, dict[str, Any]] = {}
        for entry in dataset["images"]:
            if not entry["path"].startswith(folder + "/"):
                continue
            relative = entry["path"][len(folder) + 1 :]
            key = str(PurePosixPath(relative).with_suffix(""))
            if key in found:
                raise ValueError(
                    message(
                        "images.ambiguous_image_name_value_in_value_af2519",
                        value1=f"{key}",
                        value2=f"{folder}",
                    )
                )
            found[key] = entry
        return found

    inputs, outputs = collect(source), collect(target)
    if not inputs or not outputs:
        raise ValueError(
            message("images.choose_folders_containing_input_and_output_im_2e1b19")
        )
    missing_output = sorted(inputs.keys() - outputs.keys())
    missing_input = sorted(outputs.keys() - inputs.keys())
    if missing_output or missing_input:
        details = []
        if missing_output:
            details.append(
                message(
                    "images.missing_outputs_value_118094",
                    value1=f"{', '.join(missing_output[:5])}",
                )
            )
        if missing_input:
            details.append(
                message(
                    "images.missing_inputs_value_08abac",
                    value1=f"{', '.join(missing_input[:5])}",
                )
            )
        raise ValueError(message("images.unpaired_images_480813") + ". ".join(details))
    if len(inputs) < min_pairs:
        raise ValueError(
            message(
                "images.pix2pix_needs_at_least_value_matched_image_pa_1184ef",
                value1=f"{min_pairs}",
            )
        )
    result = []
    for key in sorted(inputs):
        a, b = inputs[key], outputs[key]
        if (a["width"], a["height"]) != (b["width"], b["height"]):
            raise ValueError(
                message(
                    "images.pair_value_has_different_input_output_dimensi_d5f0d3",
                    value1=f"{key}",
                )
            )
        result.append({"key": key, "input": a, "output": b})
    return result


MAX_REFERENCE_IMAGES = 50000
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def public_dataset(document: dict[str, Any]) -> dict[str, Any]:
    """Keep library responses small even when the stored file index is large."""
    if document.get("type") == "images":
        return {**document, "images": document["images"][:12]}
    return document


def reference_root(value: str) -> Path:
    if not value.strip() or not Path(value).expanduser().is_absolute():
        raise ValueError(
            message("images.provide_an_absolute_directory_path_visible_to_1c14dd")
        )
    try:
        root = Path(value).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError(
                message("images.the_image_path_must_point_to_a_directory_605979")
            )
        allowed = os.environ.get("NODEFORGE_IMAGE_ROOTS", "")
        if allowed and not any(
            root.is_relative_to(Path(item).resolve())
            for item in allowed.split(os.pathsep)
            if item
        ):
            raise ValueError(
                message("images.image_path_is_outside_the_configured_dataset__3ddef9")
            )
        return root
    except OSError as exc:
        raise ValueError(
            message("images.image_directory_is_missing_or_unreadable_by_t_02dff8")
        ) from exc


def register_paths(store: Store, body: ImagePathInput) -> dict[str, Any]:
    roots = (
        {"images": reference_root(body.path)}
        if body.pairing_layout == "side_by_side"
        else {
            "input": reference_root(body.input_path),
            "output": reference_root(body.output_path),
        }
    )
    if body.pairing_layout == "folders" and roots["input"] == roots["output"]:
        raise ValueError(
            message("images.choose_different_input_and_output_directories_9ef05c")
        )
    entries: list[dict[str, Any]] = []
    total = 0
    digest = hashlib.sha256()

    def unreadable(error: OSError) -> None:
        raise ValueError(
            message("images.a_directory_could_not_be_read_check_its_permi_c44eb6")
        ) from error

    for role, root in roots.items():
        for parent, directories, files in os.walk(
            root, followlinks=False, onerror=unreadable
        ):
            directories.sort()
            for filename in sorted(files):
                original = Path(parent) / filename
                if original.suffix.lower() not in EXTENSIONS:
                    continue
                try:
                    resolved = original.resolve(strict=True)
                    if not resolved.is_relative_to(root):
                        raise ValueError(
                            message(
                                "images.image_symlinks_must_remain_inside_the_selecte_f9d495"
                            )
                        )
                    stat = resolved.stat()
                    relative = safe_path(original.relative_to(root).as_posix())
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", Image.DecompressionBombWarning)
                        with Image.open(resolved) as image:
                            if (
                                image.format not in FORMATS
                                or image.width * image.height > MAX_PIXELS
                            ):
                                raise ValueError(
                                    message(
                                        "images.unsupported_or_oversized_image_value_279d93",
                                        value1=f"{relative}",
                                    )
                                )
                            width, height = image.size
                            # Read header EXIF without decoding pixels.
                            exif_bytes = image.info.get("exif")
                            if isinstance(exif_bytes, bytes):
                                exif = Image.Exif()
                                exif.load(exif_bytes)
                                if exif.get(274) in (5, 6, 7, 8):
                                    width, height = height, width
                            mode = image.mode
                    entry = {
                        "index": len(entries),
                        "path": relative if role == "images" else f"{role}/{relative}",
                        "source_relative": relative,
                        "root": role,
                        "width": width,
                        "height": height,
                        "mode": mode,
                        "size_bytes": stat.st_size,
                        "mtime_ns": stat.st_mtime_ns,
                        "ctime_ns": stat.st_ctime_ns,
                    }
                    total += stat.st_size
                    digest.update(json.dumps(entry, sort_keys=True).encode())
                    entries.append(entry)
                    if len(entries) > MAX_REFERENCE_IMAGES:
                        raise ValueError(
                            message(
                                "images.path_datasets_support_at_most_50_000_image_fi_220007"
                            )
                        )
                except (
                    OSError,
                    UnidentifiedImageError,
                    Image.DecompressionBombError,
                    Image.DecompressionBombWarning,
                ) as exc:
                    raise ValueError(
                        message(
                            "images.cannot_inspect_image_value_14beef",
                            value1=f"{original.name}",
                        )
                    ) from exc
    if not entries:
        raise ValueError(
            message("images.the_selected_directories_contain_no_supported_80d957")
        )
    folders = sorted(
        {
            str(parent)
            for entry in entries
            for parent in PurePosixPath(entry["path"]).parents
            if str(parent) != "."
        }
    )
    document = {
        "id": uuid4().hex,
        "type": "images",
        "source_mode": "path",
        "source_paths": {role: str(root) for role, root in roots.items()},
        "fingerprint_method": "file_metadata",
        "image_config": {
            "pairing_layout": body.pairing_layout,
            "input_half": body.input_half,
            "input_dir": "." if body.pairing_layout == "side_by_side" else "input",
            "output_dir": "" if body.pairing_layout == "side_by_side" else "output",
        },
        "name": (body.name.strip() or next(iter(roots.values())).name)[:150],
        "created_at": now(),
        "rows": len(entries),
        "size_bytes": total,
        "sha256": digest.hexdigest(),
        "columns": [],
        "preview": [],
        "images": entries,
        "folders": folders,
    }
    store.put("datasets", document, b"")
    return document


def image_file(
    directory: Path, dataset: dict[str, Any] | None, entry: dict[str, Any]
) -> Path:
    if not dataset or dataset.get("source_mode") != "path":
        return directory / f"{entry['index']}.image"
    try:
        root = reference_root(dataset["source_paths"][entry["root"]])
        path = (root / safe_path(entry["source_relative"])).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(
                message("images.referenced_image_resolves_outside_its_selecte_449ec0")
            )
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) != (
            entry["size_bytes"],
            entry["mtime_ns"],
            entry["ctime_ns"],
        ):
            raise ValueError(
                message("images.referenced_images_have_changed_register_the_d_62456d")
            )
        return path
    except OSError as exc:
        raise ValueError(
            message("images.referenced_image_is_missing_or_unreadable_che_102382")
        ) from exc


def thumbnail(store: Store, dataset: dict[str, Any], index: int) -> Path:
    directory = store.directory / "images" / str(dataset["id"])
    target = directory / f"{index}.png"
    if dataset.get("source_mode") == "path":
        source = image_file(directory, dataset, dataset["images"][index])
        if not target.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with Image.open(source) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError(
                        message("images.image_exceeds_the_decoded_pixel_limit_fd5622")
                    )
                preview = ImageOps.exif_transpose(image).convert("RGB")
                preview.thumbnail((256, 256))
                preview.save(target, format="PNG")
    return target
