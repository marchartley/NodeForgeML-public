"""Create deterministic PNG pairs without downloading external image collections.

python3 examples/model-families/prepare_images.py
Use the resulting path-only dataset roots in the local application.
Only the Python standard library is required.
"""

import random
import struct
import zlib
from pathlib import Path


def png(path: Path, pixels: list[list[int]]) -> None:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + kind
            + data
            + struct.pack("!I", zlib.crc32(kind + data))
        )

    raw = b"".join(b"\x00" + bytes(row) for row in pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(
            b"IHDR", struct.pack("!2I5B", len(pixels[0]), len(pixels), 8, 0, 0, 0, 0)
        )
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def prepare(root: Path, count: int = 20) -> None:
    rng = random.Random(42)
    for index in range(count):
        left, top = rng.randrange(5, 20), rng.randrange(5, 20)
        mask = [
            [
                255 if left <= x < left + 28 and top <= y < top + 28 else 0
                for x in range(64)
            ]
            for y in range(64)
        ]
        clean = [
            [
                min(255, max(0, int(value * 0.6 + (x + y) * 0.5)))
                for x, value in enumerate(row)
            ]
            for y, row in enumerate(mask)
        ]
        noisy_mask = [
            [min(255, max(0, int(value + rng.gauss(0, 20)))) for value in row]
            for row in mask
        ]
        noisy_clean = [
            [min(255, max(0, int(value + rng.gauss(0, 20)))) for value in row]
            for row in clean
        ]
        for task, source, target in [
            ("segmentation", noisy_mask, mask),
            ("restoration", noisy_clean, clean),
        ]:
            png(root / task / "inputs" / f"{index:04d}.png", source)
            png(root / task / "outputs" / f"{index:04d}.png", target)


if __name__ == "__main__":
    prepare(Path("datasets/model-families/images"))
    print("Created synthetic image pairs in datasets/model-families/images")
