"""Generate paired outline/colored-shape PNGs for a local pix2pix smoke test."""

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if not 5 <= args.count <= 1000:
        parser.error("--count must be between 5 and 1000")
    args.directory.mkdir(parents=True, exist_ok=True)
    randomizer = random.Random(42)
    for index in range(args.count):
        path = args.directory / f"pair-{index:04d}.png"
        if path.exists():
            parser.error(f"Refusing to overwrite {path}")
        source = Image.new("RGB", (64, 64), "white")
        target = Image.new("RGB", (64, 64), "white")
        bounds = (randomizer.randint(6, 20), randomizer.randint(6, 20), randomizer.randint(40, 58), randomizer.randint(40, 58))
        color = tuple(randomizer.randint(30, 220) for _ in range(3))
        if index % 2:
            ImageDraw.Draw(source).ellipse(bounds, outline="black", width=2)
            ImageDraw.Draw(target).ellipse(bounds, fill=color)
        else:
            ImageDraw.Draw(source).rectangle(bounds, outline="black", width=2)
            ImageDraw.Draw(target).rectangle(bounds, fill=color)
        pair = Image.new("RGB", (128, 64))
        pair.paste(source, (0, 0))
        pair.paste(target, (64, 0))
        pair.save(path)
    print(f"Created {args.count} side-by-side pairs in {args.directory}")


if __name__ == "__main__":
    main()
