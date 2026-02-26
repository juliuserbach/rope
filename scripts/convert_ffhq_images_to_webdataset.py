#!/usr/bin/env python3
"""
Convert FFHQ raw images to WebDataset tar shards for efficient LUSTRE I/O.

Usage:
    python scripts/convert_ffhq_images_to_webdataset.py \
        --images-dir data/FFHQ/images1024x1024 \
        --attributes-dir data/FFHQ/json \
        --output-dir data/FFHQ_images_wds \
        --samples-per-shard 1000
"""

import argparse
import json
import os
import sys
from pathlib import Path

try:
    import webdataset as wds
except ImportError:
    print("webdataset not installed. Install with: pip install webdataset")
    sys.exit(1)


def iter_image_files(images_dir: Path, extensions: tuple[str, ...]):
    normalized_exts = tuple(ext.lower() for ext in extensions)
    for root, dirs, files in os.walk(images_dir):
        dirs.sort()
        files.sort()
        root_path = Path(root)
        for name in files:
            path = root_path / name
            if path.suffix.lower() in normalized_exts:
                yield path


def build_sample_key(path: Path, images_dir: Path) -> str:
    rel = path.relative_to(images_dir)
    stem = rel.with_suffix("").as_posix()
    if stem.isdigit():
        return stem
    return stem.replace("/", "_")


def load_attributes(attributes_dir: Path | None, key: str) -> dict | None:
    if attributes_dir is None:
        return None
    attr_path = attributes_dir / f"{key}.json"
    if not attr_path.is_file():
        return None
    with attr_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def convert_to_webdataset(
    images_dir: Path,
    attributes_dir: Path | None,
    output_dir: Path,
    samples_per_shard: int = 1000,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp"),
    first_n: int | None = None,
    verbose: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Scanning {images_dir} and writing shards incrementally...", flush=True)

    shard_pattern = str(output_dir / "shard-%06d.tar")

    seen_keys: set[str] = set()
    total_samples = 0
    first_n_limit = max(0, int(first_n)) if first_n is not None else None
    with wds.ShardWriter(shard_pattern, maxcount=samples_per_shard) as sink:
        for i, image_path in enumerate(iter_image_files(images_dir, extensions)):
            if first_n_limit is not None and i >= first_n_limit:
                break
            key = build_sample_key(image_path, images_dir)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate key '{key}' detected for image '{image_path}'. "
                    "Ensure image filenames are unique."
                )
            seen_keys.add(key)

            ext = image_path.suffix.lower().lstrip(".")
            image_bytes = image_path.read_bytes()
            rel_path = image_path.relative_to(images_dir).as_posix()

            sample = {
                "__key__": key,
                ext: image_bytes,
                "meta.json": {"relative_path": rel_path, "extension": ext},
            }

            attrs = load_attributes(attributes_dir, key)
            if attrs is not None:
                sample["attributes.json"] = attrs

            sink.write(sample)
            total_samples += 1

            if verbose and total_samples % 5000 == 0:
                print(f"Processed {total_samples} samples...", flush=True)

    if total_samples == 0:
        print("No image files found!")
        return

    if verbose:
        print(f"Processed total: {total_samples} samples", flush=True)
        print(f"Done! Shards written to {output_dir}")
        shards = sorted(output_dir.glob("shard-*.tar"))
        print(f"Created {len(shards)} shards")
        for shard in shards[:3]:
            size_mb = shard.stat().st_size / (1024 * 1024)
            print(f"  {shard.name}: {size_mb:.1f} MB")
        if len(shards) > 3:
            print(f"  ... and {len(shards) - 3} more")


def parse_extensions(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return (".png", ".jpg", ".jpeg", ".webp")
    out: list[str] = []
    for part in raw.split(","):
        token = part.strip().lower()
        if not token:
            continue
        if not token.startswith("."):
            token = "." + token
        out.append(token)
    if not out:
        raise ValueError("No valid extensions parsed from --extensions.")
    return tuple(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert FFHQ raw images to WebDataset format",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/FFHQ/images1024x1024"),
        help="Directory containing FFHQ images (default: data/FFHQ/images1024x1024)",
    )
    parser.add_argument(
        "--attributes-dir",
        type=Path,
        default=Path("data/FFHQ/json"),
        help="Directory containing FFHQ JSON metadata; set empty string to disable.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/FFHQ_images_wds"),
        help="Output directory for WebDataset shards (default: data/FFHQ_images_wds)",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=1000,
        help="Number of samples per tar shard (default: 1000)",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=".png,.jpg,.jpeg,.webp",
        help="Comma-separated image extensions to include (default: .png,.jpg,.jpeg,.webp)",
    )
    parser.add_argument(
        "--first-n",
        type=int,
        default=None,
        help="Optional limit for quick tests.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )

    args = parser.parse_args()

    if not args.images_dir.is_dir():
        print(f"Error: Images directory not found: {args.images_dir}")
        sys.exit(1)

    attributes_dir: Path | None
    if str(args.attributes_dir).strip() == "":
        attributes_dir = None
    elif args.attributes_dir.is_dir():
        attributes_dir = args.attributes_dir
    else:
        print(f"Warning: Attributes directory not found: {args.attributes_dir}")
        print("Proceeding without attributes...")
        attributes_dir = None

    extensions = parse_extensions(args.extensions)

    convert_to_webdataset(
        images_dir=args.images_dir,
        attributes_dir=attributes_dir,
        output_dir=args.output_dir,
        samples_per_shard=args.samples_per_shard,
        extensions=extensions,
        first_n=args.first_n,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
