#!/usr/bin/env python3
"""
Convert FFHQ latents to WebDataset format for efficient LUSTRE I/O.

This script converts the individual .npz latent files into WebDataset tar shards,
which are much more efficient to read from LUSTRE filesystems due to sequential
I/O patterns instead of many small random reads.

Usage:
    python scripts/convert_to_webdataset.py \
        --latents-dir data/FFHQ_latents \
        --attributes-dir data/FFHQ/json \
        --output-dir data/FFHQ_latents_wds \
        --samples-per-shard 1000

The output shards can be read directly from LUSTRE without copying to scratch.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

try:
    import webdataset as wds
except ImportError:
    print("webdataset not installed. Install with: pip install webdataset")
    sys.exit(1)


def find_latent_files(latents_dir: Path) -> list[tuple[str, Path]]:
    """Find all .npz latent files and return (key, path) pairs sorted by key."""
    latent_files = []
    for npz_path in latents_dir.rglob("*.npz"):
        # Extract key from filename: "23000/23640.png.npz" -> "23640"
        # The .png.npz suffix comes from the original image filename
        stem = npz_path.stem  # "23640.png"
        if stem.endswith(".png"):
            key = stem[:-4]  # "23640"
        else:
            key = stem
        latent_files.append((key, npz_path))

    # Sort by numeric key for reproducibility
    latent_files.sort(key=lambda x: int(x[0]) if x[0].isdigit() else x[0])
    return latent_files


def load_attributes(attributes_dir: Path, key: str) -> dict | None:
    """Load JSON attributes for a given sample key."""
    attr_path = attributes_dir / f"{key}.json"
    if attr_path.is_file():
        with open(attr_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def convert_to_webdataset(
    latents_dir: Path,
    attributes_dir: Path | None,
    output_dir: Path,
    samples_per_shard: int = 1000,
    verbose: bool = True,
) -> None:
    """
    Convert FFHQ latents to WebDataset format.

    Args:
        latents_dir: Directory containing .npz latent files
        attributes_dir: Directory containing .json attribute files (optional)
        output_dir: Output directory for WebDataset shards
        samples_per_shard: Number of samples per tar shard
        verbose: Print progress information
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all latent files
    if verbose:
        print(f"Scanning {latents_dir} for latent files...")
    latent_files = find_latent_files(latents_dir)
    total_samples = len(latent_files)

    if total_samples == 0:
        print("No latent files found!")
        return

    if verbose:
        print(f"Found {total_samples} latent files")
        print(f"Will create ~{(total_samples + samples_per_shard - 1) // samples_per_shard} shards")

    # Create shard pattern
    shard_pattern = str(output_dir / "shard-%06d.tar")

    # Write samples to shards
    with wds.ShardWriter(shard_pattern, maxcount=samples_per_shard) as sink:
        for i, (key, npz_path) in enumerate(latent_files):
            # Load latent data
            with np.load(npz_path) as latent_file:
                moments = latent_file["moments"].astype(np.float32)
                moments_flip = latent_file.get("moments_flip", moments).astype(np.float32)

            # Build sample dict
            sample = {
                "__key__": key,
                "moments.npy": moments,
                "moments_flip.npy": moments_flip,
            }

            # Optionally include attributes
            if attributes_dir is not None:
                attrs = load_attributes(attributes_dir, key)
                if attrs is not None:
                    sample["attributes.json"] = attrs

            sink.write(sample)

            if verbose and (i + 1) % 5000 == 0:
                print(f"Processed {i + 1}/{total_samples} samples...")

    if verbose:
        print(f"Done! Shards written to {output_dir}")
        # List created shards
        shards = sorted(output_dir.glob("shard-*.tar"))
        print(f"Created {len(shards)} shards:")
        for shard in shards[:3]:
            size_mb = shard.stat().st_size / (1024 * 1024)
            print(f"  {shard.name}: {size_mb:.1f} MB")
        if len(shards) > 3:
            print(f"  ... and {len(shards) - 3} more")


def main():
    parser = argparse.ArgumentParser(
        description="Convert FFHQ latents to WebDataset format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--latents-dir",
        type=Path,
        default=Path("data/FFHQ_latents"),
        help="Directory containing .npz latent files (default: data/FFHQ_latents)",
    )
    parser.add_argument(
        "--attributes-dir",
        type=Path,
        default=None,
        help="Directory containing .json attribute files (optional)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/FFHQ_latents_wds"),
        help="Output directory for WebDataset shards (default: data/FFHQ_latents_wds)",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=1000,
        help="Number of samples per tar shard (default: 1000)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    args = parser.parse_args()

    if not args.latents_dir.is_dir():
        print(f"Error: Latents directory not found: {args.latents_dir}")
        sys.exit(1)

    if args.attributes_dir is not None and not args.attributes_dir.is_dir():
        print(f"Warning: Attributes directory not found: {args.attributes_dir}")
        print("Proceeding without attributes...")
        args.attributes_dir = None

    convert_to_webdataset(
        latents_dir=args.latents_dir,
        attributes_dir=args.attributes_dir,
        output_dir=args.output_dir,
        samples_per_shard=args.samples_per_shard,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
