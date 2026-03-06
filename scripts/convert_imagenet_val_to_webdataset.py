#!/usr/bin/env python3
"""
Convert a single ImageNet validation TAR into many WebDataset shards.

This is intended for distributed evaluation where a single TAR can cause
empty-shard failures on some ranks.

Example:
    python scripts/convert_imagenet_val_to_webdataset.py \
        --input-tar /cluster/work/igp_psr/erbachj/datasets/imagenet_data/ILSVRC2012_img_val.tar \
        --output-dir /cluster/work/igp_psr/erbachj/datasets/imagenet_data/val_wds \
        --samples-per-shard 1000
"""

import argparse
import sys
import tarfile
from pathlib import Path, PurePosixPath

try:
    import webdataset as wds
except ImportError:
    print("webdataset not installed. Install with: pip install webdataset")
    sys.exit(1)


def parse_extensions(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return (".png", ".jpg", ".jpeg", ".webp")
    out: list[str] = []
    for token in raw.split(","):
        ext = token.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        out.append(ext)
    if not out:
        raise ValueError("No valid extensions parsed from --extensions.")
    return tuple(out)


def build_sample_key(member_name: str, seen: set[str], fallback_index: int) -> str:
    stem = PurePosixPath(member_name).with_suffix("").as_posix().replace("/", "_")
    if not stem:
        stem = f"sample_{fallback_index:08d}"
    key = stem
    if key in seen:
        key = f"{stem}_{fallback_index:08d}"
    seen.add(key)
    return key


def convert_tar_to_webdataset(
    input_tar: Path,
    output_dir: Path,
    *,
    samples_per_shard: int,
    extensions: tuple[str, ...],
    verbose: bool = True,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_pattern = str(output_dir / "shard-%06d.tar")

    written = 0
    skipped_non_images = 0
    skipped_empty = 0
    seen_keys: set[str] = set()

    if verbose:
        print(f"Reading source tar: {input_tar}", flush=True)
        print(f"Writing shards to : {output_dir}", flush=True)
        print(f"Extensions       : {', '.join(extensions)}", flush=True)
        print(f"Samples/shard    : {samples_per_shard}", flush=True)

    with tarfile.open(input_tar, mode="r|*") as source, wds.ShardWriter(
        shard_pattern, maxcount=samples_per_shard
    ) as sink:
        for member in source:
            if not member.isfile():
                continue

            suffix = PurePosixPath(member.name).suffix.lower()
            if suffix not in extensions:
                skipped_non_images += 1
                continue

            fileobj = source.extractfile(member)
            if fileobj is None:
                skipped_empty += 1
                continue
            payload = fileobj.read()
            if not payload:
                skipped_empty += 1
                continue

            ext = suffix.lstrip(".")
            key = build_sample_key(member.name, seen_keys, fallback_index=written)
            sample = {
                "__key__": key,
                ext: payload,
                "meta.json": {
                    "member_path": member.name,
                    "extension": ext,
                },
            }
            sink.write(sample)
            written += 1

            if verbose and written % 5000 == 0:
                print(f"Written {written} samples...", flush=True)

    if written == 0:
        raise RuntimeError(
            "No images were written. Check --extensions and the input tar contents."
        )

    shards = sorted(output_dir.glob("shard-*.tar"))
    total_size_bytes = sum(p.stat().st_size for p in shards)
    avg_size_mb = (total_size_bytes / max(1, len(shards))) / (1024 * 1024)

    print(f"Done. Wrote {written} samples into {len(shards)} shards.", flush=True)
    print(f"Skipped non-images: {skipped_non_images}", flush=True)
    print(f"Skipped empty files: {skipped_empty}", flush=True)
    print(f"Average shard size: {avg_size_mb:.1f} MB", flush=True)
    if shards:
        preview = ", ".join(p.name for p in shards[:3])
        print(f"First shards: {preview}", flush=True)
        if len(shards) > 3:
            print(f"... and {len(shards) - 3} more", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split ImageNet val TAR into multiple WebDataset shards.",
    )
    parser.add_argument(
        "--input-tar",
        type=Path,
        default=Path(
            "/cluster/work/igp_psr/erbachj/datasets/imagenet_data/ILSVRC2012_img_val.tar"
        ),
        help="Path to source validation tar.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for shard-*.tar files.",
    )
    parser.add_argument(
        "--samples-per-shard",
        type=int,
        default=1000,
        help="Number of samples per output shard (default: 1000).",
    )
    parser.add_argument(
        "--extensions",
        type=str,
        default=".jpg,.jpeg,.png,.webp",
        help="Comma-separated file extensions to include.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output.",
    )
    args = parser.parse_args()

    if not args.input_tar.is_file():
        print(f"Input tar not found: {args.input_tar}", file=sys.stderr)
        sys.exit(1)
    if args.samples_per_shard <= 0:
        print("--samples-per-shard must be > 0", file=sys.stderr)
        sys.exit(1)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        print(
            f"Output directory is not empty: {args.output_dir}\n"
            "Please choose an empty directory to avoid mixing shards.",
            file=sys.stderr,
        )
        sys.exit(1)

    extensions = parse_extensions(args.extensions)
    convert_tar_to_webdataset(
        input_tar=args.input_tar,
        output_dir=args.output_dir,
        samples_per_shard=int(args.samples_per_shard),
        extensions=extensions,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
