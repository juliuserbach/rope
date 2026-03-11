"""Compute FID reference statistics for FFHQ 256x256 images.

Run this once to build the `.npz` file consumed during training. The script
reads images from `data/FFHQ/images256x256` and writes the statistics to
`fid_stats/ffhq256_stats.npz`.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.fid_eval import compute_and_save_fid_stats_with_torch_fidelity


def main() -> None:
    data_root = Path("data/FFHQ/images256x256").resolve()
    if not data_root.exists():
        raise FileNotFoundError(f"Expected dataset directory {data_root} not found")

    out_path = Path("fid_stats/").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Computing FID stats from {data_root} -> {out_path}")
    metrics, saved_path = compute_and_save_fid_stats_with_torch_fidelity(
        dataset_folder=str(data_root),
        out_path=str(out_path),
        cuda=True,
        isc=False,
        verbose=True,
    )

    print("Finished computing FID reference statistics.")
    print(f"  Saved file: {saved_path}")
    print(f"  Metrics snapshot: {metrics}")


if __name__ == "__main__":
    main()
