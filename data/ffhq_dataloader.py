import json
import os
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from src.vae import DiagonalGaussianDistribution

try:
    import torch.distributed as dist
except ImportError:  # pragma: no cover - torch may omit distributed support
    dist = None  # type: ignore[assignment]


def find_images_in_subfolders(base_path, extensions=(".png", ".jpg", ".jpeg")):
    """
    Recursively find all image files in subfolders of the given base path.

    Args:
        base_path (str): The base directory to search.
        extensions (tuple): A tuple of file extensions to look for.
    """
    image_files = []
    for root, _, files in os.walk(base_path):
        for file in files:
            if file.lower().endswith(extensions):
                image_files.append(os.path.join(root, file))
    return image_files


def _extract_nested(metadata: Any, key_path: str) -> Any:
    """
    Retrieve a nested value from metadata using a dotted key path. Handles the
    FFHQ JSON convention where the root may be a list containing a single dict.
    """
    if metadata is None:
        return None
    current = metadata
    if isinstance(current, list):
        current = current[0] if current else None
    for key in key_path.split("."):
        if current is None:
            return None
        if isinstance(current, list):
            current = current[0] if current else None
        if isinstance(current, dict):
            current = current.get(key)
        else:
            return None
    return current


def make_face_attribute_target(
    attribute: str,
    mapping: Optional[Dict[str, Any]] = None,
    default: Any = None,
    ignore_case: bool = True,
) -> Callable[[Any], Any]:
    """
    Build a target transform that extracts a specific attribute from the FFHQ
    metadata dict and (optionally) maps it to a numeric label.

    Parameters
    ----------
    attribute : str
        Dotted path to the attribute (e.g. "faceAttributes.gender").
    mapping : dict, optional
        If provided, maps the raw attribute value to a label. Keys are coerced
        to strings. When `ignore_case` is True the lookup is case-insensitive.
    default : Any, optional
        Value returned when the attribute is missing or not in the mapping.
    ignore_case : bool, default True
        Whether to normalise string keys to lowercase before lookup.
    """

    norm_mapping: Optional[Dict[str, Any]]
    if mapping is None:
        norm_mapping = None
    else:
        if ignore_case:
            norm_mapping = {str(k).lower(): v for k, v in mapping.items()}
        else:
            norm_mapping = {str(k): v for k, v in mapping.items()}

    def transform(metadata: Any) -> Any:
        value = _extract_nested(metadata, attribute)
        if value is None:
            return default
        if norm_mapping is None:
            return value
        key = str(value)
        if ignore_case:
            key = key.lower()
        return norm_mapping.get(key, default)

    return transform


class ImageDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        folder,
        resolution=128,
        attributes_folder=None,
        metadata_filter: Optional[Callable[[Any], bool]] = None,
        transform: Optional[Callable[[Image.Image], Any]] = None,
        target_transform: Optional[Callable[[Any], Any]] = None,
        *,
        load_latents: bool = False,
        latents_folder: Optional[str] = None,
        latents_key: str = "moments",
        latents_flip_key: Optional[str] = "moments_flip",
        latents_random_flip: bool = True,
        latent_transform: Optional[Callable[[torch.Tensor], Any]] = None,
        manifest_path: Optional[str] = None,
        use_manifest_cache: bool = True,
        force_manifest_refresh: bool = False,
        first_n: Optional[int] = None,
        last_n: Optional[int] = None,
    ):
        self.parent_folder = Path(folder)
        self.resolution = resolution
        self.attributes_folder = Path(attributes_folder) if attributes_folder else None
        if self.attributes_folder and not self.attributes_folder.exists():
            raise FileNotFoundError(f"Attributes folder not found: {self.attributes_folder}")
        self.transform = transform
        self.target_transform = target_transform
        self.load_latents = bool(load_latents)
        self.latent_transform = latent_transform
        self.latents_key = latents_key
        self.latents_flip_key = latents_flip_key
        self.latents_random_flip = bool(latents_random_flip)
        self._filter_signature = self._describe_callable(metadata_filter)
        self.use_manifest_cache = bool(use_manifest_cache)
        self.force_manifest_refresh = bool(force_manifest_refresh)
        self._manifest_path = self._resolve_manifest_path(manifest_path) if self.use_manifest_cache else None

        if self.load_latents:
            if latents_folder is None:
                raise ValueError("latents_folder must be provided when load_latents is True.")
            self.latents_folder = Path(latents_folder)
            if not self.latents_folder.exists():
                raise FileNotFoundError(f"Latents folder not found: {self.latents_folder}")
        else:
            self.latents_folder = Path(latents_folder) if latents_folder else None

        samples: list[Tuple[str, Optional[Path], Optional[Any], str]]
        missing_latents = 0
        manifest_payload: Optional[Tuple[list[Tuple[str, Optional[Path], Optional[Any], str]], int]] = None
        if self._manifest_enabled() and not self.force_manifest_refresh:
            manifest_payload = self._try_load_manifest()

        if manifest_payload is not None:
            samples, missing_latents = manifest_payload
        else:
            if self._manifest_enabled() and self._is_distributed():
                if self._distributed_rank() == 0:
                    samples, missing_latents = self._build_sample_index(metadata_filter)
                    try:
                        self._write_manifest(samples, missing_latents)
                    finally:
                        self._distributed_barrier()
                else:
                    self._distributed_barrier()
                    loaded_after_sync = self._try_load_manifest()
                    if loaded_after_sync is not None:
                        samples, missing_latents = loaded_after_sync
                    else:
                        samples, missing_latents = self._build_sample_index(metadata_filter)
            else:
                samples, missing_latents = self._build_sample_index(metadata_filter)
                if self._manifest_enabled():
                    self._write_manifest(samples, missing_latents)

        self.samples = samples
        if first_n is not None:
            self.samples = self.samples[:first_n]
        if last_n is not None:
            self.samples = self.samples[-last_n:]
        self.image_paths = [sample[0] for sample in self.samples]
        
        if self.load_latents and missing_latents:
            warnings.warn(
                f"Skipped {missing_latents} files without cached latents under '{self.latents_folder}'.",
                RuntimeWarning,
            )

    def __len__(self):
        return len(self.samples)

    def load_image(self, path):
        image = Image.open(path).convert("RGB")
        image = image.resize((self.resolution, self.resolution))  # Resize to a fixed size for simplicity
        return image

    def _resolve_attribute_path(self, image_path):
        if not self.attributes_folder:
            return None
        candidate = self.attributes_folder / f"{Path(image_path).stem}.json"
        return candidate if candidate.is_file() else None

    def _read_attributes(self, attr_path: Path):
        if not attr_path:
            return None
        with attr_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def load_attributes(self, attr_path):
        return self._read_attributes(Path(attr_path)) if attr_path else None

    def _latent_path(self, relative_path: str) -> Path:
        if self.latents_folder is None:
            raise RuntimeError("Latents folder is not configured for this dataset.")
        relative = Path(relative_path)
        latent_rel = Path(f"{relative.as_posix()}.npz")
        return self.latents_folder / latent_rel

    def _load_latents(self, relative_path: str) -> torch.Tensor:
        latent_path = self._latent_path(relative_path)
        with np.load(latent_path) as latent_file:
            key = self.latents_key
            if self.latents_random_flip and self.latents_flip_key and self.latents_flip_key in latent_file:
                if torch.rand(1).item() < 0.5:
                    key = self.latents_flip_key
            if key not in latent_file:
                available = ", ".join(latent_file.files)
                raise KeyError(f"Key '{key}' not found in latent file '{latent_path}'. Available: {available}.")
            latent_array = np.array(latent_file[key], copy=True)
        latent_tensor = torch.from_numpy(latent_array).float()
        # inintialize as DiagonalGaussianDistribution 
        posterior = DiagonalGaussianDistribution(latent_tensor.unsqueeze(0))
        latent_tensor = posterior.sample().mul_(0.2325)[0]  # scale to match VAE output stddev # C, H, W
        return latent_tensor

    def __getitem__(self, idx):
        image_path, attr_path, attr_data, rel_path = self.samples[idx]
        if self.load_latents:
            sample = self._load_latents(rel_path)
            transform = self.latent_transform
        else:
            sample = self.load_image(image_path)
            transform = self.transform
        if transform:
            sample = transform(sample)
        if self.target_transform:
            attributes_source = attr_data if attr_data is not None else self._read_attributes(attr_path)
            attributes = self.target_transform(attributes_source)
            if attributes is None:
                attributes = torch.full((), -1, dtype=torch.long)
        else:
            attributes = torch.full((), -1, dtype=torch.long)
        return sample, attributes

    def _manifest_enabled(self) -> bool:
        return self.use_manifest_cache and self._manifest_path is not None

    def _resolve_manifest_path(self, manifest_path: Optional[str]) -> Optional[Path]:
        if manifest_path:
            path = Path(manifest_path).expanduser()
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                warnings.warn(
                    f"Failed to create manifest directory '{path.parent}': {exc}",
                    RuntimeWarning,
                )
                return None
            return path

        cache_root = os.environ.get("KOSMOS_DATA_CACHE")
        if cache_root:
            base = Path(cache_root).expanduser()
        else:
            xdg_cache = os.environ.get("XDG_CACHE_HOME")
            if xdg_cache:
                base = Path(xdg_cache).expanduser()
            else:
                base = Path.home() / ".cache"
        base = base / "kosmos" / "manifests"
        try:
            base.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None

        safe_name = f"{self.parent_folder.name}_{self.resolution}px"
        return base / f"{safe_name}.pt"

    @staticmethod
    def _describe_callable(fn: Optional[Callable[..., Any]]) -> Optional[str]:
        if fn is None:
            return None
        module = getattr(fn, "__module__", None)
        qualname = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None)
        if module and qualname:
            return f"{module}.{qualname}"
        if qualname:
            return str(qualname)
        return repr(fn)

    def _build_sample_index(
        self,
        metadata_filter: Optional[Callable[[Any], bool]],
    ) -> Tuple[list[Tuple[str, Optional[Path], Optional[Any], str]], int]:
        image_paths = find_images_in_subfolders(str(self.parent_folder))
        image_paths.sort()
        missing_latents = 0
        samples: list[Tuple[str, Optional[Path], Optional[Any], str]] = []
        for image_path in image_paths:
            rel_path = os.path.relpath(image_path, self.parent_folder)
            if self.load_latents:
                latent_path = self._latent_path(rel_path)
                if not latent_path.is_file():
                    missing_latents += 1
                    continue

            attr_path = self._resolve_attribute_path(image_path)
            attr_data = None

            if metadata_filter:
                if not attr_path:
                    continue
                attr_data = self._read_attributes(attr_path)
                if not metadata_filter(attr_data):
                    continue

            samples.append((image_path, attr_path, attr_data, rel_path))

        return samples, missing_latents

    def _write_manifest(
        self,
        samples: list[Tuple[str, Optional[Path], Optional[Any], str]],
        missing_latents: int,
    ) -> None:
        if not self._manifest_enabled():
            return
        assert self._manifest_path is not None  # mypy hint

        dataset_info = {
            "folder": str(self.parent_folder.resolve()),
            "attributes_folder": str(self.attributes_folder.resolve())
            if self.attributes_folder
            else None,
            "resolution": int(self.resolution),
            "load_latents": bool(self.load_latents),
            "latents_folder": str(self.latents_folder.resolve())
            if self.latents_folder
            else None,
            "filter_signature": self._filter_signature,
        }

        entries = []
        for image_path, attr_path, attr_data, rel_path in samples:
            attr_rel: Optional[str] = None
            if attr_path is not None:
                if self.attributes_folder:
                    try:
                        attr_rel = attr_path.relative_to(self.attributes_folder).as_posix()
                    except ValueError:
                        attr_rel = str(attr_path)
                else:
                    attr_rel = str(attr_path)

            entries.append(
                {
                    "rel_path": rel_path,
                    "attr_rel_path": attr_rel,
                    "attr_data": attr_data,
                }
            )

        payload = {
            "version": 1,
            "dataset": dataset_info,
            "missing_latents": int(missing_latents),
            "samples": entries,
        }

        tmp_path = self._manifest_path.with_suffix(self._manifest_path.suffix + ".tmp")
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, self._manifest_path)
        except Exception as exc:  # pragma: no cover - filesystem-dependent
            warnings.warn(f"Failed to write manifest '{self._manifest_path}': {exc}", RuntimeWarning)
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

    def _try_load_manifest(
        self,
    ) -> Optional[Tuple[list[Tuple[str, Optional[Path], Optional[Any], str]], int]]:
        if not self._manifest_enabled():
            return None
        assert self._manifest_path is not None

        if not self._manifest_path.is_file():
            return None

        try:
            payload = torch.load(self._manifest_path, map_location="cpu")
        except Exception as exc:  # pragma: no cover - corrupted cache
            warnings.warn(f"Failed to read manifest '{self._manifest_path}': {exc}", RuntimeWarning)
            return None

        if not isinstance(payload, dict):
            return None

        dataset_info = payload.get("dataset", {})
        if not isinstance(dataset_info, dict):
            return None

        def _resolve_path(value: Optional[str]) -> Optional[Path]:
            if value is None:
                return None
            return Path(value)

        parent_resolved = self.parent_folder.resolve()
        folder_in_manifest = _resolve_path(dataset_info.get("folder"))
        if folder_in_manifest and folder_in_manifest != parent_resolved:
            return None

        attr_folder_in_manifest = _resolve_path(dataset_info.get("attributes_folder"))
        if attr_folder_in_manifest != (
            self.attributes_folder.resolve() if self.attributes_folder else None
        ):
            return None

        if int(dataset_info.get("resolution", self.resolution)) != int(self.resolution):
            return None

        if bool(dataset_info.get("load_latents", self.load_latents)) != bool(self.load_latents):
            return None

        latents_folder_in_manifest = _resolve_path(dataset_info.get("latents_folder"))
        if latents_folder_in_manifest != (
            self.latents_folder.resolve() if self.latents_folder else None
        ):
            return None

        if dataset_info.get("filter_signature") != self._filter_signature:
            return None

        entries = payload.get("samples")
        if not isinstance(entries, list):
            return None

        samples: list[Tuple[str, Optional[Path], Optional[Any], str]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                return None
            rel_path = entry.get("rel_path")
            if rel_path is None:
                return None
            image_path = str(self.parent_folder / rel_path)

            attr_rel_path = entry.get("attr_rel_path")
            attr_path: Optional[Path] = None
            if attr_rel_path is not None:
                attr_rel_path = str(attr_rel_path)
                attr_candidate = Path(attr_rel_path)
                if attr_candidate.is_absolute() or self.attributes_folder is None:
                    attr_path = attr_candidate
                else:
                    attr_path = self.attributes_folder / Path(attr_rel_path)

            attr_data = entry.get("attr_data")
            samples.append((image_path, attr_path, attr_data, rel_path))

        missing_latents = int(payload.get("missing_latents", 0))
        return samples, missing_latents

    @staticmethod
    def _is_distributed() -> bool:
        return bool(dist) and dist.is_available() and dist.is_initialized()

    @staticmethod
    def _distributed_rank() -> int:
        if ImageDataset._is_distributed():
            return dist.get_rank()
        return 0

    @staticmethod
    def _distributed_barrier() -> None:
        if ImageDataset._is_distributed():
            dist.barrier()

    @staticmethod
    def _primary_face_attributes(attributes):
        if not attributes:
            return None
        if isinstance(attributes, list):
            if not attributes:
                return None
            first = attributes[0]
        else:
            first = attributes
        if not isinstance(first, dict):
            return None
        return first.get("faceAttributes")

    @classmethod
    def for_gender(cls, folder, attributes_folder, gender, **kwargs):
        if gender is None:
            raise ValueError("gender must be provided")
        gender = str(gender).lower()

        def filter_fn(attrs):
            face_attrs = cls._primary_face_attributes(attrs)
            if not face_attrs:
                return False
            attr_gender = face_attrs.get("gender")
            return attr_gender is not None and str(attr_gender).lower() == gender

        return cls(folder, attributes_folder=attributes_folder, metadata_filter=filter_fn, **kwargs)

    @classmethod
    def for_age_range(
        cls,
        folder,
        attributes_folder,
        min_age: Optional[float] = None,
        max_age: Optional[float] = None,
        **kwargs,
    ):
        if min_age is None and max_age is None:
            raise ValueError("At least one of min_age or max_age must be provided")

        def filter_fn(attrs):
            face_attrs = cls._primary_face_attributes(attrs)
            if not face_attrs:
                return False
            age = face_attrs.get("age")
            if age is None:
                return False
            if min_age is not None and age < min_age:
                return False
            if max_age is not None and age > max_age:
                return False
            return True

        return cls(
            folder,
            attributes_folder=attributes_folder,
            metadata_filter=filter_fn,
            **kwargs,
        )


if __name__ == "__main__":
    # visualize random samples from filtered datasets
    import matplotlib.pyplot as plt

    images_root = "/home/erbachj/scratch2/projects/kosmos/data/FFHQ/images1024x1024/"
    attrs_root = "/home/erbachj/scratch2/projects/kosmos/data/FFHQ/json/"

    datasets = [
        ("female", ImageDataset.for_gender(images_root, attrs_root, gender="female")),
        ("child", ImageDataset.for_age_range(images_root, attrs_root, max_age=13)),
    ]

    for label, dataset in datasets:
        print(f"Dataset '{label}' size: {len(dataset)}")
        if not len(dataset):
            continue
        for _ in range(3):
            idx = np.random.randint(0, len(dataset))
            image, attributes = dataset[idx]
            plt.imshow(image)
            plt.axis("off")
            print(f"Sample '{label}' attributes:", attributes)
            plt.show()

        # print attributes line by line
        for k, v in attributes[0].items():
            print(f"  {k}: {v}")
