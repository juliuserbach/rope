import glob
import json
import os
import re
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


def _looks_like_remote_url(spec: str) -> bool:
    if "://" in spec:
        return True
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", spec))


def _resolve_shard_pattern(shard_pattern: str) -> str:
    parts = [part.strip() for part in str(shard_pattern).split("::") if part.strip()]
    if not parts:
        raise ValueError("shard_pattern must not be empty.")
    base_dir = os.environ.get("HYDRA_ORIG_CWD") or os.getcwd()
    resolved: list[str] = []
    for part in parts:
        if _looks_like_remote_url(part) or os.path.isabs(part):
            resolved.append(part)
        else:
            resolved.append(str((Path(base_dir) / part).resolve()))
    return "::".join(resolved)


def _expand_shard_urls(wds_module, shard_pattern: str) -> list[str]:
    expand_urls = getattr(getattr(wds_module, "shardlists", None), "expand_urls", None)
    expanded_specs = expand_urls(shard_pattern) if callable(expand_urls) else [shard_pattern]
    urls: list[str] = []
    for spec in expanded_specs:
        if _looks_like_remote_url(spec):
            urls.append(spec)
            continue
        if any(ch in spec for ch in "*?[]"):
            matches = sorted(glob.glob(spec))
            urls.extend(matches)
        else:
            if Path(spec).is_file():
                urls.append(spec)
    if urls:
        return urls
    raise FileNotFoundError(
        f"No WebDataset shards found for pattern '{shard_pattern}'. "
        "Set the shard pattern to an absolute path or verify shard files."
    )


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


class WebDatasetLatents(torch.utils.data.IterableDataset):
    """
    WebDataset-based loader for FFHQ latents, optimized for LUSTRE filesystems.

    This loader reads pre-converted WebDataset shards containing latents,
    using sequential I/O patterns that are much more efficient on LUSTRE
    than random access to many small files.

    The shards should be created using scripts/convert_to_webdataset.py.

    Parameters
    ----------
    shard_pattern : str
        Glob pattern for tar shards, e.g. "data/FFHQ_latents_wds/shard-{000000..000069}.tar"
        or "data/FFHQ_latents_wds/*.tar"
    latents_key : str
        Key for latent tensor in the shard (default: "moments")
    latents_flip_key : str, optional
        Key for flipped latent tensor (default: "moments_flip")
    latents_random_flip : bool
        Whether to randomly choose between normal and flipped latents (default: True)
    latent_scale : float
        Scale factor applied to sampled latents (default: 0.2325)
    shuffle_buffer : int
        Size of the shuffle buffer (default: 1000)
    target_transform : callable, optional
        Transform applied to attributes to produce labels
    epoch_length : int, optional
        If set, limits the number of samples per epoch (for compatibility with
        non-iterable dataset expectations)
    """

    def __init__(
        self,
        shard_pattern: str,
        latents_key: str = "moments",
        latents_flip_key: Optional[str] = "moments_flip",
        latents_random_flip: bool = True,
        latent_scale: float = 0.2325,
        label_key: Optional[str] = None,
        default_label: int = -1,
        shuffle_buffer: int = 1000,
        target_transform: Optional[Callable[[Any], Any]] = None,
        epoch_length: Optional[int] = None,
    ):
        super().__init__()
        try:
            import webdataset as wds
        except ImportError as e:
            raise ImportError(
                "webdataset is required for WebDatasetLatents. "
                "Install with: pip install webdataset"
            ) from e

        self._wds = wds
        self.shard_pattern = _resolve_shard_pattern(shard_pattern)
        self.shard_urls = _expand_shard_urls(self._wds, self.shard_pattern)
        self.latents_key = latents_key
        self.latents_flip_key = latents_flip_key
        self.latents_random_flip = bool(latents_random_flip)
        self.latent_scale = latent_scale
        self.label_key = str(label_key).strip() if label_key is not None and str(label_key).strip() else None
        self.default_label = int(default_label)
        self.shuffle_buffer = shuffle_buffer
        self.target_transform = target_transform
        self.epoch_length = epoch_length

    def _extract_label(self, sample: dict) -> Optional[int]:
        if self.label_key is None:
            return None
        value = sample.get(self.label_key, sample.get(f"{self.label_key}.npy"))
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            return int(value.reshape(-1)[0].item())
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return None
            return int(value.reshape(-1)[0].item())
        if isinstance(value, (np.integer, int)):
            return int(value)
        if isinstance(value, (np.floating, float)):
            return int(value)
        return None

    def _process_sample(self, sample: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Process a single sample from WebDataset."""
        # Get latent array - choose between normal and flipped
        moments_key = f"{self.latents_key}.npy"
        flip_key = f"{self.latents_flip_key}.npy" if self.latents_flip_key else None

        if self.latents_random_flip and flip_key and flip_key in sample:
            if torch.rand(1).item() < 0.5:
                moments_key = flip_key

        latent_array = sample[moments_key]
        if isinstance(latent_array, np.ndarray):
            latent_tensor = torch.from_numpy(latent_array).float()
        else:
            latent_tensor = latent_array.float()

        # Apply DiagonalGaussianDistribution sampling (same as ImageDataset)
        posterior = DiagonalGaussianDistribution(latent_tensor.unsqueeze(0))
        latent_tensor = posterior.sample().mul_(self.latent_scale)[0]

        # Process attributes/labels
        if self.target_transform is not None:
            attrs = sample.get("attributes.json")
            label = self.target_transform(attrs)
            if label is None:
                label = torch.full((), self.default_label, dtype=torch.long)
        elif self.label_key is not None:
            parsed_label = self._extract_label(sample)
            if parsed_label is None:
                label = torch.full((), self.default_label, dtype=torch.long)
            else:
                label = torch.tensor(parsed_label, dtype=torch.long)
        else:
            label = torch.full((), self.default_label, dtype=torch.long)

        return latent_tensor, label

    def _make_pipeline(self):
        """Create the WebDataset pipeline."""
        wds = self._wds
        shard_shuffle = max(1, int(self.shuffle_buffer))
        nodesplitter = getattr(getattr(wds, "shardlists", None), "split_by_node", None)
        dataset_kwargs = {"shardshuffle": shard_shuffle}
        if nodesplitter is not None:
            dataset_kwargs["nodesplitter"] = nodesplitter
        pipeline = (
            wds.WebDataset(self.shard_urls, **dataset_kwargs)
            .shuffle(self.shuffle_buffer)
            .decode()
            .map(self._process_sample)
        )
        if self.epoch_length is not None:
            pipeline = pipeline.with_length(self.epoch_length)
        return pipeline

    def __iter__(self):
        return iter(self._make_pipeline())

    def __len__(self) -> int:
        """Return epoch length if set, otherwise raise TypeError."""
        if self.epoch_length is not None:
            return self.epoch_length
        raise TypeError(
            "WebDatasetLatents has no len() by default. "
            "Set epoch_length to enable len() for progress bars."
        )


class WebDatasetImages(torch.utils.data.IterableDataset):
    """
    WebDataset-based loader for FFHQ raw images.

    This loader reads image shards from tar files and yields `(image, label)`
    pairs with the same interface as `ImageDataset`.

    Parameters
    ----------
    shard_pattern : str
        Glob/brace pattern for tar shards, e.g. "data/FFHQ_images_wds/shard-*.tar".
    image_key : str, optional
        Explicit key for image payload in each sample (e.g. "png", "jpg").
        When omitted, the loader auto-detects common image extensions.
    image_exts : tuple[str, ...]
        Extensions used for auto-detection when `image_key` is not provided.
    shuffle_buffer : int
        Size of the shuffle buffer.
    transform : callable, optional
        Transform applied to decoded image data.
    target_transform : callable, optional
        Transform applied to `attributes.json` to produce labels.
    epoch_length : int, optional
        If set, limits the number of samples per epoch for progress bars.
    """

    def __init__(
        self,
        shard_pattern: str,
        image_key: Optional[str] = None,
        image_exts: tuple[str, ...] = ("png", "jpg", "jpeg", "webp"),
        shuffle_buffer: int = 1000,
        transform: Optional[Callable[[Any], Any]] = None,
        target_transform: Optional[Callable[[Any], Any]] = None,
        epoch_length: Optional[int] = None,
    ):
        super().__init__()
        try:
            import webdataset as wds
        except ImportError as e:
            raise ImportError(
                "webdataset is required for WebDatasetImages. "
                "Install with: pip install webdataset"
            ) from e

        if image_key is not None and not str(image_key).strip():
            image_key = None
        ext_values = tuple(str(ext).strip().lower().lstrip(".") for ext in image_exts if str(ext).strip())
        if not ext_values:
            raise ValueError("image_exts must include at least one extension.")

        self._wds = wds
        self.shard_pattern = _resolve_shard_pattern(shard_pattern)
        self.shard_urls = _expand_shard_urls(self._wds, self.shard_pattern)
        self.image_key = image_key
        self.image_exts = ext_values
        self.shuffle_buffer = int(shuffle_buffer)
        self.transform = transform
        self.target_transform = target_transform
        self.epoch_length = epoch_length

    def _extract_image(self, sample: dict) -> Any:
        if self.image_key:
            if self.image_key in sample:
                return sample[self.image_key]
            raise KeyError(
                f"Configured image_key '{self.image_key}' not found in sample keys: "
                f"{sorted(sample.keys())}"
            )

        for ext in self.image_exts:
            if ext in sample:
                return sample[ext]

        for key, value in sample.items():
            lowered = str(key).lower()
            if lowered in self.image_exts:
                return value
            if any(lowered.endswith(f".{ext}") for ext in self.image_exts):
                return value

        raise KeyError(f"No image payload found in sample keys: {sorted(sample.keys())}")

    @staticmethod
    def _to_tensor(image: Any) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            tensor = image.float()
            if tensor.ndim == 3 and tensor.max().item() > 1.0:
                tensor = tensor / 255.0
            return tensor

        if isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
            array = np.asarray(pil_image, dtype=np.float32)
        elif isinstance(image, np.ndarray):
            array = image
            if array.ndim == 2:
                array = np.repeat(array[..., None], 3, axis=2)
            if array.ndim != 3:
                raise ValueError(f"Expected image ndarray with 3 dims, got shape {array.shape}.")
            if array.shape[2] == 1:
                array = np.repeat(array, 3, axis=2)
            elif array.shape[2] > 3:
                array = array[:, :, :3]
            if array.dtype != np.float32:
                array = array.astype(np.float32)
        else:
            raise TypeError(f"Unsupported image type {type(image)!r}")

        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous().float()
        if tensor.max().item() > 1.0:
            tensor = tensor / 255.0
        return tensor

    def _process_sample(self, sample: dict) -> tuple[torch.Tensor, torch.Tensor]:
        image = self._extract_image(sample)
        if isinstance(image, Image.Image):
            image = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] > 3:
                image = image[:, :, :3]

        if self.transform is not None:
            image = self.transform(image)
        image_tensor = self._to_tensor(image)

        if self.target_transform is not None:
            attrs = sample.get("attributes.json")
            label = self.target_transform(attrs)
            if label is None:
                label = torch.full((), -1, dtype=torch.long)
        else:
            label = torch.full((), -1, dtype=torch.long)

        return image_tensor, label

    def _make_pipeline(self):
        wds = self._wds
        shard_shuffle = max(1, int(self.shuffle_buffer))
        nodesplitter = getattr(getattr(wds, "shardlists", None), "split_by_node", None)
        dataset_kwargs = {"shardshuffle": shard_shuffle}
        if nodesplitter is not None:
            dataset_kwargs["nodesplitter"] = nodesplitter

        pipeline = (
            wds.WebDataset(self.shard_urls, **dataset_kwargs)
            .shuffle(self.shuffle_buffer)
            .decode("pil")
            .map(self._process_sample)
        )
        if self.epoch_length is not None:
            pipeline = pipeline.with_length(self.epoch_length)
        return pipeline

    def __iter__(self):
        return iter(self._make_pipeline())

    def __len__(self) -> int:
        if self.epoch_length is not None:
            return self.epoch_length
        raise TypeError(
            "WebDatasetImages has no len() by default. "
            "Set epoch_length to enable len() for progress bars."
        )


def make_webdataset_loader(
    shard_pattern: str,
    batch_size: int,
    num_workers: int = 4,
    latents_key: str = "moments",
    latents_flip_key: Optional[str] = "moments_flip",
    latents_random_flip: bool = True,
    latent_scale: float = 0.2325,
    shuffle_buffer: int = 1000,
    target_transform: Optional[Callable[[Any], Any]] = None,
    epoch_length: Optional[int] = None,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader using WebDataset for FFHQ latents.

    This is a convenience function that creates the dataset and wraps it
    in a DataLoader with appropriate settings for distributed training.

    Parameters
    ----------
    shard_pattern : str
        Glob pattern for tar shards
    batch_size : int
        Batch size per worker
    num_workers : int
        Number of data loading workers
    latents_key, latents_flip_key, latents_random_flip, latent_scale, shuffle_buffer,
    target_transform, epoch_length : see WebDatasetLatents
    pin_memory : bool
        Whether to pin memory for faster GPU transfer
    drop_last : bool
        Whether to drop the last incomplete batch

    Returns
    -------
    DataLoader
        Configured DataLoader for training
    """
    dataset = WebDatasetLatents(
        shard_pattern=shard_pattern,
        latents_key=latents_key,
        latents_flip_key=latents_flip_key,
        latents_random_flip=latents_random_flip,
        latent_scale=latent_scale,
        shuffle_buffer=shuffle_buffer,
        target_transform=target_transform,
        epoch_length=epoch_length,
    )

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        # Note: shuffle=False because WebDataset handles shuffling internally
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
