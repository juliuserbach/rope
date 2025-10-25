import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch
import numpy as np
from PIL import Image

import os

def find_images_in_subfolders(base_path, extensions=('.png', '.jpg', '.jpeg')):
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
    ):
        self.parent_folder = Path(folder)
        self.resolution = resolution
        self.attributes_folder = Path(attributes_folder) if attributes_folder else None
        if self.attributes_folder and not self.attributes_folder.exists():
            raise FileNotFoundError(f"Attributes folder not found: {self.attributes_folder}")
        self.transform = transform
        self.target_transform = target_transform

        image_paths = find_images_in_subfolders(folder)
        self.samples = []
        for image_path in image_paths:
            attr_path = self._resolve_attribute_path(image_path)
            attr_data = None

            if metadata_filter:
                if not attr_path:
                    continue
                attr_data = self._read_attributes(attr_path)
                if not metadata_filter(attr_data):
                    continue

            self.samples.append((image_path, attr_path, attr_data))

        self.image_paths = [sample[0] for sample in self.samples]

    def __len__(self):
        return len(self.samples)
    
    def load_image(self, path):
        image = Image.open(path).convert('RGB')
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

    def __getitem__(self, idx):
        image_path, attr_path, attr_data = self.samples[idx]
        image = self.load_image(image_path)
        if self.transform:
            image = self.transform(image)
        attributes = attr_data if attr_data is not None else self._read_attributes(attr_path)
        if self.target_transform and attributes is not None:
            attributes = self.target_transform(attributes)
        return image, attributes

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
            plt.axis('off')
            print(f"Sample '{label}' attributes:", attributes)
            plt.show()
        
        # print attributes line by line
        for k, v in attributes[0].items():
            print(f"  {k}: {v}")
                
