import argparse
import copy
import datetime
import numpy as np
import os
import time
from typing import List, Optional, Tuple

import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

import util.misc as misc
from util.loader import ImageFolderWithFilename

from models.vae import AutoencoderKL
from engine_mar import cache_latents

from util.crop import center_crop_arr

SUPPORTED_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


def list_image_files(base_path: str, extensions: Tuple[str, ...] = SUPPORTED_IMAGE_EXTS) -> List[str]:
    image_files: List[str] = []
    for root, _, files in os.walk(base_path):
        for file_name in files:
            if file_name.lower().endswith(extensions):
                image_files.append(os.path.join(root, file_name))
    image_files.sort()
    return image_files


class ImageListDataset(Dataset):
    """
    Dataset that returns transformed images from an explicit list of file paths.
    The third element mirrors ImageFolderWithFilename by exposing a relative path string.
    """

    def __init__(self, files: List[str], root: str, transform):
        self.files = files
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        path = self.files[index]
        with Image.open(path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        rel_path = os.path.relpath(path, self.root)
        rel_path = rel_path.replace(os.path.sep, "/")
        return image, 0, rel_path


def build_ffhq_splits(
    root: str,
    transform,
    train_count: int,
    val_count: int,
) -> Tuple[ImageListDataset, Optional[ImageListDataset]]:
    """
    Build FFHQ train/val datasets using a deterministic split on sorted file paths.
    """
    all_files = list_image_files(root)
    total = len(all_files)
    required = train_count + val_count
    if required > total:
        raise ValueError(
            f"Requested {required} images (train={train_count}, val={val_count}) "
            f"but only found {total} matching files under {root}."
        )
    train_files = all_files[:train_count]
    val_files = all_files[train_count:train_count + val_count] if val_count > 0 else []

    train_dataset = ImageListDataset(train_files, root=root, transform=transform)
    val_dataset = ImageListDataset(val_files, root=root, transform=transform) if val_files else None
    return train_dataset, val_dataset


def get_args_parser():
    parser = argparse.ArgumentParser('Cache VAE latents', add_help=False)
    parser.add_argument('--batch_size', default=128, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * # gpus')

    # VAE parameters
    parser.add_argument('--img_size', default=256, type=int,
                        help='images input size')
    parser.add_argument('--vae_path', default="pretrained_models/vae/kl16.ckpt", type=str,
                        help='images input size')
    parser.add_argument('--vae_embed_dim', default=16, type=int,
                        help='vae output embedding dimension')
    # Dataset parameters
    parser.add_argument('--data_path', default='./data/imagenet', type=str,
                        help='dataset path')
    parser.add_argument('--dataset_format', default='imagenet', choices=['imagenet', 'ffhq'],
                        help='Structure of the dataset path.')
    parser.add_argument('--ffhq_train_count', default=60000, type=int,
                        help='Number of images to use for the FFHQ training split.')
    parser.add_argument('--ffhq_val_count', default=10000, type=int,
                        help='Number of images to use for the FFHQ validation split.')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)

    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    # caching latents
    parser.add_argument('--cached_path', default='./cached_latents', help='path to cached latents')

    return parser


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    # augmentation following DiT and ADM
    transform_train = transforms.Compose([
        # transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.img_size)),
        transforms.Resize((args.img_size, args.img_size), interpolation=Image.BICUBIC),
        # transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    dataset_splits = {}
    if args.dataset_format == 'imagenet':
        train_root = os.path.join(args.data_path, 'train')
        if not os.path.isdir(train_root):
            raise FileNotFoundError(f"Could not find ImageNet-style train folder at {train_root}")
        dataset_train = ImageFolderWithFilename(train_root, transform=transform_train)
        dataset_splits['train'] = dataset_train
    elif args.dataset_format == 'ffhq':
        dataset_train, dataset_val = build_ffhq_splits(
            root=args.data_path,
            transform=transform_train,
            train_count=args.ffhq_train_count,
            val_count=args.ffhq_val_count,
        )
        dataset_splits['train'] = dataset_train
        if dataset_val is not None:
            dataset_splits['val'] = dataset_val
    else:
        raise ValueError(f"Unsupported dataset_format '{args.dataset_format}'")

    dataloaders = {}
    for split_name, dataset in dataset_splits.items():
        sampler = torch.utils.data.DistributedSampler(
            dataset, num_replicas=num_tasks, rank=global_rank, shuffle=False,
        )
        print(f"{split_name.capitalize()} dataset: {len(dataset)} samples")
        print(f"Sampler_{split_name} = {sampler}")

        dataloaders[split_name] = torch.utils.data.DataLoader(
            dataset,
            sampler=sampler,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=False,  # Don't drop in cache
        )

    # define the vae
    vae = AutoencoderKL(embed_dim=args.vae_embed_dim, ch_mult=(1, 1, 2, 2, 4), ckpt_path=args.vae_path).to(device).eval()

    for param in vae.parameters():
        param.requires_grad_(False)

    # caching
    for split_name, loader in dataloaders.items():
        split_args = copy.deepcopy(args)
        split_args.cached_path = os.path.join(args.cached_path, split_name)
        os.makedirs(split_args.cached_path, exist_ok=True)

        print(f"Start caching VAE latents for split '{split_name}'")
        start_time = time.time()
        cache_latents(
            vae,
            loader,
            device,
            args=split_args
        )
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f"[{split_name}] Caching time {total_time_str}")


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    main(args)
