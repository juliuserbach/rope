import argparse
import torch
from data import ffhq_dataloader
from pathlib import Path
from torchvision import transforms

if __name__ == "__main__":
    # compute fid stats for dataset config or folder
    parser = argparse.ArgumentParser(description="rescale a dataset of images to a target size.")
    parser.add_argument("--out-path", type=str)
    parser.add_argument("--data-root", type=str, help="Path to image folder to rescale.")
    parser.add_argument("--target-size", type=int, default=256, help="Target size to rescale images to (default: 256).")
    args = parser.parse_args()

    dataset = ffhq_dataloader.ImageDataset(
        folder=args.data_root,
        resolution=args.target_size,
        transform=transforms.Compose([
            transforms.ToTensor(),
        ]),
    )
    # init 8 workers
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    out_path = Path(args.out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    for i, (imgs, _) in enumerate(dataloader):
        # save images to out_path with filenames img_00000.png, img_00001.png, batched
        for j in range(imgs.size(0)):
            img = imgs[j]
            img_path = out_path / f"img_{i * dataloader.batch_size + j:05d}.png"
            transforms.ToPILImage()(img).save(img_path)
            
            