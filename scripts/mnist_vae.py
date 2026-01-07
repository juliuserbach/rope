import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, utils
from tqdm.auto import tqdm

# ensure the repository root (parent of `src/`) is on sys.path so `import src...` works
# scripts/ and src/ are siblings, so add the parent directory (repo root), not the src/ folder itself
repo_root = Path(__file__).resolve().parent.parent
sys.path.append(str(repo_root))
from src.vae import VAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a simple VAE on MNIST digits.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size.")
    parser.add_argument("--latent-dim", type=int, default=32, help="Dimension of the latent space.")
    parser.add_argument(
        "--hidden-dims",
        type=int,
        nargs="+",
        default=[512, 256, 256],
        help="Fully-connected layer widths for encoder (decoder mirrors automatically).",
    )
    parser.add_argument(
        "--image-shape",
        type=int,
        nargs=3,
        default=(1, 28, 28),
        help="Shape of input images as (C, H, W).",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Optimizer learning rate.")
    parser.add_argument(
        "--use-cosine-lr",
        action="store_true",
        help="Use CosineAnnealingLR scheduler over epochs (T_max=epochs).",
    )
    parser.add_argument("--beta", type=float, default=1.0, help="Weight applied to KL divergence.")
    parser.add_argument("--num-workers", type=int, default=4, help="Dataloader worker processes.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", default="auto", help="Device to use: 'auto', 'cpu', or 'cuda[:index]'.")
    parser.add_argument("--data-root", type=Path, default=Path("./data"), help="Directory where MNIST is stored.")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs/mnist_vae"), help="Where to save outputs.")
    parser.add_argument(
        "--sample-frequency",
        type=int,
        default=5,
        help="Save reconstructions and prior samples every N epochs (0 disables).",
    )
    parser.add_argument(
        "--num-visual-samples",
        type=int,
        default=16,
        help="How many images to use when saving reconstructions and samples.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Skip downloading MNIST even if it is missing.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def loss_function(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch_size = target.size(0)
    recon_flat = recon.view(batch_size, -1)
    target_flat = target.view(batch_size, -1)
    # rescale target from [-1, 1] to [0, 1]
    target_flat = (target_flat + 1.0) / 2.0
    # rescale reconstruction to [0, 1]
    recon_flat = (recon_flat + 1.0) / 2.0
    recon_loss = F.binary_cross_entropy(recon_flat, target_flat, reduction="sum") / batch_size
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss


def train_one_epoch(
    model: VAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
) -> dict[str, float]:
    model.train()
    running = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    for data, _ in tqdm(loader, desc="Train", leave=False):
        data = data.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        reconstruction, mu, logvar = model(data)
        loss, recon_loss, kl_loss = loss_function(reconstruction, data, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        batch_size = data.size(0)
        running["loss"] += loss.item() * batch_size
        running["recon"] += recon_loss.item() * batch_size
        running["kl"] += kl_loss.item() * batch_size
    num_samples = len(loader.dataset)
    for key in running:
        running[key] /= num_samples
    return running


@torch.no_grad()
def evaluate(model: VAE, loader: DataLoader, device: torch.device, beta: float) -> dict[str, float]:
    model.eval()
    running = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    for data, _ in tqdm(loader, desc="Eval", leave=False):
        data = data.to(device, non_blocking=True)
        reconstruction, mu, logvar = model(data)
        loss, recon_loss, kl_loss = loss_function(reconstruction, data, mu, logvar, beta)
        batch_size = data.size(0)
        running["loss"] += loss.item() * batch_size
        running["recon"] += recon_loss.item() * batch_size
        running["kl"] += kl_loss.item() * batch_size
    num_samples = len(loader.dataset)
    for key in running:
        running[key] /= num_samples
    return running


@torch.no_grad()
def save_reconstructions(
    model: VAE,
    loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    epoch: int,
    num_images: int,
) -> None:
    batch, _ = next(iter(loader))
    originals = batch[:num_images].to(device)
    reconstructions, _, _ = model(originals)
    comparison = torch.cat([originals.cpu(), reconstructions.cpu()])
    utils.save_image(
        comparison,
        output_dir / f"reconstructions_epoch_{epoch:03d}.png",
        nrow=num_images,
        normalize=True,
        value_range=(-1.0, 1.0),
    )


@torch.no_grad()
def save_prior_samples(model: VAE, device: torch.device, output_dir: Path, epoch: int, num_images: int) -> None:
    samples = model.sample(num_images, device).cpu()
    nrow = int(math.sqrt(num_images)) or 1
    utils.save_image(
        samples,
        output_dir / f"samples_epoch_{epoch:03d}.png",
        nrow=nrow,
        normalize=True,
        value_range=(-1.0, 1.0),
    )


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pin_memory = device.type == "cuda"

    # transform = transforms.ToTensor()
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    train_dataset = datasets.MNIST(
        root=args.data_root,
        train=True,
        download=not args.no_download,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=args.data_root,
        train=False,
        download=False,
        transform=transform,
    )

    persistent_workers = args.num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    eval_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = VAE(
        latent_dim=args.latent_dim,
        hidden_dims=args.hidden_dims,
        image_shape=args.image_shape,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.use_cosine_lr else None

    history: list[dict[str, object]] = []
    print(
        f"Training VAE on {device} for {args.epochs} epochs "
        f"(train samples={len(train_dataset)}, val samples={len(test_dataset)})."
    )

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, args.beta)
        eval_metrics = evaluate(model, eval_loader, device, args.beta)
        history.append({"epoch": epoch, "train": train_metrics, "eval": eval_metrics})
        current_lr = optimizer.param_groups[0].get("lr", args.learning_rate)
        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_metrics['loss']:.4f} "
            f"(recon={train_metrics['recon']:.4f}, kl={train_metrics['kl']:.4f}) | "
            f"val_loss={eval_metrics['loss']:.4f} "
            f"(recon={eval_metrics['recon']:.4f}, kl={eval_metrics['kl']:.4f}) | "
            f"lr={current_lr:.3e}"
        )

        if scheduler is not None:
            scheduler.step()

        should_sample = args.sample_frequency > 0 and (epoch % args.sample_frequency == 0 or epoch == args.epochs)
        if should_sample:
            save_reconstructions(model, eval_loader, device, args.output_dir, epoch, args.num_visual_samples)
            save_prior_samples(model, device, args.output_dir, epoch, args.num_visual_samples)

    checkpoint_path = args.output_dir / "mnist_vae.pt"
    config = vars(args).copy()
    config["device"] = str(device)
    config["data_root"] = str(args.data_root)
    config["output_dir"] = str(args.output_dir)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "config": config,
            "history": history,
        },
        checkpoint_path,
    )

    metrics_path = args.output_dir / "training_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(history, fp, indent=2)

    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Recorded metrics to {metrics_path}")
    # analyse std of latent space on test set
    model.eval()
    latents = []
    with torch.no_grad():
        for data, _ in tqdm(eval_loader, desc="Latent Analysis", leave=False):
            data = data.to(device, non_blocking=True)
            sample = model.encode(data).sample()
            latents.append(sample.cpu())
    latents_tensor = torch.cat(latents, dim=0)
    latent_std = torch.std(latents_tensor)
    print("Latent space standard deviation:")
    print(latent_std.numpy())
    # save the latent std to the checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    checkpoint["latent_std"] = latent_std.numpy().item()
    torch.save(checkpoint, checkpoint_path)
    print(f"Updated checkpoint with latent std at {checkpoint_path}")

if __name__ == "__main__":
    main()
