import argparse
import math
import sys
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
repo_root = Path(__file__).resolve().parent.parent
sys.path.append(str(repo_root))
from src.vae import VAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train classifiers of different sizes on MNIST VAE latents."
    )
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=Path("pretrained_models/vae/mnist_vae.pt"),
        help="Path to the pretrained VAE checkpoint used to encode MNIST digits.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/MNIST"),
        help="Location to download/load the MNIST dataset.",
    )
    parser.add_argument(
        "--encode-batch-size",
        type=int,
        default=512,
        help="Batch size used while running the VAE encoder over the dataset.",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=256,
        help="Batch size used for training the classifiers.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=150,
        help="Number of epochs to train each classifier.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Learning rate for the classifier optimizers.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of workers for DataLoader instances.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device to use (e.g., 'cuda', 'cuda:0', 'cpu'). Auto-selects if not set.",
    )
    parser.add_argument(
        "--train-on-full",
        action="store_true",
        help="Train classifiers on the full MNIST set (train + test) with no held-out split.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("pretrained_models/latent_classifier"),
        help="Directory to save trained latent classifier checkpoints.",
    )
    parser.add_argument(
        "--limit-train",
        type=int,
        default=None,
        help="Optionally limit the number of training examples for quick experiments.",
    )
    parser.add_argument(
        "--limit-test",
        type=int,
        default=None,
        help="Optionally limit the number of test examples for quick experiments.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_mnist(
    root: Path,
    batch_size: int,
    num_workers: int,
    train: bool,
) -> DataLoader:
    transform = transforms.Compose(
        [
            transforms.Resize(28),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    dataset = datasets.MNIST(
        root=str(root),
        train=train,
        download=True,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


@torch.no_grad()
def encode_dataset(
    vae: VAE,
    dataloader: DataLoader,
    device: torch.device,
    limit: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    vae.eval()
    latents: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    seen = 0

    for images, y in dataloader:
        images = images.to(device)
        posterior = vae.encode(images)
        if hasattr(posterior, "mean"):
            z = posterior.mean
        elif hasattr(posterior, "sample"):
            z = posterior.sample()
        elif isinstance(posterior, (tuple, list)):
            z = posterior[0]
        else:
            z = posterior
        z = z.view(z.size(0), -1).cpu()
        latents.append(z)
        labels.append(y)

        seen += images.size(0)
        if limit is not None and seen >= limit:
            break

    latents_tensor = torch.cat(latents, dim=0)
    labels_tensor = torch.cat(labels, dim=0)
    if limit is not None:
        latents_tensor = latents_tensor[:limit]
        labels_tensor = labels_tensor[:limit]
    return latents_tensor, labels_tensor


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)


def train_classifier(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader | None,
    *,
    device: torch.device,
    epochs: int,
    lr: float,
) -> tuple[float, float]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    if test_loader is None:
        best_test_acc = float("nan")
        final_test_acc = float("nan")
    else:
        best_test_acc = 0.0
        final_test_acc = 0.0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        if test_loader is not None:
            test_acc = evaluate(model, test_loader, device)
            best_test_acc = max(best_test_acc, test_acc)
            final_test_acc = test_acc
            test_acc_str = f"{test_acc:.4f}"
        else:
            test_acc_str = "n/a"

        print(
            f"[{name}] epoch {epoch + 1}/{epochs} "
            f"loss={train_loss:.4f} train_acc={train_acc:.4f} test_acc={test_acc_str}"
        )

    return best_test_acc, final_test_acc


def build_classifiers(
    input_dim: int,
    num_classes: int = 10,
) -> list[tuple[str, Callable[[], nn.Module]]]:
    return [
        (
            "linear",
            lambda: nn.Linear(input_dim, num_classes),
        ),
        (
            "mlp_small",
            lambda: nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Linear(256, num_classes),
            ),
        ),
        (
            "mlp_large",
            lambda: nn.Sequential(
                nn.Linear(input_dim, 512),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, num_classes),
            ),
        ),
    ]

def format_acc(acc: float) -> str:
    return "n/a" if math.isnan(acc) else f"{acc:.4f}"


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Using device: {device}")

    vae = VAE.from_checkpoint(str(args.vae_checkpoint)).to(device).eval()

    print("Encoding training set...")
    train_loader_images = load_mnist(
        args.data_root,
        batch_size=args.encode_batch_size,
        num_workers=args.num_workers,
        train=True,
    )
    train_latents, train_labels = encode_dataset(
        vae,
        train_loader_images,
        device,
        limit=args.limit_train,
    )

    print("Encoding test set...")
    test_loader_images = load_mnist(
        args.data_root,
        batch_size=args.encode_batch_size,
        num_workers=args.num_workers,
        train=False,
    )
    test_latents, test_labels = encode_dataset(
        vae,
        test_loader_images,
        device,
        limit=args.limit_test,
    )

    input_dim = train_latents.size(1)
    num_classes = 10
    if args.train_on_full:
        print("Training classifiers on full MNIST (train + test); no held-out test split.")
        full_latents = torch.cat([train_latents, test_latents], dim=0)
        full_labels = torch.cat([train_labels, test_labels], dim=0)
        train_loader = DataLoader(
            TensorDataset(full_latents, full_labels),
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        test_loader = None
        train_examples = full_latents.size(0)
    else:
        train_loader = DataLoader(
            TensorDataset(train_latents, train_labels),
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        test_loader = DataLoader(
            TensorDataset(test_latents, test_labels),
            batch_size=args.train_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        train_examples = train_latents.size(0)

    results: list[tuple[str, float, float]] = []
    save_dir = args.save_dir
    save_dir.mkdir(parents=True, exist_ok=True)
    for name, builder in build_classifiers(input_dim, num_classes=num_classes):
        model = builder().to(device)
        best_acc, final_acc = train_classifier(
            name,
            model,
            train_loader,
            test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.learning_rate,
        )
        results.append((name, best_acc, final_acc))
        save_path = save_dir / f"latent_classifier_{name}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_dim": input_dim,
                "num_classes": num_classes,
                "model_name": name,
                "train_on_full": args.train_on_full,
                "train_examples": train_examples,
                "seed": args.seed,
                "vae_checkpoint": str(args.vae_checkpoint),
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
            },
            save_path,
        )
        print(f"Saved {name} classifier to {save_path}")

    print("\n=== Test accuracy comparison ===")
    for name, best_acc, final_acc in results:
        print(
            f"{name:10s} | best: {format_acc(best_acc)} | final: {format_acc(final_acc)}"
        )


if __name__ == "__main__":
    main()
