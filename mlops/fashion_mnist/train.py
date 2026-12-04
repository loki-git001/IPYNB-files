import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

import mlflow
import config


class FashionClassifier(nn.Module):
    def __init__(self, hidden_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


def main() -> None:
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["learning_rate"])
    val_split = float(cfg["val_split"])
    hidden_dim = int(cfg["hidden_dim"])
    data_dir = Path(cfg["data_dir"])
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print("MLflow Run ID:", run_id)
        mlflow.log_params(
            {
                "seed": seed,
                "batch_size": batch_size,
                "epochs": epochs,
                "learning_rate": lr,
                "val_split": val_split,
                "hidden_dim": hidden_dim,
            }
        )

        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print("Using device:", device)

        transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
            ]
        )

        full_train_dataset = datasets.FashionMNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=transform,
        )
        test_dataset = datasets.FashionMNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=transform,
        )

        val_size = int(len(full_train_dataset) * val_split)
        train_size = len(full_train_dataset) - val_size
        split_generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = random_split(
            full_train_dataset,
            [train_size, val_size],
            generator=split_generator,
        )

        loader_generator = torch.Generator().manual_seed(seed)
        # Keep num_workers=0 on Windows/macOS or use num_workers=2 with seed_worker on Linux
        num_workers = 2 if os.name == "posix" else 0

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            worker_init_fn=seed_worker,
        )

        model = FashionClassifier(hidden_dim=hidden_dim, num_classes=10).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        best_val_acc = -1.0
        best_checkpoint_path = output_dir / "best_model.pt"
        history = []

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            train_correct = 0
            train_total = 0

            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * labels.size(0)
                preds = outputs.argmax(dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)

            train_loss = running_loss / train_total
            train_acc = train_correct / train_total
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)

            mlflow.log_metrics(
                {
                    "train_loss": round(train_loss, 6),
                    "train_acc": round(train_acc, 6),
                    "val_loss": round(val_loss, 6),
                    "val_acc": round(val_acc, 6),
                },
                step=epoch,
            )

            mlflow.pytorch.log_model(
                model,
                name=f"model_epoch_{epoch}",
                serialization_format=mlflow.pytorch.SERIALIZATION_FORMAT_PICKLE,
            )

            print(
                f"Epoch {epoch}/{epochs} | "
                f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            )

        # if val_acc > best_val_acc:
        #     best_val_acc = val_acc
        #     torch.save(
        #         {
        #             "epoch": epoch,
        #             "model_state_dict": model.state_dict(),
        #             "optimizer_state_dict": optimizer.state_dict(),
        #             "val_acc": best_val_acc,
        #             "classes": full_train_dataset.classes,
        #             "config": cfg,
        #         },
        #         best_checkpoint_path,
        #     )

        mlflow.pytorch.log_model(
            model,
            name=f"final_model",
            registered_model_name="FashionMNISTModel",
            serialization_format=mlflow.pytorch.SERIALIZATION_FORMAT_PICKLE,
        )

    # best_ckpt = torch.load(best_checkpoint_path, map_location=device)
    # model.load_state_dict(best_ckpt["model_state_dict"])
    # test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    # results = {
    #     "config": cfg,
    #     "best_val_acc": round(best_val_acc, 6),
    #     "best_checkpoint_epoch": best_ckpt["epoch"],
    #     "test_loss": round(test_loss, 6),
    #     "test_acc": round(test_acc, 6),
    #     "history": history,
    # }

    # metrics_path = output_dir / "metrics.json"
    # with open(metrics_path, "w", encoding="utf-8") as f:
    #     json.dump(results, f, indent=2)

    # print(f"Saved best checkpoint to {best_checkpoint_path}")
    # print(f"Saved metrics to {metrics_path}")
    # print(f"Test loss={test_loss:.4f}, Test acc={test_acc:.4f}")



if __name__ == "__main__":
    main()
