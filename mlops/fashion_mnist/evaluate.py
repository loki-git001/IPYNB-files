import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml
import mlflow
import mlflow.pytorch

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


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

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate FashionMNIST model using MLflow"
    )

    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="MLflow run ID containing the trained model",
    )

    args = parser.parse_args()

    # Load configuration
    with open("config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    batch_size = int(cfg["batch_size"])
    data_dir = Path(cfg["data_dir"])

    # Select device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    # Prepare test dataset
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    test_dataset = datasets.FashionMNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # Define loss function
    criterion = nn.CrossEntropyLoss()

    # Load the final model from MLflow
    model_uri = f"runs:/{args.run_id}/final_model"

    print("Loading model from:", model_uri)

    model = mlflow.pytorch.load_model(model_uri)

    model.to(device)
    model.eval()

    # Resume the previous MLflow run
    with mlflow.start_run(run_id=args.run_id):

        print("\nEvaluating model on test dataset...\n")

        # Evaluate model
        test_loss, test_acc = evaluate(
            model,
            test_loader,
            criterion,
            device,
        )

        # Log test metrics to the existing MLflow run
        mlflow.log_metrics(
            {
                "test_loss": round(test_loss, 6),
                "test_accuracy": round(test_acc, 6),
            }
        )

        print("-" * 40)
        print(f"Test Loss     : {test_loss:.4f}")
        print(f"Test Accuracy : {test_acc:.2f}%")
        print("-" * 40)

        print(f"\nTest metrics successfully logged to MLflow.")


if __name__ == "__main__":
    main()
