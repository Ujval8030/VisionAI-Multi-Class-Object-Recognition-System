
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

SEED = 42
EPOCHS = 5
BATCH_SIZE = 32
TRAIN_N = 5000
VAL_N = 1000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def main():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # Training image transformations
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # Validation transformations
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    # Download CIFAR-10 dataset
    train_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=train_transform
    )

    val_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=val_transform
    )

    # Create reproducible train-validation split
    indices = torch.randperm(
        len(train_data),
        generator=torch.Generator().manual_seed(SEED)
    ).tolist()

    train_indices = indices[:TRAIN_N]
    val_indices = indices[TRAIN_N:TRAIN_N + VAL_N]

    train_dataset = Subset(train_data, train_indices)
    val_dataset = Subset(val_data, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Load pretrained ResNet-18
    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Freeze pretrained layers
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Replace final classification layer
    model.fc = nn.Linear(
        model.fc.in_features,
        10
    )

    model = model.to(DEVICE)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.fc.parameters(),
        lr=0.001
    )

    history = []
    best_accuracy = 0.0

    # Training loop
    for epoch in range(EPOCHS):

        model.train()

        total = 0
        correct = 0
        running_loss = 0.0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        # Validation
        model.eval()

        val_correct = 0
        val_total = 0
        val_loss = 0.0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)

                predictions = outputs.argmax(1)

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        validation_loss = val_loss / val_total
        validation_accuracy = val_correct / val_total

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 4),
            "train_accuracy_percent": round(
                train_accuracy * 100, 2
            ),
            "validation_loss": round(validation_loss, 4),
            "validation_accuracy_percent": round(
                validation_accuracy * 100, 2
            )
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}% | "
            f"Validation Accuracy: "
            f"{validation_accuracy * 100:.2f}%"
        )

        # Save best model
        if validation_accuracy > best_accuracy:

            best_accuracy = validation_accuracy

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": train_data.classes
            }, "model.pth")

    # Save training metrics
    metrics = {
        "project": "VisionAI - Multi-Class Object Recognition",
        "dataset": "CIFAR-10",
        "model": "ResNet-18 Transfer Learning",
        "epochs": EPOCHS,
        "training_images": TRAIN_N,
        "validation_images": VAL_N,
        "optimizer": "AdamW",
        "validation_accuracy_percent": round(
            best_accuracy * 100, 2
        ),
        "best_validation_accuracy_percent": round(
            best_accuracy * 100, 2
        ),
        "history": history
    }

    Path("metrics.json").write_text(
        json.dumps(metrics, indent=4)
    )

    print("Training completed!")
    print(
        "Best Validation Accuracy:",
        round(best_accuracy * 100, 2),
        "%"
    )


if __name__ == "__main__":
    main()
