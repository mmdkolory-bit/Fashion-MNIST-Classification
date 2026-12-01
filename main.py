# -*- coding: utf-8 -*-
"""Fashion-MNIST classification with a baseline CNN, AlexNet and VGG-16.

The script trains the selected models, tracks Cross-Entropy and one-hot/softmax
MSE per epoch, evaluates on the official test split, and writes metrics,
confusion matrices, plots, checkpoints, and a Persian results report.

Example:
    python main.py --epochs 15 --batch-size 128
    python main.py --models alexnet vgg16 --epochs 20
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
MODEL_NAMES = ("baseline", "alexnet", "vgg16")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic behavior improves reproducibility, with a possible speed cost.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BaselineCNN(nn.Module):
    """A compact CNN used as a transparent substitute for the missing prior code."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(torch.flatten(x, 1))


class AlexNetFashion(nn.Module):
    """AlexNet-style network adapted for 1-channel 32x32 Fashion-MNIST images."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(256 * 3 * 3, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(torch.flatten(x, 1))


class VGG16Fashion(nn.Module):
    """VGG-16 depth (13 conv + 3 FC layers), adapted to 32x32 grayscale inputs.

    A compact 512-unit fully-connected head replaces the original very large
    4096-unit VGG classifier to make the experiment practical on student hardware.
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_channels = 1
        # VGG-16 configuration: 2, 2, 3, 3, 3 convolution layers per block.
        for out_channels, num_convs in [(64, 2), (128, 2), (256, 3), (512, 3), (512, 3)]:
            for _ in range(num_convs):
                layers.extend([
                    nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                ])
                in_channels = out_channels
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return self.classifier(torch.flatten(x, 1))


def build_model(name: str) -> nn.Module:
    if name == "baseline":
        return BaselineCNN()
    if name == "alexnet":
        return AlexNetFashion()
    if name == "vgg16":
        return VGG16Fashion()
    raise ValueError(f"Unknown model: {name}")


def make_dataloaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    seed: int,
    val_fraction: float = 0.10,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    # Fashion-MNIST is 28x28; resize to 32x32 so all five VGG pooling blocks fit.
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    full_train = datasets.FashionMNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )
    val_size = int(len(full_train) * val_fraction)
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_train, [train_size, val_size], generator=generator
    )
    pin_memory = torch.cuda.is_available()
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    train_loader = DataLoader(train_dataset, shuffle=True, **common)
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def calculate_batch_mse(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """MSE between class probabilities and one-hot encoded labels."""
    probabilities = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(targets, num_classes=len(CLASS_NAMES)).float()
    return F.mse_loss(probabilities, one_hot, reduction="mean")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_mse = 0.0
    total_correct = 0
    total_examples = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            count = labels.size(0)
            total_examples += count
            total_loss += float(loss.detach().item()) * count
            total_mse += float(calculate_batch_mse(logits.detach(), labels).item()) * count
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())

    if total_examples == 0:
        raise RuntimeError("DataLoader produced no batches. Check the dataset and batch size.")
    return {
        "loss": total_loss / total_examples,
        "mse": total_mse / total_examples,
        "accuracy": total_correct / total_examples,
    }


def train_model(
    model_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    output_dir: Path,
) -> List[Dict[str, float]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model.to(device)
    for epoch in range(1, epochs + 1):
        started = time.time()
        train_stats = run_epoch(model, train_loader, criterion, device, optimizer)
        val_stats = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_stats["loss"])
        current_lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "model": model_name,
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
            "train_mse": train_stats["mse"],
            "val_mse": val_stats["mse"],
            "train_accuracy": train_stats["accuracy"],
            "val_accuracy": val_stats["accuracy"],
            "learning_rate": current_lr,
        }
        history.append(row)
        elapsed = time.time() - started
        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs} | "
            f"train loss={row['train_loss']:.4f}, val loss={row['val_loss']:.4f} | "
            f"train MSE={row['train_mse']:.5f}, val MSE={row['val_mse']:.5f} | "
            f"val acc={row['val_accuracy']:.4f} | {elapsed:.1f}s"
        )

        if val_stats["loss"] < best_val_loss:
            best_val_loss = val_stats["loss"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, checkpoint_dir / f"{model_name}_best.pth")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if patience > 0 and epochs_without_improvement >= patience:
                print(f"[{model_name}] Early stopping: validation loss did not improve for {patience} epochs.")
                break

    if best_state is None:
        raise RuntimeError(f"Training failed for {model_name}: no checkpoint was created.")
    model.load_state_dict(best_state)
    return history


def evaluate_model(
    model_name: str,
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
) -> Dict[str, object]:
    model.eval()
    all_targets: List[int] = []
    all_predictions: List[int] = []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_mse = 0.0
    total_examples = 0

    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            count = labels.size(0)
            total_loss += float(criterion(logits, labels).item())
            total_mse += float(calculate_batch_mse(logits, labels).item()) * count
            total_examples += count
            all_predictions.extend(logits.argmax(dim=1).cpu().numpy().astype(int).tolist())
            all_targets.extend(labels.cpu().numpy().astype(int).tolist())

    accuracy = accuracy_score(all_targets, all_predictions)
    precision_macro = precision_score(all_targets, all_predictions, average="macro", zero_division=0)
    recall_macro = recall_score(all_targets, all_predictions, average="macro", zero_division=0)
    f1_macro = f1_score(all_targets, all_predictions, average="macro", zero_division=0)
    precision_weighted = precision_score(all_targets, all_predictions, average="weighted", zero_division=0)
    recall_weighted = recall_score(all_targets, all_predictions, average="weighted", zero_division=0)
    f1_weighted = f1_score(all_targets, all_predictions, average="weighted", zero_division=0)
    cm = confusion_matrix(all_targets, all_predictions, labels=list(range(10)))
    class_report = classification_report(
        all_targets,
        all_predictions,
        labels=list(range(10)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    metrics: Dict[str, object] = {
        "model": model_name,
        "test_loss": total_loss / total_examples,
        "test_mse": total_mse / total_examples,
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "classification_report": class_report,
        "confusion_matrix": cm.tolist(),
    }

    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(model_dir / "confusion_matrix.csv", cm, delimiter=",", fmt="%d")
    with (model_dir / "classification_report.json").open("w", encoding="utf-8") as file:
        json.dump(class_report, file, ensure_ascii=False, indent=2)
    with (model_dir / "test_metrics.json").open("w", encoding="utf-8") as file:
        json.dump({key: value for key, value in metrics.items() if key not in {"classification_report", "confusion_matrix"}}, file, ensure_ascii=False, indent=2)
    save_confusion_matrix_plot(cm, model_name, model_dir / "confusion_matrix.png")
    return metrics


def save_confusion_matrix_plot(cm: np.ndarray, model_name: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"Confusion Matrix - {model_name}",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, format(cm[row, col], "d"), ha="center", va="center",
                    color="white" if cm[row, col] > threshold else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_history_csv(history: List[Dict[str, float]], path: Path) -> None:
    if not history:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def plot_mse(history: List[Dict[str, float]], model_name: str, output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [row["train_mse"] for row in history], marker="o", label="Train MSE")
    ax.plot(epochs, [row["val_mse"] for row in history], marker="s", label="Validation MSE")
    ax.set_title(f"MSE vs Epochs - {model_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Squared Error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"mse_{model_name}.png", dpi=180)
    plt.close(fig)


def plot_loss(history: List[Dict[str, float]], model_name: str, output_dir: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, [row["train_loss"] for row in history], marker="o", label="Train Cross-Entropy")
    ax.plot(epochs, [row["val_loss"] for row in history], marker="s", label="Validation Cross-Entropy")
    ax.set_title(f"Cross-Entropy Loss vs Epochs - {model_name}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"loss_{model_name}.png", dpi=180)
    plt.close(fig)


def plot_model_comparison(metrics: List[Dict[str, object]], output_dir: Path) -> None:
    if not metrics:
        return
    names = [str(item["model"]) for item in metrics]
    series = [
        ("accuracy", "Accuracy"),
        ("precision_macro", "Precision (macro)"),
        ("recall_macro", "Recall (macro)"),
        ("f1_macro", "F1-score (macro)"),
    ]
    x = np.arange(len(names))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10, 6))
    for index, (key, label) in enumerate(series):
        values = [float(item[key]) for item in metrics]
        ax.bar(x + (index - 1.5) * width, values, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Test-set model comparison")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=180)
    plt.close(fig)


def write_results_report(
    metrics: List[Dict[str, object]],
    histories: Dict[str, List[Dict[str, float]]],
    args: argparse.Namespace,
    output_dir: Path,
    device: torch.device,
) -> None:
    lines = [
        "# گزارش نتایج پروژه طبقه‌بندی Fashion-MNIST",
        "",
        "## مشخصات آزمایش",
        "",
        f"- چارچوب پیاده‌سازی: PyTorch",
        f"- دستگاه اجرا: `{device}`",
        f"- تعداد epoch درخواستی: {args.epochs}",
        f"- اندازه batch: {args.batch_size}",
        f"- نرخ یادگیری اولیه: {args.learning_rate}",
        f"- بذر تصادفی: {args.seed}",
        "- داده‌ها: ۵۴٬۰۰۰ نمونه آموزش، ۶٬۰۰۰ نمونه اعتبارسنجی و ۱۰٬۰۰۰ نمونه آزمون (تقسیم پیش‌فرض این کد)",
        "- ورودی شبکه‌ها: تصویر تک‌کاناله، تغییر اندازه‌یافته به ۳۲×۳۲ و نرمال‌سازی‌شده",
        "",
        "## تعریف MSE",
        "",
        "برای مسئله‌ی طبقه‌بندی، ابتدا خروجی شبکه با Softmax به احتمال هر کلاس تبدیل شده و سپس میانگین مربع اختلاف این بردار احتمال با بردار One-Hot برچسب واقعی محاسبه شده است. تابع هدف آموزش Cross-Entropy است؛ MSE نیز در هر epoch به‌عنوان معیار خطا ثبت و رسم می‌شود.",
        "",
        "## نتایج مجموعه آزمون",
        "",
        "مقادیر جدول زیر پس از اجرای واقعی برنامه از روی مجموعه آزمون محاسبه می‌شوند؛ هیچ مقدار عملکردی از پیش حدس زده یا درج نشده است.",
        "",
        "| مدل | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Test MSE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in metrics:
        lines.append(
            f"| {item['model']} | {float(item['accuracy']):.4f} | "
            f"{float(item['precision_macro']):.4f} | {float(item['recall_macro']):.4f} | "
            f"{float(item['f1_macro']):.4f} | {float(item['test_mse']):.5f} |"
        )

    lines.extend([
        "",
        "## مقایسه با کد جلسه قبل",
        "",
        "از آنجا که کد جلسه قبل در اختیار نبوده است، مدل `baseline` (یک CNN ساده و کم‌عمق) به‌عنوان معیار مرجع در همین پروژه پیاده‌سازی شده است. بنابراین این مقایسه، مقایسه با یک مدل پایه‌ی جایگزین است و نباید به‌عنوان مقایسه‌ی مستقیم با کد واقعی جلسه قبل معرفی شود. برای مقایسه‌ی دقیق، لازم است کد یا نتایج جلسه قبل در اختیار باشد.",
        "",
        "## نکات معماری",
        "",
        "- AlexNet: پنج لایه‌ی کانولوشن با کانال ورودی تک‌کاناله و اندازه‌ی تصویر متناسب با Fashion-MNIST تنظیم شده است.",
        "- VGG-16: ساختار ۱۳ لایه‌ی کانولوشن در پنج بلوک (۲، ۲، ۳، ۳، ۳) حفظ شده؛ سرِ تمام‌متصل برای کاهش مصرف حافظه به لایه‌های ۵۱۲ واحدی کوچک شده است.",
        "- برای اینکه پنج مرحله‌ی Pooling در VGG-16 قابل اجرا باشد، تصاویر ۲۸×۲۸ به ۳۲×۳۲ تغییر اندازه داده شده‌اند.",
        "",
        "## فایل‌های خروجی",
        "",
        "- `history.csv`: تاریخچه‌ی خطا، MSE، دقت و نرخ یادگیری در هر epoch",
        "- `mse_*.png`: نمودار MSE آموزش و اعتبارسنجی بر حسب epoch",
        "- `loss_*.png`: نمودار Cross-Entropy آموزش و اعتبارسنجی",
        "- `<model>/confusion_matrix.png` و `confusion_matrix.csv`: ماتریس ابهام",
        "- `<model>/classification_report.json`: معیارهای هر کلاس",
        "- `metrics.csv` و `metrics.json`: مقایسه‌ی نهایی مدل‌ها",
        "- `checkpoints/`: وزن‌های بهترین مدل بر اساس کمترین خطای اعتبارسنجی",
        "",
        "## نتیجه‌گیری",
        "",
        "پس از اجرای برنامه، بر اساس مقادیر واقعی جدول و نمودارها، مدل برتر از نظر Accuracy و F1-score انتخاب می‌شود. در تفسیر نتایج، به اختلاف بین معیارهای macro و weighted نیز توجه کنید؛ معیار macro به تمام کلاس‌ها وزن برابر می‌دهد.",
        "",
    ])
    (output_dir / "report_summary_fa.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate baseline CNN, AlexNet and VGG-16 on Fashion-MNIST."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Dataset download/cache directory.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for results and checkpoints.")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES),
                        help="Models to train. Default: baseline alexnet vgg16")
    parser.add_argument("--epochs", type=int, default=15, help="Maximum number of epochs per model.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Initial Adam learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Adam weight decay.")
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience; 0 disables early stopping.")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    return args


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader = make_dataloaders(
        args.data_dir, args.batch_size, args.num_workers, args.seed
    )
    print(
        f"Dataset ready | train={len(train_loader.dataset)} | "
        f"validation={len(val_loader.dataset)} | test={len(test_loader.dataset)}"
    )

    all_history: List[Dict[str, float]] = []
    histories: Dict[str, List[Dict[str, float]]] = {}
    all_metrics: List[Dict[str, object]] = []

    for model_name in args.models:
        print("\n" + "=" * 72)
        print(f"Training {model_name}")
        model = build_model(model_name)
        parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        print(f"Trainable parameters: {parameter_count:,}")
        history = train_model(
            model_name=model_name,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            patience=args.patience,
            output_dir=args.output_dir,
        )
        histories[model_name] = history
        all_history.extend(history)
        plot_mse(history, model_name, args.output_dir)
        plot_loss(history, model_name, args.output_dir)

        metrics = evaluate_model(model_name, model, test_loader, device, args.output_dir)
        metrics["parameters"] = parameter_count
        all_metrics.append(metrics)
        print(
            f"[{model_name}] TEST | accuracy={float(metrics['accuracy']):.4f} | "
            f"precision_macro={float(metrics['precision_macro']):.4f} | "
            f"recall_macro={float(metrics['recall_macro']):.4f} | "
            f"f1_macro={float(metrics['f1_macro']):.4f} | "
            f"mse={float(metrics['test_mse']):.5f}"
        )

    save_history_csv(all_history, args.output_dir / "history.csv")
    plot_model_comparison(all_metrics, args.output_dir)
    compact_metrics = [
        {key: value for key, value in item.items() if key not in {"classification_report", "confusion_matrix"}}
        for item in all_metrics
    ]
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(compact_metrics, file, ensure_ascii=False, indent=2)
    if compact_metrics:
        with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=list(compact_metrics[0].keys()))
            writer.writeheader()
            writer.writerows(compact_metrics)

    write_results_report(all_metrics, histories, args, args.output_dir, device)
    print("\nFinished. Results saved to:", args.output_dir.resolve())
    print("Open report:", (args.output_dir / "report_summary_fa.md").resolve())


if __name__ == "__main__":
    main()
