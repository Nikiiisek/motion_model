from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from argparse import ArgumentParser

import csv
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

#from motion_models.data_utils.config import PROCESSED_DIR
from motion_models.data_utils.dataset_fixedlen import FixedLenVideoDataset
from motion_models.data_utils.transforms import get_train_transforms, get_val_transforms
from motion_models.models.videomae_v2_small import VideoMAEV2Small
from motion_models.data_utils.seed import set_seed
from motion_models.utils.experiment_logger import save_experiment_to_csv


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for videos, labels, video_ids in loader:
        videos = videos.to(device)   # (B, T, C, H, W)
        labels = labels.to(device)   # (B,)

        optimizer.zero_grad()

        outputs = model(videos)      # (B, num_classes)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * videos.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    for videos, labels, video_ids in loader:
        videos = videos.to(device)
        labels = labels.to(device)

        outputs = model(videos)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * videos.size(0)

        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    epoch_macro_f1 = f1_score(
        all_labels,
        all_preds,
        labels=list(range(model.model.head.out_features)),
        average="macro",
        zero_division=0)

    return epoch_loss, epoch_acc, epoch_macro_f1

@torch.no_grad()
def list_wrong_predictions(model, loader, device, class_names):
    model.eval()

    wrong = []

    for videos, labels, video_ids in loader:
        videos = videos.to(device)
        labels = labels.to(device)

        outputs = model(videos)
        preds = outputs.argmax(dim=1)

        for i in range(len(video_ids)):
            true_label = labels[i].item()
            pred_label = preds[i].item()

            if true_label != pred_label:
                wrong.append({
                    "video_id": video_ids[i],
                    "true": class_names[true_label],
                    "pred": class_names[pred_label],
                })

    print(f"\nWrong predictions: {len(wrong)}")

    for item in wrong:
        print(item)

    return wrong

def main():
    default_learning_rate = 5e-4

    parser = ArgumentParser()
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--weighted-loss", action="store_true")
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=default_learning_rate)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--brightness-contrast", action="store_true")
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to the processed E12 dataset containing 'train', 'val', and 'test' directories.",)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--last-block-lr",type=float)
    args = parser.parse_args()

    if args.last_block_lr is not None:
        if args.init_checkpoint is None:
            parser.error("--last-block-lr requires --init-checkpoint.")
        if not 0 < args.last_block_lr < args.learning_rate:
            parser.error("--last-block-lr must be positive and smaller than --learning-rate.")

    if not args.validation_only:
        parser.error("--validation-only is required for E12.")

    seed = args.seed
    augmentation = "brightness_contrast" if args.brightness_contrast else "none"

    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_root = args.data_root.expanduser()

    print("data_root:", data_root)
    print("train exists:", (data_root / "train").exists())
    print("val exists:", (data_root / "val").exists())
    print("test exists:", (data_root / "test").exists())

    train_dir = data_root / "train"
    val_dir = data_root / "val"
    test_dir = data_root / "test"

    class_names = ["J", "O", "P", "T"]
    num_classes = len(class_names)

    batch_size = args.batch_size
    num_workers = 0
    num_epochs = args.epochs
    learning_rate = args.learning_rate

    train_dataset = FixedLenVideoDataset(
        root_dir=train_dir,
        class_names=class_names,
        transform=get_train_transforms(),
        augment=args.brightness_contrast,
    )

    val_dataset = FixedLenVideoDataset(
        root_dir=val_dir,
        class_names=class_names,
        transform=get_val_transforms(),
        augment=False,
    )

    test_dataset = FixedLenVideoDataset(
        root_dir=test_dir,
        class_names=class_names,
        transform=get_val_transforms(),
        augment=False,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")
    print(f"Test samples:  {len(test_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    for videos, labels, video_ids in train_loader:
        print("videos shape:", videos.shape)
        print("labels shape:", labels.shape)
        print("example video_ids:", video_ids[:2])
        break

    CHECK_ONLY = False

    if CHECK_ONLY:
        print("\nCHECK_ONLY = True")
        print("Dataset byl pouze zkontrolován.")
        print("Trénink se nespustí.")
        return

    model = VideoMAEV2Small(
        source_dir=Path.home() / "Documents/VideoMAEv2",
        checkpoint_path=(
            Path.home() / "Documents/model_weights/videomae_v2"
            / "vit_s_k710_dl_from_giant.pth"
        ),
        num_classes=num_classes,
        train_last_block=args.last_block_lr is not None,
    )

    if args.init_checkpoint is not None:
        model.load_state_dict(
            torch.load(
                args.init_checkpoint.expanduser(),
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    class_weights = None
    train_criterion = criterion

    if args.weighted_loss:
        train_class_counts = torch.tensor(
            [69, 149, 338, 398],dtype=torch.float32, device=device
        )
        class_weights = train_class_counts.sum() / (num_classes * train_class_counts)
        train_criterion = nn.CrossEntropyLoss(weight=class_weights)

    parametr_groups = [
        {"params": model.model.head.parameters()},
    ]

    if args.last_block_lr is not None:
        parametr_groups.append({
            "params": model.model.blocks[-1].parameters(),
            "lr": args.last_block_lr,
        })

    optimizer = torch.optim.Adam(
        parametr_groups,
        lr=learning_rate,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_val_macro_f1 = 0.0
    best_epoch = 0

    dataset_version = "split_subject_v3_224"
    experiment_name = f"batch{batch_size}_seed{seed}_{num_epochs}ep_224"

    if args.weighted_loss:
        experiment_name = f"batch{batch_size}_seed{seed}_weighted_{num_epochs}ep_224"

    if learning_rate != default_learning_rate:
        experiment_name = f"{experiment_name}_lr{learning_rate}"

    if args.weight_decay != 0.0:
        experiment_name = f"{experiment_name}_wd{args.weight_decay}"

    if args.brightness_contrast:
        experiment_name = f"{experiment_name}_{augmentation}"

    if args.init_checkpoint is not None:
        if args.last_block_lr is None:
            experiment_name = f"head_only_{experiment_name}_init{args.init_checkpoint.stem}"
        else:
            experiment_name = (
                f"last_block_{experiment_name}_block_lr{args.last_block_lr:g}"
                )

    report_root = Path(__file__).resolve().parents[1] / "reports"

    report_dir = (
        report_root
        / dataset_version
        / "videomaev2_small_224"
        / experiment_name
    )

    try:
        report_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(
            f"Report directory already exists: {report_dir}. Training aborted to avoid overwriting existing results."
        ) from None

    save_path = report_dir / "best.pth"
    log_path = report_dir / "results.txt"
    metrics_path = report_dir / "metrics.csv"
    config_path = report_dir / "config.json"
    classification_report_path = report_dir / "classification_report.txt"

    config = {
        "dataset_version": dataset_version,
        "dataset_path": str(data_root),
        "split_type": "subject_independent",
        "model": "VideoMAEv2Small",
        "encoder_frozen": args.last_block_lr is None,
        "last_block_lr": args.last_block_lr,
        "validation_only": args.validation_only,
        "classes": class_names,
        "num_classes": num_classes,
        "num_frames": 16,
        "input_size": "224x224",
        "pretrained": True,
        "augmentation": args.brightness_contrast,
        "augmentation_type": augmentation,
        "epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": args.weight_decay,
        "optimizer": "Adam",
        "scheduler": "ReduceLROnPlateau",
        "seed": seed,
        "class_weights": class_weights.tolist() if class_weights is not None else None,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    history = []

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, train_criterion, optimizer, device
        )

        val_loss, val_acc, val_macro_f1 = validate_one_epoch(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] | "
            f"LR: {current_lr:.6f} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"Val Macro F1: {val_macro_f1:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
        })

        if args.init_checkpoint is not None:
            is_best = val_macro_f1 > best_val_macro_f1 or (
                val_macro_f1 == best_val_macro_f1 and val_loss < best_val_loss
                )
        else:
            is_best = val_loss < best_val_loss

        if is_best:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_val_macro_f1 = val_macro_f1
            best_epoch = epoch + 1

            torch.save(model.state_dict(), save_path)

            print(
                f"Best model saved to: {save_path} "
                f"(epoch {best_epoch}, val_loss={best_val_loss:.4f}, "
                f"val_acc={best_val_acc:.4f}, val_macro_f1={best_val_macro_f1:.4f})"
            )

    print("Training finished.")

    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "learning_rate",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "val_macro_f1",
            ],
        )

        writer.writeheader()
        writer.writerows(history)

    print(f"Metrics saved to: {metrics_path}")

    # načtení nejlepšího modelu a finální validace/test
    model.load_state_dict(
        torch.load(
            save_path,
            map_location=device,
            weights_only=True
        )
    )

    if args.validation_only:
        all_labels = []
        all_preds = []

        model.eval()
        with torch.no_grad():
            for videos, labels, _ in val_loader:
                outputs = model(videos.to(device))
                all_preds.extend(outputs.argmax(dim=1).cpu().tolist())
                all_labels.extend(labels.tolist())

        val_report = classification_report(
            all_labels,
            all_preds,
            labels=list(range(num_classes)),
            target_names=class_names,
            digits=4,
            zero_division=0
        )
        val_report_path = report_dir / "validation_classification_report.txt"
        val_report_path.write_text(val_report, encoding="utf-8")
        print(f"Validation report saved to {val_report_path}:")
        return

    test_loss, test_acc, test_macro_f1 = validate_one_epoch(
        model, test_loader, criterion, device
    )

    print(
        f"Test Loss: {test_loss:.4f} | "
        f"Test Acc: {test_acc:.4f} | "
        f"Test Macro F1: {test_macro_f1:.4f}"
    )

    all_preds = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for videos, labels, video_ids in test_loader:
            videos = videos.to(device)
            labels = labels.to(device)

            outputs = model(videos)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    with open(log_path, "w") as f:
        f.write(f"Dataset version: {dataset_version}\n")
        f.write(f"Experiment: {experiment_name}\n")
        f.write("Model: MobileNetV3Small + LSTM + Temporal Attention\n")
        f.write(f"Augmentation: {augmentation}\n")
        f.write("Input size: 224x224\n")
        f.write(f"Epochs: {num_epochs}\n")
        f.write(f"Learning rate: {learning_rate}\n")
        f.write(f"Batch size: {batch_size}\n")
        f.write(f"Seed: {seed}\n")

        f.write("\nDataset sizes:\n")
        f.write(f"Train samples: {len(train_dataset)}\n")
        f.write(f"Val samples: {len(val_dataset)}\n")
        f.write(f"Test samples: {len(test_dataset)}\n")

        f.write("\n")
        f.write(f"Final Train Loss: {train_loss:.4f}\n")
        f.write(f"Final Train Acc: {train_acc:.4f}\n")
        f.write(f"Final Val Loss: {val_loss:.4f}\n")
        f.write(f"Final Val Acc: {val_acc:.4f}\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best Val Loss: {best_val_loss:.4f}\n")
        f.write(f"Val acc at Best Epoch: {best_val_acc:.4f}\n")
        f.write(f"Val Macro F1 at Best Epoch: {best_val_macro_f1:.4f}\n")

        f.write("\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Acc: {test_acc:.4f}\n")
        f.write(f"Test Macro F1: {test_macro_f1:.4f}\n")

        f.write("\nConfusion Matrix:\n")
        f.write(str(confusion_matrix(all_labels, all_preds)))

        f.write("\n\nClassification Report:\n")
        f.write(classification_report(all_labels, all_preds, target_names=class_names))

    print("Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

    classification_report_text = classification_report(
        all_labels,
        all_preds,
        target_names=class_names
    )

    with open(
        classification_report_path,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(classification_report_text)

    print("Classification Report:")
    print(classification_report_text)

    wrong = list_wrong_predictions(
        model,
        test_loader,
        device,
        class_names
    )

    # Classification report také jako slovník kvůli uložení F1 do CSV
    report_dict = classification_report(
        all_labels,
        all_preds,
        target_names=class_names,
        output_dict=True
    )

    macro_f1 = report_dict["macro avg"]["f1-score"]
    weighted_f1 = report_dict["weighted avg"]["f1-score"]


# Cesta k centrálnímu CSV se všemi experimenty
    csv_path = report_root / "experiments_v3_attention.csv"


    experiment_data = {
        "dataset": dataset_version,
        "model": "MobileNetV3Small_LSTM_Attention",
        "experiment": experiment_name,
        "augmentation": augmentation,
        "epochs": num_epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "seed": seed,

        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "test_samples": len(test_dataset),

        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_acc": round(best_val_acc, 4),
        "best_val_macro_f1": round(best_val_macro_f1, 4),
        "test_loss": round(test_loss, 4),
        "test_acc": round(test_acc, 4),

        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
    }


    save_experiment_to_csv(
        csv_path,
        experiment_data
    )

    print(f"Experiment added to CSV: {csv_path}")

if __name__ == "__main__":
    main()