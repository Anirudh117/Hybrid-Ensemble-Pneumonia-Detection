import os
import argparse
import random
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.svm import LinearSVC
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------- CONFIG ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "chest_xray")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 8
PATIENCE = 3
SEED = 42

MODEL_PATHS = {
    "resnet": "resnet50.pth",
    "densenet": "densenet121.pth",
    "efficientnet": "efficientnet_b0.pth",
    "mobilenet": "mobilenet_v2.pth",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Train/evaluate pneumonia classifiers")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="number of epochs for CNN training")
    parser.add_argument("--patience", type=int, default=PATIENCE, help="early stopping patience")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="batch size")
    parser.add_argument("--skip-simple", action="store_true", help="skip SimpleCNN training/evaluation")
    parser.add_argument("--skip-mobilenet", action="store_true", help="skip MobileNetV2 training/evaluation")
    parser.add_argument("--skip-hybrid", action="store_true", help="skip CNN+SVM hybrid")
    parser.add_argument("--no-eval-pretrained", action="store_true", help="do not evaluate ResNet/DenseNet/EfficientNet")
    parser.add_argument("--force-train", action="store_true", help="retrain models even if checkpoint files exist")
    parser.add_argument("--no-show", action="store_true", help="save plots without opening plot windows")
    return parser.parse_args()


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- TRANSFORMS ----------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.RandomAffine(degrees=0, translate=(0.04, 0.04), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.12, contrast=0.12),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.3, 3.3)),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ---------------- DATASET ----------------
class ChestXRayDataset(Dataset):
    def __init__(self, folder, transform=None):
        self.transform = transform
        self.samples = []

        for label, cls in enumerate(["NORMAL", "PNEUMONIA"]):
            class_dir = os.path.join(folder, cls)
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"Missing class folder: {class_dir}")
            for img in os.listdir(class_dir):
                if img.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.samples.append((os.path.join(class_dir, img), label))

        if not self.samples:
            raise RuntimeError(f"No images found in {folder}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    @property
    def labels(self):
        return [label for _, label in self.samples]


def build_sampler(dataset):
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels, minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def class_weight_tensor(dataset):
    labels = np.array(dataset.labels)
    class_counts = np.bincount(labels, minlength=2)
    weights = class_counts.sum() / (2.0 * np.maximum(class_counts, 1))
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def get_loaders(batch_size=BATCH_SIZE):
    train_ds = ChestXRayDataset(os.path.join(DATA_DIR, "train"), train_transform)
    train_eval_ds = ChestXRayDataset(os.path.join(DATA_DIR, "train"), eval_transform)
    val_ds = ChestXRayDataset(os.path.join(DATA_DIR, "val"), eval_transform)
    test_ds = ChestXRayDataset(os.path.join(DATA_DIR, "test"), eval_transform)

    return (
        DataLoader(train_ds, batch_size=batch_size, sampler=build_sampler(train_ds)),
        DataLoader(train_eval_ds, batch_size=batch_size, shuffle=False),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        class_weight_tensor(train_ds),
    )


# ---------------- MODELS ----------------
class SimpleCNN(nn.Module):
    """A compact CNN with dropout to reduce overfitting on small X-ray datasets."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.15),
        )
        feat_dim = 128 * (IMG_SIZE // 8) * (IMG_SIZE // 8)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.55),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class LegacySimpleCNN(nn.Module):
    """Original SimpleCNN architecture, used only to evaluate old checkpoints."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        feat_dim = 128 * (IMG_SIZE // 8) * (IMG_SIZE // 8)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 2),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def load_state_if_compatible(model, path):
    try:
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return model, True
    except RuntimeError as exc:
        print(f"[Warning] Could not load {path} into {model.__class__.__name__}: {exc}")
        return model, False


def build_mobilenet():
    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model


def build_resnet50():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def build_densenet121():
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, 2)
    return model


def build_efficientnet_b0():
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model


# ---------------- TRAIN/EVALUATE ----------------
def evaluate_model(model, loader, criterion=None):
    model.eval()
    y_true, y_pred = [], []
    total_loss, total_count = 0.0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            if criterion is not None:
                loss = criterion(out, y)
                total_loss += loss.item() * y.size(0)
                total_count += y.size(0)
            preds = torch.argmax(out, 1)
            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    avg_loss = total_loss / total_count if total_count else np.nan
    return acc, prec, rec, f1, cm, y_true, y_pred, avg_loss


def train_model(model, save_path, train_loader, train_eval_loader, val_loader, criterion, epochs, patience):
    model = model.to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    best_val_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    history = []

    for epoch in range(1, epochs + 1):
        print(f"\nStarting epoch {epoch}/{epochs}...")
        model.train()
        running_loss, seen = 0.0, 0

        iterator = tqdm(train_loader, desc="train", leave=False)
        for x, y in iterator:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * y.size(0)
            seen += y.size(0)

        train_acc, _, _, train_f1, _, _, _, train_loss = evaluate_model(model, train_eval_loader, criterion)
        val_acc, _, _, val_f1, _, _, _, val_loss = evaluate_model(model, val_loader, criterion)
        scheduler.step(val_f1)

        history.append({
            "Epoch": epoch,
            "Train Loss": train_loss,
            "Val Loss": val_loss,
            "Train Acc": train_acc,
            "Val Acc": val_acc,
            "Train F1": train_f1,
            "Val F1": val_f1,
        })

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Acc: {train_acc:.3f}, Val Acc: {val_acc:.3f}, "
            f"Train F1: {train_f1:.3f}, Val F1: {val_f1:.3f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            stale_epochs = 0
            torch.save(model.state_dict(), save_path)
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Early stopping at epoch {epoch}; best validation F1 was {best_val_f1:.3f} at epoch {best_epoch}.")
                break

    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    print(f"Saved best model -> {save_path}")
    return history


def extract_features(model, loader):
    model.eval()
    feats, labs = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            out = model.features(x) if hasattr(model, "features") else nn.Sequential(*list(model.children())[:-1])(x)
            out = out.view(out.size(0), -1)
            feats.append(out.cpu().numpy())
            labs.append(y.numpy())
    return np.concatenate(feats), np.concatenate(labs)


def generalization_gap(train_acc, test_acc):
    return train_acc - test_acc


def overfit_status(gap):
    if gap <= 0.05:
        return "No overfitting"
    if gap <= 0.12:
        return "Mild gap"
    return "High gap - review"


def result_row(name, train_metrics, val_metrics, test_metrics):
    train_acc, train_prec, train_rec, train_f1 = train_metrics[:4]
    val_acc, val_prec, val_rec, val_f1 = val_metrics[:4]
    test_acc, test_prec, test_rec, test_f1 = test_metrics[:4]
    gap = generalization_gap(train_acc, test_acc)
    return [
        name,
        train_acc, train_prec, train_rec, train_f1,
        val_acc, val_prec, val_rec, val_f1,
        test_acc, test_prec, test_rec, test_f1,
        gap, overfit_status(gap),
    ]


def plot_cm(cm, title, filename, show=False):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["NORMAL", "PNEUMONIA"],
        yticklabels=["NORMAL", "PNEUMONIA"],
        cmap="Blues",
    )
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(filename, dpi=160)
    if show:
        plt.show()
    plt.close()


def plot_history(history, model_name):
    if not history:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(history)
    safe_name = model_name.lower().replace(" ", "_").replace("+", "_")
    df.to_csv(f"history_{safe_name}.csv", index=False)

    plt.figure(figsize=(7, 5))
    plt.plot(df["Epoch"], df["Train Acc"], marker="o", label="Train Acc")
    plt.plot(df["Epoch"], df["Val Acc"], marker="o", label="Val Acc")
    plt.plot(df["Epoch"], df["Train F1"], marker="s", label="Train F1")
    plt.plot(df["Epoch"], df["Val F1"], marker="s", label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title(f"{model_name} Training vs Validation")
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"history_{safe_name}.png", dpi=160)
    plt.close()


def evaluate_and_record(name, model, train_loader, val_loader, test_loader, criterion, results, show_plots=False):
    train_metrics = evaluate_model(model, train_loader, criterion)
    val_metrics = evaluate_model(model, val_loader, criterion)
    test_metrics = evaluate_model(model, test_loader, criterion)

    print(f"{name} metrics:")
    print(f"  train -> acc {train_metrics[0]:.3f}, prec {train_metrics[1]:.3f}, rec {train_metrics[2]:.3f}, f1 {train_metrics[3]:.3f}")
    print(f"  val   -> acc {val_metrics[0]:.3f}, prec {val_metrics[1]:.3f}, rec {val_metrics[2]:.3f}, f1 {val_metrics[3]:.3f}")
    print(f"  test  -> acc {test_metrics[0]:.3f}, prec {test_metrics[1]:.3f}, rec {test_metrics[2]:.3f}, f1 {test_metrics[3]:.3f}")

    safe_name = name.lower().replace(" ", "_").replace("+", "_").replace("-", "_")
    plot_cm(train_metrics[4], f"{name} - Train", f"cm_{safe_name}_train.png", show_plots)
    plot_cm(val_metrics[4], f"{name} - Validation", f"cm_{safe_name}_val.png", show_plots)
    plot_cm(test_metrics[4], f"{name} - Test", f"cm_{safe_name}_test.png", show_plots)

    results.append(result_row(name, train_metrics, val_metrics, test_metrics))


def main():
    args = parse_args()
    set_seed()

    train_loader, train_eval_loader, val_loader, test_loader, class_weights = get_loaders(args.batch_size)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    results = []

    simple_cnn = SimpleCNN()

    if not args.skip_simple:
        simple_path = "simple_cnn.pth"
        if os.path.exists(simple_path) and not args.force_train:
            print("\nFound existing Simple CNN weights, loading instead of training.")
            simple_cnn, loaded = load_state_if_compatible(simple_cnn, simple_path)
            if not loaded:
                print("Using legacy SimpleCNN architecture for the existing checkpoint.")
                simple_cnn = LegacySimpleCNN()
                simple_cnn.load_state_dict(torch.load(simple_path, map_location=DEVICE))
        else:
            print("\nTraining Simple CNN with augmentation, class balancing, dropout, and early stopping...")
            history = train_model(simple_cnn, simple_path, train_loader, train_eval_loader, val_loader, criterion, args.epochs, args.patience)
            plot_history(history, "Simple CNN")
        simple_cnn.to(DEVICE)
        evaluate_and_record("Simple CNN", simple_cnn, train_eval_loader, val_loader, test_loader, criterion, results, not args.no_show)
    else:
        print("\nSkipping Simple CNN as requested.")

    if not args.skip_mobilenet:
        mob_path = "mobilenet_v2.pth"
        mobilenet = build_mobilenet()
        if os.path.exists(mob_path) and not args.force_train:
            print("\nFound existing MobileNetV2 weights, loading instead of training.")
            mobilenet.load_state_dict(torch.load(mob_path, map_location=DEVICE))
        else:
            print("\nTraining MobileNetV2 with transfer learning and regularization...")
            history = train_model(mobilenet, mob_path, train_loader, train_eval_loader, val_loader, criterion, args.epochs, args.patience)
            plot_history(history, "MobileNetV2")
        mobilenet.to(DEVICE)
        evaluate_and_record("MobileNetV2", mobilenet, train_eval_loader, val_loader, test_loader, criterion, results, not args.no_show)
    else:
        print("\nSkipping MobileNetV2 as requested.")

    if not args.skip_hybrid:
        if args.skip_simple and not os.path.exists("simple_cnn.pth"):
            print("\nSkipping CNN+SVM because Simple CNN weights are unavailable.")
        else:
            print("\nBuilding hybrid CNN+SVM from Simple CNN features...")
            if os.path.exists("simple_cnn.pth"):
                simple_cnn, loaded = load_state_if_compatible(simple_cnn, "simple_cnn.pth")
                if not loaded:
                    simple_cnn = LegacySimpleCNN()
                    simple_cnn.load_state_dict(torch.load("simple_cnn.pth", map_location=DEVICE))
            simple_cnn.to(DEVICE)

            train_feats, train_labels = extract_features(simple_cnn, train_eval_loader)
            val_feats, val_labels = extract_features(simple_cnn, val_loader)
            test_feats, test_labels = extract_features(simple_cnn, test_loader)

            svm = LinearSVC(C=0.25, class_weight="balanced", max_iter=10000, random_state=SEED)
            svm.fit(train_feats, train_labels)

            def svm_metrics(labels, preds):
                return (
                    accuracy_score(labels, preds),
                    precision_score(labels, preds, zero_division=0),
                    recall_score(labels, preds, zero_division=0),
                    f1_score(labels, preds, zero_division=0),
                    confusion_matrix(labels, preds),
                )

            train_metrics = svm_metrics(train_labels, svm.predict(train_feats))
            val_metrics = svm_metrics(val_labels, svm.predict(val_feats))
            test_metrics = svm_metrics(test_labels, svm.predict(test_feats))
            print(f"CNN+SVM test metrics: acc {test_metrics[0]:.3f}, prec {test_metrics[1]:.3f}, rec {test_metrics[2]:.3f}, f1 {test_metrics[3]:.3f}")
            plot_cm(test_metrics[4], "CNN+SVM - Test", "cm_cnn_svm_test.png", not args.no_show)
            results.append(result_row("CNN+SVM", train_metrics, val_metrics, test_metrics))
    else:
        print("\nSkipping CNN+SVM as requested.")

    if not args.no_eval_pretrained:
        for name, path, builder in [
            ("ResNet50", MODEL_PATHS["resnet"], build_resnet50),
            ("DenseNet121", MODEL_PATHS["densenet"], build_densenet121),
            ("EfficientNet-B0", MODEL_PATHS["efficientnet"], build_efficientnet_b0),
        ]:
            if not os.path.exists(path):
                print(f"[Warning] Weights file not found for {name} ({path}), skipping.")
                continue
            print(f"\nEvaluating saved {name} weights...")
            model = builder()
            model.load_state_dict(torch.load(path, map_location=DEVICE))
            model.to(DEVICE)
            evaluate_and_record(name, model, train_eval_loader, val_loader, test_loader, criterion, results, not args.no_show)

    if not results:
        print("[Warning] No results to write.")
        return

    columns = [
        "Model",
        "Train Acc", "Train Prec", "Train Rec", "Train F1",
        "Val Acc", "Val Prec", "Val Rec", "Val F1",
        "Test Acc", "Test Prec", "Test Rec", "Test F1",
        "Generalization Gap", "Overfitting Status",
    ]
    df = pd.DataFrame(results, columns=columns)
    df = df.sort_values(["Test F1", "Test Acc"], ascending=False).reset_index(drop=True)
    df.to_csv("results.csv", index=False)

    print("\n===== COMPARATIVE RESULTS WITH OVERFITTING CHECK =====")
    print(df.to_string(index=False))
    print("\nInterpretation: smaller generalization gap means train and test performance are close, so the output is more reliable.")
    print("[Status] results.csv and confusion-matrix images written.")


if __name__ == "__main__":
    main()
