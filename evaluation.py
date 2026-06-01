import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import models, transforms
from torchvision.datasets import ImageFolder


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "resnet50.pth"
DATA_DIR = "chest_xray"
BATCH_SIZE = 16
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_loader(split):
    return DataLoader(
        ImageFolder(os.path.join(DATA_DIR, split), transform=transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )


def build_model():
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


def evaluate_split(model, loader):
    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            out = model(x)
            preds = torch.argmax(out, 1)
            y_true.extend(y.numpy())
            y_pred.extend(preds.cpu().numpy())

    return y_true, y_pred, accuracy_score(y_true, y_pred), confusion_matrix(y_true, y_pred)


def overfit_status(gap):
    if gap <= 0.05:
        return "No overfitting"
    if gap <= 0.12:
        return "Mild train-test gap"
    return "High train-test gap - review regularization or outcomes"


if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

    model = build_model()
    train_loader = build_loader("train")
    test_loader = build_loader("test")

    train_true, train_pred, train_acc, _ = evaluate_split(model, train_loader)
    test_true, test_pred, test_acc, test_cm = evaluate_split(model, test_loader)
    gap = train_acc - test_acc

    print("\nClassification Report - Test Set:")
    print(classification_report(test_true, test_pred, target_names=CLASS_NAMES, zero_division=0))
    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}")
    print(f"Generalization Gap: {gap:.4f}")
    print(f"Overfitting Check : {overfit_status(gap)}")

    sns.heatmap(
        test_cm,
        annot=True,
        fmt="d",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        cmap="Blues",
    )
    plt.title("Confusion Matrix - ResNet50 Test Set")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig("cm_resnet50_test.png", dpi=160)
    print("Saved confusion matrix to cm_resnet50_test.png")
