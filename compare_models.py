import os

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from torchvision import models as tvmodels, transforms
from torchvision.datasets import ImageFolder

from train_ensemble_models import LegacySimpleCNN


DATA_DIR = "chest_xray"
IMG_SIZE = 224
BATCH_SIZE = 16
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]


def overfit_status(gap):
    if gap <= 0.05:
        return "No overfitting"
    if gap <= 0.12:
        return "Mild gap"
    return "High gap - review"


def metric_tuple(y_true, y_pred):
    return (
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, zero_division=0),
        recall_score(y_true, y_pred, zero_division=0),
        f1_score(y_true, y_pred, zero_division=0),
    )


def make_row(name, train_metrics, test_metrics):
    gap = train_metrics[0] - test_metrics[0]
    return [
        name,
        train_metrics[0], train_metrics[1], train_metrics[2], train_metrics[3],
        test_metrics[0], test_metrics[1], test_metrics[2], test_metrics[3],
        gap, overfit_status(gap),
    ]


def extract_flat_features(folder):
    x_values, y_values = [], []
    classes = {"NORMAL": 0, "PNEUMONIA": 1}

    for label_name, label in classes.items():
        path = os.path.join(folder, label_name)
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            x_values.append(img.flatten())
            y_values.append(label)

    return np.array(x_values) / 255.0, np.array(y_values)


def evaluate_classical_models(results):
    print("Extracting flattened image features for classical ML models...")
    x_values, y_values = extract_flat_features(os.path.join(DATA_DIR, "train"))

    x_train, x_test, y_train, y_test = train_test_split(
        x_values,
        y_values,
        test_size=0.2,
        random_state=42,
        stratify=y_values,
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "SVM": SVC(C=1.0, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42),
    }

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(x_train, y_train)
        train_metrics = metric_tuple(y_train, model.predict(x_train))
        test_metrics = metric_tuple(y_test, model.predict(x_test))
        results.append(make_row(name, train_metrics, test_metrics))


transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def loader_for(split):
    return DataLoader(ImageFolder(os.path.join(DATA_DIR, split), transform=transform), batch_size=BATCH_SIZE, shuffle=False)


def eval_pt_model(path, builder, adjust_fn=None):
    model = builder()
    if adjust_fn:
        adjust_fn(model)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()

    def run(loader):
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in loader:
                out = model(x)
                preds = torch.argmax(out, 1)
                y_true.extend(y.numpy())
                y_pred.extend(preds.numpy())
        return metric_tuple(y_true, y_pred)

    return run(loader_for("train")), run(loader_for("test"))


def adjust_efficientnet(model):
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)


def adjust_mobilenet(model):
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)


def evaluate_saved_pytorch_models(results):
    pt_models = [
        ("ResNet50", "resnet50.pth", lambda: tvmodels.resnet50(weights=None),
         lambda m: setattr(m, "fc", nn.Linear(m.fc.in_features, 2))),
        ("DenseNet121", "densenet121.pth", lambda: tvmodels.densenet121(weights=None),
         lambda m: setattr(m, "classifier", nn.Linear(m.classifier.in_features, 2))),
        ("EfficientNet-B0", "efficientnet_b0.pth", lambda: tvmodels.efficientnet_b0(weights=None),
         adjust_efficientnet),
        ("MobileNetV2", "mobilenet_v2.pth", lambda: tvmodels.mobilenet_v2(weights=None),
         adjust_mobilenet),
        ("SimpleCNN", "simple_cnn.pth", lambda: LegacySimpleCNN(), None),
    ]

    for name, path, builder, adjust in pt_models:
        if os.path.exists(path):
            print(f"\nEvaluating {name}...")
            train_metrics, test_metrics = eval_pt_model(path, builder, adjust)
            results.append(make_row(name, train_metrics, test_metrics))
        else:
            print(f"Path {path} not found, skipping {name}.")


if __name__ == "__main__":
    results = []
    evaluate_classical_models(results)
    evaluate_saved_pytorch_models(results)

    df = pd.DataFrame(
        results,
        columns=[
            "Model",
            "Train Acc", "Train Prec", "Train Rec", "Train F1",
            "Test Acc", "Test Prec", "Test Rec", "Test F1",
            "Generalization Gap", "Overfitting Status",
        ],
    )
    df = df.sort_values(["Test F1", "Test Acc"], ascending=False).reset_index(drop=True)

    print("\n===== COMPARATIVE ANALYSIS WITH OVERFITTING CHECK =====")
    print(df.to_string(index=False))
    df.to_csv("classic_and_saved_model_comparison.csv", index=False)
    print("[Status] classic_and_saved_model_comparison.csv written.")
