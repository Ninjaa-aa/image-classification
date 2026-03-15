"""
Medical Image Classification — Chest X-Ray (Normal vs Pneumonia)
Custom CNN + Pre-trained model comparison + Hyperparameter experiments
Designed to run on Kaggle with the paultimothymooney/chest-xray-pneumonia dataset.
"""

import os, glob, random, warnings, time, copy, json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score, roc_curve, auc,
    ConfusionMatrixDisplay,
)

warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.max_open_warning": 0})

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

OUTPUT_DIR = Path("outputs")
(OUTPUT_DIR / "models").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "histories").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "plots" / "training").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "plots" / "evaluation").mkdir(parents=True, exist_ok=True)
(OUTPUT_DIR / "plots" / "eda").mkdir(parents=True, exist_ok=True)


def safe_name(name: str) -> str:
    """Turn an experiment name into a filesystem-safe string."""
    return name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "_").replace(",", "")

# ════════════════════════════════════════════════════════════════════
# 1.  DATASET PATH  (Kaggle layout)
# ════════════════════════════════════════════════════════════════════

BASE = Path("/kaggle/input/chest-xray-pneumonia/chest_xray/chest_xray")

CLASS_MAP = {"NORMAL": 0, "PNEUMONIA": 1}
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224


# ════════════════════════════════════════════════════════════════════
# 2.  POOL ALL IMAGES → CUSTOM STRATIFIED SPLIT  (70 / 15 / 15)
# ════════════════════════════════════════════════════════════════════

def collect_all_paths(base: Path):
    """Walk through train/, val/, test/ and return (path_list, label_list)."""
    paths, labels = [], []
    for split in ("train", "val", "test"):
        for cls_name, cls_idx in CLASS_MAP.items():
            folder = base / split / cls_name
            if not folder.exists():
                continue
            for img_path in sorted(folder.glob("*")):
                if img_path.suffix.lower() in (".jpeg", ".jpg", ".png"):
                    paths.append(str(img_path))
                    labels.append(cls_idx)
    return paths, labels


all_paths, all_labels = collect_all_paths(BASE)
print(f"\nTotal images collected: {len(all_paths)}")
print(f"  NORMAL:    {all_labels.count(0)}")
print(f"  PNEUMONIA: {all_labels.count(1)}")

train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    all_paths, all_labels, test_size=0.30, stratify=all_labels, random_state=SEED,
)
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths, temp_labels, test_size=0.50, stratify=temp_labels, random_state=SEED,
)

print(f"\n--- Custom Split ---")
print(f"Train : {len(train_paths)}  (NORMAL={train_labels.count(0)}, PNEUMONIA={train_labels.count(1)})")
print(f"Val   : {len(val_paths)}  (NORMAL={val_labels.count(0)}, PNEUMONIA={val_labels.count(1)})")
print(f"Test  : {len(test_paths)}  (NORMAL={test_labels.count(0)}, PNEUMONIA={test_labels.count(1)})")


# ════════════════════════════════════════════════════════════════════
# 3.  EXPLORATORY DATA ANALYSIS
# ════════════════════════════════════════════════════════════════════

def plot_class_distribution():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (name, lbls) in zip(axes, [("Train", train_labels), ("Val", val_labels), ("Test", test_labels)]):
        counts = Counter(lbls)
        ax.bar(CLASS_NAMES, [counts[0], counts[1]], color=["#4CAF50", "#F44336"])
        ax.set_title(f"{name} Set")
        ax.set_ylabel("Count")
        for i, v in enumerate([counts[0], counts[1]]):
            ax.text(i, v + 20, str(v), ha="center", fontweight="bold")
    plt.suptitle("Class Distribution Across Splits", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "plots" / "eda" / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.show()


def show_sample_images(paths, labels, n=8):
    fig, axes = plt.subplots(2, n, figsize=(n * 2.2, 5))
    for row, cls_idx in enumerate([0, 1]):
        cls_paths = [p for p, l in zip(paths, labels) if l == cls_idx]
        sampled = random.sample(cls_paths, min(n, len(cls_paths)))
        for col, p in enumerate(sampled):
            img = Image.open(p).convert("RGB")
            axes[row, col].imshow(img)
            axes[row, col].set_title(CLASS_NAMES[cls_idx], fontsize=9)
            axes[row, col].axis("off")
    plt.suptitle("Sample Images (top: NORMAL, bottom: PNEUMONIA)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "plots" / "eda" / "sample_images.png", dpi=150, bbox_inches="tight")
    plt.show()


def plot_image_size_histogram(paths, sample_n=500):
    sample = random.sample(paths, min(sample_n, len(paths)))
    widths, heights = [], []
    for p in sample:
        with Image.open(p) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    axes[0].hist(widths, bins=30, color="#2196F3", edgecolor="black")
    axes[0].set_title("Image Widths")
    axes[1].hist(heights, bins=30, color="#FF9800", edgecolor="black")
    axes[1].set_title("Image Heights")
    plt.suptitle("Image Size Distribution (sampled)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "plots" / "eda" / "size_histogram.png", dpi=150, bbox_inches="tight")
    plt.show()


plot_class_distribution()
show_sample_images(train_paths, train_labels)
plot_image_size_histogram(all_paths)


# ════════════════════════════════════════════════════════════════════
# 4.  DATASET CLASS  &  TRANSFORMS
# ════════════════════════════════════════════════════════════════════

class XRayDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        self.paths = paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def get_transforms(augment=True, img_size=IMG_SIZE):
    """Return (train_transform, eval_transform)."""
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])

    if augment:
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            normalize,
        ])
    else:
        train_tf = eval_tf

    return train_tf, eval_tf


def build_loaders(train_p, train_l, val_p, val_l, test_p, test_l,
                  batch_size=32, augment=True):
    train_tf, eval_tf = get_transforms(augment=augment)
    train_ds = XRayDataset(train_p, train_l, train_tf)
    val_ds   = XRayDataset(val_p, val_l, eval_tf)
    test_ds  = XRayDataset(test_p, test_l, eval_tf)

    # class-weight for imbalanced data
    counts = Counter(train_l)
    total = len(train_l)
    class_weights = torch.tensor([total / (NUM_CLASSES * counts[i]) for i in range(NUM_CLASSES)],
                                 dtype=torch.float).to(DEVICE)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, test_loader, class_weights


# ════════════════════════════════════════════════════════════════════
# 5.  CUSTOM CNN
# ════════════════════════════════════════════════════════════════════

class ChestXRayCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ════════════════════════════════════════════════════════════════════
# 6.  TRAINING  PIPELINE
# ════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, class_weights,
                epochs=20, lr=1e-3, patience=5, l2_lambda=0.0):
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=l2_lambda)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_weights = None
    wait = 0

    for epoch in range(1, epochs + 1):
        # — train —
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(DEVICE), torch.tensor(lbls, dtype=torch.long).to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            correct += (out.argmax(1) == lbls).sum().item()
            total += imgs.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # — validate —
        model.eval()
        running_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(DEVICE), torch.tensor(lbls, dtype=torch.long).to(DEVICE)
                out = model(imgs)
                loss = criterion(out, lbls)
                running_loss += loss.item() * imgs.size(0)
                correct += (out.argmax(1) == lbls).sum().item()
                total += imgs.size(0)

        val_loss = running_loss / total
        val_acc = correct / total
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}")

        # early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if getattr(DEVICE, "type", None) == "xla":
                best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                best_weights = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_weights)
    return model, history


# ════════════════════════════════════════════════════════════════════
# 7.  EVALUATION  FUNCTIONS
# ════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for imgs, lbls in loader:
        imgs = imgs.to(DEVICE)
        out = model(imgs)
        probs = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
        preds = out.argmax(1).cpu().numpy()
        all_labels.extend(lbls if isinstance(lbls, list) else lbls)
        all_preds.extend(preds)
        all_probs.extend(probs)
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    return y_true, y_pred, y_prob


def full_evaluation(model, loader, title="Model"):
    y_true, y_pred, y_prob = evaluate(model, loader)

    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec  = recall_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {roc_auc:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=axes[0], cmap="Blues")
    axes[0].set_title(f"{title} — Confusion Matrix")

    axes[1].plot(fpr, tpr, color="#1976D2", lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title(f"{title} — ROC Curve")
    axes[1].legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "plots" / "evaluation" / f"{safe_name(title)}_eval.png",
                dpi=150, bbox_inches="tight")
    plt.show()

    return {"model": title, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "auc_roc": roc_auc}


def plot_history(history, title=""):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   label="Val Loss")
    axes[0].set_title(f"{title} — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["val_acc"],   label="Val Acc")
    axes[1].set_title(f"{title} — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "plots" / "training" / f"{safe_name(title)}_history.png",
                dpi=150, bbox_inches="tight")
    plt.show()


# ════════════════════════════════════════════════════════════════════
# 8.  HYPERPARAMETER  EXPERIMENTS
# ════════════════════════════════════════════════════════════════════

results = []

def run_experiment(name, batch_size=32, lr=1e-3, dropout=0.5,
                   patience=5, l2_lambda=0.0, augment=True, epochs=20,
                   train_fraction=1.0):
    """Build loaders → build model → train → evaluate → record."""
    print(f"\n{'#'*60}")
    print(f"  EXPERIMENT: {name}")
    print(f"  bs={batch_size} lr={lr} dropout={dropout} patience={patience} "
          f"l2={l2_lambda} aug={augment} train_frac={train_fraction}")
    print(f"{'#'*60}\n")

    # optionally subsample training data
    if train_fraction < 1.0:
        sub_paths, _, sub_labels, _ = train_test_split(
            train_paths, train_labels,
            train_size=train_fraction, stratify=train_labels, random_state=SEED,
        )
    else:
        sub_paths, sub_labels = train_paths, train_labels

    tr_loader, vl_loader, te_loader, cw = build_loaders(
        sub_paths, sub_labels, val_paths, val_labels, test_paths, test_labels,
        batch_size=batch_size, augment=augment,
    )

    model = ChestXRayCNN(dropout=dropout).to(DEVICE)
    model, history = train_model(model, tr_loader, vl_loader, cw,
                                 epochs=epochs, lr=lr, patience=patience,
                                 l2_lambda=l2_lambda)

    tag = safe_name(name)
    torch.save(model.state_dict(), OUTPUT_DIR / "models" / f"{tag}.pth")
    with open(OUTPUT_DIR / "histories" / f"{tag}.json", "w") as f:
        json.dump(history, f, indent=2)

    plot_history(history, title=name)
    metrics = full_evaluation(model, te_loader, title=name)
    results.append(metrics)

    pd.DataFrame(results).to_csv(OUTPUT_DIR / "results_so_far.csv", index=False)

    return model, history


# ── 8.1  Baseline ─────────────────────────────────────────────────
baseline_model, baseline_hist = run_experiment("Baseline (default)")

# ── 8.2  Batch Size ───────────────────────────────────────────────
for bs in [16, 64]:
    run_experiment(f"BatchSize={bs}", batch_size=bs)

# ── 8.3  Learning Rate ───────────────────────────────────────────
for lr in [1e-4, 1e-2]:
    run_experiment(f"LR={lr}", lr=lr)

# ── 8.4  Dropout Ratio ───────────────────────────────────────────
for dp in [0.25, 0.75]:
    run_experiment(f"Dropout={dp}", dropout=dp)

# ── 8.5  Early Stopping Patience ─────────────────────────────────
for pat in [3, 10]:
    run_experiment(f"Patience={pat}", patience=pat)

# ── 8.6  L2 Regularization ───────────────────────────────────────
for l2 in [1e-3, 1e-2]:
    run_experiment(f"L2={l2}", l2_lambda=l2)

# ── 8.7  Data Augmentation Off ────────────────────────────────────
run_experiment("NoAugmentation", augment=False)

# ── 8.8  Training Dataset Size ────────────────────────────────────
for frac in [0.25, 0.50, 0.75]:
    run_experiment(f"TrainFrac={frac}", train_fraction=frac)


# ════════════════════════════════════════════════════════════════════
# 9.  PRE-TRAINED MODEL COMPARISONS
# ════════════════════════════════════════════════════════════════════

def build_pretrained(arch_name, num_classes=NUM_CLASSES, freeze=True):
    if arch_name == "vgg16":
        base = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        if freeze:
            for p in base.features.parameters():
                p.requires_grad = False
        base.classifier[-1] = nn.Linear(base.classifier[-1].in_features, num_classes)
    elif arch_name == "resnet50":
        base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        if freeze:
            for p in list(base.parameters())[:-2]:
                p.requires_grad = False
        base.fc = nn.Linear(base.fc.in_features, num_classes)
    elif arch_name == "densenet121":
        base = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        if freeze:
            for p in base.features.parameters():
                p.requires_grad = False
        base.classifier = nn.Linear(base.classifier.in_features, num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}")
    return base


tr_loader, vl_loader, te_loader, cw = build_loaders(
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels,
    batch_size=32, augment=True,
)

for arch in ["vgg16", "resnet50", "densenet121"]:
    print(f"\n{'#'*60}")
    print(f"  PRE-TRAINED: {arch.upper()}")
    print(f"{'#'*60}\n")

    pt_model = build_pretrained(arch).to(DEVICE)
    pt_model, pt_hist = train_model(
        pt_model, tr_loader, vl_loader, cw,
        epochs=15, lr=1e-4, patience=5,
    )

    tag = safe_name(arch.upper())
    torch.save(pt_model.state_dict(), OUTPUT_DIR / "models" / f"{tag}.pth")
    with open(OUTPUT_DIR / "histories" / f"{tag}.json", "w") as f:
        json.dump(pt_hist, f, indent=2)

    plot_history(pt_hist, title=arch.upper())
    metrics = full_evaluation(pt_model, te_loader, title=arch.upper())
    results.append(metrics)

    pd.DataFrame(results).to_csv(OUTPUT_DIR / "results_so_far.csv", index=False)


# ════════════════════════════════════════════════════════════════════
# 10.  FINAL COMPARISON TABLE  &  SAMPLE PREDICTIONS
# ════════════════════════════════════════════════════════════════════

df_results = pd.DataFrame(results)
df_results.to_csv(OUTPUT_DIR / "final_results.csv", index=False)

print("\n\n" + "="*70)
print("  FINAL COMPARISON TABLE")
print("="*70)
print(df_results.to_string(index=False))
print()

fig_cmp, axes_cmp = plt.subplots(1, 3, figsize=(18, 5))
metrics_to_plot = ["accuracy", "f1", "auc_roc"]
colors = sns.color_palette("husl", len(df_results))

for ax, metric in zip(axes_cmp, metrics_to_plot):
    bars = ax.barh(df_results["model"], df_results[metric], color=colors)
    ax.set_xlabel(metric.upper())
    ax.set_title(metric.replace("_", " ").upper())
    ax.set_xlim(0, 1)
    for bar, val in zip(bars, df_results[metric]):
        ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)

fig_cmp.suptitle("Model Comparison", fontsize=14, fontweight="bold")
fig_cmp.tight_layout()
fig_cmp.savefig(OUTPUT_DIR / "plots" / "model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n--- Sample Predictions ---")
eval_tf = get_transforms(augment=False)[1]
test_ds = XRayDataset(test_paths, test_labels, eval_tf)

fig_pred, axes_pred = plt.subplots(2, 5, figsize=(16, 7))
indices = random.sample(range(len(test_ds)), 10)

baseline_model.eval()
for ax, idx in zip(axes_pred.flat, indices):
    img_tensor, true_label = test_ds[idx]
    with torch.no_grad():
        out = baseline_model(img_tensor.unsqueeze(0).to(DEVICE))
        prob = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred = prob.argmax()

    raw_img = np.array(Image.open(test_paths[idx]).convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
    ax.imshow(raw_img)
    color = "green" if pred == true_label else "red"
    ax.set_title(f"True: {CLASS_NAMES[true_label]}\nPred: {CLASS_NAMES[pred]} ({prob[pred]:.2f})",
                 fontsize=9, color=color)
    ax.axis("off")

fig_pred.suptitle("Sample Test Predictions (green=correct, red=wrong)", fontsize=13, fontweight="bold")
fig_pred.tight_layout()
fig_pred.savefig(OUTPUT_DIR / "plots" / "sample_predictions.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"\n✅ All experiments complete. Results saved to: {OUTPUT_DIR.resolve()}")
print(f"   ├── final_results.csv          (comparison table)")
print(f"   ├── results_so_far.csv         (incremental backup)")
print(f"   ├── models/                    (.pth weights for all 18 models)")
print(f"   ├── histories/                 (.json training histories)")
print(f"   └── plots/                     (.png figures)")
print(f"       ├── eda/                   (class dist, samples, size hist)")
print(f"       ├── training/              (loss/acc curves per experiment)")
print(f"       ├── evaluation/            (confusion matrix + ROC per experiment)")
print(f"       ├── model_comparison.png")
print(f"       └── sample_predictions.png")
