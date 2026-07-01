"""Training loop and AAMI evaluation (confusion matrix + per-class Se/Sp/Pr/Re/F1)."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset


def get_default_device() -> torch.device:
    """Pick the best available accelerator: CUDA, then Intel XPU, then CPU.

    The previous version of this check only looked at CUDA, so it silently
    fell back to CPU on machines with a non-NVIDIA GPU (e.g. Intel integrated
    graphics) even when an XPU-enabled torch build was installed and usable.
    """
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        return torch.device('xpu')
    return torch.device('cpu')


def _extract_targets(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, 'targets'):
        return np.asarray(dataset.targets)
    if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):  # torch Subset
        return np.asarray(dataset.dataset.targets)[dataset.indices]
    raise TypeError(f"Cannot extract targets from dataset of type {type(dataset)}")


def compute_class_weights(dataset: Dataset, num_classes: int, device: torch.device,
                          max_weight: float = 10.0) -> torch.Tensor:
    """Inverse-frequency class weights, square-root-dampened and capped at ``max_weight``.

    Raw inverse-frequency weighting (``compute_class_weight('balanced', ...)``) blows up on
    AAMI's natural class distribution: a class with single-digit beat counts (e.g. ``Q``) gets a
    weight in the hundreds or thousands relative to ``N``. That lets a handful of examples
    dominate the loss, which crushes recall on the majority class (``N``) without meaningfully
    improving the minority class — there's no signal to learn from 8 examples regardless of how
    hard the loss pushes on them. Square-rooting and capping keeps the loss tilted toward rare
    classes without that runaway effect.
    """
    targets = _extract_targets(dataset)
    raw_weights = compute_class_weight('balanced', classes=np.arange(num_classes), y=targets)
    weights = np.minimum(np.sqrt(raw_weights), max_weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
            criterion: nn.Module | None = None):
    model.eval()
    running_loss, total = 0.0, 0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)

        if criterion is not None:
            running_loss += criterion(outputs, labels).item() * images.size(0)
        total += images.size(0)

        all_preds.append(outputs.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    accuracy = float((preds == labels).mean())
    loss = running_loss / total if criterion is not None else None

    return loss, accuracy, preds, labels


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                device: torch.device, epochs: int = 15, lr: float = 1e-4,
                class_weights: torch.Tensor | None = None):
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=lr)

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_state, best_val_acc = None, 0.0

    for epoch in range(epochs):
        model.train()
        running_loss, running_correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            # Comparing/reducing bool tensors directly on XPU crashes on this
            # backend (Level Zero UR_RESULT_ERROR_INVALID_ARGUMENT) even though
            # the forward/backward pass works fine, so do this cheap check on CPU.
            running_correct += (outputs.argmax(dim=1).cpu() == labels.cpu()).sum().item()
            total += images.size(0)

        train_loss, train_acc = running_loss / total, running_correct / total
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, criterion)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        print(f"Epoch {epoch + 1}/{epochs} - "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


def per_class_metrics(labels: np.ndarray, preds: np.ndarray, classes: list[str]):
    """Confusion matrix + per-class Se/Sp/Pr/Re/F1, matching paper 2's Table 1 layout."""
    cm = confusion_matrix(labels, preds, labels=range(len(classes)))
    total = cm.sum()
    rows = []

    for i, cls in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(total - tp - fn - fp)

        sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2 * precision * sensitivity / (precision + sensitivity)
              if (precision + sensitivity) else 0.0)

        rows.append({
            'class': cls, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'Se': sensitivity, 'Sp': specificity, 'Pr': precision,
            'Re': sensitivity, 'F1': f1,
        })

    return cm, rows
