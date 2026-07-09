"""Training loop and AAMI evaluation (confusion matrix + per-class Se/Sp/Pr/Re/F1)."""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset


def get_default_device() -> torch.device:
    """Pick the best available accelerator: CUDA, then Intel XPU, then CPU."""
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

    Raw inverse-frequency weighting blows up on AAMI's natural class distribution:
    a class with single-digit beat counts (e.g. Q) gets a weight in the hundreds
    relative to N. Sqrt + cap keeps the loss tilted toward rare classes without
    the runaway gradient effect.
    """
    targets = _extract_targets(dataset)
    raw_weights = compute_class_weight('balanced', classes=np.arange(num_classes), y=targets)
    weights = np.minimum(np.sqrt(raw_weights), max_weight)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _unpack_batch(batch):
    """Accept both 2-tuple (image, label) and 3-tuple (image, rr, label) batches."""
    if len(batch) == 3:
        return batch[0], batch[1], batch[2]
    images, labels = batch
    rr = torch.zeros(images.size(0), 4)
    return images, rr, labels


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             criterion: nn.Module | None = None):
    model.eval()
    running_loss, total = 0.0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        images, rr, labels = _unpack_batch(batch)
        images, rr, labels = images.to(device), rr.to(device), labels.to(device)
        outputs = model(images, rr)

        if criterion is not None:
            running_loss += criterion(outputs, labels).item() * images.size(0)
        total += images.size(0)

        all_preds.append(outputs.argmax(dim=1).cpu())
        all_labels.append(labels.cpu())

    preds  = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()
    accuracy = float((preds == labels).mean())
    loss = running_loss / total if criterion is not None else None

    return loss, accuracy, preds, labels


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                device: torch.device, epochs: int = 15, lr: float = 1e-4,
                class_weights: torch.Tensor | None = None):
    model.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    # Halve LR when val_loss stops improving for 3 consecutive epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=3, factor=0.5
    )

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_state, best_val_acc = None, 0.0

    for epoch in range(epochs):
        model.train()
        running_loss, running_correct, total = 0.0, 0, 0

        for batch in train_loader:
            images, rr, labels = _unpack_batch(batch)
            images, rr, labels = images.to(device), rr.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images, rr)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss    += loss.item() * images.size(0)
            running_correct += (outputs.argmax(dim=1).cpu() == labels.cpu()).sum().item()
            total           += images.size(0)

        train_loss = running_loss / total
        train_acc  = running_correct / total
        val_loss, val_acc, _, _ = evaluate(model, val_loader, device, criterion)

        scheduler.step(val_loss)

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
        precision   = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2 * precision * sensitivity / (precision + sensitivity)
              if (precision + sensitivity) else 0.0)

        rows.append({
            'class': cls, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
            'Se': sensitivity, 'Sp': specificity, 'Pr': precision,
            'Re': sensitivity, 'F1': f1,
        })

    return cm, rows
