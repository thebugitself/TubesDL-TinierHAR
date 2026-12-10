"""Training pipeline for TinierHAR.

Implements the experimental setup from:
Bian et al. (ISWC '25), "TinierHAR: Towards Ultra-Lightweight Deep Learning Models
for Efficient Human Activity Recognition on Edge Devices" (Section 4):
- Optimizer: AdamW (lr=1e-3)
- Scheduler: ReduceLROnPlateau (factor=0.1, patience=7) or CosineAnnealingLR
- Early stopping: patience=15 on validation loss
- Loss: CrossEntropyLoss (optional label_smoothing on train only)
- Evaluation: Leave-One-Subject-Out (LOSO) / grouped CV across 5 seeds (1..5)
- Checkpointing: best model per (seed, fold) + atomic JSON resume state
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
import yaml


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    result = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def load_config(
    config_path: str | Path,
    default_path: Optional[str | Path] = "configs/default.yaml",
    experiment_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load YAML config layered as default -> dataset -> experiment."""
    cfg: Dict[str, Any] = {}
    if default_path and Path(default_path).exists():
        with open(default_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    with open(config_path, "r", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f) or {}
    cfg = deep_merge(cfg, ds_cfg)

    if experiment_path:
        with open(experiment_path, "r", encoding="utf-8") as f:
            exp_cfg = yaml.safe_load(f) or {}
        cfg = deep_merge(cfg, exp_cfg)

    return cfg


def seed_everything(seed: int) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    """Atomically write JSON to `path` via a temp file + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=str(target.parent), prefix=".tmp_", suffix=".json"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def load_json(path: str | Path) -> Dict[str, Any]:
    """Load JSON file if it exists, else return empty dict."""
    target = Path(path)
    if not target.exists():
        return {}
    with open(target, "r", encoding="utf-8") as f:
        return json.load(f)


class EarlyStopping:
    """Stop training when monitored validation loss stops improving."""

    def __init__(self, patience: int = 15, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss: Optional[float] = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float) -> bool:
        """Update state with current `val_loss`. Returns True if improved."""
        if self.best_loss is None or val_loss < (self.best_loss - self.min_delta):
            self.best_loss = val_loss
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def build_optimizer(model: nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """Create AdamW (default) or Adam optimizer from config."""
    train_cfg = cfg.get("training", {})
    lr = float(train_cfg.get("learning_rate", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    opt_name = str(train_cfg.get("optimizer", "adamw")).lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Dict[str, Any]
) -> Tuple[Any, str]:
    """Create LR scheduler and return (scheduler, kind)."""
    train_cfg = cfg.get("training", {})
    sched_cfg = train_cfg.get("scheduler", {})
    sched_type = str(sched_cfg.get("type", "reduce_on_plateau")).lower()

    if sched_type == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(sched_cfg.get("factor", 0.1)),
            patience=int(sched_cfg.get("patience", 7)),
            min_lr=float(sched_cfg.get("min_lr", 1e-6)),
        )
        return scheduler, "plateau"

    if sched_type == "cosine":
        t_max = int(train_cfg.get("epochs", 150))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=float(sched_cfg.get("min_lr", 1e-6)),
        )
        return scheduler, "epoch"

    raise ValueError(f"Unsupported scheduler type: {sched_type}")


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> Dict[str, float]:
    """Compute Macro-F1 and Accuracy."""
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def _unpack_batch(batch: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
        return batch[0], batch[1]
    raise ValueError("Expected batch to be a (x, y) tuple or list.")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: Optional[float] = 1.0,
    augment_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        x, y = _unpack_batch(batch)
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True).long()

        if augment_fn is not None:
            x = augment_fn(x)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluate model on `loader` and return loss, macro_f1, accuracy."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    for batch in loader:
        x, y = _unpack_batch(batch)
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True).long()

        logits = model(x)
        loss = criterion(logits, y)
        preds = torch.argmax(logits, dim=-1)

        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / max(total_samples, 1)
    return metrics


def train_fold(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    cfg: Dict[str, Any],
    device: torch.device,
    checkpoint_path: Optional[str | Path] = None,
    augment_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Train a single fold with early stopping, best checkpointing, and test eval."""
    train_cfg = cfg.get("training", {})
    epochs = int(train_cfg.get("epochs", 150))
    grad_clip = train_cfg.get("grad_clip", 1.0)
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))

    es_cfg = train_cfg.get("early_stopping", {})
    early_stopping = EarlyStopping(
        patience=int(es_cfg.get("patience", 15)),
        min_delta=float(es_cfg.get("min_delta", 0.0)),
    )

    # Label smoothing is applied ONLY on training loss (val/test use standard CE)
    train_criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()

    model = model.to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler, sched_kind = build_scheduler(optimizer, cfg)

    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=train_criterion,
            device=device,
            grad_clip=grad_clip,
            augment_fn=augment_fn,
        )
        val_metrics = evaluate(model, val_loader, eval_criterion, device)
        val_loss = val_metrics["loss"]

        if sched_kind == "plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        improved = early_stopping.step(val_loss)
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            if checkpoint_path is not None:
                ckpt_file = Path(checkpoint_path)
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, ckpt_file)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_accuracy": val_metrics["accuracy"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if early_stopping.should_stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, eval_criterion, device)
    return {
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "test_loss": float(test_metrics["loss"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "epochs_trained": len(history),
        "history": history,
    }


def default_model_builder(
    cfg: Dict[str, Any], n_channels: int, n_classes: int
) -> nn.Module:
    """Build TinierHAR model from `src.models`."""
    from src.models import TinierHAR  # Imported lazily to decouple merge order

    m_cfg = cfg.get("model", {})
    return TinierHAR(
        in_channels=n_channels,
        num_classes=n_classes,
        n_blocks=int(m_cfg.get("n_blocks", 4)),
        gru_hidden=int(m_cfg.get("gru_hidden", 16)),
        kernel_size=int(m_cfg.get("kernel_size", 5)),
        use_conv=bool(m_cfg.get("use_conv", True)),
        shortcut=bool(m_cfg.get("shortcut", True)),
        use_gru=bool(m_cfg.get("use_gru", True)),
        aggregation=str(m_cfg.get("aggregation", "attention")),
    )


def default_folds_builder(
    cfg: Dict[str, Any], seed: int
) -> Iterable[Tuple[int, DataLoader, DataLoader, DataLoader, int, int]]:
    """Load dataset folds from `src.data`."""
    ds_name = str(cfg.get("dataset", {}).get("name", "")).lower()
    if ds_name == "pamap2":
        from src.data.pamap2 import get_pamap2_folds

        return get_pamap2_folds(cfg, seed=seed)

    from src.data import get_dataset_folds

    return get_dataset_folds(cfg, seed=seed)


def run_experiment(
    cfg: Dict[str, Any],
    output_dir: str | Path,
    model_builder: Optional[Callable[[Dict[str, Any], int, int], nn.Module]] = None,
    folds_builder: Optional[
        Callable[[Dict[str, Any], int], Iterable[Tuple[Any, ...]]]
    ] = None,
    augment_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run multi-seed cross-validation with atomic JSON resume support."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    state_file = out_path / "state.json"

    resume_enabled = bool(cfg.get("output", {}).get("resume", True))
    state = load_json(state_file) if resume_enabled else {}
    if "results" not in state:
        state["results"] = {}

    seeds: List[int] = [int(s) for s in cfg.get("seed_list", [1, 2, 3, 4, 5])]
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m_builder = model_builder or default_model_builder
    f_builder = folds_builder or default_folds_builder

    for seed in seeds:
        seed_key = str(seed)
        if seed_key not in state["results"]:
            state["results"][seed_key] = {"folds": {}}

        seed_everything(seed)
        for fold_item in f_builder(cfg, seed):
            fold_id, train_loader, val_loader, test_loader, n_channels, n_classes = (
                fold_item
            )
            fold_key = str(fold_id)

            if fold_key in state["results"][seed_key]["folds"]:
                continue

            seed_everything(seed + int(fold_id) if str(fold_id).isdigit() else seed)
            model = m_builder(cfg, n_channels, n_classes)
            ckpt_path = out_path / "checkpoints" / f"seed_{seed}_fold_{fold_key}.pt"

            t0 = time.time()
            fold_res = train_fold(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader,
                cfg=cfg,
                device=device,
                checkpoint_path=ckpt_path,
                augment_fn=augment_fn,
            )
            fold_res["elapsed_sec"] = round(time.time() - t0, 2)
            # Omit full epoch history from state.json to keep resume file compact
            compact_res = {k: v for k, v in fold_res.items() if k != "history"}
            state["results"][seed_key]["folds"][fold_key] = compact_res
            atomic_write_json(state_file, state)

        fold_vals = list(state["results"][seed_key]["folds"].values())
        if fold_vals:
            f1s = [f["test_macro_f1"] for f in fold_vals]
            accs = [f["test_accuracy"] for f in fold_vals]
            state["results"][seed_key]["mean_macro_f1"] = float(np.mean(f1s))
            state["results"][seed_key]["mean_accuracy"] = float(np.mean(accs))
            atomic_write_json(state_file, state)

    seed_f1s = [
        v["mean_macro_f1"]
        for v in state["results"].values()
        if "mean_macro_f1" in v
    ]
    seed_accs = [
        v["mean_accuracy"]
        for v in state["results"].values()
        if "mean_accuracy" in v
    ]
    summary = {
        "dataset": cfg.get("dataset", {}).get("name", "unknown"),
        "seeds": seeds,
        "macro_f1_mean": float(np.mean(seed_f1s)) if seed_f1s else 0.0,
        "macro_f1_std": float(np.std(seed_f1s)) if seed_f1s else 0.0,
        "accuracy_mean": float(np.mean(seed_accs)) if seed_accs else 0.0,
        "accuracy_std": float(np.std(seed_accs)) if seed_accs else 0.0,
    }
    state["summary"] = summary
    atomic_write_json(state_file, state)
    atomic_write_json(out_path / "summary.json", summary)
    return state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TinierHAR model.")
    parser.add_argument("--config", type=str, required=True, help="Dataset YAML path")
    parser.add_argument(
        "--default", type=str, default="configs/default.yaml", help="Default YAML path"
    )
    parser.add_argument(
        "--experiment", type=str, default=None, help="Optional experiment YAML path"
    )
    parser.add_argument(
        "--output", type=str, default="runs/default", help="Output directory"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args.default, args.experiment)
    state = run_experiment(cfg, output_dir=args.output)
    s = state["summary"]
    print(
        f"[{s['dataset']}] Macro-F1: {s['macro_f1_mean']*100:.2f}% ± "
        f"{s['macro_f1_std']*100:.2f}% | Acc: {s['accuracy_mean']*100:.2f}% ± "
        f"{s['accuracy_std']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
