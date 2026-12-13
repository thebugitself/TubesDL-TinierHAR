"""Training + evaluasi TinierHAR per fold & seed, bisa di-resume (fold/seed yang sudah selesai dilewati).

Contoh:
  python -m src.train --dataset mhealth --seeds 1 2 3 4 5 --out runs
  python -m src.train --dataset mhealth --quick          # 1 fold, 1 seed, 5 epoch (smoke test)

Hasil: <out>/<dataset>/<name>/seed_<s>/fold_<i>.json (+ fold_<i>.pt = checkpoint terbaik)
"""
import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from src.models import build_model
import torch
import torch.nn as nn
import yaml

from .augment import Augmenter
from .data import load_dataset
from .metrics import accuracy, count_macs, count_params, macro_f1
from .models.tinierhar import TinierHAR

ROOT = Path(__file__).resolve().parents[1]


def load_config(dataset, extra_config=None):
    def merge(a, b):
        for k, v in b.items():
            a[k] = merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
        return a
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml"))
    cfg = merge(cfg, yaml.safe_load(open(ROOT / f"configs/{dataset}.yaml")))
    if extra_config:
        extra = yaml.safe_load(open(extra_config))
        if "model" in extra and extra["model"].get("type", "tinierhar") != cfg["model"].get("type", "tinierhar"):
            cfg["model"] = {}  # ganti penuh blok model agar argumen TinierHAR tidak bocor
        cfg = merge(cfg, extra)
    return cfg


def set_seed(seed):
    """Seed semua sumber acak (spec tugas + sama dengan resmi: dipanggil di awal tiap fold)."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


@torch.no_grad()
def evaluate(model, X, y, criterion, device, batch_size=512):
    """Loss, accuracy, macro-F1 pada satu set data."""
    model.eval()
    losses, preds = [], []
    for i in range(0, len(X), batch_size):
        out = model(X[i:i + batch_size])
        losses.append(criterion(out, y[i:i + batch_size]).item() * len(out))
        preds.append(out.argmax(1).cpu())
    preds = torch.cat(preds).numpy()
    y_np = y.cpu().numpy()
    return sum(losses) / len(X), accuracy(y_np, preds), macro_f1(y_np, preds)


def train_one_fold(cfg, data, fold, seed, device, ckpt_path):
    """Satu fold: latih sampai early stopping, muat checkpoint val-loss terbaik, evaluasi di test."""
    tc, mc = cfg["train"], cfg["model"]
    set_seed(seed)
    parts = data.get_fold(fold, seed, tc["val_frac"])
    # (n, T, C) -> (n, 1, T, C) agar sesuai input TinierHAR; semua data ditaruh di device (kecil)
    X = {k: torch.from_numpy(v[0]).unsqueeze(1).to(device) for k, v in parts.items()}
    y = {k: torch.from_numpy(v[1]).to(device) for k, v in parts.items()}

    model = build_model(data.n_channels, data.n_classes, mc).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"])  # Paper Sec. 4: AdamW, lr 1e-3
    if tc.get("scheduler", "plateau") == "cosine":  # E3 (opsional): cosine LR, tanpa memantau val loss
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc["epochs"])
    else:  # Paper Sec. 4: ReduceLROnPlateau, factor 0.1, patience 7 (dipantau dari val loss)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=tc["lr_factor"], patience=tc["lr_patience"])
    criterion = nn.CrossEntropyLoss()  # Paper Sec. 4; dipakai untuk val/test (val loss = dasar early stopping)
    # E3 (opsional): label smoothing hanya untuk loss TRAINING, val loss tetap CE biasa
    train_criterion = nn.CrossEntropyLoss(label_smoothing=tc.get("label_smoothing", 0.0))
    augment = Augmenter(cfg.get("augment"))  # E2 (opsional): jitter / scaling / magnitude warp

    g = torch.Generator(device="cpu").manual_seed(seed)
    n_train = len(X["train"])
    best_loss, best_state, best_epoch, bad_epochs = float("inf"), None, 0, 0
    history = []
    t0 = time.time()

    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g).to(device)
        train_loss = 0.0
        for i in range(0, n_train, tc["batch_size"]):
            idx = perm[i:i + tc["batch_size"]]
            loss = train_criterion(model(augment(X["train"][idx])), y["train"][idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(idx)
        val_loss, val_acc, val_f1 = evaluate(model, X["val"], y["val"], criterion, device)
        scheduler.step() if tc.get("scheduler") == "cosine" else scheduler.step(val_loss)
        history.append(dict(epoch=epoch, train_loss=train_loss / n_train, val_loss=val_loss,
                            val_acc=val_acc, val_f1=val_f1, lr=optimizer.param_groups[0]["lr"]))

        # Early stopping (patience 15) pada val loss; simpan bobot terbaik
        if val_loss < best_loss:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if bad_epochs >= tc["early_stop_patience"]:
                break

    model.load_state_dict(best_state)
    test_loss, test_acc, test_f1 = evaluate(model, X["test"], y["test"], criterion, device)
    torch.save(best_state, ckpt_path)
    return dict(
        test_subjects=data.folds[fold], n_train=n_train, n_val=len(X["val"]), n_test=len(X["test"]),
        best_epoch=best_epoch, epochs_run=len(history), val_loss=best_loss,
        test_loss=test_loss, test_acc=test_acc, test_f1=test_f1,
        seconds=time.time() - t0, history=history)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--out", default="runs")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--config", default=None, help="YAML tambahan (override default/dataset), untuk eksperimen Fase 4")
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="hanya fold ini (default: semua)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 fold, 1 seed, 5 epoch")
    args = ap.parse_args()

    cfg = load_config(args.dataset, args.config)
    if args.quick:
        cfg["train"]["epochs"] = 5
        cfg["name"] = "quick"
        args.seeds = args.seeds[:1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_dataset(args.dataset, args.data_root)
    folds = args.folds or range(1 if args.quick else len(data.folds))
    exp_dir = Path(args.out) / args.dataset / cfg["name"]
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Params & MACs dihitung sekali (tidak tergantung seed/fold)
    info_model = build_model(data.n_channels, data.n_classes, cfg["model"])
    info = dict(params=count_params(info_model), macs=count_macs(info_model, data.window, data.n_channels),
                window=data.window, n_channels=data.n_channels, n_classes=data.n_classes, config=cfg)
    (exp_dir / "model_info.json").write_text(json.dumps(info, indent=1))
    print(f"[{args.dataset}/{cfg['name']}] device={device} params={info['params']} macs={info['macs']} "
          f"folds={len(folds)} seeds={args.seeds}")

    for seed in args.seeds:
        seed_dir = exp_dir / f"seed_{seed}"
        seed_dir.mkdir(exist_ok=True)
        for fold in folds:
            result_path = seed_dir / f"fold_{fold}.json"
            if result_path.exists():  # resume: fold ini sudah selesai
                print(f"  seed {seed} fold {fold}: sudah ada, lewati")
                continue
            res = train_one_fold(cfg, data, fold, seed, device, seed_dir / f"fold_{fold}.pt")
            res.update(dataset=args.dataset, exp=cfg["name"], seed=seed, fold=fold)
            tmp = result_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(res))
            tmp.rename(result_path)  # tulis atomik: file json ada = fold selesai utuh
            print(f"  seed {seed} fold {fold} test={res['test_subjects']}: F1={res['test_f1']:.4f} "
                  f"acc={res['test_acc']:.4f} best_ep={res['best_epoch']}/{res['epochs_run']} {res['seconds']:.0f}s")
        f1s = [json.loads(p.read_text())["test_f1"] for p in sorted(seed_dir.glob("fold_*.json"))]
        print(f"  == seed {seed}: macro F1 rata-rata {len(f1s)} fold = {np.mean(f1s):.4f}")


if __name__ == "__main__":
    main()
