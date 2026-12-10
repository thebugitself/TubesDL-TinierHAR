"""Agregasi hasil training -> tabel mean ± std macro F1 vs paper (dipakai notebooks/analysis.ipynb)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def status(achievement_pct):
    """Aturan tugas: >=95% tercapai, 90-95% mendekati, <90% belum (wajib analisis penyebab)."""
    if achievement_pct >= 95:
        return "tercapai"
    return "mendekati" if achievement_pct >= 90 else "belum"


def collect(runs_dir):
    """Baca semua fold_*.json -> DataFrame satu baris per (dataset, exp, seed, fold)."""
    rows = []
    for p in Path(runs_dir).glob("*/*/seed_*/fold_*.json"):
        r = json.loads(p.read_text())
        r.pop("history")
        rows.append(r)
    return pd.DataFrame(rows)


def summary_table(runs_dir):
    """Tabel ringkasan per (dataset, exp).

    Cara agregasi (sama dengan kode resmi): F1 tiap fold -> rata-rata antar fold = 1 angka per seed;
    lalu mean ± std antar seed.
    """
    df = collect(runs_dir)
    if df.empty:
        return pd.DataFrame()
    out = []
    for (ds, exp), g in df.groupby(["dataset", "exp"]):
        per_seed = g.groupby("seed")[["test_f1", "test_acc"]].mean() * 100
        info = json.loads((Path(runs_dir) / ds / exp / "model_info.json").read_text())
        paper = yaml.safe_load(open(ROOT / f"configs/{ds}.yaml"))["paper"]
        f1 = per_seed["test_f1"].mean()
        pct = 100 * f1 / paper["f1"]
        out.append({
            "dataset": ds, "exp": exp, "n_seed": len(per_seed), "n_fold": g["fold"].nunique(),
            "F1 (mean)": f1, "F1 (std)": per_seed["test_f1"].std(ddof=0),
            "Acc (mean)": per_seed["test_acc"].mean(), "F1 paper": paper["f1"],
            "capaian %": pct, "status": status(pct),
            "params": info["params"], "params paper": paper["params"],
            "MACs": info["macs"], "MACs paper": paper["macs"],
        })
    return pd.DataFrame(out).set_index(["dataset", "exp"])


def load_history(runs_dir, dataset, exp, seed, fold):
    r = json.loads((Path(runs_dir) / dataset / exp / f"seed_{seed}" / f"fold_{fold}.json").read_text())
    return pd.DataFrame(r["history"])


def compare_to_baseline(tab, baseline="baseline"):
    """Untuk tiap dataset: selisih F1 (poin), rasio params & MACs tiap eksperimen terhadap baseline."""
    rows = []
    for ds in tab.index.get_level_values("dataset").unique():
        t = tab.loc[ds]
        if baseline not in t.index:
            continue
        b = t.loc[baseline]
        for exp, r in t.iterrows():
            rows.append({"dataset": ds, "exp": exp, "F1 (mean)": r["F1 (mean)"], "F1 (std)": r["F1 (std)"],
                         "ΔF1 vs baseline": r["F1 (mean)"] - b["F1 (mean)"],
                         "params x": r["params"] / b["params"], "MACs x": r["MACs"] / b["MACs"],
                         "n_seed": r["n_seed"], "n_fold": r["n_fold"]})
    return pd.DataFrame(rows).set_index(["dataset", "exp"])
