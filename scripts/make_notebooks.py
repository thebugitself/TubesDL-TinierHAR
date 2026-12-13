"""Membuat notebooks/run_<dataset>.ipynb (launcher Colab) dan notebooks/analysis.ipynb.
Jalankan ulang skrip ini kalau template di bawah diubah: python scripts/make_notebooks.py
"""
import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"
TITLES = {"mhealth": "MHEALTH", "uci": "UCI-HAR", "pamap2": "PAMAP2", "dsads": "DSADS", "recgym": "RECGYM",
          "dg": "DG (Daphnet)", "uschad": "USC-HAD", "skodar": "SKODAR", "hapt": "HAPT", "rw": "RealWorld (RW)",
          "wisdm": "WISDM", "oppo": "OPPO (Opportunity)", "motionsense": "MotionSense", "sho": "SHO"}
# dataset tanpa URL unduhan otomatis: unduh manual, taruh di Google Drive: MyDrive/tinierhar_data/<nama>/
MANUAL = {"uschad": "https://sipi.usc.edu/had/", "skodar": "http://har-dataset.org/doku.php?id=wiki:dataset",
          "wisdm": "https://www.cis.fordham.edu/wisdm/dataset.php (WISDM v1.1, WISDM_ar_v1.1.tar.gz)",
          "rw": "https://www.uni-mannheim.de/dws/research/projects/activity-recognition/dataset/dataset-realworld/",
          "motionsense": "https://www.kaggle.com/datasets/malekzadeh/motionsense-dataset",
          "sho": "https://www.utwente.nl/en/eemcs/ps/research/dataset/"}
NOTES = {
    "recgym": ("**Catatan RECGYM:** file zip RecGym di UCI korup (±60 MB pertama berisi nol). Unduh `RecGym.csv` "
               "dari Kaggle (zhaxidelebsz/10-gym-exercises-with-615-abstracted-features), taruh di Google Drive "
               "`MyDrive/RecGym.csv`, lalu jalankan sel *Siapkan data* di bawah (menyalin dari Drive)."),
    **{k: f"**Catatan {k.upper()}:** tidak ada unduhan otomatis. Unduh manual dari {u}, ekstrak, lalu taruh isinya di "
          f"Google Drive `MyDrive/tinierhar_data/{k}/`. Sel *Siapkan data* menyalinnya ke Colab." for k, u in MANUAL.items()},
    "dsads": "**Catatan DSADS:** server UCI kadang sangat lambat untuk file ini; jika gagal, ulangi sel download.",
}


_ids = iter(range(10**6))


def md(text):
    return {"cell_type": "markdown", "id": f"c{next(_ids)}", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "id": f"c{next(_ids)}", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def save(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                       "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
    (NB_DIR / name).write_text(json.dumps(nb, indent=1, ensure_ascii=False))


def run_notebook(ds):
    if ds == "recgym":
        data_cell = code('''
# Salin RecGym.csv dari Google Drive (unduhan UCI rusak, lihat catatan di atas)
!mkdir -p /content/data/recgym && cp /content/drive/MyDrive/RecGym.csv /content/data/recgym/RecGym.csv
!ls -la /content/data/recgym''')
    elif ds in MANUAL:
        data_cell = code(f"""
# Salin data dari Google Drive (unduhan manual, lihat catatan di atas)
!mkdir -p /content/data/{ds} && cp -r /content/drive/MyDrive/tinierhar_data/{ds}/. /content/data/{ds}/
!ls /content/data/{ds}""")
    else:
        data_cell = code(f"!python scripts/download_data.py {ds} --root /content/data")
    cells = [
        md(f"# TinierHAR - {TITLES[ds]} (launcher Colab)\n\nRuntime > Change runtime type > **T4 GPU**. "
           "Hasil disimpan di Google Drive dan **otomatis di-resume**: kalau sesi putus, jalankan ulang semua sel "
           "dari atas, fold/seed yang sudah selesai dilewati."),
        md(NOTES.get(ds, "Jalankan sel dari atas ke bawah.")),
        code('''
from google.colab import drive
drive.mount("/content/drive")'''),
        code('''
REPO_URL = "https://github.com/thebugitself/TubesDL-TinierHAR.git"  
!git clone $REPO_URL /content/tinierhar || git -C /content/tinierhar pull
%cd /content/tinierhar
!pip install -q -r requirements.txt'''),
        md("## Siapkan data"),
        data_cell,
        md("## Smoke test (1 fold, 1 seed, 5 epoch) - pastikan semuanya jalan"),
        code(f'!python -m src.train --dataset {ds} --quick --data-root /content/data --out /content/quick_runs'),
        md("## Training penuh: 5 seed x semua fold (resume otomatis)"),
        code(f'''
OUT = "/content/drive/MyDrive/tinierhar_runs"
!python -m src.train --dataset {ds} --seeds 1 2 3 4 5 --data-root /content/data --out $OUT'''),
        md("## Ringkasan hasil vs paper"),
        code('''
import pandas as pd
from src.analysis import summary_table
pd.set_option("display.width", 200)
summary_table(OUT).T'''),
    ]
    save(f"run_{ds}.ipynb", cells)


def analysis_notebook():
    cells = [
        md("# Analisis hasil TinierHAR vs paper\n\nGanti `RUNS` ke folder hasil (Drive / lokal). "
           "Aturan capaian: >=95% **tercapai**, 90-95% **mendekati**, <90% **belum** (wajib analisis penyebab)."),
        code('''
import os, sys, pandas as pd, matplotlib.pyplot as plt
sys.path[:0] = [os.path.abspath(".."), "/content/tinierhar"]   # lokal (dari notebooks/) dan Colab
from src.analysis import collect, summary_table, load_history, compare_to_baseline
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
RUNS = "../runs"           # Colab: "/content/drive/MyDrive/tinierhar_runs"'''),
        md("## 1. Tabel utama: mean ± std macro F1 (antar seed) vs paper"),
        code('''
tab = summary_table(RUNS)
main = tab[["n_seed", "n_fold", "F1 (mean)", "F1 (std)", "F1 paper", "capaian %", "status"]].round(2)
main'''),
        md("## 2. Params & MACs vs paper"),
        code('tab[["params", "params paper", "MACs", "MACs paper"]]'),
        md("## 2b. Eksperimen tambahan (Fase 4) vs baseline: ΔF1, kenaikan params/MACs"),
        code('compare_to_baseline(tab).round(3)'),
        md("## 3. Plot: F1 kita vs paper"),
        code('''
base = tab.xs("baseline", level="exp") if "baseline" in tab.index.get_level_values("exp") else tab
ax = base[["F1 (mean)", "F1 paper"]].plot.bar(yerr=[base["F1 (std)"], 0*base["F1 (std)"]], figsize=(7, 4), capsize=3)
ax.set_ylabel("macro F1 (%)"); ax.set_title("TinierHAR: reproduksi vs paper"); plt.tight_layout(); plt.show()'''),
        md("## 4. F1 per fold (rata-rata antar seed)"),
        code('''
df = collect(RUNS)
(df.groupby(["dataset", "exp", "fold"])["test_f1"].mean().mul(100).round(1).unstack("fold"))'''),
        md("## 5. Kurva training (satu dataset, seed 1, semua fold)"),
        code('''
DATASET, EXP, SEED = "mhealth", "baseline", 1
folds = sorted(df[(df.dataset == DATASET) & (df.exp == EXP) & (df.seed == SEED)]["fold"])
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for f in folds:
    h = load_history(RUNS, DATASET, EXP, SEED, f)
    axes[0].plot(h["epoch"], h["train_loss"], label=f"fold {f}")
    axes[1].plot(h["epoch"], h["val_loss"])
    axes[2].plot(h["epoch"], h["val_f1"])
for a, t in zip(axes, ["train loss", "val loss", "val macro F1"]):
    a.set_title(f"{DATASET} - {t}"); a.set_xlabel("epoch")
axes[0].legend(); plt.tight_layout(); plt.show()'''),
    ]
    save("analysis.ipynb", cells)


if __name__ == "__main__":
    NB_DIR.mkdir(exist_ok=True)
    for d in TITLES:
        run_notebook(d)
    analysis_notebook()
    print("notebook dibuat di", NB_DIR)
