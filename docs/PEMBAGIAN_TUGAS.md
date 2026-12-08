# Pembagian Tugas (5 orang)

Kode sudah lengkap di `tinierhar-code.zip`. Tiap anggota **meng-commit bagiannya sendiri ke repo**, membaca dan
memahami tiap baris file-nya, dan bisa menjelaskannya saat tanya jawab. Bacalah `docs/CODE_WALKTHROUGH.md`
(alur dari data mentah sampai F1 + daftar pertanyaan dosen) sebelum mulai.

> `docs/paper.pdf` tidak ikut repo (hak cipta). Taruh salinan masing-masing di `docs/paper.pdf` (sudah di `.gitignore`).

## Tabel pembagian

| | Anggota 1 - **Model** | Anggota 2 - **Data inti** | Anggota 3 - **Training** | Anggota 4 - **Eksperimen (Fase 4)** | Anggota 5 - **Analisis & dokumentasi** |
|---|---|---|---|---|---|
| **Kode utama** | `src/models/tinierhar.py` `src/metrics.py` `src/models/__init__.py` | `src/data/base.py` `src/data/__init__.py` | `src/train.py` | `src/augment.py` | `src/analysis.py` |
| **Test** | `tests/test_model.py` `tests/__init__.py` | `tests/test_data.py` | `tests/test_train.py` | `tests/test_phase4.py` | - |
| **Script** | `scripts/compare_params.py` | `scripts/verify_data.py` `scripts/compare_official.py` | - | `scripts/download_data.py` | `scripts/make_notebooks.py` |
| **Config** | - | - | `configs/default.yaml` | `configs/experiments/*.yaml` (9 file) | - |
| **Dataset milik** | **UCI-HAR**: `src/data/uci.py` `configs/uci.yaml` | **MHEALTH**: `src/data/mhealth.py` `configs/mhealth.yaml` | **PAMAP2**: `src/data/pamap2.py` `configs/pamap2.yaml` | **DSADS**: `src/data/dsads.py` `configs/dsads.yaml` | **RECGYM**: `src/data/recgym.py` `configs/recgym.yaml` |
| **Notebook Colab** | `notebooks/run_uci.ipynb` | `notebooks/run_mhealth.ipynb` | `notebooks/run_pamap2.ipynb` | `notebooks/run_dsads.ipynb` | `notebooks/run_recgym.ipynb` `notebooks/analysis.ipynb` |
| **Dokumen** | `PAPER_TO_CODE.md` | - | `docs/CODE_WALKTHROUGH.md` | - | `README.md` `docs/DISCREPANCIES.md` `requirements.txt` |

Total ±250-300 baris kode + config + notebook per orang.

## Yang harus bisa dijelaskan tiap anggota

1. **Model** - arsitektur Figure 1 baris demi baris: depthwise-separable conv, residual shortcut (kapan 1x1 conv + BN), `MaxPool(2,1)` hanya di 2 blok awal,
   reshape ke `(B, T/4, 8C)`, BiGRU, attention aggregation (33 parameter), dan **cara menghitung 20.539 parameter** MHEALTH.
   Flag ablation (`use_conv`, `shortcut`, `use_gru`, `aggregation`) dan E1 (`n_blocks`, `gru_hidden`) juga ada di file ini.
   Plus UCI-HAR: kenapa window 128 sampel (2.56 s), bukan 4 s.
2. **Data inti** - sliding window 50% overlap, label = modus, pembuangan window null, normalisasi hanya dari subjek train,
   split fold dan validasi 10%, kenapa validasi bocor sedikit. Plus MHEALTH: 5 fold x 2 subjek, 72% baris null.
   Cara cross-check dengan dataloader resmi.
3. **Training** - AdamW, ReduceLROnPlateau, early stopping pada val loss, seed per fold, checkpoint terbaik, resume (json atomik),
   serta cara F1 per fold dirata-rata. Plus PAMAP2: downsample 100->33 Hz, interpolasi NaN, 12 kelas.
4. **Eksperimen** - jitter / scaling / magnitude warp (`augment.py`), E1 scaling M/N, label smoothing hanya di loss training,
   cosine LR, dan config ablation. Plus DSADS: 1 window per segmen 5 detik, bug `used_cols` di kode resmi.
   `download_data.py`: kenapa zip bersarang perlu loop.
5. **Analisis & dokumentasi** - agregasi mean ± std antar seed, capaian % dan status, `compare_to_baseline`, generator notebook,
   semua temuan di DISCREPANCIES. Plus RECGYM: kenapa file UCI korup, 9 fold, 12 kelas vs Table 1 paper.

## Alur kerja Git

```bash
# Ketua (sekali): buat repo kosong di GitHub, lalu push isi folder repo-init/ sebagai commit awal ke branch main
cd repo-init && git init -b main && git add . && git commit -m "Inisialisasi repo" \
  && git remote add origin <URL_REPO> && git push -u origin main

# Tiap anggota
git clone <URL_REPO> && cd <repo>
git checkout -b feat/<nama>-<bagian>          # contoh: feat/budi-model
# salin file bagianmu dari tinierhar-code.zip ke folder yang sama, lalu commit KECIL per file/fitur:
git add src/models/tinierhar.py && git commit -m "Tambah model TinierHAR (blok residual separable conv, BiGRU, attention)"
git push -u origin feat/<nama>-<bagian>       # buka Pull Request ke main, minta 1 orang me-review
```

**Urutan merge** (karena saling bergantung): Anggota 1 dan 2 dulu (tidak bergantung ke siapa pun) -> Anggota 3 (butuh model + data) ->
Anggota 4 dan 5. Setelah semua merge: `pip install -r requirements.txt && python -m pytest -q tests` harus hijau (34 test; 5 di antaranya otomatis di-skip kalau folder `reference/` tidak ada).

## Setelah kode masuk: menjalankan di Colab

Tiap anggota menjalankan **dataset miliknya** (`notebooks/run_<dataset>.ipynb`, GPU T4, 5 seed). Isi `REPO_URL` di notebook.
Hasil otomatis disimpan di Google Drive dan di-resume kalau sesi putus. Anggota 5 menggabungkan folder hasil
(salin semua `tinierhar_runs/<dataset>/` ke satu folder) lalu menjalankan `notebooks/analysis.ipynb`.

Catatan per dataset:
- **UCI-HAR, MHEALTH**: pipeline sudah diverifikasi identik dengan dataloader resmi.
- **PAMAP2, DSADS, RECGYM**: parser **belum pernah dijalankan pada data asli**. Pemilik dataset harus menjalankan
  `python scripts/verify_data.py <dataset>` dulu (jumlah window, kelas, kanal masuk akal?) dan bila perlu
  `scripts/compare_official.py` terhadap repo resmi sebelum training penuh. Perbaiki parser bila ada yang salah.
- **RECGYM**: zip UCI korup. Unduh `RecGym.csv` dari Kaggle (`zhaxidelebsz/10-gym-exercises-with-615-abstracted-features`),
  taruh di Drive, notebook akan menyalinnya.
- **DSADS**: unduhan UCI kadang sangat lambat; ulangi bila putus.

## Jadwal usulan (deadline Senin 14 Des 2026)

| Tanggal | Target |
|---|---|
| 8-9 Des | Semua anggota push bagiannya, PR di-merge, test hijau |
| 10-12 Des | Training Colab per dataset (5 seed); eksperimen Fase 4 pada dataset masing-masing bila waktu cukup |
| 13 Des | Anggota 5 menjalankan analisis; isi bagian "penyebab selisih" di `docs/DISCREPANCIES.md` |
| 14 Des | Latihan tanya jawab (daftar pertanyaan di `docs/CODE_WALKTHROUGH.md`), kumpulkan |
