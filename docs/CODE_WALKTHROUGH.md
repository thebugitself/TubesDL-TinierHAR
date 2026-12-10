# Code Walkthrough — TinierHAR Training & Data Pipeline

Dokumen ini menjelaskan alur lengkap dari data sensor mentah hingga evaluasi **Macro-F1** pada reimplementasi paper **TinierHAR** (*Bian et al., ISWC '25*), beserta daftar pertanyaan persiapan tanya jawab (tanggung jawab **Anggota 3 — Training & PAMAP2**).

---

## 1. Alur End-to-End (Data Mentah -> Macro-F1)

1. **Konfigurasi Berlapis (`load_config` di `src/train.py`)**:
   - `configs/default.yaml` memuat hyperparameter standar paper: `seed_list: [1, 2, 3, 4, 5]`, `epochs: 150`, `learning_rate: 0.001`, `optimizer: adamw`, `ReduceLROnPlateau (factor=0.1, patience=7)`, `EarlyStopping (patience=15)` pada `val_loss`, serta arsitektur default `M = 4` blok residual separable conv dan `N = 16` hidden size BiGRU.
   - `configs/<dataset>.yaml` (misal `configs/pamap2.yaml`) menimpa parameter spesifik dataset menggunakan `deep_merge`.

2. **Preprocessing Dataset (`src/data/pamap2.py`)**:
   - **Interpolasi NaN (`interpolate_nan`)**: nilai `NaN` pada rekaman sensor PAMAP2 diisi secara linear sepanjang sumbu waktu (`limit_direction="both"`), dengan fallback `0.0` bila seluruh kolom kosong.
   - **Downsampling (`downsample_100_to_33`)**: sinyal 100 Hz diambil tiap 3 sampel (`[::3]`) menjadi ~33 Hz sesuai Tabel 1 paper.
   - **Sliding Window (`create_sliding_windows`)**: jendela 4 detik (`132` sampel) dengan overlap 50% / 2 detik (`step_size = 66`). Label tiap window ditentukan dari **modus** label sampel di dalamnya. Window dengan modus aktivitas transien (`0`) atau di luar 12 kelas utama dibuang (*pembuangan window null*), lalu dipetakan ke `0..11`.
   - **Split LOSO & Validasi 10% (`build_loso_fold_loaders`)**: 1 subjek menjadi `test`, 8 subjek sisanya digabung lalu dibagi `90% train` / `10% val` secara stratified.
   - **Normalisasi Train-Only (`normalize_splits`)**: `mean` dan `std` per kanal dihitung **hanya dari `x_train`**, lalu diterapkan ke `x_train`, `x_val`, dan `x_test` agar tidak terjadi *data leakage* dari test set.
   - **Bentuk Tensor**: tiap sampel dikembalikan sebagai `(1, T, C)` sehingga batch berbentuk `(B, 1, T, C)` sesuai input `Conv2d` pada Figure 1 paper.

3. **Training Loop per Fold (`train_fold` di `src/train.py`)**:
   - **Optimizer**: `AdamW(lr=1e-3, weight_decay=1e-4)` — memisahkan *weight decay* dari pembaruan gradien adaptif Adam.
   - **Loss**: `CrossEntropyLoss(label_smoothing=...)` hanya pada `train_criterion`; evaluasi `val` dan `test` tetap menggunakan `CrossEntropyLoss()` standar agar `val_loss` terukur murni.
   - **Scheduler**: `ReduceLROnPlateau(mode="min", factor=0.1, patience=7)` menurunkan LR 10x jika `val_loss` stagnan selama 7 epoch. (Mendukung juga `CosineAnnealingLR` untuk eksperimen Fase 4).
   - **Early Stopping & Best Checkpoint**: `EarlyStopping(patience=15)` memantau `val_loss`. Setiap ada perbaikan `val_loss`, bobot model disimpan ke `checkpoints/seed_<S>_fold_<F>.pt`. Saat berhenti, bobot terbaik dimuat ulang sebelum evaluasi `test_loader`.

4. **Agregasi Metrik & Resume Atomik (`run_experiment` di `src/train.py`)**:
   - Setiap `(seed, fold)` yang selesai langsung dicatat ke `state.json` menggunakan `atomic_write_json` (menulis ke file sementara lalu `os.replace`, sehingga aman bila sesi Colab terputus di tengah jalan).
   - Rata-rata `test_macro_f1` dan `test_accuracy` dihitung per seed (rata-rata lintas fold), lalu diagregasi menjadi `mean ± std` lintas 5 seed dan disimpan ke `summary.json`.

---

## 2. Daftar Pertanyaan Dosen & Jawaban Ringkas (Tanya Jawab)

1. **Mengapa memakai `AdamW` dibanding `Adam` biasa?**

   `AdamW` menerapkan *decoupled weight decay* langsung pada bobot, bukan mencampurnya ke dalam momen gradien adaptif, sehingga regularisasi lebih stabil dan sesuai dengan setup Section 4 paper.
2. **Mengapa `EarlyStopping` dan `ReduceLROnPlateau` memantau `val_loss`, bukan `val_accuracy` atau `train_loss`?**

   `val_loss` lebih sensitif dan kontinu terhadap kalibrasi probabilitas serta *overfitting* dibanding akurasi diskrit; memantau `train_loss` tidak akan mendeteksi *overfitting*.
3. **Bagaimana cara mencegah *data leakage* saat normalisasi dan kenapa validasi 10% sedikit bocor?**

   Statistik Z-score (`mean`, `std`) dihitung murni dari `x_train`. Validasi 10% diambil secara acak dari pool subjek training yang sudah di-*window* dengan overlap 50%, sehingga dua window berdekatan dari subjek yang sama bisa terpisah ke `train` dan `val` — namun `test` tetap 100% terisolasi pada subjek berbeda (LOSO).
4. **Bagaimana mekanisme *resume* bekerja agar file JSON tidak korup jika Colab mati mendadak?**

   `atomic_write_json` menulis payload ke file sementara (`tempfile.mkstemp`) di direktori yang sama, melakukan `flush()` + `os.fsync()`, lalu memanggil `os.replace()` yang bersifat atomik di level OS.
5. **Mengapa PAMAP2 di-downsample dari 100 Hz ke 33 Hz dan bagaimana penanganan `NaN`?**

   Agar konsisten dengan Tabel 1 paper (`Freq = 33 Hz`, `SW = 4s -> 132 sampel`). Nilai `NaN` (sering muncul pada sensor detak jantung/IMU yang drop sesaat) diinterpolasi linear per kanal sepanjang waktu sebelum downsampling dan windowing.
6. **Mengapa `label_smoothing` hanya dipasang di loss training dan tidak di evaluasi?**

   Label smoothing adalah regularizer untuk mencegah model terlalu *overconfident* saat training; saat validasi/testing, `val_loss` harus dihitung dengan `CrossEntropyLoss` standar agar perbandingan antar eksperimen adil.
