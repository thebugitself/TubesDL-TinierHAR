# Peta Paper -> Kode

Paper: *TinierHAR* (Bian et al., ISWC 2025), `docs/paper.pdf`. Nomor baris merujuk ke commit ini.

## Arsitektur (Sec. 3, Figure 1)

| Bagian paper | Isi | File : baris |
|---|---|---|
| Sec. 3 "Residual Separable CNN" - depthwise + pointwise | depthwise `(5,1)` per filter, lalu 1x1 conv | `src/models/tinierhar.py:13` `DepthwiseSeparableConv` |
| Sec. 3 - blok: DSConv -> BN -> ReLU (-> MaxPool 2x1) + residual shortcut | shortcut = 1x1 conv + BN jika kanal beda, selain itu identity; di-pool juga jika blok ber-pool | `src/models/tinierhar.py:30` `ResidualSepConvBlock` |
| Fig. 1 "Residual Separable Conv2D (1,4,(5,1)) ... Params=38" | blok 1: 1->4, pool | `tinierhar.py` `TinierHAR.__init__` (`blocks = [...]`) |
| Fig. 1 "(4,8,(5,1)) ... Params=136" | blok 2: 4->8, pool | idem |
| Fig. 1 "4x Residual Separable Conv2D (8,8,(5,1)) ... 4x136" | M=4 blok 8->8 tanpa pool | idem (`n_blocks`) |
| Fig. 1 "Reshape (Batch, T/4, -1)" | `(B,8,T/4,C) -> (B,T/4,8C)` | `TinierHAR.forward` |
| Sec. 3 "BiGRU", Fig. 1 "GRU (Hidden=16, Bidirectional)" Params `2x3x(8C·16+16·16+2x16)` | GRU dua arah, N=16 | `tinierhar.py:58` `BiGRU` |
| Sec. 3 "Attention-Based Temporal Aggregation" (Linear + Softmax + jumlah berbobot), Fig. 1 Params=33 | skor per langkah waktu, softmax di sumbu waktu | `tinierhar.py:69` `AttentionAggregation` |
| Fig. 1 "Classifier Params = 33 x N_class" | Linear(32, K) | `TinierHAR.classifier` |
| Sec. 5.2 "M=4, N=16" | `n_blocks=4`, `gru_hidden=16` | `configs/default.yaml: model` |
| Dropout 0.3 (tidak di paper, ada di kode resmi) | sebelum GRU | `configs/default.yaml`, `TinierHAR.forward` |

## Data & setup eksperimen (Sec. 4, Table 1)

| Bagian paper | File : fungsi |
|---|---|
| Window 4 detik, overlap 2 detik (50%) | `src/data/base.py:26` `sliding_window_starts` (step = window//2); panjang window = `WINDOW_SECONDS*FREQ` di `src/data/<ds>.py` |
| Table 1 (frekuensi, kanal, kelas) | `src/data/<ds>.py` (`FREQ`, `LABELS`, kolom) ; cek `configs/` |
| Leave-one-subject-out / subjek dikelompokkan | `FOLDS` di `src/data/<ds>.py`; `HARData.get_fold` (`base.py:70`) |
| (tidak di paper) normalisasi standardisasi dari data train | `HARData.get_fold` |
| (tidak di paper) label window = modus | `HARData.__init__` (`base.py:44`) |
| Parser mentah -> array + id subjek | `src/data/mhealth.py`, `uci.py`, `pamap2.py`, `dsads.py`, `recgym.py` (`load`) |
| Unduh dataset | `scripts/download_data.py` |

## Training (Sec. 4)

| Hyperparameter paper | Nilai | File : baris |
|---|---|---|
| Optimizer AdamW, lr 1e-3 | | `src/train.py:79`; `configs/default.yaml: train` |
| ReduceLROnPlateau factor 0.1, patience 7 | | `src/train.py:83` |
| CrossEntropy | | `src/train.py:84` |
| Maks 150 epoch | | `configs/default.yaml: train.epochs` |
| Early stopping patience 15 | pada val loss | `src/train.py:117` |
| 5 seed (1-5), rata-rata | `--seeds 1 2 3 4 5`; seed di-set per fold | `src/train.py:43` `set_seed`, `main` |
| Metrik macro F1, accuracy | | `src/metrics.py:6`, `:10` |
| Params, MACs | `count_params`, `count_macs` (ptflops) | `src/metrics.py:14`, `:18` |
| Tabel Fig. 2 (angka paper) | disimpan di `configs/<ds>.yaml: paper` | `src/analysis.py` `summary_table` |

## Ablation (Sec. 5.1, Fig. 3) dan scalability (Sec. 5.2, Fig. 6)

| Bagian paper | Cara menjalankan | Implementasi |
|---|---|---|
| Hapus blok konvolusi | `--config configs/experiments/abl_no_conv.yaml` | `TinierHAR(use_conv=False)` |
| Hapus shortcut | `abl_no_shortcut.yaml` | `shortcut=False` -> `ResidualSepConvBlock` |
| Hapus GRU | `abl_no_gru.yaml` | `use_gru=False` |
| Hapus aggregation (diganti rata-rata waktu) | `abl_no_attention.yaml` | `aggregation="mean"` -> `MeanAggregation` |
| Fig. 6 (M_N lebih besar) -> E1 | `e1_m8n32.yaml`, `e1_m8n32_f8.yaml` | `n_blocks`, `gru_hidden`, `n_filters` |

## Eksperimen tambahan kita (di luar paper, Fase 4)

| Eksperimen | Config | Kode |
|---|---|---|
| E2 augmentasi (jitter, scaling, magnitude warp) | `e2_augment.yaml` | `src/augment.py`, dipanggil di `src/train.py` (`augment(...)`) |
| E3a label smoothing 0.1 (loss training saja) | `e3_label_smoothing.yaml` | `src/train.py` (`train_criterion`) |
| E3b cosine LR | `e3_cosine.yaml` | `src/train.py` (`scheduler == "cosine"`) |
