"""TinierHAR (Bian et al., ISWC 2025) - reimplementasi sendiri, PyTorch.

Input  : (B, 1, T, C)  -> 1 "gambar" berukuran T (waktu) x C (kanal sensor)
Output : (B, n_classes) -> logit

Alur (Paper Sec. 3 + Figure 1):
  Residual Separable Conv x (2 + M)  ->  reshape  ->  BiGRU(N)  ->  attention aggregation  ->  linear
"""
import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """Paper Sec. 3: depthwise conv (kernel temporal, per-filter) + pointwise 1x1 conv.

    Kernel (k, 1): hanya bergerak di sumbu waktu; sumbu kanal sensor (C) tidak
    di-konvolusi, sehingga bobot dibagi untuk semua kanal sensor.
    """

    def __init__(self, in_ch, out_ch, kernel_size=5):
        super().__init__()
        pad = (kernel_size - 1) // 2  # 'same' padding -> panjang waktu tetap
        self.depthwise = nn.Conv2d(in_ch, in_ch, (kernel_size, 1), padding=(pad, 0), groups=in_ch)
        self.pointwise = nn.Conv2d(in_ch, out_ch, (1, 1))

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class ResidualSepConvBlock(nn.Module):
    """Paper Sec. 3: DSConv -> BN -> ReLU (-> MaxPool(2,1)), ditambah residual shortcut.

    Shortcut: 1x1 conv + BN jika jumlah kanal beda, selain itu identity.
    Jika ada max-pool, shortcut juga di-pool agar ukurannya sama.
    """

    def __init__(self, in_ch, out_ch, kernel_size=5, pool=False, shortcut=True):
        super().__init__()
        main = [DepthwiseSeparableConv(in_ch, out_ch, kernel_size), nn.BatchNorm2d(out_ch), nn.ReLU()]
        if pool:
            main.append(nn.MaxPool2d((2, 1)))  # Paper: 2 blok pertama mengecilkan waktu T -> T/2 -> T/4
        self.main = nn.Sequential(*main)

        self.shortcut = None
        if shortcut:
            sc = []
            if in_ch != out_ch:
                sc += [nn.Conv2d(in_ch, out_ch, (1, 1)), nn.BatchNorm2d(out_ch)]
            if pool:
                sc.append(nn.MaxPool2d((2, 1)))
            self.shortcut = nn.Sequential(*sc)  # Sequential kosong = identity

    def forward(self, x):
        out = self.main(x)
        return out + self.shortcut(x) if self.shortcut is not None else out


class BiGRU(nn.Module):
    """Paper Sec. 3: GRU dua arah. Input (B, T, F) -> output (B, T, 2*hidden)."""

    def __init__(self, in_dim, hidden):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.gru(x)[0]


class AttentionAggregation(nn.Module):
    """Paper Sec. 3: satu Linear -> softmax di sumbu waktu -> jumlah berbobot.

    Params = 2*hidden + 1 (= 33 untuk hidden 16, sesuai Figure 1).
    """

    def __init__(self, dim):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x):  # x: (B, T, dim)
        w = torch.softmax(self.score(x), dim=1)  # (B, T, 1), jumlah = 1 di sumbu T
        return (w * x).sum(dim=1)  # (B, dim)


class MeanAggregation(nn.Module):
    """Pooling statis (rata-rata waktu). Hanya untuk ablation 'tanpa attention aggregation' (Sec. 5.1)."""

    def forward(self, x):  # (B, T, dim) -> (B, dim)
        return x.mean(dim=1)


class TinierHAR(nn.Module):
    """Hyperparameter final paper (Sec. 5.2): M=4 blok conv tambahan, N=16 unit GRU.

    Argumen:
      n_channels : jumlah kanal sensor C
      n_classes  : jumlah kelas
      n_filters  : filter blok pertama (4 di Figure 1; blok lain 2x = 8)
      n_blocks   : M, jumlah blok residual tanpa pooling (4)
      gru_hidden : N, hidden size GRU (16)
      dropout    : 0.3 (configs/model.yaml resmi; tidak disebut di paper)

    Flag ablation (Paper Sec. 5.1 / Fig. 3), default = model lengkap:
      use_conv    : False -> tanpa blok konvolusi (input langsung ke GRU)
      shortcut    : False -> tanpa residual shortcut
      use_gru     : False -> tanpa BiGRU (fitur konv langsung ke agregasi)
      aggregation : "attention" (default) atau "mean" (tanpa attention aggregation)
    """

    def __init__(self, n_channels, n_classes, n_filters=4, n_blocks=4, gru_hidden=16,
                 dropout=0.3, kernel_size=5, use_conv=True, shortcut=True, use_gru=True,
                 aggregation="attention"):
        super().__init__()
        f = n_filters
        if use_conv:
            blocks = [
                ResidualSepConvBlock(1, f, kernel_size, pool=True, shortcut=shortcut),       # Fig. 1: (1 -> 4), pool
                ResidualSepConvBlock(f, 2 * f, kernel_size, pool=True, shortcut=shortcut),   # Fig. 1: (4 -> 8), pool
            ]
            blocks += [ResidualSepConvBlock(2 * f, 2 * f, kernel_size, shortcut=shortcut)
                       for _ in range(n_blocks)]                                              # 4x (8 -> 8)
            self.conv = nn.Sequential(*blocks)
            feat_dim = 2 * f * n_channels   # fitur per langkah waktu = 8 * C
        else:
            self.conv = nn.Identity()
            feat_dim = n_channels           # (B,1,T,C): langsung pakai C kanal mentah

        self.dropout = nn.Dropout(dropout)
        if use_gru:
            self.gru = BiGRU(feat_dim, gru_hidden)
            out_dim = 2 * gru_hidden
        else:
            self.gru = nn.Identity()
            out_dim = feat_dim
        self.aggregate = AttentionAggregation(out_dim) if aggregation == "attention" else MeanAggregation()
        self.classifier = nn.Linear(out_dim, n_classes)

    def forward(self, x):
        x = self.conv(x)                                 # (B, 8, T/4, C)
        B, F, T, C = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, F * C)   # Figure 1 "Reshape": (B, T/4, 8C)
        x = self.gru(self.dropout(x))                    # (B, T/4, 32)
        return self.classifier(self.aggregate(x))        # (B, n_classes)
