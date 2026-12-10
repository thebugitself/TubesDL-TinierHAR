"""Augmentasi data untuk training (Fase 4, eksperimen E2). Hanya dipakai pada batch training.

Input x: (B, 1, T, C) sudah distandardisasi (mean 0, std 1 per kanal), jadi sigma di bawah relatif ke std sinyal.
Semua fungsi memakai RNG global torch (sudah di-seed per fold) -> hasil bisa direproduksi.
Referensi teknik: Um et al. 2017 (jitter, scaling, magnitude warping) untuk data wearable.
"""
import torch
import torch.nn.functional as F


def jitter(x, sigma):
    """Tambah noise Gaussian i.i.d. di setiap titik."""
    return x + sigma * torch.randn_like(x)


def scaling(x, sigma):
    """Kalikan seluruh window dengan faktor acak ~ N(1, sigma), satu faktor per (sampel, kanal)."""
    factor = 1 + sigma * torch.randn(x.shape[0], 1, 1, x.shape[3], device=x.device)
    return x * factor


def magnitude_warp(x, sigma, knots=4):
    """Kalikan sinyal dengan kurva mulus acak: titik kontrol ~ N(1, sigma), diinterpolasi linear sepanjang waktu."""
    B, _, T, C = x.shape
    ctrl = 1 + sigma * torch.randn(B, C, knots + 2, device=x.device)        # (B, C, K+2)
    curve = F.interpolate(ctrl, size=T, mode="linear", align_corners=True)  # (B, C, T)
    return x * curve.permute(0, 2, 1).unsqueeze(1)                          # (B, 1, T, C)


class Augmenter:
    """Menerapkan augmentasi sesuai blok `augment:` di config. Tiap sampel diaugmentasi dengan peluang `p`.

    Contoh config:  augment: {p: 0.5, jitter: 0.05, scaling: 0.1, magnitude_warp: 0.2}
    Nilai 0 / tidak ada = teknik itu mati.
    """

    def __init__(self, cfg):
        self.cfg = cfg or {}
        self.p = self.cfg.get("p", 0.5)
        self.enabled = any(self.cfg.get(k, 0) for k in ("jitter", "scaling", "magnitude_warp"))

    def __call__(self, x):
        if not self.enabled:
            return x
        out = x
        if self.cfg.get("scaling", 0):
            out = scaling(out, self.cfg["scaling"])
        if self.cfg.get("magnitude_warp", 0):
            out = magnitude_warp(out, self.cfg["magnitude_warp"], self.cfg.get("knots", 4))
        if self.cfg.get("jitter", 0):
            out = jitter(out, self.cfg["jitter"])
        keep = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < self.p  # sampel mana yang diaugmentasi
        return torch.where(keep, out, x)
