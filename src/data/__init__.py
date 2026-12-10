from . import dsads, mhealth, pamap2, recgym, uci
from .base import HARData

DATASETS = {m.NAME: m for m in (mhealth, uci, pamap2, dsads, recgym)}


def load_dataset(name, data_root="data"):
    """Baca dataset mentah -> HARData (window, label, fold siap pakai)."""
    m = DATASETS[name]
    rec = m.load(f"{data_root}/{name}")
    return HARData(rec, m.FOLDS, window=int(m.WINDOW_SECONDS * m.FREQ))
