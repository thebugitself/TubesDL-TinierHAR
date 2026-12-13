from .tinierhar import TinierHAR
from .tinyhar import TinyHAR
from .deepconvlstm import DeepConvLSTM

MODELS = {
    "tinierhar": TinierHAR,
    "tinyhar": TinyHAR,
    "deepconvlstm": DeepConvLSTM,
}

def build_model(n_channels, n_classes, model_cfg):
    cfg = dict(model_cfg)
    model_type = cfg.pop("type", "tinierhar").lower()
    if model_type not in MODELS:
        raise KeyError(f"Model '{model_type}' tidak dikenal. Tersedia: {list(MODELS)}")
    return MODELS[model_type](n_channels, n_classes, **cfg)