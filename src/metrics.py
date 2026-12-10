"""Metrik: macro F1, accuracy, jumlah parameter, MACs."""
import torch
from sklearn.metrics import accuracy_score, f1_score


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_macs(model, window_len, n_channels):
    """MACs satu window, pakai ptflops (sama dengan train.py resmi)."""
    from ptflops import get_model_complexity_info
    was_training = model.training
    model.eval()
    macs, _ = get_model_complexity_info(model, (1, window_len, n_channels), as_strings=False,
                                        print_per_layer_stat=False, verbose=False)
    model.train(was_training)
    return int(macs)
