import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, filter_width, in_filters, nb_filters, dilation=1, batch_norm=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_filters, nb_filters, (filter_width, 1), dilation=(dilation, 1))
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(nb_filters, nb_filters, (filter_width, 1), dilation=(dilation, 1), stride=(2, 1))
        self.batch_norm = batch_norm
        if batch_norm:
            self.norm1 = nn.BatchNorm2d(nb_filters)
            self.norm2 = nn.BatchNorm2d(nb_filters)

    def forward(self, x):
        out = self.relu(self.conv1(x))
        if self.batch_norm:
            out = self.norm1(out)
        out = self.relu(self.conv2(out))
        if self.batch_norm:
            out = self.norm2(out)
        return out


class DeepConvLSTM(nn.Module):
    """Input: (B, 1, T, C) -> Output: (B, n_classes)."""

    def __init__(
        self,
        n_channels,
        n_classes,
        nb_conv_blocks=2,
        nb_filters=64,
        dilation=1,
        batch_norm=False,
        filter_width=5,
        nb_layers_lstm=1,
        drop_prob=0.5,
        nb_units_lstm=128,
    ):
        super().__init__()
        self.nb_channels = n_channels
        self.nb_filters = nb_filters

        self.conv_blocks = nn.ModuleList([
            ConvBlock(filter_width, 1 if i == 0 else nb_filters, nb_filters, dilation, batch_norm)
            for i in range(nb_conv_blocks)
        ])
        self.dropout = nn.Dropout(drop_prob)
        self.lstm_layers = nn.ModuleList([
            nn.LSTM(n_channels * nb_filters if i == 0 else nb_units_lstm, nb_units_lstm, batch_first=True)
            for i in range(nb_layers_lstm)
        ])
        self.fc = nn.Linear(nb_units_lstm, n_classes)

    def forward(self, x):
        for block in self.conv_blocks:
            x = block(x)
        B, F, T, C = x.shape
        x = x.permute(0, 2, 1, 3).reshape(B, T, F * C)
        x = self.dropout(x)
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
        return self.fc(x[:, -1, :])