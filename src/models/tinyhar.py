import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionInteraction(nn.Module):
    def __init__(self, n_channels):
        super().__init__()
        self.query = nn.Linear(n_channels, n_channels, bias=False)
        self.key = nn.Linear(n_channels, n_channels, bias=False)
        self.value = nn.Linear(n_channels, n_channels, bias=False)
        self.gamma = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x):
        f, g, h = self.query(x), self.key(x), self.value(x)
        beta = F.softmax(torch.bmm(f, g.permute(0, 2, 1).contiguous()), dim=1)
        o = self.gamma * torch.bmm(h.permute(0, 2, 1).contiguous(), beta) + x.permute(0, 2, 1).contiguous()
        return o.permute(0, 2, 1).contiguous()


class TemporalWeightedAggregation(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.fc_1 = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.Tanh()
        self.fc_2 = nn.Linear(hidden_dim, 1, bias=False)
        self.sm = nn.Softmax(dim=1)
        self.gamma = nn.Parameter(torch.tensor([0.0]))

    def forward(self, x):
        scores = self.fc_2(self.act(self.fc_1(x))).squeeze(2)
        weights = self.sm(scores).unsqueeze(2)
        context = torch.sum(weights * x, dim=1)
        return x[:, -1, :] + self.gamma * context


class TinyHAR(nn.Module):
    """Input: (B, 1, T, C) -> Output: (B, n_classes)."""

    def __init__(self, n_channels, n_classes, filter_num=20, nb_conv_layers=4, filter_size=5, dropout=0.1):
        super().__init__()
        ch_list = [1] + [filter_num] * nb_conv_layers
        self.layers_conv = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch_list[i], ch_list[i + 1], (filter_size, 1), stride=(2, 1) if i % 2 == 1 else (1, 1)),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(ch_list[i + 1]),
            )
            for i in range(nb_conv_layers)
        ])
        self.channel_interaction = SelfAttentionInteraction(filter_num)
        self.dropout = nn.Dropout(dropout)
        self.channel_fusion = nn.Linear(n_channels * filter_num, 2 * filter_num)
        self.activation = nn.ReLU()
        self.temporal_interaction = nn.LSTM(2 * filter_num, 2 * filter_num, batch_first=True)
        self.temporal_fusion = TemporalWeightedAggregation(2 * filter_num)
        self.prediction = nn.Linear(2 * filter_num, n_classes)

    def forward(self, x):
        for layer in self.layers_conv:
            x = layer(x)                                        # (B, F, T*, C)
        x = x.permute(0, 3, 2, 1)                               # (B, C, T*, F)
        x = torch.cat(
            [self.channel_interaction(x[:, :, t, :]).unsqueeze(3) for t in range(x.shape[2])],
            dim=-1,
        )                                                       # (B, C, F, T*)
        x = self.dropout(x)
        x = x.permute(0, 3, 1, 2).reshape(x.shape[0], x.shape[3], -1)  # (B, T*, C*F)
        x = self.activation(self.channel_fusion(x))             # (B, T*, 2F)
        x, _ = self.temporal_interaction(x)                     # (B, T*, 2F)
        x = self.temporal_fusion(x)                             # (B, 2F)
        return self.prediction(x)