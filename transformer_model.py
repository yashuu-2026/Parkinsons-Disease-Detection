import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        position = torch.arange(max_len).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class ParkinsonTransformer(nn.Module):
    def __init__(self, input_dim=14, d_model=64,
                 nhead=4, num_layers=2, dropout=0.3):
        super().__init__()

        self.input_norm = nn.LayerNorm(input_dim)
        # Local temporal conv downsamples 3x (~48 ms per token) before self-attention
        self.conv_subsample = nn.Sequential(
            nn.Conv1d(input_dim, d_model, kernel_size=5, stride=3, padding=2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.post_conv_norm = nn.LayerNorm(d_model)
        self.positional_encoding = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2)
        )

    def forward(self, x, padding_mask=None):
        x = self.input_norm(x)
        # Conv1d expects (batch, channels, seq_len)
        x = self.conv_subsample(x.transpose(1, 2)).transpose(1, 2)
        x = self.post_conv_norm(x)
        x = self.positional_encoding(x)

        if padding_mask is not None:
            padding_mask = padding_mask[:, ::3]
            if padding_mask.size(1) != x.size(1):
                padding_mask = padding_mask[:, :x.size(1)]

        x = self.transformer(x, src_key_padding_mask=padding_mask)

        if padding_mask is not None:
            valid_mask = (~padding_mask).unsqueeze(-1).type_as(x)
            summed = (x * valid_mask).sum(dim=1)
            counts = valid_mask.sum(dim=1).clamp(min=1.0)
            x = summed / counts
        else:
            x = x.mean(dim=1)

        return self.classifier(x)
