import torch
import torch.nn as nn


class TemporalDeepLOB(nn.Module):

    def __init__(self, feature_dim=40):

        super().__init__()

        self.input_layer = nn.Linear(feature_dim,128)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=8,
            dim_feedforward=256,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )

        self.output_layer = nn.Linear(128,3)

    def forward(self,x):

        x = self.input_layer(x)

        x = self.transformer(x)

        x = x[:,-1]

        return self.output_layer(x)
