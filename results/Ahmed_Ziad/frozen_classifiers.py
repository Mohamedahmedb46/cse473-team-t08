
import torch
import torch.nn as nn


class LinearProbe(nn.Module):

    def __init__(
        self,
        input_dim=256,
        num_classes=10
    ):

        super().__init__()

        self.fc = nn.Linear(
            input_dim,
            num_classes
        )

    def forward(self, x):

        return self.fc(x)


class MLPClassifier(nn.Module):

    def __init__(
        self,
        input_dim=256,
        hidden_dim=128,
        num_classes=10,
        dropout=0.0
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_dim,
                hidden_dim
            ),

            nn.ReLU(),

            nn.Dropout(dropout),

            nn.Linear(
                hidden_dim,
                num_classes
            )
        )

    def forward(self, x):

        return self.network(x)


def build_head(
    kind,
    hidden_dim=128,
    dropout=0.0
):

    if kind == "linear":

        return LinearProbe()

    elif kind == "mlp":

        return MLPClassifier(
            hidden_dim=hidden_dim,
            dropout=dropout
        )

    else:

        raise ValueError(
            f"Unknown classifier: {kind}"
        )
