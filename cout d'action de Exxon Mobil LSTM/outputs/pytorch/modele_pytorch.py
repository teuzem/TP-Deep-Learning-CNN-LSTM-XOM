"""Architecture LSTM XOM PyTorch (variante simple), livrée avec les poids."""
import torch.nn as nn


class LSTMMultiSorties(nn.Module):
    def __init__(self, entrees=18, cache=64, sorties=20, dropout=0.10):
        super().__init__()
        self.lstm = nn.LSTM(input_size=entrees, hidden_size=cache, batch_first=True)
        self.dropout_1 = nn.Dropout(dropout)
        self.dense = nn.Linear(cache, 64)
        self.relu = nn.ReLU()
        self.dropout_2 = nn.Dropout(dropout / 2)
        self.tete = nn.Linear(64, sorties)

    def forward(self, x):
        etats, _ = self.lstm(x)
        h = self.dropout_1(etats[:, -1, :])
        h = self.dropout_2(self.relu(self.dense(h)))
        return self.tete(h)
