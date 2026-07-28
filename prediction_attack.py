"""
Prediction Attack using LSTM and Transformer (§6.2.3)

Eve trains deep learning models on accumulated CSI observations
to predict future effective channel states.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import config as cfg


def prepare_sequences(csi_history: np.ndarray,
                       lookback: int = 20,
                       horizon: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert CSI time series to supervised learning format.

    Args:
        csi_history: Shape (T, ...) — T probing rounds of CSI data
        lookback: Number of past rounds to use
        horizon: How many rounds ahead to predict

    Returns:
        X of shape (samples, lookback, ...), y of shape (samples, ...)
    """
    T = csi_history.shape[0]
    X, y = [], []
    for t in range(lookback, T - horizon):
        X.append(csi_history[t - lookback:t])
        y.append(csi_history[t + horizon - 1])
    return np.array(X), np.array(y)


class LSTMPredictor(nn.Module):
    """LSTM-based channel predictor."""
    def __init__(self, input_dim: int, hidden_dim: int = cfg.LSTM_HIDDEN,
                 num_layers: int = cfg.LSTM_LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class TransformerPredictor(nn.Module):
    """Transformer-based channel predictor."""
    def __init__(self, input_dim: int, d_model: int = 64,
                 nhead: int = cfg.TRANSFORMER_HEADS,
                 num_layers: int = cfg.TRANSFORMER_LAYERS):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.fc = nn.Linear(d_model, input_dim)

    def forward(self, x):
        x = self.input_proj(x)
        out = self.transformer(x)
        return self.fc(out[:, -1, :])


def train_predictor(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray,
                    X_test: np.ndarray, y_test: np.ndarray,
                    epochs: int = 50, batch_size: int = 64,
                    lr: float = 1e-3) -> dict:
    """
    Train a predictor and return MSE history.

    Returns dict with 'train_mse', 'test_mse' arrays of shape (epochs,).
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    X_tr = torch.FloatTensor(X_train).to(device)
    y_tr = torch.FloatTensor(y_train).to(device)
    X_te = torch.FloatTensor(X_test).to(device)
    y_te = torch.FloatTensor(y_test).to(device)

    train_ds = TensorDataset(X_tr, y_tr)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_mse_history = []
    test_mse_history = []

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_X)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
        train_mse_history.append(np.mean(train_losses))

        model.eval()
        with torch.no_grad():
            pred_test = model(X_te)
            test_loss = criterion(pred_test, y_te).item()
        test_mse_history.append(test_loss)

    return {
        'train_mse': np.array(train_mse_history),
        'test_mse': np.array(test_mse_history),
    }
