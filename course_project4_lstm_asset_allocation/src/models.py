"""PyTorch LSTM architecture and baseline models for multi-asset return prediction."""
import torch
import torch.nn as nn
import numpy as np

class MultiAssetLSTM(nn.Module):
    """Deep Multi-Asset LSTM Return Predictor.
    
    Encodes temporal dynamics over seq_len trading days and outputs
    predicted 21-day forward returns for the 7 investable assets.
    """
    def __init__(
        self,
        input_dim: int = 71,
        hidden_dim: int = 64,
        num_layers: int = 2,
        output_dim: int = 7,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        self.input_norm = nn.LayerNorm(input_dim)
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
        # Non-linear regression head with residual connection & GELU activation
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Parameters
        ----------
        x : torch.Tensor
            Shape: (batch_size, seq_len, input_dim)
            
        Returns
        -------
        torch.Tensor
            Predicted 21-day returns, shape: (batch_size, output_dim)
        """
        x_norm = self.input_norm(x)
        lstm_out, _ = self.lstm(x_norm)  # (B, L, H)
        # Take the final hidden state at the last timestep
        last_step = self.layer_norm(lstm_out[:, -1, :])  # (B, H)
        preds = self.head(last_step)  # (B, output_dim)
        return preds

class ZeroReturnBaseline:
    """Baseline predicting zero return for all assets."""
    def __init__(self, output_dim: int = 7):
        self.output_dim = output_dim
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        # X: (N, L, F)
        N = X.shape[0]
        return np.zeros((N, self.output_dim), dtype=np.float32)

class HistoricalMeanBaseline:
    """Baseline predicting historical mean return for each asset."""
    def __init__(self):
        self.means = None
        
    def fit(self, y_train: np.ndarray):
        self.means = np.mean(y_train, axis=0) # shape (7,)
        return self
        
    def predict(self, X: np.ndarray) -> np.ndarray:
        N = X.shape[0]
        return np.tile(self.means, (N, 1)).astype(np.float32)
