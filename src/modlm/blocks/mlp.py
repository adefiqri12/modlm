from abc import ABC, abstractmethod

import torch.nn as nn
import torch.nn.functional as F


class BaseMLP(nn.Module, ABC):
    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        assert n_embd > 0, "n_embd must be positive"
        self.n_embd = n_embd
        self.dropout = dropout

    @abstractmethod
    def forward(self, x):
        raise NotImplementedError


class MLP(BaseMLP):
    def __init__(self, n_embd, dropout=0.1):
        super().__init__(n_embd, dropout)
        self.c_fc = nn.Linear(n_embd, 4 * n_embd)
        self.c_proj = nn.Linear(4 * n_embd, n_embd)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x):
        x = F.gelu(self.c_fc(x))
        return self.dropout_layer(self.c_proj(x))


class SwiGLUMLP(BaseMLP):
    def __init__(self, n_embd, dropout=0.1, hidden_mult=8 / 3, multiple_of=64):
        super().__init__(n_embd, dropout)
        assert hidden_mult > 0, "hidden_mult must be positive"
        assert multiple_of > 0, "multiple_of must be positive"
        
        hidden_dim = int(hidden_mult * n_embd)
        assert hidden_dim > 0, "hidden_dim must be positive"

        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.c_fc = nn.Linear(n_embd, hidden_dim, bias=False)
        self.c_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout_layer(self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x)))