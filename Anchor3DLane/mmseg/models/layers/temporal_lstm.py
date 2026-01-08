# mmseg/models/layers/temporal_lstm.py
import torch
import torch.nn as nn

class TemporalLSTM(nn.Module):
    """
    Temporal LSTM over per-frame features.

    Accepts input of shape (B, T, C, H, W) or (B, T, C) and returns the same shape
    with the last dimension C replaced by hidden_size (or same C if proj_back=True).

    Typical usage:
      - extract per-frame pooled features per anchor: (B, T, C) -> TemporalLSTM -> (B, T, C)
      - use only the last LSTM output (or all) for prediction.

    Args:
      in_channels: input feature dim (C)
      hidden_size: hidden size of LSTM
      num_layers: number of LSTM layers
      bidirectional: bool
      proj_back: whether to project LSTM hidden dim back to in_channels (so downstream heads don't change)
    """
    def __init__(self, in_channels, hidden_size=256, num_layers=1, bidirectional=False, proj_back=True, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.proj_back = proj_back
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=bidirectional
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        if proj_back:
            self.project = nn.Sequential(
                nn.Linear(out_dim, in_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.project = None

    def forward(self, x, lengths=None):
        """
        x: Tensor either (B, T, C) or (B, T, C, H, W) -- if spatial, we'll global-pool H,W
        lengths: optional list/tensor of valid lengths for variable-length sequences
        Returns: Tensor shaped like input with C dimension replaced (if proj_back True -> same C)
        """
        shape = x.shape
        if x.dim() == 5:
            # (B, T, C, H, W) -> global pool H,W
            B, T, C, H, W = x.shape
            xp = x.view(B * T, C, H, W).mean(dim=[2,3])  # (B*T, C)
            xseq = xp.view(B, T, C)                      # (B, T, C)
        elif x.dim() == 3:
            xseq = x
        else:
            raise ValueError("TemporalLSTM expects (B,T,C) or (B,T,C,H,W) tensor.")

        # Optionally pack padded sequences if lengths provided
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(xseq, lengths=lengths, batch_first=True, enforce_sorted=False)
            packed_out, _ = self.lstm(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        else:
            out, _ = self.lstm(xseq)  # out: (B, T, out_dim)

        if self.project is not None:
            out_projected = self.project(out)  # (B, T, in_channels)
            return out_projected
        return out
