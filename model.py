from __future__ import annotations
import math
import torch
import torch.nn as nn

def sinusoidal_time_embedding(t: torch.Tensor, d_model: int) -> torch.Tensor:
    """Map continuous time t to a sinusoidal embedding vector.

    Args:
        t:       Diffusion time per example. Shape (B,), values in (0, 1].
        d_model: Embedding dimension. Must be even.

    Returns:
        Sinusoidal embeddings. Shape (B, d_model).
    """
    half = d_model // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([args.sin(), args.cos()], dim=-1)

class DenoisingTransformer(nn.Module):
    """BERT-style encoder denoiser for masked discrete diffusion.

    Args:
        vocab_size: Total vocabulary size including PAD and MASK tokens.
        max_len:    Maximum sequence length (same as in data.py).
        d_model:    Transformer hidden dimension. Default 256.
        nhead:      Number of attention heads. Default 8.
        num_layers: Number of transformer encoder layers. Default 4.
        dim_feedforward: FFN hidden dimension. Default 1024.
        dropout:    Dropout probability. Default 0.1.
        pad_id:     Token ID for [PAD]. Default 0.
    """

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        pad_id: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.time_proj = nn.Linear(d_model, d_model)

        self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                                        dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer=self.encoder_layer, num_layers=num_layers)

        self.output_head = nn.Linear(d_model, vocab_size)

    def forward(self, zt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Run the denoiser forward pass.

        Args:
            zt: Corrupted token IDs. Shape (B, L), dtype torch.long.
            t:  Diffusion time per example. Shape (B,), values in (0, 1].

        Returns:
            Logits over vocabulary at every position.
            Shape (B, L, vocab_size).
        """
        B, L = zt.shape
        positions = torch.arange(L, device = zt.device, dtype=torch.long).unsqueeze(0).expand(B,L)
        emb_tokens = self.token_emb(zt)
        emb_positions = self.pos_emb(positions)
        emb_time = self.time_proj(
            sinusoidal_time_embedding(t, d_model=self.d_model)
        ).unsqueeze(1)
        sum_emb = emb_tokens + emb_positions + emb_time
        pad_mask = (zt == self.pad_id)
        x = self.transformer(sum_emb, src_key_padding_mask=pad_mask)
        return self.output_head(x)

def build_model(
    vocab_size: int,
    max_len: int,
    d_model: int = 256,
    nhead: int = 8,
    num_layers: int = 4,
    dim_feedforward: int = 1024,
    dropout: float = 0.1,
    pad_id: int = 0,
) -> DenoisingTransformer:
    """Convenience constructor. Returns an initialized DenoisingTransformer.

    Also prints the total parameter count.

    Args: (same as DenoisingTransformer.__init__)

    Returns:
        DenoisingTransformer instance.
    """
    model = DenoisingTransformer(
        vocab_size=vocab_size,
        max_len=max_len,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
        pad_id=pad_id
    )
    print(sum(p.numel() for p in model.parameters()))
    return model