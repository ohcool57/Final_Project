"""
Transformer encoder denoiser for masked discrete diffusion.

The model takes a partially-masked sequence of token IDs and a diffusion
timestep t, and outputs per-position logits over the vocabulary. These
logits are interpreted as the model's prediction of the original (unmasked)
token at every position.

Architecture:
    - Token embedding:      nn.Embedding(vocab_size, d_model)
    - Positional embedding: nn.Embedding(max_len, d_model)  [learned]
    - Time embedding:       sinusoidal, projected to d_model, added to input
    - Transformer encoder:  nn.TransformerEncoder, 4 layers, 256 dim, 8 heads
    - Output head:          nn.Linear(d_model, vocab_size)

Key design points:
    - Bidirectional attention (no causal mask) -- the model sees the whole
      partially-masked sequence at once.
    - PAD tokens (ID 0) are excluded from attention via src_key_padding_mask.
    - Time conditioning is additive: time embedding added to the sum of token
      and positional embeddings before the transformer layers.
    - ~7M parameters total.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ---- Time embedding --------------------------------------------------------

def sinusoidal_time_embedding(t: torch.Tensor, d_model: int) -> torch.Tensor:
    """Map continuous time t to a sinusoidal embedding vector.

    Identical to the positional encoding formula in DDPM / "Attention is All
    You Need", applied to the scalar diffusion time rather than position.

    Args:
        t:       Diffusion time per example. Shape (B,), values in (0, 1].
        d_model: Embedding dimension. Must be even.

    Returns:
        Sinusoidal embeddings. Shape (B, d_model).

    Hints:
        - half = d_model // 2
        - freqs = torch.exp(
              -math.log(10000) * torch.arange(half, device=t.device) / half
          )                                              # shape (half,)
        - args = t.unsqueeze(-1) * freqs.unsqueeze(0)   # shape (B, half)
        - return torch.cat([args.sin(), args.cos()], dim=-1)  # (B, d_model)

    Smell test (postcondition):
        - result.shape == (t.shape[0], d_model)
        - result requires no learned parameters
    """
    half = d_model // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.unsqueeze(-1) * freqs.unsqueeze(0)
    return torch.cat([args.sin(), args.cos()], dim=-1)


# ---- Model -----------------------------------------------------------------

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

        # ---- Embeddings ----------------------------------------------------
        # TODO: define self.token_emb  (nn.Embedding mapping token IDs to vectors)
        # TODO: define self.pos_emb    (nn.Embedding mapping positions to vectors)
        # TODO: define self.time_proj  (nn.Linear projecting sinusoidal time
        #                               embedding to d_model, in case d_model
        #                               is odd or you want a learned projection)
        #
        # Note: sinusoidal_time_embedding already outputs d_model dims,
        # so time_proj can be nn.Identity() if d_model is even.
        # Using a small linear layer (d_model -> d_model) is cleaner and
        # handles any d_model. Make it: nn.Linear(d_model, d_model)

        # ---- Transformer ---------------------------------------------------
        # TODO: define self.encoder_layer  (nn.TransformerEncoderLayer)
        #   - d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward
        #   - dropout=dropout, batch_first=True, norm_first=True
        #   - norm_first=True (Pre-LN) is more stable than Post-LN for training
        #
        # TODO: define self.transformer  (nn.TransformerEncoder)
        #   - encoder_layer=self.encoder_layer, num_layers=num_layers

        # ---- Output head ---------------------------------------------------
        # TODO: define self.output_head  (nn.Linear: d_model -> vocab_size)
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

        Steps:
            1. Build position indices: torch.arange(L, device=zt.device)
               expanded to (B, L).
            2. Embed tokens:    token_emb(zt)          -> (B, L, d_model)
            3. Embed positions: pos_emb(positions)     -> (B, L, d_model)
            4. Embed time:      sinusoidal_time_embedding(t, d_model)
                                then time_proj(...)    -> (B, d_model)
               Unsqueeze to (B, 1, d_model) so it broadcasts across L.
            5. Sum all three embeddings -> (B, L, d_model)
            6. Build PAD mask: (zt == pad_id)  -> (B, L) bool tensor.
               Pass as src_key_padding_mask to self.transformer.
               True means "ignore this position".
            7. Run self.transformer(x, src_key_padding_mask=pad_mask)
            8. Run self.output_head(x) -> (B, L, vocab_size)

        Hints:
            - positions = torch.arange(L).unsqueeze(0).expand(B, L)
            - time embedding needs .unsqueeze(1) to become (B, 1, d_model)
              before adding to (B, L, d_model)
            - The three embeddings should be summed, not concatenated.

        Smell tests (postconditions):
            - result.shape == (B, L, vocab_size)
            - PAD positions in the output are well-defined (not NaN)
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

    Hints:
        - sum(p.numel() for p in model.parameters()) gives parameter count
        - Target: ~7M parameters with default config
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