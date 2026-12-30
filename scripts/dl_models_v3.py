"""Five modern Deep Learning architectures tailored for Wi-Fi CSI Occupancy Sensing (Presence v3).

Models:
  1. ModernTCN_SE_Attn   - Large-kernel ConvNeXt/ModernTCN-1D + Squeeze-and-Excitation + Masked Attention Pooling
  2. CfC_ContinuousRNN   - Closed-form Continuous-time Liquid Neural Network (CfC) with explicit irregular dt_rel
  3. TinyPatchConformer  - PatchTST + Macaron Conformer hybrid with CSI SpecAugment
  4. CSI_MAE_Classifier  - 2D Time-Subcarrier Masked Autoencoder (self-supervised pretraining + fine-tuning)
  5. DeepSVDD_VAE_OOD    - 1D-Conv Variational Autoencoder + Deep SVDD Empty-Room Hypersphere & OOD Detector
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralStem(nn.Module):
    """Shared lightweight spectral stem across 192 CSI pairs without temporal padding leakage.

    Combines:
      - GroupNorm spectral-shape convolutions (48 dims, domain/scale invariant multipath shape)
      - Un-erased physical multi-band RMS energy stream (16 dims, standardized strictly by train-split buffers)
    So neither motion energy magnitude nor multipath fading geometry is lost.
    """

    def __init__(self, in_ch: int = 4, d_model: int = 64):
        super().__init__()
        shape_dim = d_model - 16
        self.conv1 = nn.Conv2d(in_ch, 16, kernel_size=(1, 5), stride=(1, 3), padding=(0, 2), bias=False)
        self.gn1 = nn.GroupNorm(4, 16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=(1, 5), stride=(1, 4), padding=(0, 2), bias=False)
        self.gn2 = nn.GroupNorm(8, 32)
        self.proj = nn.Conv1d(160, shape_dim, kernel_size=1, bias=False)
        self.gn_out = nn.GroupNorm(8, shape_dim)

        # Train-fitted standardization buffers for the 16 physical energy bands (4 channels x 4 spectral bands)
        self.register_buffer("energy_mean", torch.zeros(1, 16, 1))
        self.register_buffer("energy_std", torch.ones(1, 16, 1))

    @staticmethod
    def raw_band_energy(x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, T, 192) -> 4 spectral bands of 48 subcarriers -> RMS energy (B, 16, T)
        b, c, t, _ = x.shape
        bands = x.reshape(b, c, t, 4, 48)
        rms = torch.sqrt(bands.pow(2).mean(dim=-1) + 1e-6)  # (B, 4, T, 4)
        return rms.permute(0, 1, 3, 2).reshape(b, c * 4, t)

    @torch.no_grad()
    def fit_energy_stats(self, x_batches: list[torch.Tensor], mask_batches: list[torch.Tensor] | None = None) -> None:
        vals = []
        for idx, xb in enumerate(x_batches):
            eb = self.raw_band_energy(xb)  # (B, 16, T)
            if mask_batches is not None:
                mb = mask_batches[idx]  # (B, T)
                for bi in range(eb.size(0)):
                    valid = eb[bi, :, mb[bi] > 0.5]  # (16, T_valid)
                    if valid.numel() > 0:
                        vals.append(valid.transpose(0, 1))
            else:
                vals.append(eb.permute(0, 2, 1).reshape(-1, 16))
        if vals:
            cat = torch.cat(vals, dim=0)
            self.energy_mean.copy_(cat.mean(dim=0).reshape(1, 16, 1))
            self.energy_std.copy_(cat.std(dim=0, unbiased=False).clamp(min=1e-3).reshape(1, 16, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 4, T, 192)
        b, _, t, _ = x.shape
        h = F.gelu(self.gn1(self.conv1(x)))  # (B, 16, T, 64)
        h = F.gelu(self.gn2(self.conv2(h)))  # (B, 32, T, 16)
        quad_avg = h.reshape(b, 32, t, 4, 4).mean(dim=-1).permute(0, 1, 3, 2).reshape(b, 128, t)
        spec_max = h.max(dim=-1).values  # (B, 32, T)
        shape_feat = F.gelu(self.gn_out(self.proj(torch.cat([quad_avg, spec_max], dim=1))))  # (B, d_model-16, T)

        e_norm = (self.raw_band_energy(x) - self.energy_mean) / self.energy_std  # (B, 16, T)
        return torch.cat([shape_feat, e_norm], dim=1)  # (B, d_model, T)


def masked_moments_and_attn(
    h: torch.Tensor, mask: torch.Tensor, attn_proj: nn.Module
) -> torch.Tensor:
    """Compute [masked_attention_pool, masked_temporal_std] from h: (B, D, T), mask: (B, T)."""
    m = mask.unsqueeze(1)  # (B, 1, T)
    denom = m.sum(dim=-1).clamp(min=1.0)  # (B, 1)
    h_masked = h * m

    scores = attn_proj(h.transpose(1, 2)).squeeze(-1)  # (B, T)
    scores = scores.masked_fill(mask < 0.5, -1e4)
    weights = torch.softmax(scores, dim=-1).unsqueeze(1)  # (B, 1, T)
    h_attn = (h_masked * weights).sum(dim=-1)  # (B, D)

    h_mean = (h_masked.sum(dim=-1) / denom).unsqueeze(-1)  # (B, D, 1)
    var = (((h - h_mean) * m).pow(2).sum(dim=-1) / denom).clamp(min=1e-6)
    h_std = torch.sqrt(var)  # (B, D)
    return torch.cat([h_attn, h_std], dim=-1)  # (B, 2*D)


# ==============================================================================
# 1. ModernTCN / ConvNeXt-1D + Squeeze-and-Excitation + Masked Attention Pooling
# ==============================================================================
class ModernTCNBlock(nn.Module):
    def __init__(self, d_model: int = 64, kernel_size: int = 11, expansion: int = 2, dropout: float = 0.2):
        super().__init__()
        self.dwconv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.norm = nn.GroupNorm(8, d_model)
        self.pw1 = nn.Conv1d(d_model, d_model * expansion, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Conv1d(d_model * expansion, d_model, kernel_size=1)
        self.se1 = nn.Linear(d_model, max(d_model // 4, 8))
        self.se2 = nn.Linear(max(d_model // 4, 8), d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(1)  # (B, 1, T)
        residual = x
        h = self.dwconv(x * m) * m
        h = self.norm(h)
        h = self.pw2(self.drop(F.gelu(self.pw1(h)))) * m
        # Masked Squeeze-and-Excitation
        pool = h.sum(dim=-1) / m.sum(dim=-1).clamp(min=1.0)
        gate = torch.sigmoid(self.se2(F.gelu(self.se1(pool)))).unsqueeze(-1)
        return (residual + h * gate) * m


class ModernTCN_SE_Attn(nn.Module):
    model_type = "seq"

    def __init__(self, d_model: int = 64, dropout: float = 0.25):
        super().__init__()
        self.stem = SpectralStem(4, d_model)
        self.blocks = nn.ModuleList([
            ModernTCNBlock(d_model, kernel_size=7, dropout=dropout * 0.8),
            ModernTCNBlock(d_model, kernel_size=11, dropout=dropout * 0.8),
            ModernTCNBlock(d_model, kernel_size=15, dropout=dropout * 0.8),
        ])
        self.attn_proj = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.Tanh(), nn.Linear(d_model // 2, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

    def extract_embedding(self, x_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_seq) * mask.unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, mask)
        return masked_moments_and_attn(h, mask, self.attn_proj)

    def forward(self, x_seq: torch.Tensor, dt_rel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emb = self.extract_embedding(x_seq, mask)
        return self.head(emb)


# ==============================================================================
# 2. Closed-form Continuous-time Neural Network (CfC / Liquid ODE RNN) with dt
# ==============================================================================
class CfCCell(nn.Module):
    """Closed-form Continuous-time cell (Hasani et al., Nat. Mach. Intell. 2022)."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        cat_dim = input_dim + hidden_dim
        self.backbone = nn.Sequential(nn.Linear(cat_dim, cat_dim), nn.LayerNorm(cat_dim), nn.SiLU())
        self.ff_g = nn.Linear(cat_dim, hidden_dim)
        self.ff_h = nn.Linear(cat_dim, hidden_dim)
        self.time_a = nn.Linear(cat_dim, hidden_dim)
        self.time_b = nn.Linear(cat_dim, hidden_dim)

    def forward(self, u_t: torch.Tensor, h_prev: torch.Tensor, dt_t: torch.Tensor) -> torch.Tensor:
        # u_t: (B, D), h_prev: (B, H), dt_t: (B, 1)
        z = self.backbone(torch.cat([u_t, h_prev], dim=-1))
        g = torch.tanh(self.ff_g(z))
        q = torch.tanh(self.ff_h(z))
        # Positive liquid decay rate * elapsed step dt_t + learned offset
        rate = F.softplus(self.time_a(z)) + 0.05
        interp = torch.sigmoid(rate * dt_t + self.time_b(z))
        return (1.0 - interp) * (0.5 * h_prev + 0.5 * g) + interp * q


class CfC_ContinuousRNN(nn.Module):
    model_type = "seq"

    def __init__(self, d_model: int = 64, hidden_dim: int = 64, dropout: float = 0.25):
        super().__init__()
        self.stem = SpectralStem(4, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.local_norm = nn.GroupNorm(8, d_model)
        self.cell_fwd = CfCCell(d_model, hidden_dim)
        self.cell_bwd = CfCCell(d_model, hidden_dim)
        self.hidden_dim = hidden_dim
        self.attn_proj = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x_seq: torch.Tensor, dt_rel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, _, t_len, _ = x_seq.shape
        m = mask.unsqueeze(1)
        u = self.stem(x_seq) * m
        u = (u + F.gelu(self.local_norm(self.local_conv(u)))) * m
        u_seq = u.transpose(1, 2)  # (B, T, D)

        h_f = torch.zeros(b, self.hidden_dim, device=x_seq.device, dtype=x_seq.dtype)
        h_b = torch.zeros(b, self.hidden_dim, device=x_seq.device, dtype=x_seq.dtype)
        fwd_states = []
        bwd_states = []

        for step in range(t_len):
            mt = mask[:, step : step + 1]  # (B, 1)
            dt_step = dt_rel[:, step : step + 1]
            cand_f = self.cell_fwd(u_seq[:, step, :], h_f, dt_step)
            h_f = mt * cand_f + (1.0 - mt) * h_f
            fwd_states.append(h_f)

            r_step = t_len - 1 - step
            mr = mask[:, r_step : r_step + 1]
            dt_r = dt_rel[:, min(r_step + 1, t_len - 1) : min(r_step + 1, t_len - 1) + 1]
            cand_b = self.cell_bwd(u_seq[:, r_step, :], h_b, dt_r)
            h_b = mr * cand_b + (1.0 - mr) * h_b
            bwd_states.append(h_b)

        bwd_states.reverse()
        h_bi = torch.cat([torch.stack(fwd_states, dim=-1), torch.stack(bwd_states, dim=-1)], dim=1)  # (B, 2H, T)
        pooled = masked_moments_and_attn(h_bi, mask, self.attn_proj)  # (B, 4H)
        return self.head(pooled)


# ==============================================================================
# 3. TinyPatchConformer (PatchTST Tokenization + Macaron Conformer + SpecAugment)
# ==============================================================================
class ConformerBlock(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model), nn.Dropout(dropout)
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Conv1d(d_model, d_model * 2, kernel_size=1)
        self.dw = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.dw_gn = nn.GroupNorm(8, d_model)
        self.pw_out = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model), nn.Dropout(dropout)
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, P, D)
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        qn = self.attn_norm(x)
        attn_out, _ = self.attn(qn, qn, qn, need_weights=False)
        x = x + self.attn_drop(attn_out)

        cn = self.conv_norm(x).transpose(1, 2)  # (B, D, P)
        u, v = self.pw_in(cn).chunk(2, dim=1)
        cn = u * torch.sigmoid(v)  # GLU
        cn = self.pw_out(F.silu(self.dw_gn(self.dw(cn))))
        x = x + self.conv_drop(cn.transpose(1, 2))

        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class TinyPatchConformer(nn.Module):
    model_type = "grid"

    def __init__(self, grid_len: int = 48, d_model: int = 64, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.stem = SpectralStem(4, d_model)
        # Overlapping temporal patch embedding: 48 -> 16 patches (patch_len=6, stride=3)
        self.patch_embed = nn.Conv1d(d_model, d_model, kernel_size=6, stride=3, padding=2)
        n_patches = (grid_len + 4 - 6) // 3 + 1
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.randn(1, n_patches + 1, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, n_heads=n_heads, dropout=dropout * 0.8),
            ConformerBlock(d_model, n_heads=n_heads, dropout=dropout * 0.8),
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

    def _spec_augment(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        out = x.clone()
        _, _, l_t, l_s = out.shape
        if torch.rand(1).item() < 0.5:
            t_w = int(torch.randint(3, 7, (1,)).item())
            t0 = int(torch.randint(0, max(1, l_t - t_w), (1,)).item())
            out[:, :, t0 : t0 + t_w, :] = 0.0
        if torch.rand(1).item() < 0.5:
            s_w = int(torch.randint(12, 28, (1,)).item())
            s0 = int(torch.randint(0, max(1, l_s - s_w), (1,)).item())
            out[:, :, :, s0 : s0 + s_w] = 0.0
        return out

    def forward(self, x_grid: torch.Tensor) -> torch.Tensor:
        x = self._spec_augment(x_grid)
        h = self.stem(x)  # (B, D, 48)
        tokens = self.patch_embed(h).transpose(1, 2)  # (B, 16, D)
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        seq = torch.cat([cls, tokens], dim=1) + self.pos_emb[:, : tokens.size(1) + 1, :]
        for blk in self.blocks:
            seq = blk(seq)
        cls_out = seq[:, 0, :]
        patches = seq[:, 1:, :]
        feat = torch.cat([cls_out, patches.mean(dim=1), patches.std(dim=1, unbiased=False)], dim=-1)
        return self.head(feat)


# ==============================================================================
# 4. CSI-MAE: 2D Time-Subcarrier Masked Autoencoder + Supervised Classifier
# ==============================================================================
class CSI_MAE_Classifier(nn.Module):
    """Self-supervised 2D Masked Autoencoder over 8x12 (=96) Time-Subcarrier patches."""

    model_type = "grid"

    def __init__(
        self,
        in_ch: int = 4,
        grid_len: int = 48,
        num_sub: int = 192,
        pt: int = 6,
        ps: int = 16,
        d_enc: int = 64,
        d_dec: int = 48,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.pt = pt
        self.ps = ps
        self.nt = grid_len // pt  # 8
        self.ns = num_sub // ps   # 12
        self.num_patches = self.nt * self.ns  # 96
        self.patch_dim = in_ch * pt * ps      # 384

        # Patchifier: combines scale-invariant LayerNorm shape (d_enc - 4) + train-standardized 4-ch patch energy (4)
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(self.patch_dim),
            nn.Linear(self.patch_dim, d_enc - 4),
        )
        self.register_buffer("patch_e_mean", torch.zeros(1, 1, 4))
        self.register_buffer("patch_e_std", torch.ones(1, 1, 4))
        self.pos_t = nn.Parameter(torch.randn(1, self.nt, 1, d_enc) * 0.02)
        self.pos_s = nn.Parameter(torch.randn(1, 1, self.ns, d_enc) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_enc, nhead=4, dim_feedforward=d_enc * 2, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=3, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_enc)

        # Lightweight MAE Decoder (used during self-supervised pretraining & drift diagnostics)
        self.enc_to_dec = nn.Linear(d_enc, d_dec)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_dec))
        self.dec_pos = nn.Parameter(torch.randn(1, self.num_patches, d_dec) * 0.02)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_dec, nhead=4, dim_feedforward=d_dec * 2, dropout=0.1, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=1, enable_nested_tensor=False)
        self.dec_pred = nn.Sequential(nn.LayerNorm(d_dec), nn.Linear(d_dec, self.patch_dim))

        # Downstream Presence Classifier Head
        self.cls_head = nn.Sequential(
            nn.LayerNorm(d_enc * 3),
            nn.Dropout(dropout),
            nn.Linear(d_enc * 3, d_enc),
            nn.GELU(),
            nn.Linear(d_enc, 2),
        )

    def patchify(self, x_grid: torch.Tensor) -> torch.Tensor:
        # x_grid: (B, C, 48, 192) -> (B, 96, 384)
        b, c, _, _ = x_grid.shape
        p = x_grid.reshape(b, c, self.nt, self.pt, self.ns, self.ps)
        p = p.permute(0, 2, 4, 1, 3, 5).reshape(b, self.num_patches, self.patch_dim)
        return p

    def patch_channel_energy(self, patches: torch.Tensor) -> torch.Tensor:
        # patches: (B, 96, 4 * 6 * 16) -> per-channel RMS energy (B, 96, 4)
        b, n, _ = patches.shape
        ch = patches.reshape(b, n, self.in_ch, self.pt * self.ps)
        return torch.sqrt(ch.pow(2).mean(dim=-1) + 1e-6)

    @torch.no_grad()
    def fit_energy_stats(self, x_grid_batches: list[torch.Tensor]) -> None:
        vals = [self.patch_channel_energy(self.patchify(xb)).reshape(-1, self.in_ch) for xb in x_grid_batches]
        if vals:
            cat = torch.cat(vals, dim=0)
            self.patch_e_mean.copy_(cat.mean(dim=0).reshape(1, 1, self.in_ch))
            self.patch_e_std.copy_(cat.std(dim=0, unbiased=False).clamp(min=1e-3).reshape(1, 1, self.in_ch))

    def _embed_patches(self, patches: torch.Tensor) -> torch.Tensor:
        e_norm = (self.patch_channel_energy(patches) - self.patch_e_mean) / self.patch_e_std
        return torch.cat([self.patch_proj(patches), e_norm], dim=-1) + self._pos_flat()

    def _pos_flat(self) -> torch.Tensor:
        return (self.pos_t + self.pos_s).reshape(1, self.num_patches, -1)

    def forward_mae(self, x_grid: torch.Tensor, mask_ratio: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        """Self-supervised masked patch reconstruction loss."""
        patches = self.patchify(x_grid)  # (B, N, P_dim)
        b, n, _ = patches.shape
        len_keep = max(1, int(n * (1.0 - mask_ratio)))

        noise = torch.rand(b, n, device=x_grid.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        tok = self._embed_patches(patches)
        tok_vis = torch.gather(tok, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, tok.size(-1)))
        enc_vis = self.enc_norm(self.encoder(tok_vis))

        dec_vis = self.enc_to_dec(enc_vis)
        mask_tokens = self.mask_token.expand(b, n - len_keep, -1)
        dec_full = torch.cat([dec_vis, mask_tokens], dim=1)
        dec_full = torch.gather(dec_full, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, dec_full.size(-1)))
        dec_out = self.decoder(dec_full + self.dec_pos)
        pred = self.dec_pred(dec_out)  # (B, N, P_dim)

        target = patches
        mask = torch.ones(b, n, device=x_grid.device)
        mask[:, :len_keep] = 0.0
        mask = torch.gather(mask, dim=1, index=ids_restore)  # 1 where masked

        mse_per_patch = (pred - target).pow(2).mean(dim=-1)  # (B, N)
        loss = (mse_per_patch * mask).sum() / mask.sum().clamp(min=1.0)
        return loss, mse_per_patch.mean(dim=-1)

    def encode_all(self, x_grid: torch.Tensor) -> torch.Tensor:
        patches = self.patchify(x_grid)
        tok = self._embed_patches(patches)
        enc = self.enc_norm(self.encoder(tok))  # (B, 96, D)
        grid_enc = enc.reshape(x_grid.size(0), self.nt, self.ns, -1)  # (B, 8, 12, D)
        g_mean = grid_enc.mean(dim=(1, 2))
        t_series = grid_enc.mean(dim=2)  # (B, 8, D)
        t_std = t_series.std(dim=1, unbiased=False)
        s_peak = grid_enc.max(dim=2).values.mean(dim=1)
        return torch.cat([g_mean, t_std, s_peak], dim=-1)

    def forward(self, x_grid: torch.Tensor) -> torch.Tensor:
        return self.cls_head(self.encode_all(x_grid))


# ==============================================================================
# 5. DeepSVDD_VAE_OOD: 1D-Conv Variational Autoencoder + Deep SVDD & OOD Head
# ==============================================================================
class DeepSVDD_VAE_OOD(nn.Module):
    """Joint 1D-Conv Variational Autoencoder + Contrastive Deep SVDD Empty-Room Hypersphere.

    Provides both:
      - Calibrated presence logits (EMPTY vs OCCUPIED)
      - Principled Deep OOD score = min_class_latent_distance + reconstruction_error
    """

    model_type = "grid"

    def __init__(self, d_model: int = 64, latent_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.stem = SpectralStem(4, d_model)
        # Compress 48 -> 24 -> 12
        self.enc_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(d_model * 2, latent_dim)
        self.fc_logvar = nn.Linear(d_model * 2, latent_dim)

        # Reconstruct subband spectral-temporal summary (4 ch x 48 steps x 12 subbands = 48 ch x 48 steps)
        self.target_bands = 12
        target_ch = 4 * self.target_bands  # 48
        self.dec_fc = nn.Linear(latent_dim, d_model * 12)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.ConvTranspose1d(d_model, d_model, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
            nn.Conv1d(d_model, target_ch, kernel_size=3, padding=1),
        )

        # Fixed Deep SVDD Empty-Room Hypersphere center (set after Stage-1 VAE warmup)
        self.register_buffer("svdd_center", torch.zeros(latent_dim))
        # Post-fit Mahalanobis OOD calibration buffers (decoupled from cls_head so OOD calibration never shifts logits!)
        self.register_buffer("center_empty", torch.zeros(latent_dim))
        self.register_buffer("center_occupied", torch.ones(latent_dim) * 0.5)
        self.register_buffer("var_empty", torch.ones(latent_dim))
        self.register_buffer("var_occupied", torch.ones(latent_dim))
        self.register_buffer("ood_threshold", torch.tensor(10.0))

        self.mu_norm = nn.LayerNorm(latent_dim)
        self.cls_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(latent_dim + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
        )

    def _compress_target(self, x_grid: torch.Tensor) -> torch.Tensor:
        # (B, 4, 48, 192) -> 12 subbands of 16 pairs -> (B, 48, 48)
        b = x_grid.size(0)
        sub = x_grid.reshape(b, 4, 48, self.target_bands, 192 // self.target_bands).mean(dim=-1)
        return sub.permute(0, 1, 3, 2).reshape(b, 4 * self.target_bands, 48)

    def encode(self, x_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.enc_conv(self.stem(x_grid))  # (B, D, 12)
        pooled = torch.cat([h.mean(dim=-1), h.std(dim=-1, unbiased=False)], dim=-1)
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled).clamp(-6.0, 4.0)
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.dec_fc(z)).reshape(z.size(0), -1, 12)
        return self.dec_conv(h)  # (B, 48, 48)

    def forward_details(self, x_grid: torch.Tensor) -> dict[str, torch.Tensor]:
        mu, logvar = self.encode(x_grid)
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mu + torch.randn_like(std) * std
        else:
            z = mu
        recon = self.decode(z)
        target = self._compress_target(x_grid)
        recon_err = (recon - target).pow(2).mean(dim=(1, 2))  # (B,)

        svdd_raw = (mu - self.svdd_center).pow(2).mean(dim=-1)

        dist_empty = ((mu - self.center_empty).pow(2) / self.var_empty.clamp(min=0.05)).mean(dim=-1)
        dist_occ = ((mu - self.center_occupied).pow(2) / self.var_occupied.clamp(min=0.05)).mean(dim=-1)
        # True OOD score: high when sample lies far from BOTH Empty and Occupied manifolds OR fails reconstruction
        ood_score = torch.minimum(dist_empty, dist_occ) + 2.5 * recon_err

        cls_in = torch.cat([
            self.mu_norm(mu),
            torch.log1p(svdd_raw).unsqueeze(-1),
            torch.log1p(recon_err).unsqueeze(-1),
        ], dim=-1)
        logits = self.cls_head(cls_in)
        return {
            "logits": logits,
            "mu": mu,
            "logvar": logvar,
            "recon_err": recon_err,
            "svdd_raw": svdd_raw,
            "ood_score": ood_score,
        }

    def forward(self, x_grid: torch.Tensor) -> torch.Tensor:
        return self.forward_details(x_grid)["logits"]


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "ModernTCN_SE_Attn": ModernTCN_SE_Attn,
    "CfC_ContinuousRNN": CfC_ContinuousRNN,
    "TinyPatchConformer": TinyPatchConformer,
    "CSI_MAE_Classifier": CSI_MAE_Classifier,
    "DeepSVDD_VAE_OOD": DeepSVDD_VAE_OOD,
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
