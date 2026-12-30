"""Pocket TTS Mimi Continuous VAE Tokenizer (24 kHz -> 12.5 Hz, 32-D Gaussian latent).

Architecture directly follows:
- kyutai-labs/pocket-tts (pocket_tts/models/mimi.py, modules/seanet.py,
  modules/transformer.py, modules/conv.py, modules/resample.py, config/english.yaml)
- Continuous Audio Language Models (Rouard et al., arXiv:2509.06926, Sec 4.1, Sec F, Tab 13)
- Moshi / Mimi (Defossez et al., arXiv:2410.00037, Sec 3.3)

All convolutions, transposed convolutions, and transformer attention layers are strictly
causal in stateless training mode (identical to streaming inference with zero initial state).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Causal convolutions (exact streaming equivalence for stateless training)
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    """Causal 1D convolution matching pocket_tts.modules.conv.StreamingConv1d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        pad_mode: str = "constant",
    ):
        super().__init__()
        assert pad_mode in ("constant", "replicate"), f"Unsupported pad_mode={pad_mode}"
        self.pad_mode = pad_mode
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    @property
    def _effective_kernel_size(self) -> int:
        k = self.conv.kernel_size[0]
        d = self.conv.dilation[0]
        return (k - 1) * d + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_stride(x, stride=self.conv.stride[0])

    def forward_with_stride(self, x: torch.Tensor, stride: int) -> torch.Tensor:
        t = x.shape[-1]
        assert t > 0 and t % stride == 0, f"Input length {t} must be a positive multiple of stride {stride}"
        pad_left = self._effective_kernel_size - stride
        if pad_left > 0:
            if self.pad_mode == "replicate":
                x = F.pad(x, (pad_left, 0), mode="replicate")
            else:
                x = F.pad(x, (pad_left, 0), mode="constant", value=0.0)
        if stride == self.conv.stride[0]:
            return self.conv(x)
        return F.conv1d(
            x,
            self.conv.weight,
            self.conv.bias,
            stride=stride,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )


class CausalConvTranspose1d(nn.Module):
    """Causal 1D transposed convolution matching pocket_tts StreamingConvTranspose1d.

    In streaming mode with zero initial partial buffer, ConvTranspose1d produces
    T * stride + (K - stride) samples and trims the trailing (K - stride) samples.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        self.convtr = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.convtr(x)
        trim = self.convtr.kernel_size[0] - self.convtr.stride[0]
        if trim > 0:
            y = y[..., :-trim]
        return y


# ---------------------------------------------------------------------------
# SEANet Encoder & Decoder (exact pocket_tts/modules/seanet.py structure)
# ---------------------------------------------------------------------------

class SEANetResnetBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_sizes: Sequence[int] = (3, 1),
        dilations: Sequence[int] = (1, 1),
        pad_mode: str = "constant",
        compress: int = 2,
    ):
        super().__init__()
        assert len(kernel_sizes) == len(dilations)
        hidden = dim // compress
        layers: list[nn.Module] = []
        for i, (ks, dil) in enumerate(zip(kernel_sizes, dilations)):
            in_c = dim if i == 0 else hidden
            out_c = dim if i == len(kernel_sizes) - 1 else hidden
            layers.append(nn.ELU(alpha=1.0))
            layers.append(
                CausalConv1d(in_c, out_c, kernel_size=ks, dilation=dil, pad_mode=pad_mode)
            )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SEANetEncoder(nn.Module):
    def __init__(
        self,
        channels: int = 1,
        dimension: int = 512,
        n_filters: int = 64,
        n_residual_layers: int = 1,
        ratios: Sequence[int] = (6, 5, 4),
        kernel_size: int = 7,
        last_kernel_size: int = 3,
        residual_kernel_size: int = 3,
        dilation_base: int = 2,
        pad_mode: str = "constant",
        compress: int = 2,
    ):
        super().__init__()
        self.channels = channels
        self.dimension = dimension
        self.ratios = list(reversed(ratios))
        self.hop_length = int(np.prod(self.ratios))

        mult = 1
        layers: list[nn.Module] = [
            CausalConv1d(channels, mult * n_filters, kernel_size, pad_mode=pad_mode)
        ]
        for ratio in self.ratios:
            for j in range(n_residual_layers):
                layers.append(
                    SEANetResnetBlock(
                        mult * n_filters,
                        kernel_sizes=(residual_kernel_size, 1),
                        dilations=(dilation_base**j, 1),
                        pad_mode=pad_mode,
                        compress=compress,
                    )
                )
            layers.append(nn.ELU(alpha=1.0))
            layers.append(
                CausalConv1d(
                    mult * n_filters,
                    mult * n_filters * 2,
                    kernel_size=ratio * 2,
                    stride=ratio,
                    pad_mode=pad_mode,
                )
            )
            mult *= 2

        layers.append(nn.ELU(alpha=1.0))
        layers.append(
            CausalConv1d(mult * n_filters, dimension, last_kernel_size, pad_mode=pad_mode)
        )
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class SEANetDecoder(nn.Module):
    def __init__(
        self,
        channels: int = 1,
        dimension: int = 512,
        n_filters: int = 64,
        n_residual_layers: int = 1,
        ratios: Sequence[int] = (6, 5, 4),
        kernel_size: int = 7,
        last_kernel_size: int = 3,
        residual_kernel_size: int = 3,
        dilation_base: int = 2,
        pad_mode: str = "constant",
        compress: int = 2,
    ):
        super().__init__()
        self.channels = channels
        self.dimension = dimension
        self.ratios = list(ratios)
        self.hop_length = int(np.prod(self.ratios))

        mult = int(2 ** len(self.ratios))
        layers: list[nn.Module] = [
            CausalConv1d(dimension, mult * n_filters, kernel_size, pad_mode=pad_mode)
        ]
        for ratio in self.ratios:
            layers.append(nn.ELU(alpha=1.0))
            layers.append(
                CausalConvTranspose1d(
                    mult * n_filters,
                    mult * n_filters // 2,
                    kernel_size=ratio * 2,
                    stride=ratio,
                )
            )
            for j in range(n_residual_layers):
                layers.append(
                    SEANetResnetBlock(
                        mult * n_filters // 2,
                        kernel_sizes=(residual_kernel_size, 1),
                        dilations=(dilation_base**j, 1),
                        pad_mode=pad_mode,
                        compress=compress,
                    )
                )
            mult //= 2

        layers.append(nn.ELU(alpha=1.0))
        layers.append(CausalConv1d(n_filters, channels, last_kernel_size, pad_mode=pad_mode))
        self.model = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.model(z)


# ---------------------------------------------------------------------------
# Causal Sliding-Window Transformer with RoPE & LayerScale (pocket_tts)
# ---------------------------------------------------------------------------

class LayerScale(nn.Module):
    def __init__(self, channels: int, init: float = 0.01):
        super().__init__()
        self.scale = nn.Parameter(torch.full((channels,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * x


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, max_period: float = 10_000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE matching pocket_tts/modules/rope.py. q, k shape: [B, T, H, D]."""
    B, T, H, D = q.shape
    ds = torch.arange(D // 2, device=q.device, dtype=torch.float32)
    freqs = torch.exp(ds * (-math.log(max_period) * 2.0 / D))
    ts = torch.arange(T, device=q.device, dtype=torch.float32).view(-1, 1, 1)

    angles = freqs * ts  # [T, 1, D//2]
    rotr = torch.cos(angles)
    roti = torch.sin(angles)

    q_pair = q.view(B, T, H, D // 2, 2)
    k_pair = k.view(B, T, H, D // 2, 2)

    qr, qi = q_pair[..., 0].float(), q_pair[..., 1].float()
    kr, ki = k_pair[..., 0].float(), k_pair[..., 1].float()

    qor = qr * rotr - qi * roti
    qoi = qr * roti + qi * rotr
    kor = kr * rotr - ki * roti
    koi = kr * roti + ki * rotr

    dtype = q.dtype
    qo = torch.stack((qor.to(dtype), qoi.to(dtype)), dim=-1).view(B, T, H, D)
    ko = torch.stack((kor.to(dtype), koi.to(dtype)), dim=-1).view(B, T, H, D)
    return qo, ko


_CAUSAL_MASK_CACHE: dict[tuple[int | None, torch.device], torch.Tensor] = {}


def get_causal_mask(t: int, context: int | None, device: torch.device) -> torch.Tensor | None:
    if context is None or t <= context:
        return None  # use fast is_causal=True in SDPA
    key = (context, device)
    cached = _CAUSAL_MASK_CACHE.get(key)
    if cached is None or cached.shape[-1] < t:
        size = max(t, cached.shape[-1] if cached is not None else 0)
        pos = torch.arange(size, device=device, dtype=torch.long)
        delta = pos[:, None] - pos[None, :]
        mask = (delta >= 0) & (delta < context)
        cached = mask[None, None, :, :]  # [1, 1, size, size]
        _CAUSAL_MASK_CACHE[key] = cached
    return cached[..., :t, :t]


class CausalAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, max_period: float = 10_000.0):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_period = max_period
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.in_proj(x).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k = apply_rope(q, k, self.max_period)
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if attn_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


class TransformerLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        layer_scale: float = 0.01,
        max_period: float = 10_000.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, eps=1e-5)
        self.self_attn = CausalAttention(d_model, num_heads, max_period=max_period)
        self.layer_scale_1 = LayerScale(d_model, layer_scale)

        self.norm2 = nn.LayerNorm(d_model, eps=1e-5)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=False)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=False)
        self.layer_scale_2 = LayerScale(d_model, layer_scale)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.layer_scale_1(self.self_attn(self.norm1(x), attn_mask))
        ff = self.linear2(F.gelu(self.linear1(self.norm2(x)), approximate="tanh"))
        x = x + self.layer_scale_2(ff)
        return x


class ProjectedCausalTransformer(nn.Module):
    """Matches pocket_tts.modules.transformer.ProjectedTransformer (channel-first I/O)."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 2048,
        context: int | None = 250,
        layer_scale: float = 0.01,
        max_period: float = 10_000.0,
    ):
        super().__init__()
        self.context = context
        self.layers = nn.ModuleList(
            [
                TransformerLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    layer_scale=layer_scale,
                    max_period=max_period,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        h = x.transpose(1, 2)  # [B, T, C]
        mask = get_causal_mask(h.shape[1], self.context, h.device)
        for layer in self.layers:
            h = layer(h, mask)
        return h.transpose(1, 2)


# ---------------------------------------------------------------------------
# Pocket TTS Mimi Continuous VAE Model
# ---------------------------------------------------------------------------

@dataclass
class MimiVAEConfig:
    sample_rate: int = 24000
    frame_rate: float = 12.5
    channels: int = 1
    latent_dim: int = 32
    # SEANet (exact pocket_tts/config/english.yaml)
    dimension: int = 512
    n_filters: int = 64
    n_residual_layers: int = 1
    ratios: tuple[int, ...] = (6, 5, 4)
    kernel_size: int = 7
    residual_kernel_size: int = 3
    last_kernel_size: int = 3
    dilation_base: int = 2
    compress: int = 2
    pad_mode: str = "constant"
    # Bottleneck Transformers (2 layers = Pocket TTS ~20M; 8 layers = CALM Tab 13)
    num_heads: int = 8
    num_layers: int = 2
    dim_feedforward: int = 2048
    context: int = 250
    layer_scale: float = 0.01
    max_period: float = 10_000.0
    # VAE posterior clamp
    logvar_min: float = -10.0
    logvar_max: float = 4.0
    # Optional clip-level speaker summary branch on decoder (Fix #2)
    use_speaker_branch: bool = False
    # Optional explicit encoder downsample kernel size (None -> default 2 * stride; set 32 to hold fixed across rates)
    downsample_kernel_size: int | None = None

    @classmethod
    def pocket(
        cls,
        use_speaker_branch: bool = False,
        frame_rate: float = 12.5,
        downsample_kernel_size: int | None = None,
        latent_dim: int = 32,
        context: int = 250,
    ) -> "MimiVAEConfig":
        """Exact Pocket TTS 20M tokenizer (pocket_tts/config/english.yaml), configurable rate/dim/context."""
        return cls(
            ratios=(6, 5, 4),
            num_layers=2,
            context=context,
            latent_dim=latent_dim,
            frame_rate=frame_rate,
            use_speaker_branch=use_speaker_branch,
            downsample_kernel_size=downsample_kernel_size,
        )

    @classmethod
    def calm_speech(
        cls,
        use_speaker_branch: bool = False,
        frame_rate: float = 12.5,
        downsample_kernel_size: int | None = None,
        latent_dim: int = 32,
        context: int = 250,
    ) -> "MimiVAEConfig":
        """Larger CALM speech continuation VAE (CALM Table 13)."""
        return cls(
            ratios=(8, 6, 5, 4),
            num_layers=8,
            context=context,
            latent_dim=latent_dim,
            frame_rate=frame_rate,
            use_speaker_branch=use_speaker_branch,
            downsample_kernel_size=downsample_kernel_size,
        )


class PocketMimiVAE(nn.Module):
    """Pocket TTS 32-D, 12.5 Hz continuous speech VAE tokenizer.

    Pipeline:
      x [B, 1, L] (24 kHz)
        -> SEANetEncoder (stride 120 -> 200 Hz, dim 512)
        -> Causal Encoder Transformer (2 layers, dim 512, context 250)
        -> Causal ConvDownsample1d (stride 16 -> 12.5 Hz, out 64 = [mu(32), logvar(32)])
           (Note: at inference, dropping the logvar channels recovers the exact
            Pocket TTS ConvDownsample1d(512 -> 32) inference path.)
        -> Reparameterize: z = mu + exp(0.5 * logvar) * eps  (z = mu at eval)
        -> DummyQuantizer output_proj: Conv1d(32 -> 512, k=1, bias=False)
        -> Causal ConvTrUpsample1d (stride 16, depthwise groups=512 -> 200 Hz)
        -> Causal Decoder Transformer (2 layers, dim 512, context 250)
        -> SEANetDecoder (stride 120 -> 24 kHz)
        -> x_hat [B, 1, L]
    """

    def __init__(self, cfg: MimiVAEConfig | None = None):
        super().__init__()
        self.cfg = cfg or MimiVAEConfig.pocket()
        c = self.cfg

        self.sample_rate = c.sample_rate
        self.frame_rate = c.frame_rate
        self.latent_dim = c.latent_dim
        self.frame_size = int(round(c.sample_rate / c.frame_rate))  # 1920 samples = 80 ms

        self.encoder = SEANetEncoder(
            channels=c.channels,
            dimension=c.dimension,
            n_filters=c.n_filters,
            n_residual_layers=c.n_residual_layers,
            ratios=c.ratios,
            kernel_size=c.kernel_size,
            last_kernel_size=c.last_kernel_size,
            residual_kernel_size=c.residual_kernel_size,
            dilation_base=c.dilation_base,
            pad_mode=c.pad_mode,
            compress=c.compress,
        )
        self.decoder = SEANetDecoder(
            channels=c.channels,
            dimension=c.dimension,
            n_filters=c.n_filters,
            n_residual_layers=c.n_residual_layers,
            ratios=c.ratios,
            kernel_size=c.kernel_size,
            last_kernel_size=c.last_kernel_size,
            residual_kernel_size=c.residual_kernel_size,
            dilation_base=c.dilation_base,
            pad_mode=c.pad_mode,
            compress=c.compress,
        )

        self.encoder_transformer = ProjectedCausalTransformer(
            d_model=c.dimension,
            num_heads=c.num_heads,
            num_layers=c.num_layers,
            dim_feedforward=c.dim_feedforward,
            context=c.context,
            layer_scale=c.layer_scale,
            max_period=c.max_period,
        )
        self.decoder_transformer = ProjectedCausalTransformer(
            d_model=c.dimension,
            num_heads=c.num_heads,
            num_layers=c.num_layers,
            dim_feedforward=c.dim_feedforward,
            context=c.context,
            layer_scale=c.layer_scale,
            max_period=c.max_period,
        )

        self.encoder_frame_rate = c.sample_rate / self.encoder.hop_length
        downsample_ratio = self.encoder_frame_rate / c.frame_rate
        assert abs(downsample_ratio - round(downsample_ratio)) < 1e-6, (
            f"Non-integer downsample stride: {downsample_ratio}"
        )
        self.downsample_stride = int(round(downsample_ratio))

        if self.downsample_stride > 1:
            # Output 2 * latent_dim = [mu, logvar] directly in the causal downsample conv
            ds_kernel = (
                c.downsample_kernel_size
                if c.downsample_kernel_size is not None
                else 2 * self.downsample_stride
            )
            self.downsample = CausalConv1d(
                c.dimension,
                2 * c.latent_dim,
                kernel_size=ds_kernel,
                stride=self.downsample_stride,
                bias=False,
                pad_mode="replicate",
            )
            self.upsample = CausalConvTranspose1d(
                c.dimension,
                c.dimension,
                kernel_size=2 * self.downsample_stride,
                stride=self.downsample_stride,
                groups=c.dimension,
                bias=False,
            )
        else:
            self.downsample = nn.Conv1d(c.dimension, 2 * c.latent_dim, kernel_size=1, bias=False)
            self.upsample = nn.Identity()

        # Matches pocket_tts.modules.dummy_quantizer.DummyQuantizer
        self.latent_to_dec = nn.Conv1d(c.latent_dim, c.dimension, kernel_size=1, bias=False)

        # Optional clip-level speaker summary branch feeding decoder (Fix #2)
        self.use_speaker_branch = c.use_speaker_branch
        if self.use_speaker_branch:
            self.spk_proj = nn.Sequential(
                nn.Linear(c.dimension, c.dimension),
                nn.GELU(),
                nn.Linear(c.dimension, c.dimension),
            )
        else:
            self.spk_proj = None

    def pad_to_frame_size(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        orig_len = x.shape[-1]
        rem = orig_len % self.frame_size
        if rem != 0:
            x = F.pad(x, (0, self.frame_size - rem))
        return x, orig_len

    def encode_posterior(
        self,
        x: torch.Tensor,
        return_pre_tr: bool = False,
        return_h_conv: bool = False,
        return_h_tr: bool = False,
        return_mu_dense: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Encode waveform [B, 1, L] -> (mu, logvar) each shaped [B, T, 32] at 12.5 Hz.

        If return_pre_tr=True, also returns causal 12.5 Hz pooled SEANetEncoder features [B, T, 512].
        If return_h_conv=True, also returns raw 200 Hz SEANetEncoder features [B, 512, T*16].
        If return_h_tr=True, also returns raw 200 Hz encoder_transformer features [B, 512, T*16].
        If return_mu_dense=True, evaluates the shared causal downsample conv at stride 4 (50 Hz)
          and returns mu_dense [B, 4*T, 32] where mu_dense[:, 3::4, :] == mu bit-for-bit.
        """
        assert x.dim() == 3, f"Expected [B, C, L], got {tuple(x.shape)}"
        x, _ = self.pad_to_frame_size(x)
        h_conv = self.encoder(x)  # [B, 512, T * downsample_stride]
        h = self.encoder_transformer(h_conv)
        mu_dense = None
        if return_mu_dense and self.downsample_stride == 16 and isinstance(self.downsample, CausalConv1d):
            stats_50 = self.downsample.forward_with_stride(h, stride=4)  # [B, 64, 4*T]
            stats = stats_50[:, :, 3::4]  # [B, 64, T] exact match to stride-16
            mu_dense = stats_50[:, : self.latent_dim, :].transpose(1, 2).contiguous()
        else:
            stats = self.downsample(h)  # [B, 64, T]
        mu, logvar = stats.chunk(2, dim=1)
        logvar = logvar.clamp(self.cfg.logvar_min, self.cfg.logvar_max)
        mu_t = mu.transpose(1, 2).contiguous()
        lv_t = logvar.transpose(1, 2).contiguous()
        extras: list[torch.Tensor] = []
        if return_pre_tr:
            if self.downsample_stride > 1:
                h_12hz = F.avg_pool1d(
                    h_conv, kernel_size=self.downsample_stride, stride=self.downsample_stride
                )
            else:
                h_12hz = h_conv
            extras.append(h_12hz.transpose(1, 2).contiguous())
        if return_h_conv:
            extras.append(h_conv)
        if return_h_tr:
            extras.append(h)
        if return_mu_dense:
            assert mu_dense is not None, "return_mu_dense requires downsample_stride == 16"
            extras.append(mu_dense)
        if extras:
            return (mu_t, lv_t, *extras)
        return mu_t, lv_t

    def encode_masked_from_conv(
        self, h_conv: torch.Tensor, frame_mask: torch.Tensor
    ) -> torch.Tensor:
        """Leak-free masked forward reusing SEANetEncoder output h_conv [B, 512, T*stride].

        Zeroes out masked 80ms spans BEFORE encoder_transformer so unmasked future frames
        cannot leak masked content backward into a bidirectional context head.
        """
        if self.downsample_stride > 1:
            m_hi = frame_mask.repeat_interleave(self.downsample_stride, dim=1)
        else:
            m_hi = frame_mask
        h_masked = h_conv.masked_fill(m_hi[:, None, : h_conv.shape[-1]], 0.0)
        h = self.encoder_transformer(h_masked)
        stats = self.downsample(h)
        mu, _ = stats.chunk(2, dim=1)
        return mu.transpose(1, 2).contiguous()

    def decode_from_latent(
        self, z: torch.Tensor, spk_cond: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Decode continuous latents [B, T, 32] -> waveform [B, 1, T * 1920]."""
        h = self.latent_to_dec(z.transpose(1, 2))  # [B, 512, T]
        if spk_cond is not None:
            h = h + spk_cond.unsqueeze(-1)
        h = self.upsample(h)
        h = self.decoder_transformer(h)
        return self.decoder(h)

    def extract_speaker_cond(self, x: torch.Tensor) -> torch.Tensor | None:
        """Extract clip-level speaker conditioning [B, 512] from conv features when enabled."""
        if not self.use_speaker_branch or self.spk_proj is None:
            return None
        x_pad, _ = self.pad_to_frame_size(x)
        h_conv = self.encoder(x_pad)
        return self.spk_proj(h_conv.mean(dim=-1))

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)
        return mu

    def forward(
        self,
        x: torch.Tensor,
        sample_posterior: bool | None = None,
        return_pre_tr: bool = False,
        return_h_conv: bool = False,
        return_h_tr: bool = False,
        return_mu_dense: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Full VAE forward pass."""
        orig_len = x.shape[-1]
        need_pre = return_pre_tr or self.use_speaker_branch
        enc_out = self.encode_posterior(
            x,
            return_pre_tr=need_pre,
            return_h_conv=return_h_conv,
            return_h_tr=return_h_tr,
            return_mu_dense=return_mu_dense,
        )
        mu, logvar = enc_out[0], enc_out[1]
        idx = 2
        h_pre_tr = None
        if need_pre:
            h_pre_tr = enc_out[idx]
            idx += 1
        h_conv = None
        if return_h_conv:
            h_conv = enc_out[idx]
            idx += 1
        h_tr = None
        if return_h_tr:
            h_tr = enc_out[idx]
            idx += 1
        mu_dense = enc_out[idx] if return_mu_dense else None

        spk_cond = None
        if self.use_speaker_branch and self.spk_proj is not None:
            assert h_pre_tr is not None
            spk_cond = self.spk_proj(h_pre_tr.mean(dim=1))  # [B, 512]

        use_sample = self.training if sample_posterior is None else sample_posterior
        z = (mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)) if use_sample else mu
        x_hat = self.decode_from_latent(z, spk_cond=spk_cond)[..., :orig_len]
        kl_loss = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean()
        out = {
            "x_hat": x_hat,
            "mu": mu,
            "logvar": logvar,
            "z": z,
            "kl_loss": kl_loss,
        }
        if return_pre_tr and h_pre_tr is not None:
            out["h_pre_tr"] = h_pre_tr
        if return_h_conv and h_conv is not None:
            out["h_conv"] = h_conv
        if return_h_tr and h_tr is not None:
            out["h_tr"] = h_tr
        if return_mu_dense and mu_dense is not None:
            out["mu_dense"] = mu_dense
        return out

    def encoder_parameters(self) -> list[nn.Parameter]:
        """Shared encoder parameters (for gradient norm monitoring)."""
        params: list[nn.Parameter] = []
        for mod in (self.encoder, self.encoder_transformer, self.downsample):
            params.extend(mod.parameters())
        return params

    def parameter_groups(self, lr: float, transformer_wd: float = 5e-2) -> list[dict]:
        """Moshi Sec 3.3.1: apply weight decay only to Transformer parameters."""
        tr_ids = set(
            id(p)
            for m in (self.encoder_transformer, self.decoder_transformer)
            for p in m.parameters()
        )
        tr_params = [p for p in self.parameters() if p.requires_grad and id(p) in tr_ids]
        other_params = [p for p in self.parameters() if p.requires_grad and id(p) not in tr_ids]
        return [
            {"params": tr_params, "lr": lr, "weight_decay": transformer_wd},
            {"params": other_params, "lr": lr, "weight_decay": 0.0},
        ]


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
