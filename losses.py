"""Codec losses, Multi-Scale STFT Discriminator, WavLM distillation (Run B), and CPC (Run C).

References:
- Multi-Scale STFT Discriminator & Multi-Scale Mel loss:
    Audiocraft / EnCodec (config/solver/compression/default.yaml, msstftd.py)
- WavLM distillation (Run B):
    Moshi (arXiv:2410.00037 Sec 3.3.2) & CALM (arXiv:2509.06926 Sec 5.1, Tab 13)
- CPC loss (Run C):
    Exact specification from README (4).md (GRU(32, 128), 2 linear heads, cosine / 0.1).
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


# ---------------------------------------------------------------------------
# Multi-Scale STFT Discriminator (Audiocraft / EnCodec / Moshi exact spec)
# ---------------------------------------------------------------------------

def _get_2d_padding(kernel_size: tuple[int, int], dilation: tuple[int, int] = (1, 1)):
    return (
        ((kernel_size[0] - 1) * dilation[0]) // 2,
        ((kernel_size[1] - 1) * dilation[1]) // 2,
    )


class DiscriminatorSTFT(nn.Module):
    def __init__(
        self,
        filters: int = 32,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        kernel_size: tuple[int, int] = (3, 9),
        dilations: Sequence[int] = (1, 2, 4),
        stride: tuple[int, int] = (1, 2),
        negative_slope: float = 0.3,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.act = nn.LeakyReLU(negative_slope=negative_slope)

        convs: list[nn.Module] = [
            weight_norm(
                nn.Conv2d(2, filters, kernel_size=kernel_size, padding=_get_2d_padding(kernel_size))
            )
        ]
        for dil in dilations:
            convs.append(
                weight_norm(
                    nn.Conv2d(
                        filters,
                        filters,
                        kernel_size=kernel_size,
                        stride=stride,
                        dilation=(dil, 1),
                        padding=_get_2d_padding(kernel_size, (dil, 1)),
                    )
                )
            )
        k_sq = (kernel_size[0], kernel_size[0])
        convs.append(
            weight_norm(nn.Conv2d(filters, filters, kernel_size=k_sq, padding=_get_2d_padding(k_sq)))
        )
        self.convs = nn.ModuleList(convs)
        self.conv_post = weight_norm(
            nn.Conv2d(filters, 1, kernel_size=k_sq, padding=_get_2d_padding(k_sq))
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # x: [B, 1, L] -> STFT in float32 for numerical stability, convs follow autocast dtype
        x_flat = x.squeeze(1).float()
        spec = torch.stft(
            x_flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(device=x.device, dtype=torch.float32),
            center=False,
            normalized=True,
            return_complex=True,
        )  # [B, F, T]
        # Stack real & imag as channels, transpose to [B, 2, T, F] matching Audiocraft
        z = torch.stack((spec.real, spec.imag), dim=1).transpose(2, 3).contiguous()
        fmap: list[torch.Tensor] = []
        for layer in self.convs:
            z = self.act(layer(z))
            fmap.append(z)
        logits = self.conv_post(z)
        return logits.float(), fmap


class MultiScaleSTFTDiscriminator(nn.Module):
    """Exact Audiocraft MS-STFT discriminator (n_ffts=[1024, 2048, 512, 256, 128])."""

    def __init__(
        self,
        filters: int = 32,
        n_ffts: Sequence[int] = (1024, 2048, 512, 256, 128),
        hop_lengths: Sequence[int] = (256, 512, 128, 64, 32),
        win_lengths: Sequence[int] = (1024, 2048, 512, 256, 128),
    ):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [
                DiscriminatorSTFT(
                    filters=filters, n_fft=nf, hop_length=hl, win_length=wl
                )
                for nf, hl, wl in zip(n_ffts, hop_lengths, win_lengths)
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        logits, fmaps = [], []
        for disc in self.discriminators:
            l, fm = disc(x)
            logits.append(l)
            fmaps.append(fm)
        return logits, fmaps


def hinge_disc_loss(
    real_logits: list[torch.Tensor], fake_logits: list[torch.Tensor]
) -> torch.Tensor:
    losses = [
        (F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean())
        for r, f in zip(real_logits, fake_logits)
    ]
    return torch.stack(losses).mean()


def hinge_gen_loss(fake_logits: list[torch.Tensor]) -> torch.Tensor:
    return torch.stack([F.relu(1.0 - f).mean() for f in fake_logits]).mean()


def feature_matching_loss(
    real_fmaps: list[list[torch.Tensor]], fake_fmaps: list[list[torch.Tensor]]
) -> torch.Tensor:
    """Normalized L1 feature matching loss (Audiocraft / EnCodec style)."""
    total = 0.0
    count = 0
    for r_fm, f_fm in zip(real_fmaps, fake_fmaps):
        for r, f in zip(r_fm, f_fm):
            r_det = r.detach()
            denom = r_det.abs().mean().clamp_min(1e-6)
            total = total + (r_det - f).abs().mean() / denom
            count += 1
    return total / max(count, 1)


# ---------------------------------------------------------------------------
# Multi-Scale Mel Spectrogram Reconstruction Loss (pure PyTorch, no torchaudio)
# ---------------------------------------------------------------------------

def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int, n_fft: int, n_mels: int, f_min: float = 64.0, f_max: float | None = None
) -> torch.Tensor:
    """Slaney-area-normalized triangular mel filterbank [n_fft // 2 + 1, n_mels]."""
    f_max = f_max or (sample_rate / 2.0)
    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_min = _hz_to_mel(torch.tensor(f_min))
    m_max = _hz_to_mel(torch.tensor(f_max))
    m_pts = torch.linspace(m_min.item(), m_max.item(), n_mels + 2)
    f_pts = _mel_to_hz(m_pts)

    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]  # [n_freqs, n_mels + 2]
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].clamp_min(1e-8)
    up_slopes = slopes[:, 2:] / f_diff[1:].clamp_min(1e-8)
    fb = torch.clamp(torch.minimum(down_slopes, up_slopes), min=0.0)
    # Slaney normalization
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels]).clamp_min(1e-8)
    fb = fb * enorm[None, :]
    return fb


class MultiScaleMelLoss(nn.Module):
    """Multi-scale mel spectrogram L1 + log-L1 loss (Audiocraft msspec range 6..10)."""

    def __init__(
        self,
        sample_rate: int = 24000,
        n_ffts: Sequence[int] = (64, 128, 256, 512, 1024),
        n_mels: int = 64,
        f_min: float = 64.0,
        floor_level: float = 1e-5,
    ):
        super().__init__()
        self.n_ffts = list(n_ffts)
        self.floor_level = floor_level
        for i, nf in enumerate(self.n_ffts):
            self.register_buffer(f"win_{i}", torch.hann_window(nf), persistent=False)
            fb = build_mel_filterbank(sample_rate, nf, min(n_mels, nf // 2), f_min=f_min)
            self.register_buffer(f"fb_{i}", fb, persistent=False)

    def _mel(self, x: torch.Tensor, idx: int) -> torch.Tensor:
        nf = self.n_ffts[idx]
        hop = nf // 4
        win = getattr(self, f"win_{idx}").to(device=x.device, dtype=torch.float32)
        fb = getattr(self, f"fb_{idx}").to(device=x.device, dtype=torch.float32)
        spec = torch.stft(
            x.squeeze(1).float(),
            n_fft=nf,
            hop_length=hop,
            win_length=nf,
            window=win,
            center=True,
            normalized=True,
            return_complex=True,
        )
        mag = spec.abs()  # [B, F, T]
        return torch.einsum("bft,fm->bmt", mag, fb)

    def forward(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        losses = []
        for idx in range(len(self.n_ffts)):
            m_real = self._mel(x, idx)
            m_fake = self._mel(x_hat, idx)
            l1 = (m_real - m_fake).abs().mean()
            log_l1 = (
                torch.log(m_real.clamp_min(self.floor_level))
                - torch.log(m_fake.clamp_min(self.floor_level))
            ).abs().mean()
            losses.append(l1 + log_l1)
        return torch.stack(losses).mean()


# ---------------------------------------------------------------------------
# Run C: Contrastive Predictive Coding (CPC) — verbatim from README (4).md
# ---------------------------------------------------------------------------

class CPCLoss(nn.Module):
    """Causal GRU CPC loss on latent sequence [B, T, D] (Run C & fix ablations).

    Supports three negative sampling modes (`neg_mode`):
      - 'same':   all T frames in the same clip (original README (4).md formulation)
      - 'xbatch': 1 positive + all (B-1)*T frames from OTHER clips in the batch
                  (eliminates same-clip false negatives on repeated phones)
      - 'mixed':  all B*T frames across the entire batch (same-clip + cross-clip;
                  blocks speaker-ID shortcuts while diluting same-clip false negatives)
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        num_steps: int = 2,
        temperature: float = 0.1,
        neg_mode: str = "same",
    ):
        super().__init__()
        assert neg_mode in ("same", "xbatch", "mixed"), f"Unsupported neg_mode={neg_mode}"
        self.num_steps = num_steps
        self.temperature = temperature
        self.neg_mode = neg_mode
        self.gru = nn.GRU(latent_dim, hidden_dim, batch_first=True)
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, latent_dim) for _ in range(num_steps)])

    def forward_with_metrics(self, z: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        batch, frames, dim = z.shape
        context, _ = self.gru(z)
        candidates = F.normalize(z, dim=-1)  # [B, T, D]
        losses = []
        metrics: dict[str, float] = {}

        if self.neg_mode == "same":
            n_choices = frames
            for k, head in enumerate(self.heads, start=1):
                query = F.normalize(head(context[:, :-k]), dim=-1)
                logits = (query @ candidates.transpose(1, 2)) / self.temperature
                labels = torch.arange(k, frames, device=z.device)
                flat_logits = logits.flatten(0, 1)
                flat_labels = labels.repeat(batch)
                loss_k = F.cross_entropy(flat_logits, flat_labels)
                losses.append(loss_k)
                with torch.no_grad():
                    acc_k = (flat_logits.argmax(dim=-1) == flat_labels).float().mean().item()
                    metrics[f"cpc_loss_k{k}"] = round(float(loss_k.item()), 4)
                    metrics[f"cpc_acc_k{k}"] = round(100.0 * acc_k, 2)

        elif self.neg_mode == "xbatch":
            assert batch >= 2, "xbatch negative mode requires batch_size >= 2"
            n_choices = 1 + (batch - 1) * frames
            # Mask picking all b' != b for each batch item b: [B, B-1]
            all_idx = torch.arange(batch, device=z.device)
            other_idx = torch.stack([all_idx[all_idx != b] for b in range(batch)], dim=0)
            # neg_cands: [B, (B-1)*T, D]
            neg_cands = candidates[other_idx].reshape(batch, (batch - 1) * frames, dim)
            for k, head in enumerate(self.heads, start=1):
                query = F.normalize(head(context[:, :-k]), dim=-1)  # [B, T-k, D]
                pos_cand = candidates[:, k:]  # [B, T-k, D]
                pos_logit = (query * pos_cand).sum(dim=-1, keepdim=True) / self.temperature  # [B, T-k, 1]
                neg_logits = (query @ neg_cands.transpose(1, 2)) / self.temperature  # [B, T-k, (B-1)*T]
                logits = torch.cat([pos_logit, neg_logits], dim=-1)  # [B, T-k, 1 + (B-1)*T]
                flat_logits = logits.flatten(0, 1)
                flat_labels = torch.zeros(flat_logits.shape[0], dtype=torch.long, device=z.device)
                loss_k = F.cross_entropy(flat_logits, flat_labels)
                losses.append(loss_k)
                with torch.no_grad():
                    acc_k = (flat_logits.argmax(dim=-1) == flat_labels).float().mean().item()
                    metrics[f"cpc_loss_k{k}"] = round(float(loss_k.item()), 4)
                    metrics[f"cpc_acc_k{k}"] = round(100.0 * acc_k, 2)

        else:  # mixed: all B*T frames in the batch
            n_choices = batch * frames
            flat_cands = candidates.reshape(batch * frames, dim)  # [B*T, D]
            b_offsets = (torch.arange(batch, device=z.device) * frames)[:, None]  # [B, 1]
            for k, head in enumerate(self.heads, start=1):
                query = F.normalize(head(context[:, :-k]), dim=-1)  # [B, T-k, D]
                flat_q = query.reshape(-1, dim)  # [B*(T-k), D]
                flat_logits = (flat_q @ flat_cands.T) / self.temperature  # [B*(T-k), B*T]
                t_targets = torch.arange(k, frames, device=z.device)[None, :]  # [1, T-k]
                flat_labels = (b_offsets + t_targets).reshape(-1)
                loss_k = F.cross_entropy(flat_logits, flat_labels)
                losses.append(loss_k)
                with torch.no_grad():
                    acc_k = (flat_logits.argmax(dim=-1) == flat_labels).float().mean().item()
                    metrics[f"cpc_loss_k{k}"] = round(float(loss_k.item()), 4)
                    metrics[f"cpc_acc_k{k}"] = round(100.0 * acc_k, 2)

        total = torch.stack(losses).mean()
        metrics["cpc_mi_nats"] = round(math.log(n_choices) - float(total.item()), 4)
        return total, metrics

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        loss, _ = self.forward_with_metrics(z)
        return loss


# ---------------------------------------------------------------------------
# Run B: WavLM Distillation Loss (Moshi Sec 3.3.2 & CALM Sec 5.1)
# ---------------------------------------------------------------------------

def _resample_24k_to_16k_fft(wav_24k: torch.Tensor) -> torch.Tensor:
    """Fast GPU resampling from 24 kHz -> 16 kHz (exact 2/3 ratio via rFFT)."""
    # wav_24k: [B, L] where L is multiple of 3 (e.g. 96000 -> 64000)
    B, L = wav_24k.shape
    target_len = (L * 2) // 3
    x = wav_24k.float()
    X = torch.fft.rfft(x, dim=-1)
    n_bins = target_len // 2 + 1
    Y = X[..., :n_bins] * (target_len / L)
    return torch.fft.irfft(Y, n=target_len, dim=-1)


class WavLMDistillLoss(nn.Module):
    """Frozen WavLM-Large cosine distillation loss onto the full 32-D latent mean (Run B).

    Follows Moshi Sec 3.3.2 & CALM Sec 5.1:
      - Downsample 24 kHz audio -> 16 kHz
      - Extract 50 Hz, 1024-D features from frozen microsoft/wavlm-large
      - Non-causal average pooling (kernel_size=8, stride=4) -> 12.5 Hz
      - Trainable Linear(32 -> 1024) on posterior mean mu
      - Cosine distance: (1 - cos_sim(proj(mu), target)).mean()
    """

    def __init__(
        self,
        latent_dim: int = 32,
        model_name: str = "microsoft/wavlm-large",
        layer: int = -1,
        cache_dir: str | None = None,
    ):
        super().__init__()
        from transformers import WavLMModel

        self.layer = layer
        self.teacher = WavLMModel.from_pretrained(model_name, cache_dir=cache_dir)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

        teacher_dim = self.teacher.config.hidden_size
        self.proj = nn.Linear(latent_dim, teacher_dim)

    def train(self, mode: bool = True):
        # Always keep frozen teacher in eval mode
        super().train(mode)
        self.teacher.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.proj.parameters())

    @torch.no_grad()
    def extract_target(self, wav_24k: torch.Tensor, target_frames: int) -> torch.Tensor:
        # wav_24k: [B, 1, L]
        wav_16k = _resample_24k_to_16k_fft(wav_24k.squeeze(1))
        # WavLM standard input normalization (zero-mean unit-var per utterance)
        mean = wav_16k.mean(dim=-1, keepdim=True)
        var = wav_16k.var(dim=-1, keepdim=True, unbiased=False)
        wav_16k = (wav_16k - mean) / torch.sqrt(var + 1e-7)

        use_amp = wav_16k.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = self.teacher(
                wav_16k, output_hidden_states=(self.layer != -1), return_dict=True
            )
            if self.layer == -1:
                feats = out.last_hidden_state  # [B, T_50, 1024]
            else:
                feats = out.hidden_states[self.layer]

        # Non-causal average pooling: kernel=8, stride=4 (50 Hz -> 12.5 Hz)
        # Pad symmetrically by 2 on each side so ~200 frames -> 50 frames
        feats_t = feats.float().transpose(1, 2)  # [B, 1024, T_50]
        needed_in = (target_frames - 1) * 4 + 8
        total_pad = max(0, needed_in - feats_t.shape[-1])
        pad_left = total_pad // 2
        pad_right = total_pad - pad_left
        if total_pad > 0:
            feats_t = F.pad(feats_t, (pad_left, pad_right), mode="replicate")
        pooled = F.avg_pool1d(feats_t, kernel_size=8, stride=4)  # [B, 1024, >=target_frames]
        pooled = pooled[..., :target_frames].transpose(1, 2).contiguous()  # [B, T, 1024]
        return pooled

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        target = self.extract_target(wav_24k, target_frames=mu.shape[1])
        pred = self.proj(mu)
        cos = F.cosine_similarity(pred, target, dim=-1)
        return (1.0 - cos).mean()


# ---------------------------------------------------------------------------
# Exp 3 Fix #1: Teacher-Free Voice-Shifted Consistency (Pitch + Formant + EQ)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _phase_vocoder_stretch_1d(
    wav_1d: torch.Tensor, target_len: int, n_fft: int = 1024, hop: int = 256
) -> torch.Tensor:
    """Fast GPU phase-vocoder time stretch of a 1D waveform to exact target_len."""
    device = wav_1d.device
    win = torch.hann_window(n_fft, device=device, dtype=torch.float32)
    spec = torch.stft(
        wav_1d.float(),
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        return_complex=True,
    )  # [F, T_in]
    n_freq, t_in = spec.shape
    if t_in < 2:
        return F.interpolate(
            wav_1d.view(1, 1, -1), size=target_len, mode="linear", align_corners=False
        ).view(-1)

    t_out = max(2, int(round(t_in * (target_len / max(wav_1d.shape[-1], 1)))))
    time_steps = torch.linspace(0.0, t_in - 1.0001, t_out, device=device, dtype=torch.float32)
    idx0 = time_steps.long().clamp(0, t_in - 2)
    frac = (time_steps - idx0.float()).unsqueeze(0)  # [1, t_out]

    mag = spec.abs()
    angle = spec.angle()
    # Expected phase advance per hop
    omega = 2.0 * math.pi * hop * torch.arange(n_freq, device=device, dtype=torch.float32) / n_fft

    dphi = angle[:, 1:] - angle[:, :-1] - omega.unsqueeze(1)
    dphi = dphi - 2.0 * math.pi * torch.round(dphi / (2.0 * math.pi))
    phase_inc = dphi + omega.unsqueeze(1)  # [F, t_in - 1]

    mag_out = (1.0 - frac) * mag[:, idx0] + frac * mag[:, idx0 + 1]
    inc_out = phase_inc[:, idx0]
    phase_acc = torch.cumsum(inc_out, dim=1)
    phase_acc = phase_acc - phase_acc[:, :1] + angle[:, :1]

    spec_out = torch.polar(mag_out, phase_acc)
    out = torch.istft(
        spec_out,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        length=target_len,
    )
    return out


@torch.no_grad()
def voice_shift_batch(wav_24k: torch.Tensor) -> torch.Tensor:
    """Create time-aligned 'fake second speaker' copies via pitch+formant shift + spectral EQ tilt.

    Preserves exact millisecond phonetic timing so frame t matches frame t of wav_24k.
    """
    B, C, L = wav_24k.shape
    device = wav_24k.device
    shifted = []
    for b in range(B):
        # Shift pitch & formants noticeably up (+10..28%) or down (-10..22%)
        if torch.rand((), device=device).item() < 0.5:
            alpha = 0.78 + 0.12 * torch.rand((), device=device).item()
        else:
            alpha = 1.10 + 0.18 * torch.rand((), device=device).item()

        x = wav_24k[b, 0].float()
        # 1) Resample by 1/alpha -> shifts BOTH pitch & formants by alpha
        l_res = max(2048, int(round(L / alpha)))
        x_res = F.interpolate(
            x.view(1, 1, L), size=l_res, mode="linear", align_corners=False
        ).view(-1)
        # 2) Phase-vocoder stretch back to exact length L -> restores exact timing!
        y = _phase_vocoder_stretch_1d(x_res, target_len=L)

        # 3) Random spectral tilt (-6..+6 dB across spectrum) to alter voice/mic timbre
        Y = torch.fft.rfft(y)
        tilt_db = -6.0 + 12.0 * torch.rand((), device=device).item()
        freqs = torch.linspace(0.0, 1.0, Y.shape[-1], device=device)
        eq = torch.pow(10.0, (tilt_db * (freqs - 0.5)) / 20.0)
        y = torch.fft.irfft(Y * eq, n=L)

        # Match RMS roughly and clamp
        rms_in = x.pow(2).mean().sqrt().clamp_min(1e-4)
        rms_out = y.pow(2).mean().sqrt().clamp_min(1e-4)
        gain = 0.8 + 0.4 * torch.rand((), device=device).item()
        y = (y * (rms_in / rms_out) * gain).clamp(-1.0, 1.0)
        shifted.append(y)

    return torch.stack(shifted, dim=0).unsqueeze(1)  # [B, 1, L]


class VoiceShiftContrastiveLoss(nn.Module):
    """Exp 3 Fix #1: Teacher-free cross-voice InfoNCE with random RoPE time-offset.

    Matches online mu(wav_orig)[b, t] to EMA target mu(voice_shift(wav_orig))[b, t + delta_b]
    against all B*T frames in the batch:
      - Voice shift forces speaker invariance (same phonemes, different voice)
      - Random prefix offset delta_b in [2, max_offset] frames makes RoPE clock cheating impossible
      - In-batch InfoNCE prevents representation collapse
    """

    def __init__(self, temperature: float = 0.1, max_offset_frames: int = 12, frame_size: int = 1920):
        super().__init__()
        self.temperature = temperature
        self.max_offset_frames = max_offset_frames
        self.frame_size = frame_size

    def forward_with_metrics(
        self,
        mu_online: torch.Tensor,
        wav_24k: torch.Tensor,
        ema_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu_online.shape
        device = wav_24k.device

        with torch.no_grad():
            wav_shift = voice_shift_batch(wav_24k)
            # Prepend random delta_b frames of quiet noise so RoPE positions differ from wav_orig!
            deltas = torch.randint(2, self.max_offset_frames + 1, (B,), device=device)
            padded = []
            for b in range(B):
                dl = int(deltas[b].item()) * self.frame_size
                dr = (self.max_offset_frames - int(deltas[b].item())) * self.frame_size
                pre = torch.randn(1, dl, device=device) * 1e-4
                post = torch.randn(1, dr, device=device) * 1e-4
                padded.append(torch.cat([pre, wav_shift[b], post], dim=-1))
            wav_shift_pad = torch.stack(padded, dim=0)  # [B, 1, (T + max_offset)*1920]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
                mu_shift_full, _ = ema_model.encode_posterior(wav_shift_pad)
            mu_shift_full = mu_shift_full.float()

            # Slice back exact time-aligned frames [B, T, D]
            aligned = [mu_shift_full[b, int(deltas[b].item()) : int(deltas[b].item()) + T] for b in range(B)]
            mu_target = torch.stack(aligned, dim=0)  # [B, T, D]

        q = F.normalize(mu_online.reshape(B * T, D), dim=-1)
        k = F.normalize(mu_target.reshape(B * T, D), dim=-1)
        logits = (q @ k.T) / self.temperature  # [B*T, B*T]
        labels = torch.arange(B * T, device=device)
        loss = F.cross_entropy(logits, labels)

        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            pos_cos = (q * k).sum(dim=-1).mean().item()
        metrics = {
            "vshift_acc": round(100.0 * acc, 2),
            "vshift_pos_cos": round(float(pos_cos), 4),
            "vshift_mi_nats": round(math.log(B * T) - float(loss.item()), 4),
        }
        return loss, metrics


# ---------------------------------------------------------------------------
# Exp 3 Fix #3: Teacher-Free Masked EMA Prediction on 32-D Bottleneck
# ---------------------------------------------------------------------------

class MaskedEMAPredictionLoss(nn.Module):
    """Exp 3 Fix #3: Mini-Data2Vec / HuBERT masked span prediction on 32-D mu.

    Zeros out contiguous 3-5 frame (240-400 ms) audio spans (~40% of clip), encodes
    the masked audio with the online encoder, and predicts clean EMA targets ONLY on
    masked positions via in-batch InfoNCE (blocks collapse & timestamp shortcuts).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        mask_prob: float = 0.40,
        min_span: int = 3,
        max_span: int = 5,
        temperature: float = 0.1,
        frame_size: int = 1920,
    ):
        super().__init__()
        self.mask_prob = mask_prob
        self.min_span = min_span
        self.max_span = max_span
        self.temperature = temperature
        self.frame_size = frame_size
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def _sample_span_mask(self, batch: int, frames: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(batch, frames, dtype=torch.bool, device=device)
        target_masked = max(self.min_span, int(round(frames * self.mask_prob)))
        for b in range(batch):
            covered = 0
            attempts = 0
            while covered < target_masked and attempts < 20:
                span = int(torch.randint(self.min_span, self.max_span + 1, (1,)).item())
                # Keep first 2 frames unmasked so causal context exists
                start = int(torch.randint(2, max(3, frames - span + 1), (1,)).item())
                mask[b, start : start + span] = True
                covered = int(mask[b].sum().item())
                attempts += 1
        return mask

    def forward_with_metrics(
        self,
        wav_24k: torch.Tensor,
        online_model: nn.Module,
        ema_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, C, L = wav_24k.shape
        device = wav_24k.device
        T = L // self.frame_size

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
                mu_target, _ = ema_model.encode_posterior(wav_24k)
            mu_target = mu_target.float()  # [B, T, 32]

            mask = self._sample_span_mask(B, T, device)  # [B, T]
            audio_mask = mask.repeat_interleave(self.frame_size, dim=1)[:, :L].unsqueeze(1)
            wav_masked = wav_24k.masked_fill(audio_mask, 0.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            mu_masked, _ = online_model.encode_posterior(wav_masked)
        pred = self.predictor(mu_masked.float())  # [B, T, 32]

        flat_mask = mask.reshape(-1)
        flat_idx = torch.nonzero(flat_mask, as_tuple=False).squeeze(1)
        q = F.normalize(pred.reshape(B * T, -1)[flat_idx], dim=-1)  # [M, 32]
        k = F.normalize(mu_target.reshape(B * T, -1), dim=-1)  # [B*T, 32]
        logits = (q @ k.T) / self.temperature  # [M, B*T]
        loss = F.cross_entropy(logits, flat_idx)

        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == flat_idx).float().mean().item()
            pos_cos = (q * k[flat_idx]).sum(dim=-1).mean().item()
        metrics = {
            "mask_acc": round(100.0 * acc, 2),
            "mask_pos_cos": round(float(pos_cos), 4),
            "mask_mi_nats": round(math.log(B * T) - float(loss.item()), 4),
            "mask_frac": round(float(mask.float().mean().item()), 3),
        }
        return loss, metrics


# ---------------------------------------------------------------------------
# Exp 4: Non-Contrastive Voice-Shift, BEST-RQ, and HuBERT-Iter1 CMVN-MFCC K-Means
# ---------------------------------------------------------------------------

def _sample_span_mask(
    batch: int, frames: int, device: torch.device, mask_prob: float = 0.40, min_span: int = 2, max_span: int = 4
) -> torch.Tensor:
    mask = torch.zeros(batch, frames, dtype=torch.bool, device=device)
    target_masked = max(min_span, int(round(frames * mask_prob)))
    for b in range(batch):
        covered = 0
        attempts = 0
        while covered < target_masked and attempts < 25:
            span = int(torch.randint(min_span, max_span + 1, (1,)).item())
            start = int(torch.randint(2, max(3, frames - span + 1), (1,)).item())
            mask[b, start : start + span] = True
            covered = int(mask[b].sum().item())
            attempts += 1
    return mask


class VoiceShiftCosineLoss(nn.Module):
    """Exp 4 Fix #1: Non-contrastive Voice-Shift alignment (NO InfoNCE negatives!).

    In a VAE audio codec, waveform reconstruction already prevents representation collapse,
    so dropping InfoNCE negatives removes frame-repulsion while keeping full voice invariance
    + random RoPE prefix shift (zero clock cheat).
    """

    def __init__(self, max_offset_frames: int = 12, frame_size: int = 1920):
        super().__init__()
        self.max_offset_frames = max_offset_frames
        self.frame_size = frame_size

    def forward_with_metrics(
        self,
        mu_online: torch.Tensor,
        wav_24k: torch.Tensor,
        ema_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu_online.shape
        device = wav_24k.device

        with torch.no_grad():
            wav_shift = voice_shift_batch(wav_24k)
            deltas = torch.randint(2, self.max_offset_frames + 1, (B,), device=device)
            padded = []
            for b in range(B):
                dl = int(deltas[b].item()) * self.frame_size
                dr = (self.max_offset_frames - int(deltas[b].item())) * self.frame_size
                pre = torch.randn(1, dl, device=device) * 1e-4
                post = torch.randn(1, dr, device=device) * 1e-4
                padded.append(torch.cat([pre, wav_shift[b], post], dim=-1))
            wav_shift_pad = torch.stack(padded, dim=0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
                mu_shift_full, _ = ema_model.encode_posterior(wav_shift_pad)
            mu_shift_full = mu_shift_full.float()
            aligned = [mu_shift_full[b, int(deltas[b].item()) : int(deltas[b].item()) + T] for b in range(B)]
            mu_target = torch.stack(aligned, dim=0)

        cos = F.cosine_similarity(mu_online, mu_target, dim=-1)
        loss = (1.0 - cos).mean()
        metrics = {
            "vshift_pos_cos": round(float(cos.detach().mean().item()), 4),
        }
        return loss, metrics


class BestRQLoss(nn.Module):
    """Exp 4 Fix #2: BEST-RQ (Chiu et al. 2022) masked discrete random-codebook prediction.

    Teacher-free clustering:
      - Computes 80-bin log-Mel at 50 Hz, applies per-clip CMVN (speaker/channel normalization),
        and stacks 4 consecutive 20 ms frames -> 320-D per 80 ms frame (12.5 Hz).
      - Projects with a frozen random matrix -> nearest neighbor in frozen random codebook (K=512).
      - Trains Linear(32 -> 512) on BOTH masked mu (1.0x) and clean mu (0.5x) via cross-entropy.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        sample_rate: int = 24000,
        n_mels: int = 80,
        codebook_size: int = 512,
        proj_dim: int = 16,
        mask_prob: float = 0.40,
        frame_size: int = 1920,
        seed: int = 1337,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.mask_prob = mask_prob
        self.frame_size = frame_size
        self.n_fft = 1024
        self.hop_50hz = frame_size // 4  # 480 samples = 20 ms

        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        fb = build_mel_filterbank(sample_rate, self.n_fft, n_mels, f_min=64.0, f_max=8000.0)
        self.register_buffer("mel_fb", fb, persistent=False)

        g = torch.Generator().manual_seed(seed)
        in_dim = n_mels * 4
        proj = torch.empty(in_dim, proj_dim)
        nn.init.xavier_uniform_(proj, generator=g)
        codebook = F.normalize(torch.randn(codebook_size, proj_dim, generator=g), dim=-1)
        self.register_buffer("rand_proj", proj)
        self.register_buffer("codebook", codebook)

        self.classifier = nn.Linear(latent_dim, codebook_size)

    @torch.no_grad()
    def extract_targets(self, wav_24k: torch.Tensor, target_frames: int) -> torch.Tensor:
        # wav_24k: [B, 1, L] -> 50 Hz log-Mel -> per-clip CMVN -> stack 4 -> 12.5 Hz [B, T, 320]
        device = wav_24k.device
        spec = torch.stft(
            wav_24k.squeeze(1).float(),
            n_fft=self.n_fft,
            hop_length=self.hop_50hz,
            win_length=self.n_fft,
            window=self.window.to(device=device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        mag = spec.abs()
        mel = torch.einsum("bft,fm->btm", mag, self.mel_fb.to(device=device, dtype=torch.float32))
        log_mel = torch.log(mel.clamp_min(1e-5))  # [B, T_50, 80]

        # Trim/pad to exact 4 * target_frames
        need = target_frames * 4
        if log_mel.shape[1] >= need:
            log_mel = log_mel[:, :need]
        else:
            log_mel = F.pad(log_mel, (0, 0, 0, need - log_mel.shape[1]), mode="replicate")

        # Per-clip CMVN strips constant speaker/mic coloration
        mean = log_mel.mean(dim=1, keepdim=True)
        std = log_mel.std(dim=1, keepdim=True).clamp_min(1e-5)
        log_mel = (log_mel - mean) / std

        stacked = log_mel.reshape(wav_24k.shape[0], target_frames, -1)  # [B, T, 320]
        proj = F.normalize(stacked @ self.rand_proj.to(device), dim=-1)  # [B, T, 16]
        # Nearest neighbor in frozen random unit codebook = max cosine similarity
        sims = proj @ self.codebook.to(device).T  # [B, T, K]
        return sims.argmax(dim=-1)  # [B, T]

    def forward_with_metrics(
        self,
        mu_clean: torch.Tensor,
        wav_24k: torch.Tensor,
        online_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, _ = mu_clean.shape
        device = wav_24k.device
        L = wav_24k.shape[-1]

        targets = self.extract_targets(wav_24k, target_frames=T)  # [B, T]
        mask = _sample_span_mask(B, T, device, mask_prob=self.mask_prob)
        audio_mask = mask.repeat_interleave(self.frame_size, dim=1)[:, :L].unsqueeze(1)
        wav_masked = wav_24k.masked_fill(audio_mask, 0.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            mu_masked, _ = online_model.encode_posterior(wav_masked)
        logits_masked = self.classifier(mu_masked.float())  # [B, T, K]
        logits_clean = self.classifier(mu_clean.float())

        loss_mask = F.cross_entropy(logits_masked[mask], targets[mask])
        loss_clean = F.cross_entropy(logits_clean.reshape(-1, self.codebook_size), targets.reshape(-1))
        total = loss_mask + 0.5 * loss_clean

        with torch.no_grad():
            acc_mask = (logits_masked[mask].argmax(dim=-1) == targets[mask]).float().mean().item()
            acc_clean = (logits_clean.argmax(dim=-1) == targets).float().mean().item()
            uniq_codes = int(targets.unique().numel())
        metrics = {
            "bestrq_loss_mask": round(float(loss_mask.item()), 4),
            "bestrq_loss_clean": round(float(loss_clean.item()), 4),
            "bestrq_mask_acc": round(100.0 * acc_mask, 2),
            "bestrq_clean_acc": round(100.0 * acc_clean, 2),
            "bestrq_batch_codes": uniq_codes,
        }
        return total, metrics


class CMVNMFCCExtractor(nn.Module):
    """Pure-PyTorch 39-D CMVN MFCC extractor at 12.5 Hz (13 MFCCs + delta + delta-delta)."""

    def __init__(
        self,
        sample_rate: int = 24000,
        n_mels: int = 64,
        n_mfcc: int = 13,
        frame_size: int = 1920,
    ):
        super().__init__()
        self.n_fft = 1024
        self.hop_50hz = frame_size // 4  # 480 samples = 20 ms
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        fb = build_mel_filterbank(sample_rate, self.n_fft, n_mels, f_min=64.0, f_max=8000.0)
        self.register_buffer("mel_fb", fb, persistent=False)

        # Orthonormal DCT-II matrix [n_mels, n_mfcc]
        n = torch.arange(n_mels, dtype=torch.float32)[:, None]
        k = torch.arange(n_mfcc, dtype=torch.float32)[None, :]
        dct = torch.cos(math.pi * (n + 0.5) * k / n_mels) * math.sqrt(2.0 / n_mels)
        dct[:, 0] /= math.sqrt(2.0)
        self.register_buffer("dct", dct, persistent=False)

    @staticmethod
    def _delta(x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C] -> central difference with replicate edges
        x_p = F.pad(x.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
        return 0.5 * (x_p[:, 2:] - x_p[:, :-2])

    @torch.no_grad()
    def forward(self, wav_24k: torch.Tensor) -> torch.Tensor:
        # wav_24k: [B, 1, L] -> [B, T_12.5Hz, 39]
        device = wav_24k.device
        target_frames = wav_24k.shape[-1] // (self.hop_50hz * 4)
        spec = torch.stft(
            wav_24k.squeeze(1).float(),
            n_fft=self.n_fft,
            hop_length=self.hop_50hz,
            win_length=self.n_fft,
            window=self.window.to(device=device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        mag = spec.abs()
        mel = torch.einsum("bft,fm->btm", mag, self.mel_fb.to(device=device, dtype=torch.float32))
        log_mel = torch.log(mel.clamp_min(1e-5))  # [B, T_50, 64]

        # Average pool 50 Hz -> 12.5 Hz (non-causal 4-frame window matching 80 ms frame)
        need = target_frames * 4
        if log_mel.shape[1] >= need:
            log_mel = log_mel[:, :need]
        else:
            log_mel = F.pad(log_mel, (0, 0, 0, need - log_mel.shape[1]), mode="replicate")
        log_mel_12 = log_mel.reshape(wav_24k.shape[0], target_frames, 4, -1).mean(dim=2)  # [B, T, 64]

        mfcc = log_mel_12 @ self.dct.to(device=device, dtype=torch.float32)  # [B, T, 13]
        d1 = self._delta(mfcc)
        d2 = self._delta(d1)
        feat = torch.cat([mfcc, d1, d2], dim=-1)  # [B, T, 39]

        # Per-utterance CMVN (strips constant speaker vocal tract & mic bias)
        mean = feat.mean(dim=1, keepdim=True)
        std = feat.std(dim=1, keepdim=True).clamp_min(1e-5)
        return (feat - mean) / std


class CMVNMFCCKMeansLoss(nn.Module):
    """Exp 4 Fix #3: Teacher-free HuBERT Iter-1 masked cluster prediction on 39-D CMVN MFCCs.

    Uses offline K-means centroids fitted on train-clean-100 CMVN MFCCs (zero pretrained
    neural teacher, zero labels) and predicts discrete cluster IDs from masked + clean mu.
    """

    def __init__(
        self,
        centroids_path: str,
        latent_dim: int = 32,
        sample_rate: int = 24000,
        mask_prob: float = 0.40,
        frame_size: int = 1920,
        clean_weight: float = 0.5,
        bidir_mask_head: bool = False,
        bidir_dim: int = 128,
        bidir_layers: int = 2,
    ):
        super().__init__()
        ckpt = torch.load(centroids_path, map_location="cpu", weights_only=False)
        centroids = ckpt["centroids"].float()  # [K, 39]
        self.num_clusters = centroids.shape[0]
        self.mask_prob = mask_prob
        self.frame_size = frame_size
        self.clean_weight = clean_weight
        self.bidir_mask_head = bidir_mask_head

        self.extractor = CMVNMFCCExtractor(sample_rate=sample_rate, frame_size=frame_size)
        self.register_buffer("centroids", centroids)
        self.register_buffer("c_norm", centroids.pow(2).sum(dim=-1))
        self.classifier = nn.Linear(latent_dim, self.num_clusters)

        if bidir_mask_head:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=bidir_dim,
                nhead=4,
                dim_feedforward=bidir_dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.bidir_in = nn.Linear(latent_dim, bidir_dim)
            self.bidir_tr = nn.TransformerEncoder(enc_layer, num_layers=bidir_layers)
            self.bidir_out = nn.Linear(bidir_dim, self.num_clusters)
            self.bidir_pos = nn.Parameter(torch.randn(1, 256, bidir_dim) * 0.02)
        else:
            self.bidir_in = None
            self.bidir_tr = None
            self.bidir_out = None
            self.bidir_pos = None

    def trainable_parameters(self) -> list[nn.Parameter]:
        params = list(self.classifier.parameters())
        if self.bidir_mask_head:
            assert self.bidir_in is not None and self.bidir_tr is not None
            assert self.bidir_out is not None and self.bidir_pos is not None
            params += list(self.bidir_in.parameters())
            params += list(self.bidir_tr.parameters())
            params += list(self.bidir_out.parameters())
            params.append(self.bidir_pos)
        return params

    @torch.no_grad()
    def extract_targets(self, wav_24k: torch.Tensor) -> torch.Tensor:
        feat = self.extractor(wav_24k)  # [B, T, 39]
        c = self.centroids.to(feat.device)
        cn = self.c_norm.to(feat.device)
        dists = feat.pow(2).sum(dim=-1, keepdim=True) + cn[None, None, :] - 2.0 * (feat @ c.T)
        return dists.argmin(dim=-1)  # [B, T]

    def forward_with_metrics(
        self,
        mu_clean: torch.Tensor,
        wav_24k: torch.Tensor,
        online_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, _ = mu_clean.shape
        device = wav_24k.device
        L = wav_24k.shape[-1]

        targets = self.extract_targets(wav_24k)  # [B, T]
        mask = _sample_span_mask(B, T, device, mask_prob=self.mask_prob)
        audio_mask = mask.repeat_interleave(self.frame_size, dim=1)[:, :L].unsqueeze(1)
        wav_masked = wav_24k.masked_fill(audio_mask, 0.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            mu_masked, _ = online_model.encode_posterior(wav_masked)
        mu_masked_f = mu_masked.float()
        if self.bidir_mask_head:
            assert self.bidir_in is not None and self.bidir_tr is not None
            assert self.bidir_out is not None and self.bidir_pos is not None
            h_bi = self.bidir_in(mu_masked_f) + self.bidir_pos[:, :T, :]
            h_bi = self.bidir_tr(h_bi)
            logits_masked = self.bidir_out(h_bi)
        else:
            logits_masked = self.classifier(mu_masked_f)

        loss_mask = F.cross_entropy(logits_masked[mask], targets[mask])
        if self.clean_weight > 0.0:
            logits_clean = self.classifier(mu_clean.float())
            loss_clean = F.cross_entropy(logits_clean.reshape(-1, self.num_clusters), targets.reshape(-1))
            total = loss_mask + self.clean_weight * loss_clean
            with torch.no_grad():
                acc_clean = (logits_clean.argmax(dim=-1) == targets).float().mean().item()
                lc_val = float(loss_clean.item())
        else:
            total = loss_mask
            acc_clean = 0.0
            lc_val = 0.0

        with torch.no_grad():
            acc_mask = (logits_masked[mask].argmax(dim=-1) == targets[mask]).float().mean().item()
            uniq = int(targets.unique().numel())
        metrics = {
            "km_loss_mask": round(float(loss_mask.item()), 4),
            "km_loss_clean": round(lc_val, 4),
            "km_mask_acc": round(100.0 * acc_mask, 2),
            "km_clean_acc": round(100.0 * acc_clean, 2),
            "km_batch_codes": uniq,
        }
        return total, metrics


# ---------------------------------------------------------------------------
# Exp 5: Teacher-Free HuBERT Iter-2 Self-Distillation (K-means on Iter-1 mu)
# ---------------------------------------------------------------------------

class Iter2KMeansLoss(nn.Module):
    """Exp 5/6: HuBERT Iteration-2 discrete cluster prediction using our own Iter-1 encoder.

    100% teacher-free (no external pretrained model):
      - Loads frozen Iter-1 PocketMimiVAE encoder (trained via CMVN-MFCC k-means in Exp 4).
      - Extracts CMVN-normalized 32-D mu -> nearest neighbor in K=256 Iter-2 centroids.
      - Trains Linear(32 -> K) on clean mu (0.5x) so 32-D mu stays linearly phonetic.
      - Trains masked mu (1.0x) via either the shared linear classifier or an optional
        training-only 2-layer bidirectional Transformer head (`bidir_mask_head=True`,
        dropped at inference so the tokenizer stays 100% strictly causal!).
    """

    def __init__(
        self,
        centroids_path: str,
        iter1_ckpt: str | None = None,
        latent_dim: int = 32,
        mask_prob: float = 0.40,
        frame_size: int = 1920,
        clean_weight: float = 0.5,
        bidir_mask_head: bool = False,
        bidir_dim: int = 128,
        bidir_layers: int = 2,
    ):
        super().__init__()
        from mimi_vae import MimiVAEConfig, PocketMimiVAE

        km_ckpt = torch.load(centroids_path, map_location="cpu", weights_only=False)
        centroids = km_ckpt["centroids"].float()  # [K, 32]
        self.num_clusters = centroids.shape[0]
        self.mask_prob = mask_prob
        self.frame_size = frame_size
        self.clean_weight = clean_weight
        self.bidir_mask_head = bidir_mask_head

        t_path = iter1_ckpt or km_ckpt["iter1_ckpt"]
        t_ckpt = torch.load(t_path, map_location="cpu", weights_only=False)
        state_key = "ema_model" if "ema_model" in t_ckpt else "model"
        has_spk = any(k.startswith("spk_proj.") for k in t_ckpt[state_key].keys())
        cfg = MimiVAEConfig.pocket(use_speaker_branch=has_spk)
        self.iter1_teacher = PocketMimiVAE(cfg)
        self.iter1_teacher.load_state_dict(t_ckpt[state_key])
        self.iter1_teacher.eval()
        for p in self.iter1_teacher.parameters():
            p.requires_grad_(False)

        self.register_buffer("centroids", centroids)
        self.register_buffer("c_norm", centroids.pow(2).sum(dim=-1))
        self.classifier = nn.Linear(latent_dim, self.num_clusters)

        if bidir_mask_head:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=bidir_dim,
                nhead=4,
                dim_feedforward=bidir_dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.bidir_in = nn.Linear(latent_dim, bidir_dim)
            self.bidir_tr = nn.TransformerEncoder(enc_layer, num_layers=bidir_layers)
            self.bidir_out = nn.Linear(bidir_dim, self.num_clusters)
            # Learned positional embeddings for 4s (50-frame) crops
            self.bidir_pos = nn.Parameter(torch.randn(1, 256, bidir_dim) * 0.02)
        else:
            self.bidir_in = None
            self.bidir_tr = None
            self.bidir_out = None
            self.bidir_pos = None

    def trainable_parameters(self) -> list[nn.Parameter]:
        params = list(self.classifier.parameters())
        if self.bidir_mask_head:
            assert self.bidir_in is not None and self.bidir_tr is not None
            assert self.bidir_out is not None and self.bidir_pos is not None
            params += list(self.bidir_in.parameters())
            params += list(self.bidir_tr.parameters())
            params += list(self.bidir_out.parameters())
            params.append(self.bidir_pos)
        return params

    def train(self, mode: bool = True):
        super().train(mode)
        self.iter1_teacher.eval()
        return self

    @torch.no_grad()
    def extract_targets(self, wav_24k: torch.Tensor, use_amp: bool = True) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and wav_24k.is_cuda):
            mu_t, _ = self.iter1_teacher.encode_posterior(wav_24k)
        mu_t = mu_t.float()  # [B, T, 32]
        # Per-utterance CMVN strips residual constant speaker bias
        mu_t = (mu_t - mu_t.mean(dim=1, keepdim=True)) / mu_t.std(dim=1, keepdim=True).clamp_min(1e-5)
        c = self.centroids.to(mu_t.device)
        cn = self.c_norm.to(mu_t.device)
        dists = mu_t.pow(2).sum(dim=-1, keepdim=True) + cn[None, None, :] - 2.0 * (mu_t @ c.T)
        return dists.argmin(dim=-1)  # [B, T]

    def forward_with_metrics(
        self,
        mu_clean: torch.Tensor,
        wav_24k: torch.Tensor,
        online_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, _ = mu_clean.shape
        device = wav_24k.device
        L = wav_24k.shape[-1]

        targets = self.extract_targets(wav_24k, use_amp=use_amp)  # [B, T]
        mask = _sample_span_mask(B, T, device, mask_prob=self.mask_prob)
        audio_mask = mask.repeat_interleave(self.frame_size, dim=1)[:, :L].unsqueeze(1)
        wav_masked = wav_24k.masked_fill(audio_mask, 0.0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            mu_masked, _ = online_model.encode_posterior(wav_masked)
        mu_masked_f = mu_masked.float()

        if self.bidir_mask_head:
            assert self.bidir_in is not None and self.bidir_tr is not None
            assert self.bidir_out is not None and self.bidir_pos is not None
            h_bi = self.bidir_in(mu_masked_f) + self.bidir_pos[:, :T, :]
            h_bi = self.bidir_tr(h_bi)
            logits_masked = self.bidir_out(h_bi)
        else:
            logits_masked = self.classifier(mu_masked_f)

        loss_mask = F.cross_entropy(logits_masked[mask], targets[mask])
        if self.clean_weight > 0.0:
            logits_clean = self.classifier(mu_clean.float())
            loss_clean = F.cross_entropy(logits_clean.reshape(-1, self.num_clusters), targets.reshape(-1))
            total = loss_mask + self.clean_weight * loss_clean
            with torch.no_grad():
                acc_clean = (logits_clean.argmax(dim=-1) == targets).float().mean().item()
                lc_val = float(loss_clean.item())
        else:
            total = loss_mask
            acc_clean = 0.0
            lc_val = 0.0

        with torch.no_grad():
            acc_mask = (logits_masked[mask].argmax(dim=-1) == targets[mask]).float().mean().item()
            uniq = int(targets.unique().numel())
        metrics = {
            "iter2_loss_mask": round(float(loss_mask.item()), 4),
            "iter2_loss_clean": round(lc_val, 4),
            "iter2_mask_acc": round(100.0 * acc_mask, 2),
            "iter2_clean_acc": round(100.0 * acc_clean, 2),
            "iter2_batch_codes": uniq,
        }
        return total, metrics


# ---------------------------------------------------------------------------
# Exp 7: Self-Trained Teacher-Free Mini-HuBERT Cosine Distillation
# ---------------------------------------------------------------------------

class MiniHuBERTDistillLoss(nn.Module):
    """Exact Pocket TTS cosine distillation using our own 15M self-trained Mini-HuBERT.

    Zero pretrained external models, zero external data (trained from scratch on train-clean-100):
      - Extracts 50 Hz layer-6 features from frozen self-trained MiniHuBERT
      - Non-causal average pool (k=8, s=4) -> 12.5 Hz (exact same pooling as WavLM in Moshi!)
      - Trainable Linear(32 -> 384) + cosine distance (1 - cos_sim).mean()
    """

    def __init__(self, ckpt_path: str, latent_dim: int = 32):
        super().__init__()
        from train_mini_hubert import MiniHuBERT

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.extract_layer = int(ckpt.get("extract_layer", 6))
        self.teacher = MiniHuBERT(
            d_model=int(ckpt["d_model"]),
            nhead=int(ckpt["nhead"]),
            num_layers=int(ckpt["num_layers"]),
            num_clusters=int(ckpt["num_clusters"]),
        )
        self.teacher.load_state_dict(ckpt["model"])
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.proj = nn.Linear(latent_dim, int(ckpt["d_model"]))

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.proj.parameters())

    @torch.no_grad()
    def extract_target(self, wav_24k: torch.Tensor, target_frames: int) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=wav_24k.is_cuda):
            t = self.teacher.extract_12hz(
                wav_24k, target_frames=target_frames, extract_layer=self.extract_layer
            ).float()
        # Per-utterance CMVN strips residual constant speaker offset from teacher targets
        return (t - t.mean(dim=1, keepdim=True)) / t.std(dim=1, keepdim=True).clamp_min(1e-5)

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        target = self.extract_target(wav_24k, target_frames=mu.shape[1])
        pred = self.proj(mu)
        cos = F.cosine_similarity(pred, target, dim=-1)
        return (1.0 - cos).mean()


# ---------------------------------------------------------------------------
# Exp 8: Leak-Free Masked Context Prediction Heads (User's Joint Architecture)
# ---------------------------------------------------------------------------

class _BidirContextHead(nn.Module):
    """Training-only 2-layer bidirectional Transformer head on masked 32-D mu."""

    def __init__(self, latent_dim: int = 32, bidir_dim: int = 128, num_layers: int = 2, out_dim: int = 32):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=bidir_dim,
            nhead=4,
            dim_feedforward=bidir_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.in_proj = nn.Linear(latent_dim, bidir_dim)
        self.pos = nn.Parameter(torch.randn(1, 256, bidir_dim) * 0.02)
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_proj = nn.Linear(bidir_dim, out_dim)

    def forward(self, mu_masked: torch.Tensor) -> torch.Tensor:
        T = mu_masked.shape[1]
        h = self.in_proj(mu_masked) + self.pos[:, :T, :]
        return self.out_proj(self.tr(h))


class MaskedContextNCELoss(nn.Module):
    """Leak-free masked context prediction (100% cluster-free, zero teacher).

    Masks 2-4 frame spans (~40%) on h_conv BEFORE encoder_transformer (so future frames
    cannot leak masked audio backward), runs encoder_transformer -> mu_masked -> 2-layer
    bidirectional head, and predicts stop-grad clean mu via in-batch InfoNCE on masked frames.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        bidir_dim: int = 128,
        num_layers: int = 2,
        mask_prob: float = 0.40,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.mask_prob = mask_prob
        self.temperature = temperature
        self.head = _BidirContextHead(latent_dim, bidir_dim, num_layers, out_dim=latent_dim)

    def forward_with_metrics(
        self,
        mu_clean: torch.Tensor,
        h_conv: torch.Tensor,
        online_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu_clean.shape
        device = mu_clean.device
        mask = _sample_span_mask(B, T, device, mask_prob=self.mask_prob)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            mu_masked = online_model.encode_masked_from_conv(h_conv, mask)
        pred = self.head(mu_masked.float())  # [B, T, D]

        flat_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).squeeze(1)
        q = F.normalize(pred.reshape(B * T, D)[flat_idx], dim=-1)  # [M, D]
        k = F.normalize(mu_clean.detach().float().reshape(B * T, D), dim=-1)  # [B*T, D]
        logits = (q @ k.T) / self.temperature
        loss = F.cross_entropy(logits, flat_idx)

        with torch.no_grad():
            acc = (logits.argmax(dim=-1) == flat_idx).float().mean().item()
            pos_cos = (q * k[flat_idx]).sum(dim=-1).mean().item()
        metrics = {
            "ctx_loss": round(float(loss.item()), 4),
            "ctx_acc": round(100.0 * acc, 2),
            "ctx_pos_cos": round(float(pos_cos), 4),
            "ctx_mi_nats": round(math.log(B * T) - float(loss.item()), 4),
        }
        return loss, metrics


class MaskedContextMFCCLoss(nn.Module):
    """Leak-free masked context prediction targeting CMVN-MFCC K=100 discrete clusters.

    Reuses h_conv (zero extra SEANetEncoder pass) and masks BEFORE encoder_transformer.
    """

    def __init__(
        self,
        centroids_path: str,
        latent_dim: int = 32,
        bidir_dim: int = 128,
        num_layers: int = 2,
        sample_rate: int = 24000,
        mask_prob: float = 0.40,
        frame_size: int = 1920,
    ):
        super().__init__()
        ckpt = torch.load(centroids_path, map_location="cpu", weights_only=False)
        centroids = ckpt["centroids"].float()
        self.num_clusters = centroids.shape[0]
        self.mask_prob = mask_prob
        self.extractor = CMVNMFCCExtractor(sample_rate=sample_rate, frame_size=frame_size)
        self.register_buffer("centroids", centroids)
        self.register_buffer("c_norm", centroids.pow(2).sum(dim=-1))
        self.head = _BidirContextHead(latent_dim, bidir_dim, num_layers, out_dim=self.num_clusters)

    @torch.no_grad()
    def extract_targets(self, wav_24k: torch.Tensor) -> torch.Tensor:
        feat = self.extractor(wav_24k)
        c = self.centroids.to(feat.device)
        cn = self.c_norm.to(feat.device)
        dists = feat.pow(2).sum(dim=-1, keepdim=True) + cn[None, None, :] - 2.0 * (feat @ c.T)
        return dists.argmin(dim=-1)

    def forward_with_metrics(
        self,
        mu_clean: torch.Tensor,
        h_conv: torch.Tensor,
        wav_24k: torch.Tensor,
        online_model: nn.Module,
        use_amp: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, _ = mu_clean.shape
        device = mu_clean.device
        targets = self.extract_targets(wav_24k)
        mask = _sample_span_mask(B, T, device, mask_prob=self.mask_prob)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            mu_masked = online_model.encode_masked_from_conv(h_conv, mask)
        logits = self.head(mu_masked.float())  # [B, T, K]
        loss = F.cross_entropy(logits[mask], targets[mask])

        with torch.no_grad():
            acc = (logits[mask].argmax(dim=-1) == targets[mask]).float().mean().item()
        metrics = {
            "ctx_loss": round(float(loss.item()), 4),
            "ctx_acc": round(100.0 * acc, 2),
        }
        return loss, metrics


# ---------------------------------------------------------------------------
# Exp 9: True Pocket-TTS CPC (mu_t -> 50 Hz local h_conv, zero RoPE clock!)
# ---------------------------------------------------------------------------

class MuToHConv50CPCLoss(nn.Module):
    """Single-stage, zero-teacher, zero-cluster CPC wired correctly to Pocket TTS.

    Fixes all 3 root causes of Exp 1-2 CPC failure:
      1. Context = Pocket TTS's own 32-D bottleneck `mu_t` (after causal Transformer);
         Targets = local `SEANetEncoder` features `h_conv` pooled 4x to 50 Hz (20 ms/frame)
         BEFORE `encoder_transformer` (PosR^2 = 0.000 -> RoPE clock cheat impossible!).
      2. Predicts future 50 Hz frames `k in (2, 3, 4, 5)` (+20..100 ms strictly past
         SEANetEncoder's 20 ms receptive field -> 0.000e+00 overlap, right inside the
         28-75% intra-phoneme window).
      3. Strictly same-clip (same-speaker) negatives on per-clip CMVN-normalized `z_50`
         with +-2 frame exclusion around the positive (zero speaker-ID shortcut, zero
         adjacent same-phoneme false negatives).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        conv_dim: int = 512,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        temperature: float = 0.1,
        exclude_radius: int = 2,
    ):
        super().__init__()
        self.offsets = offsets_50hz
        self.temperature = temperature
        self.exclude_radius = exclude_radius
        self.heads = nn.ModuleList(
            [nn.Linear(latent_dim, conv_dim, bias=False) for _ in offsets_50hz]
        )

    def forward_with_metrics(
        self, mu: torch.Tensor, h_conv: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # mu: [B, T, 32] (12.5 Hz), h_conv: [B, 512, 16*T] (200 Hz)
        B, T, _ = mu.shape
        device = mu.device
        # Pool 200 Hz -> 50 Hz (20 ms/frame): [B, 4*T, 512]
        z50 = F.avg_pool1d(h_conv.float(), kernel_size=4, stride=4).transpose(1, 2)
        # Per-clip CMVN strips constant clip DC/speaker bias before unit-sphere norm
        z50 = (z50 - z50.mean(dim=1, keepdim=True)) / z50.std(dim=1, keepdim=True).clamp_min(1e-5)
        # Skip first 4 frames (80 ms) to avoid zero-padded edge conv frames
        cands = F.normalize(z50[:, 4:, :], dim=-1)  # [B, C, 512], C = 4*T - 4
        C = cands.shape[1]

        # Valid query frames t = 1 .. T - 3 (guarantees 4*t + 3 + max_k < 4*T for max_k <= 8)
        max_k = max(self.offsets)
        t_end = T - ((max_k + 3) // 4)  # for max_k=5 -> T - 2 -> t in [1..T-3]
        q_mu = mu[:, 1:t_end, :].float()  # [B, Q, 32]
        Q = q_mu.shape[1]
        t_idx = torch.arange(1, t_end, device=device)  # [Q]
        c_idx = torch.arange(C, device=device)[None, :]  # [1, C]

        losses = []
        metrics: dict[str, float] = {}
        cands_t = cands.transpose(1, 2)  # [B, 512, C]

        for head, k in zip(self.heads, self.offsets):
            query = F.normalize(head(q_mu), dim=-1)  # [B, Q, 512]
            logits = (query @ cands_t) / self.temperature  # [B, Q, C]
            # Target 50 Hz index is 4*t + 3 + k; in `cands` (offset by 4) it is 4*t + k - 1
            pos = 4 * t_idx + k - 1  # [Q]
            if self.exclude_radius > 0:
                dist = (c_idx - pos[:, None]).abs()
                excl_mask = (dist > 0) & (dist <= self.exclude_radius)  # [Q, C]
                logits = logits.masked_fill(excl_mask.unsqueeze(0), -1e4)

            flat_logits = logits.reshape(B * Q, C)
            flat_labels = pos.repeat(B)
            loss_k = F.cross_entropy(flat_logits, flat_labels)
            losses.append(loss_k)
            with torch.no_grad():
                acc_k = (flat_logits.argmax(dim=-1) == flat_labels).float().mean().item()
                metrics[f"cpc50_acc_k{k}"] = round(100.0 * acc_k, 2)
                metrics[f"cpc50_loss_k{k}"] = round(float(loss_k.item()), 4)

        total = torch.stack(losses).mean()
        eff_choices = C - 2 * self.exclude_radius
        metrics["cpc50_mi_nats"] = round(math.log(max(eff_choices, 2)) - float(total.item()), 4)
        return total, metrics


# ---------------------------------------------------------------------------
# Exp 10: Pure-CPC Fixes — Direct-in-mu Centered CPC & Online Sinkhorn-Proto CPC
# ---------------------------------------------------------------------------

def _clip_cmvn(x: torch.Tensor) -> torch.Tensor:
    """Per-clip zero-mean unit-variance normalization along time dim=1."""
    return (x - x.mean(dim=1, keepdim=True)) / x.std(dim=1, keepdim=True).clamp_min(1e-5)


@torch.no_grad()
def _log_sinkhorn(scores: torch.Tensor, n_iters: int = 3) -> torch.Tensor:
    """Numerically rock-solid log-domain Sinkhorn-Knopp returning doubly-balanced Q [N, K].

    Rows sum to 1 (valid soft distribution per frame); columns have equal total mass N/K
    (forces uniform prototype utilization across the entire multi-speaker batch -> 0 collapse).
    """
    N, K = scores.shape
    log_q = scores.float()
    log_q = log_q - log_q.amax(dim=-1, keepdim=True)
    log_n = math.log(N)
    log_k = math.log(K)
    for _ in range(n_iters):
        # Equal column mass -> each prototype gets N/K mass
        log_q = log_q - torch.logsumexp(log_q, dim=0, keepdim=True) + (log_n - log_k)
        # Rows sum to 1 -> valid probability distribution per frame
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
    return torch.exp(log_q)


class _Dense50HzTrToConvCPC(nn.Module):
    """Stage A shared by Exp 10 pure-CPC runs: dense 50 Hz CPC on h_tr -> cmvn(h_conv).

    Runs 190 queries/clip (4x denser than 12.5 Hz) directly on `encoder_transformer` (h_tr)
    predicting strictly future 50 Hz `SEANetEncoder` frames (h_conv, PosR^2=0.000, k=2..5
    = +20..100 ms past SEANet's 20 ms RF -> 0.000e+00 overlap, same-clip negatives, +-2 excl).
    """

    def __init__(
        self,
        dim: int = 512,
        proj_dim: int = 128,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        temperature: float = 0.1,
        exclude_radius: int = 2,
    ):
        super().__init__()
        self.offsets = offsets_50hz
        self.temperature = temperature
        self.exclude_radius = exclude_radius
        self.target_proj = nn.Linear(dim, proj_dim, bias=False)
        self.heads = nn.ModuleList([nn.Linear(dim, proj_dim, bias=False) for _ in offsets_50hz])

    def forward_with_metrics(
        self, h_tr: torch.Tensor, z50_cmvn: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # h_tr: [B, 512, 16*T], z50_cmvn: [B, 4*T, 512]
        c50 = F.avg_pool1d(h_tr.float(), kernel_size=4, stride=4).transpose(1, 2)  # [B, 4*T, 512]
        # Skip first 4 frames (80 ms) to avoid zero-padded edge conv frames
        cands = F.normalize(self.target_proj(z50_cmvn[:, 4:, :]), dim=-1)  # [B, C, 128]
        B, C, _ = cands.shape
        device = cands.device
        max_k = max(self.offsets)
        Q = C - max_k  # valid 50 Hz queries: c50[:, 4 : 4 + Q]
        c_q = c50[:, 4 : 4 + Q, :]  # [B, Q, 512]
        q_idx = torch.arange(Q, device=device)  # [Q]
        c_idx = torch.arange(C, device=device)[None, :]  # [1, C]
        cands_t = cands.transpose(1, 2)  # [B, 128, C]

        losses = []
        metrics: dict[str, float] = {}
        for head, k in zip(self.heads, self.offsets):
            query = F.normalize(head(c_q), dim=-1)  # [B, Q, 128]
            logits = (query @ cands_t) / self.temperature  # [B, Q, C]
            pos = q_idx + k  # [Q]
            if self.exclude_radius > 0:
                dist = (c_idx - pos[:, None]).abs()
                logits = logits.masked_fill(((dist > 0) & (dist <= self.exclude_radius)).unsqueeze(0), -1e4)
            flat_logits = logits.reshape(B * Q, C)
            flat_labels = pos.repeat(B)
            loss_k = F.cross_entropy(flat_logits, flat_labels)
            losses.append(loss_k)
            with torch.no_grad():
                acc_k = (flat_logits.argmax(dim=-1) == flat_labels).float().mean().item()
                metrics[f"cpc50_acc_k{k}"] = round(100.0 * acc_k, 2)

        total = torch.stack(losses).mean()
        metrics["cpc50_stageA_loss"] = round(float(total.item()), 4)
        return total, metrics


class DirectCenteredCPCLoss(nn.Module):
    """Exp 10A: Pure InfoNCE CPC fixing both Right-Edge Collapse & W_k Distortion.

    100% pure CPC (zero prototypes, zero MFCCs, zero SpeechRank, zero teacher):
      - Stage A: Dense 50 Hz CPC (`h_tr -> cmvn(h_conv)`, k=2..5, +20..100ms, 0 overlap).
      - Stage B: Removes `W_k` from `mu` completely! Projects `cmvn(h_conv)` DOWN into raw
        32-D `mu` space via ONE shared `P_target(512 -> 32)` so raw `F.normalize(mu_t)`
        directly matches BOTH:
          (a) Centered 80 ms frame target `P_target(sg(cmvn(h_conv_12hz[t])))` (kills 60% right-edge collapse!)
          (b) Strictly future 50 Hz targets `P_target(cmvn(h_conv_50hz[4t+3+k]))` (k=2,3,4).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        conv_dim: int = 512,
        temperature: float = 0.1,
        exclude_radius: int = 2,
    ):
        super().__init__()
        self.temperature = temperature
        self.exclude_radius = exclude_radius
        self.stage_a = _Dense50HzTrToConvCPC(dim=conv_dim, proj_dim=128, temperature=temperature)
        self.p_target = nn.Linear(conv_dim, latent_dim, bias=False)
        self.fut_offsets = (2, 3, 4)

    def forward_with_metrics(
        self, mu: torch.Tensor, h_conv: torch.Tensor, h_tr: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, _ = mu.shape
        device = mu.device
        # Per-clip CMVN 50 Hz & 12.5 Hz local conv features (PosR^2 = 0.000!)
        z50 = _clip_cmvn(F.avg_pool1d(h_conv.float(), kernel_size=4, stride=4).transpose(1, 2))
        z12 = _clip_cmvn(F.avg_pool1d(h_conv.float(), kernel_size=16, stride=16).transpose(1, 2))

        l_a, metrics = self.stage_a.forward_with_metrics(h_tr, z50)

        # Stage B: RAW unprojected mu_t directly in 32-D cosine space (NO W_k on mu!)
        t_end = T - 2  # t in [1 .. T-3] -> 47 queries, fits k=2,3,4 cleanly
        q_mu = F.normalize(mu[:, 1:t_end, :].float(), dim=-1)  # [B, Q, 32]
        Q = q_mu.shape[1]

        # (a) Centered 80 ms frame InfoNCE (detach z12 so h_conv only learns from future CPC + codec!)
        t12 = F.normalize(self.p_target(z12[:, 1:, :].detach()), dim=-1)  # [B, T-1, 32]
        C12 = t12.shape[1]
        logits_ctr = (q_mu @ t12.transpose(1, 2)) / self.temperature  # [B, Q, T-1]
        labels_ctr = torch.arange(Q, device=device).repeat(B)  # t=1 -> idx 0 in z12[:, 1:]
        l_ctr = F.cross_entropy(logits_ctr.reshape(B * Q, C12), labels_ctr)

        # (b) Strictly future 50 Hz InfoNCE (k=2,3,4 -> +40, +60, +80 ms, 0.000e+00 overlap!)
        t50 = F.normalize(self.p_target(z50[:, 4:, :]), dim=-1)  # [B, 4*T-4, 32]
        C50 = t50.shape[1]
        t_idx = torch.arange(1, t_end, device=device)  # [Q]
        c_idx = torch.arange(C50, device=device)[None, :]  # [1, C50]
        t50_t = t50.transpose(1, 2)
        fut_losses = []
        fut_accs = []
        for k in self.fut_offsets:
            logits_k = (q_mu @ t50_t) / self.temperature
            pos = 4 * t_idx + k - 1
            dist = (c_idx - pos[:, None]).abs()
            logits_k = logits_k.masked_fill(((dist > 0) & (dist <= self.exclude_radius)).unsqueeze(0), -1e4)
            fl = logits_k.reshape(B * Q, C50)
            fy = pos.repeat(B)
            fut_losses.append(F.cross_entropy(fl, fy))
            with torch.no_grad():
                fut_accs.append((fl.argmax(dim=-1) == fy).float().mean().item())
        l_fut = torch.stack(fut_losses).mean()

        total = 0.5 * l_a + 0.5 * (0.5 * l_ctr + 0.5 * l_fut)
        with torch.no_grad():
            acc_ctr = (logits_ctr.reshape(B * Q, C12).argmax(dim=-1) == labels_ctr).float().mean().item()
        metrics["mu_ctr_acc"] = round(100.0 * acc_ctr, 2)
        metrics["mu_fut_acc"] = round(100.0 * (sum(fut_accs) / len(fut_accs)), 2)
        metrics["mu_ctr_loss"] = round(float(l_ctr.item()), 4)
        metrics["mu_fut_loss"] = round(float(l_fut.item()), 4)
        return total, metrics


class SinkhornProtoCPCLoss(nn.Module):
    """Exp 10B: Online Sinkhorn-Prototype CPC (SwAV + CPC directly in raw 32-D mu space).

    100% single-stage, zero teacher, zero offline k-means, zero MFCCs, zero SpeechRank, zero speaker IDs:
      - Stage A: Dense 50 Hz CPC (`h_tr -> cmvn(h_conv)`, k=2..5, +20..100ms, 0 overlap).
      - Stage B: K=128 learnable unit prototypes `C` directly in 32-D `mu` space.
        1. Assigns batch-wide 50 Hz `P_target(cmvn(h_conv))` frames to `C` via 3-iter log-Sinkhorn
           (uniform prototype usage across all 8 speakers in the batch -> 0 collapse, shared cross-spk vocab).
        2. Raw unprojected `F.normalize(mu_t)` predicts BOTH centered 80 ms `Q_12[t]` (avg of its four 20ms
           sub-frames) AND strictly future `Q_50[4t+3+k]` (k=2,3,4) via cosine CE against `C`.
        3. Symmetric future `P_target(z50[4t+3+k])` predicts speaker-centered `Q_mu[t]` (trains `P_target` &
           `SEANetEncoder` cleanly with zero identity shortcut and zero RoPE clock!).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        conv_dim: int = 512,
        num_prototypes: int = 128,
        sinkhorn_eps: float = 0.05,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.sinkhorn_eps = sinkhorn_eps
        self.temperature = temperature
        self.stage_a = _Dense50HzTrToConvCPC(dim=conv_dim, proj_dim=128, temperature=temperature)
        self.p_target = nn.Linear(conv_dim, latent_dim, bias=False)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_prototypes, latent_dim), dim=-1))
        self.fut_offsets = (2, 3, 4)

    def forward_with_metrics(
        self, mu: torch.Tensor, h_conv: torch.Tensor, h_tr: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu.shape
        K = self.num_prototypes
        device = mu.device

        # Per-clip CMVN 50 Hz local conv features (PosR^2 = 0.000)
        z50 = _clip_cmvn(F.avg_pool1d(h_conv.float(), kernel_size=4, stride=4).transpose(1, 2))
        l_a, metrics = self.stage_a.forward_with_metrics(h_tr, z50)

        C = F.normalize(self.prototypes.float(), dim=-1)  # [K, 32]
        t50 = F.normalize(self.p_target(z50[:, 4:, :]), dim=-1)  # [B, C50, 32], C50 = 4*(T-1)
        C50 = t50.shape[1]

        # 1. Batch-wide Sinkhorn soft targets Q_50 from speaker-centered h_conv (no grad)
        with torch.no_grad():
            scores_50 = (t50.reshape(B * C50, D) @ C.T) / self.sinkhorn_eps
            q_50 = _log_sinkhorn(scores_50, n_iters=3).reshape(B, C50, K)
            # Centered 80 ms frame target: average over the 4 sub-frames of each frame t=1..T-1
            q_12 = q_50.reshape(B, T - 1, 4, K).mean(dim=2)  # [B, T-1, K]

        # 2. Raw unprojected mu_t predicts Q_12[t] (centered) & Q_50[4t+k-1] (strictly future)
        t_end = T - 2  # t in [1..T-3] -> Q = T - 3 = 47
        mu_q = mu[:, 1:t_end, :].float()  # [B, Q, 32]
        Q = mu_q.shape[1]
        mu_raw_n = F.normalize(mu_q, dim=-1)  # RAW mu (NO W_k, NO CMVN!)
        logits_mu = (mu_raw_n @ C.T) / self.temperature  # [B, Q, K]
        log_p_mu = F.log_softmax(logits_mu, dim=-1)

        l_mu_ctr = -(q_12[:, :Q, :] * log_p_mu).sum(dim=-1).mean()
        t_idx = torch.arange(1, t_end, device=device)  # [Q]
        l_mu_fut_list = []
        for k in self.fut_offsets:
            pos = 4 * t_idx + k - 1
            l_mu_fut_list.append(-(q_50[:, pos, :] * log_p_mu).sum(dim=-1).mean())
        l_mu_fut = torch.stack(l_mu_fut_list).mean()

        # 3. Symmetric backward: strictly future t50 predicts speaker-centered Q_mu (no identity leak!)
        with torch.no_grad():
            mu_cmvn_n = F.normalize(_clip_cmvn(mu_q), dim=-1)  # speaker-centered target!
            scores_mu = (mu_cmvn_n.reshape(B * Q, D) @ C.T) / self.sinkhorn_eps
            q_mu = _log_sinkhorn(scores_mu, n_iters=3).reshape(B, Q, K)

        log_p_50 = F.log_softmax((t50 @ C.T) / self.temperature, dim=-1)  # [B, C50, K]
        l_conv_fut_list = []
        for k in self.fut_offsets:
            pos = 4 * t_idx + k - 1
            l_conv_fut_list.append(-(q_mu * log_p_50[:, pos, :]).sum(dim=-1).mean())
        l_conv_fut = torch.stack(l_conv_fut_list).mean()

        l_proto = 0.4 * l_mu_ctr + 0.3 * l_mu_fut + 0.3 * l_conv_fut
        total = 0.4 * l_a + 0.6 * l_proto

        with torch.no_grad():
            # Perplexity of mu's hard prototype assignments (out of K=128) -> monitors collapse
            p_mu_mean = F.softmax(logits_mu, dim=-1).mean(dim=(0, 1)).clamp_min(1e-8)
            perp_mu = float(torch.exp(-(p_mu_mean * p_mu_mean.log()).sum()).item())
            acc_ctr = (logits_mu.argmax(dim=-1) == q_12[:, :Q, :].argmax(dim=-1)).float().mean().item()
            acc_fut = (logits_mu.argmax(dim=-1) == q_50[:, 4 * t_idx + 1, :].argmax(dim=-1)).float().mean().item()
        metrics["proto_loss"] = round(float(l_proto.item()), 4)
        metrics["proto_perp_mu"] = round(perp_mu, 2)
        metrics["proto_acc_ctr"] = round(100.0 * acc_ctr, 2)
        metrics["proto_acc_fut"] = round(100.0 * acc_fut, 2)
        return total, metrics


# ---------------------------------------------------------------------------
# Exp 11: Decoder-Free Pure CPC (CMVN-MFCC 50Hz CPC & Riviere ChannelNorm CPC)
# ---------------------------------------------------------------------------

class _CMVNMFCC50Hz(nn.Module):
    """50 Hz (20 ms hop) 39-D CMVN MFCC extractor (13 MFCC + delta + delta-delta)."""

    def __init__(self, sample_rate: int = 24000, n_mels: int = 64, n_mfcc: int = 13, hop: int = 480):
        super().__init__()
        self.n_fft = 1024
        self.hop = hop
        self.register_buffer("window", torch.hann_window(self.n_fft), persistent=False)
        fb = build_mel_filterbank(sample_rate, self.n_fft, n_mels, f_min=64.0, f_max=8000.0)
        self.register_buffer("mel_fb", fb, persistent=False)
        n = torch.arange(n_mels, dtype=torch.float32)[:, None]
        k = torch.arange(n_mfcc, dtype=torch.float32)[None, :]
        dct = torch.cos(math.pi * (n + 0.5) * k / n_mels) * math.sqrt(2.0 / n_mels)
        dct[:, 0] /= math.sqrt(2.0)
        self.register_buffer("dct", dct, persistent=False)

    @staticmethod
    def _delta(x: torch.Tensor) -> torch.Tensor:
        xp = F.pad(x.transpose(1, 2), (1, 1), mode="replicate").transpose(1, 2)
        return 0.5 * (xp[:, 2:] - xp[:, :-2])

    @torch.no_grad()
    def forward(self, wav_24k: torch.Tensor) -> torch.Tensor:
        # wav_24k: [B, 1, L] -> [B, T_50, 39]
        device = wav_24k.device
        target_t = wav_24k.shape[-1] // self.hop
        spec = torch.stft(
            wav_24k.squeeze(1).float(),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window.to(device=device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        mel = torch.einsum("bft,fm->btm", spec.abs(), self.mel_fb.to(device=device, dtype=torch.float32))
        lm = torch.log(mel.clamp_min(1e-5))
        if lm.shape[1] >= target_t:
            lm = lm[:, :target_t]
        else:
            lm = F.pad(lm, (0, 0, 0, target_t - lm.shape[1]), mode="replicate")
        mfcc = lm @ self.dct.to(device=device, dtype=torch.float32)
        d1 = self._delta(mfcc)
        d2 = self._delta(d1)
        feat = torch.cat([mfcc, d1, d2], dim=-1)
        return _clip_cmvn(feat)


class CMVNMFCC50CPCLoss(nn.Module):
    """Exp 11A: 100% Pure Single-Stage CPC predicting decoder-free 50 Hz CMVN-MFCCs.

    Zero teacher, zero offline k-means, zero SpeechRank, zero speaker IDs:
      - Target = 50 Hz 39-D CMVN-MFCC (pitch, phase, loudness, and constant speaker offset
        are already removed; waveform decoder CANNOT pollute the CPC target!).
      - Single shared linear target map `P: Linear(39 -> 32)` puts targets directly in raw
        32-D `mu` space.
      - Centered 80 ms anchor (`k = 0`, raw `F.normalize(mu_t)` with ZERO W_k!) kills
        right-edge collapse without copying waveform phase.
      - Future 50 Hz predictions (`k = 2, 3, 4, 5` = +20..100 ms past STFT window -> 0 overlap)
        use residual identity heads `F.normalize(mu_t + delta_k(mu_t))` (initialized at 0)
        with strictly same-clip negatives and +-2 frame exclusion.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        sample_rate: int = 24000,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        temperature: float = 0.1,
        exclude_radius: int = 2,
    ):
        super().__init__()
        self.offsets = offsets_50hz
        self.temperature = temperature
        self.exclude_radius = exclude_radius
        self.extractor = _CMVNMFCC50Hz(sample_rate=sample_rate)
        self.p_target = nn.Linear(39, latent_dim, bias=False)
        self.delta_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in offsets_50hz])
        for h in self.delta_heads:
            nn.init.zeros_(h.weight)
        self.last_metrics: dict[str, float] = {}

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        """DDP-safe forward returning only the scalar loss tensor (metrics cached in self.last_metrics)."""
        loss, metrics = self.forward_with_metrics(mu, wav_24k)
        self.last_metrics = metrics
        return loss

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, _ = mu.shape
        device = mu.device
        with torch.no_grad():
            f50 = self.extractor(wav_24k)  # [B, 4*T, 39]
            f12 = _clip_cmvn(f50.reshape(B, T, 4, 39).mean(dim=2))  # [B, T, 39]

        t50 = F.normalize(self.p_target(f50[:, 4:, :]), dim=-1)  # [B, C50, 32]
        t12 = F.normalize(self.p_target(f12[:, 1:, :]), dim=-1)  # [B, T-1, 32]
        C50 = t50.shape[1]
        C12 = t12.shape[1]

        t_end = T - 2  # t in [1 .. T-3] -> Q = 47
        mu_q = mu[:, 1:t_end, :].float()  # [B, Q, 32]
        Q = mu_q.shape[1]

        # 1. Centered 80 ms anchor directly on RAW mu (ZERO W_k!)
        q0 = F.normalize(mu_q, dim=-1)
        logits0 = (q0 @ t12.transpose(1, 2)) / self.temperature
        labels0 = torch.arange(Q, device=device).repeat(B)
        l_ctr = F.cross_entropy(logits0.reshape(B * Q, C12), labels0)

        # 2. Future 50 Hz CPC with residual transition heads: mu_t + delta_k(mu_t)
        t_idx = torch.arange(1, t_end, device=device)
        c_idx = torch.arange(C50, device=device)[None, :]
        t50_t = t50.transpose(1, 2)
        fut_losses = []
        metrics: dict[str, float] = {}
        for head, k in zip(self.delta_heads, self.offsets):
            qk = F.normalize(mu_q + head(mu_q), dim=-1)
            logits_k = (qk @ t50_t) / self.temperature
            pos = 4 * t_idx + k - 1
            dist = (c_idx - pos[:, None]).abs()
            logits_k = logits_k.masked_fill(((dist > 0) & (dist <= self.exclude_radius)).unsqueeze(0), -1e4)
            fl = logits_k.reshape(B * Q, C50)
            fy = pos.repeat(B)
            lk = F.cross_entropy(fl, fy)
            fut_losses.append(lk)
            with torch.no_grad():
                metrics[f"mfcc_cpc_acc_k{k}"] = round(100.0 * (fl.argmax(dim=-1) == fy).float().mean().item(), 2)

        l_fut = torch.stack(fut_losses).mean()
        total = 0.35 * l_ctr + 0.65 * l_fut
        with torch.no_grad():
            metrics["mfcc_cpc_acc_ctr"] = round(
                100.0 * (logits0.reshape(B * Q, C12).argmax(dim=-1) == labels0).float().mean().item(), 2
            )
            metrics["mfcc_cpc_loss_ctr"] = round(float(l_ctr.item()), 4)
            metrics["mfcc_cpc_loss_fut"] = round(float(l_fut.item()), 4)
        return total, metrics


class _ChannelNorm1d(nn.Module):
    """Per-frame LayerNorm across channels (Riviere et al. 2020 CPC ChannelNorm)."""

    def __init__(self, dim: int):
        super().__init__()
        self.ln = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class RiviereChannelNormCPCLoss(nn.Module):
    """Exp 11B: Classic Riviere (2020) ChannelNorm CPC with a decoder-free target ConvNet.

    100% pure neural CPC (zero MFCCs, zero clusters, zero SpeechRank, zero teacher):
      - `g_cpc`: tiny 5-layer causal Conv1d + ChannelNorm encoder (strides 5,4,4,3,2 -> 50 Hz,
        ~20 ms RF, PosR^2=0.000, ~350K params) trained EXCLUSIVELY by strictly-future CPC
        (ZERO waveform decoder gradients -> free to discard pitch, phase & speaker!).
      - Outputs per-clip CMVN 32-D targets `z50` directly in `mu`'s 32-D space.
      - Pocket TTS `mu_t` predicts:
          (a) Strictly future `z50[4t+3+k]` (k=2,3,4,5, 0.000e+00 overlap!) via residual
              `F.normalize(mu_t + delta_k(mu_t))` (gradients flow to BOTH `mu` and `g_cpc`!),
          (b) Centered 80 ms frame `sg(avg_pool(z50, 4))[t]` directly from RAW `F.normalize(mu_t)`
              (detached `z50` so `g_cpc` has ZERO same-frame identity shortcut!).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        temperature: float = 0.1,
        exclude_radius: int = 2,
    ):
        super().__init__()
        from mimi_vae import CausalConv1d

        self.offsets = offsets_50hz
        self.temperature = temperature
        self.exclude_radius = exclude_radius
        # Strides 5 * 4 * 4 * 3 * 2 = 480 samples @ 24 kHz = exact 50 Hz (20 ms/frame),
        # kernels (10, 8, 4, 3, 2) -> exact causal RF = 505 samples (~21 ms -> k>=2 is 0.000e+00 overlap!)
        self.g_cpc = nn.Sequential(
            CausalConv1d(1, hidden_dim, kernel_size=10, stride=5),
            _ChannelNorm1d(hidden_dim),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, kernel_size=8, stride=4),
            _ChannelNorm1d(hidden_dim),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, kernel_size=4, stride=4),
            _ChannelNorm1d(hidden_dim),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, stride=3),
            _ChannelNorm1d(hidden_dim),
            nn.ReLU(),
            CausalConv1d(hidden_dim, latent_dim, kernel_size=2, stride=2),
        )
        self.delta_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in offsets_50hz])
        for h in self.delta_heads:
            nn.init.zeros_(h.weight)
        self.last_metrics: dict[str, float] = {}

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        """DDP-safe forward returning only the scalar loss tensor (metrics cached in self.last_metrics)."""
        loss, metrics = self.forward_with_metrics(mu, wav_24k)
        self.last_metrics = metrics
        return loss

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu.shape
        device = mu.device
        # Decoder-free 50 Hz neural targets: [B, 4*T, 32]
        z50_raw = self.g_cpc(wav_24k.float()).transpose(1, 2)  # [B, 4*T, 32]
        z50 = _clip_cmvn(z50_raw)
        z12_det = _clip_cmvn(z50_raw.detach().reshape(B, T, 4, D).mean(dim=2))

        t50 = F.normalize(z50[:, 4:, :], dim=-1)  # [B, C50, 32]
        t12 = F.normalize(z12_det[:, 1:, :], dim=-1)  # [B, T-1, 32] (detached!)
        C50 = t50.shape[1]
        C12 = t12.shape[1]

        t_end = T - 2
        mu_q = mu[:, 1:t_end, :].float()  # [B, Q, 32]
        Q = mu_q.shape[1]

        # 1. Centered 80 ms anchor directly on RAW mu (z12 detached -> ZERO shortcut!)
        q0 = F.normalize(mu_q, dim=-1)
        logits0 = (q0 @ t12.transpose(1, 2)) / self.temperature
        labels0 = torch.arange(Q, device=device).repeat(B)
        l_ctr = F.cross_entropy(logits0.reshape(B * Q, C12), labels0)

        # 2. Strictly future 50 Hz CPC (both mu and g_cpc receive clean future-only gradients!)
        t_idx = torch.arange(1, t_end, device=device)
        c_idx = torch.arange(C50, device=device)[None, :]
        t50_t = t50.transpose(1, 2)
        fut_losses = []
        metrics: dict[str, float] = {}
        for head, k in zip(self.delta_heads, self.offsets):
            qk = F.normalize(mu_q + head(mu_q), dim=-1)
            logits_k = (qk @ t50_t) / self.temperature
            pos = 4 * t_idx + k - 1
            dist = (c_idx - pos[:, None]).abs()
            logits_k = logits_k.masked_fill(((dist > 0) & (dist <= self.exclude_radius)).unsqueeze(0), -1e4)
            fl = logits_k.reshape(B * Q, C50)
            fy = pos.repeat(B)
            lk = F.cross_entropy(fl, fy)
            fut_losses.append(lk)
            with torch.no_grad():
                metrics[f"riv_cpc_acc_k{k}"] = round(100.0 * (fl.argmax(dim=-1) == fy).float().mean().item(), 2)

        l_fut = torch.stack(fut_losses).mean()
        total = self.ctr_weight * l_ctr + self.fut_weight * l_fut
        with torch.no_grad():
            metrics["riv_cpc_acc_ctr"] = round(
                100.0 * (logits0.reshape(B * Q, C12).argmax(dim=-1) == labels0).float().mean().item(), 2
            )
            metrics["riv_cpc_loss_ctr"] = round(float(l_ctr.item()), 4)
            metrics["riv_cpc_loss_fut"] = round(float(l_fut.item()), 4)
        return total, metrics


# ---------------------------------------------------------------------------
# Exp 12: Scaled Decoder-Free Pure CPC (InfoNCE vs Online Sinkhorn Prototypes,
#         CMVN-MFCC vs Pure Neural ChannelNorm Log-Mel — 0 Teacher, 0 Offline K-Means)
# ---------------------------------------------------------------------------

class _LogMel50Hz(nn.Module):
    """50 Hz (20 ms hop) 80-bin per-clip CMVN Log-Mel spectrogram (no DCT/MFCC)."""

    def __init__(self, sample_rate: int = 24000, n_fft: int = 1024, hop: int = 480, n_mels: int = 80):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        fb = build_mel_filterbank(sample_rate, n_fft, n_mels, f_min=64.0, f_max=8000.0)
        self.register_buffer("mel_fb", fb, persistent=False)

    @torch.no_grad()
    def forward(self, wav_24k: torch.Tensor) -> torch.Tensor:
        device = wav_24k.device
        target_t = wav_24k.shape[-1] // self.hop
        spec = torch.stft(
            wav_24k.squeeze(1).float(),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window.to(device=device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        mel = torch.einsum("bft,fm->btm", spec.abs(), self.mel_fb.to(device=device, dtype=torch.float32))
        lm = torch.log(mel.clamp_min(1e-5))
        if lm.shape[1] >= target_t:
            lm = lm[:, :target_t]
        else:
            lm = F.pad(lm, (0, 0, 0, target_t - lm.shape[1]), mode="replicate")
        return _clip_cmvn(lm)


class SinkhornMFCC50CPCLoss(nn.Module):
    """Exp 12B: Online Sinkhorn-Prototype CPC on decoder-free 50 Hz CMVN-MFCCs.

    Fixes BOTH Exp 10's decoder pollution (uses decoder-free CMVN-MFCC targets) AND
    Exp 11's repeated-phoneme InfoNCE repulsion (uses K=128 online Sinkhorn prototypes
    directly in raw 32-D `mu` space). Zero offline k-means, zero teacher, zero speaker IDs!
    """

    def __init__(
        self,
        latent_dim: int = 32,
        sample_rate: int = 24000,
        num_prototypes: int = 128,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        sinkhorn_eps: float = 0.05,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.offsets = offsets_50hz
        self.sinkhorn_eps = sinkhorn_eps
        self.temperature = temperature
        self.extractor = _CMVNMFCC50Hz(sample_rate=sample_rate)
        self.p_target = nn.Linear(39, latent_dim, bias=False)
        nn.init.orthogonal_(self.p_target.weight)
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_prototypes, latent_dim), dim=-1))
        self.delta_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in offsets_50hz])
        for h in self.delta_heads:
            nn.init.zeros_(h.weight)
        self.last_metrics: dict[str, float] = {}

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        """DDP-safe forward returning only the scalar loss tensor (metrics cached in self.last_metrics)."""
        loss, metrics = self.forward_with_metrics(mu, wav_24k)
        self.last_metrics = metrics
        return loss

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu.shape
        K = self.num_prototypes
        device = mu.device
        with torch.no_grad():
            f50 = self.extractor(wav_24k)  # [B, 4*T, 39]

        C = F.normalize(self.prototypes.float(), dim=-1)  # [K, 32]
        t50 = F.normalize(self.p_target(f50[:, 4:, :]), dim=-1)  # [B, C50, 32]
        C50 = t50.shape[1]

        # 1. Batch-wide Sinkhorn soft targets Q_50 across all 8 speakers in micro-batch
        with torch.no_grad():
            q_50 = _log_sinkhorn((t50.reshape(B * C50, D) @ C.T) / self.sinkhorn_eps, n_iters=3).reshape(B, C50, K)
            q_12 = q_50.reshape(B, T - 1, 4, K).mean(dim=2)  # [B, T-1, K] centered 80 ms

        t_end = T - 2
        mu_q = mu[:, 1:t_end, :].float()  # [B, Q, 32]
        Q = mu_q.shape[1]

        # 2. RAW unprojected mu_t predicts centered Q_12[t]
        logits0 = (F.normalize(mu_q, dim=-1) @ C.T) / self.temperature
        l_ctr = -(q_12[:, :Q, :] * F.log_softmax(logits0, dim=-1)).sum(dim=-1).mean()

        # 3. Residual future mu_t + delta_k(mu_t) predicts future Q_50[4t+k-1]
        t_idx = torch.arange(1, t_end, device=device)
        fut_losses = []
        for head, k in zip(self.delta_heads, self.offsets):
            qk = F.normalize(mu_q + head(mu_q), dim=-1)
            log_pk = F.log_softmax((qk @ C.T) / self.temperature, dim=-1)
            pos = 4 * t_idx + k - 1
            fut_losses.append(-(q_50[:, pos, :] * log_pk).sum(dim=-1).mean())
        l_fut = torch.stack(fut_losses).mean()

        # 4. Symmetric backward: strictly future t50 predicts speaker-centered Q_mu (trains P_target & C!)
        with torch.no_grad():
            mu_cmvn_n = F.normalize(_clip_cmvn(mu_q), dim=-1)
            q_mu = _log_sinkhorn((mu_cmvn_n.reshape(B * Q, D) @ C.T) / self.sinkhorn_eps, n_iters=3).reshape(B, Q, K)
        log_p50 = F.log_softmax((t50 @ C.T) / self.temperature, dim=-1)
        bwd_losses = []
        for k in self.offsets:
            pos = 4 * t_idx + k - 1
            bwd_losses.append(-(q_mu * log_p50[:, pos, :]).sum(dim=-1).mean())
        l_bwd = torch.stack(bwd_losses).mean()

        total = 0.35 * l_ctr + 0.40 * l_fut + 0.25 * l_bwd
        with torch.no_grad():
            p_mean = F.softmax(logits0, dim=-1).mean(dim=(0, 1)).clamp_min(1e-8)
            perp_mu = float(torch.exp(-(p_mean * p_mean.log()).sum()).item())
            acc_ctr = (logits0.argmax(dim=-1) == q_12[:, :Q, :].argmax(dim=-1)).float().mean().item()
            qk2 = F.normalize(mu_q + self.delta_heads[0](mu_q), dim=-1)
            acc_k2 = ((qk2 @ C.T).argmax(dim=-1) == q_50[:, 4 * t_idx + 1, :].argmax(dim=-1)).float().mean().item()
        metrics = {
            "pmfcc_loss_ctr": round(float(l_ctr.item()), 4),
            "pmfcc_loss_fut": round(float(l_fut.item()), 4),
            "pmfcc_perp_mu": round(perp_mu, 2),
            "pmfcc_acc_ctr": round(100.0 * acc_ctr, 2),
            "pmfcc_acc_k2": round(100.0 * acc_k2, 2),
        }
        return total, metrics


class RiviereMelCPCLoss(nn.Module):
    """Exp 12C: Decoder-free pure neural ChannelNorm CPC on 50 Hz CMVN Log-Mel.

    Zero MFCCs, zero DCT, zero clusters, zero SpeechRank, zero speaker IDs, zero teacher:
      - `g_mel`: pointwise 3-layer ChannelNorm MLP (80 -> 128 -> 128 -> 32) on 50 Hz CMVN Log-Mel,
        trained EXCLUSIVELY by strictly-future CPC (k=2..5 -> 0.000e+00 STFT overlap, zero decoder grads).
      - Pocket TTS `mu_t` matches detached centered `z12` (zero shortcut!) + future `z50[4t+k-1]`
        via residual identity heads `mu_t + delta_k(mu_t)` with same-clip negatives.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        sample_rate: int = 24000,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        temperature: float = 0.1,
        exclude_radius: int = 2,
    ):
        super().__init__()
        self.offsets = offsets_50hz
        self.temperature = temperature
        self.exclude_radius = exclude_radius
        self.mel = _LogMel50Hz(sample_rate=sample_rate, n_mels=80)
        self.g_mel = nn.Sequential(
            nn.Linear(80, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim, bias=False),
        )
        self.delta_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in offsets_50hz])
        for h in self.delta_heads:
            nn.init.zeros_(h.weight)
        self.last_metrics: dict[str, float] = {}

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        """DDP-safe forward returning only the scalar loss tensor (metrics cached in self.last_metrics)."""
        loss, metrics = self.forward_with_metrics(mu, wav_24k)
        self.last_metrics = metrics
        return loss

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu.shape
        device = mu.device
        with torch.no_grad():
            lm50 = self.mel(wav_24k)  # [B, 4*T, 80]

        z50_raw = self.g_mel(lm50)  # [B, 4*T, 32]
        z50 = _clip_cmvn(z50_raw)
        z12_det = _clip_cmvn(z50_raw.detach().reshape(B, T, 4, D).mean(dim=2))

        t50 = F.normalize(z50[:, 4:, :], dim=-1)
        t12 = F.normalize(z12_det[:, 1:, :], dim=-1)
        C50 = t50.shape[1]
        C12 = t12.shape[1]

        t_end = T - 2
        mu_q = mu[:, 1:t_end, :].float()
        Q = mu_q.shape[1]

        q0 = F.normalize(mu_q, dim=-1)
        logits0 = (q0 @ t12.transpose(1, 2)) / self.temperature
        labels0 = torch.arange(Q, device=device).repeat(B)
        l_ctr = F.cross_entropy(logits0.reshape(B * Q, C12), labels0)

        t_idx = torch.arange(1, t_end, device=device)
        c_idx = torch.arange(C50, device=device)[None, :]
        t50_t = t50.transpose(1, 2)
        fut_losses = []
        metrics: dict[str, float] = {}
        for head, k in zip(self.delta_heads, self.offsets):
            qk = F.normalize(mu_q + head(mu_q), dim=-1)
            logits_k = (qk @ t50_t) / self.temperature
            pos = 4 * t_idx + k - 1
            dist = (c_idx - pos[:, None]).abs()
            logits_k = logits_k.masked_fill(((dist > 0) & (dist <= self.exclude_radius)).unsqueeze(0), -1e4)
            fl = logits_k.reshape(B * Q, C50)
            fy = pos.repeat(B)
            fut_losses.append(F.cross_entropy(fl, fy))
            with torch.no_grad():
                metrics[f"rmel_acc_k{k}"] = round(100.0 * (fl.argmax(dim=-1) == fy).float().mean().item(), 2)

        l_fut = torch.stack(fut_losses).mean()
        total = self.ctr_weight * l_ctr + self.fut_weight * l_fut
        with torch.no_grad():
            metrics["rmel_acc_ctr"] = round(
                100.0 * (logits0.reshape(B * Q, C12).argmax(dim=-1) == labels0).float().mean().item(), 2
            )
            metrics["rmel_loss_ctr"] = round(float(l_ctr.item()), 4)
            metrics["rmel_loss_fut"] = round(float(l_fut.item()), 4)
        return total, metrics


class RiviereMelProtoCPCLoss(nn.Module):
    """Exp 12D: 100% Pure Neural Online Sinkhorn-Prototype CPC on 50 Hz CMVN Log-Mel.

    Zero MFCCs, zero offline k-means, zero SpeechRank, zero speaker IDs, zero teacher:
      - `g_mel`: decoder-free ChannelNorm MLP (80 -> 128 -> 128 -> 32) on 50 Hz CMVN Log-Mel.
      - K=128 learnable prototypes in raw 32-D `mu` space, balanced online via batch-wide Sinkhorn.
      - Symmetric predictive coding: raw `mu_t` predicts centered `Q_12` + future `Q_50` (k=2..5),
        and strictly future `g_mel(lm50[4t+k-1])` predicts speaker-centered `Q_mu[t]`.
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        sample_rate: int = 24000,
        num_prototypes: int = 128,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        sinkhorn_eps: float = 0.05,
        temperature: float = 0.1,
    ):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.offsets = offsets_50hz
        self.sinkhorn_eps = sinkhorn_eps
        self.temperature = temperature
        self.mel = _LogMel50Hz(sample_rate=sample_rate, n_mels=80)
        self.g_mel = nn.Sequential(
            nn.Linear(80, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim, bias=False),
        )
        self.prototypes = nn.Parameter(F.normalize(torch.randn(num_prototypes, latent_dim), dim=-1))
        self.delta_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in offsets_50hz])
        for h in self.delta_heads:
            nn.init.zeros_(h.weight)
        self.last_metrics: dict[str, float] = {}

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        """DDP-safe forward returning only the scalar loss tensor (metrics cached in self.last_metrics)."""
        loss, metrics = self.forward_with_metrics(mu, wav_24k)
        self.last_metrics = metrics
        return loss

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu.shape
        K = self.num_prototypes
        device = mu.device
        with torch.no_grad():
            lm50 = self.mel(wav_24k)  # [B, 4*T, 80]

        C = F.normalize(self.prototypes.float(), dim=-1)
        z50 = _clip_cmvn(self.g_mel(lm50))
        t50 = F.normalize(z50[:, 4:, :], dim=-1)  # [B, C50, 32]
        C50 = t50.shape[1]

        with torch.no_grad():
            q_50 = _log_sinkhorn((t50.reshape(B * C50, D) @ C.T) / self.sinkhorn_eps, n_iters=3).reshape(B, C50, K)
            q_12 = q_50.reshape(B, T - 1, 4, K).mean(dim=2)

        t_end = T - 2
        mu_q = mu[:, 1:t_end, :].float()
        Q = mu_q.shape[1]

        logits0 = (F.normalize(mu_q, dim=-1) @ C.T) / self.temperature
        l_ctr = -(q_12[:, :Q, :] * F.log_softmax(logits0, dim=-1)).sum(dim=-1).mean()

        t_idx = torch.arange(1, t_end, device=device)
        fut_losses = []
        for head, k in zip(self.delta_heads, self.offsets):
            qk = F.normalize(mu_q + head(mu_q), dim=-1)
            log_pk = F.log_softmax((qk @ C.T) / self.temperature, dim=-1)
            pos = 4 * t_idx + k - 1
            fut_losses.append(-(q_50[:, pos, :] * log_pk).sum(dim=-1).mean())
        l_fut = torch.stack(fut_losses).mean()

        with torch.no_grad():
            mu_cmvn_n = F.normalize(_clip_cmvn(mu_q), dim=-1)
            q_mu = _log_sinkhorn((mu_cmvn_n.reshape(B * Q, D) @ C.T) / self.sinkhorn_eps, n_iters=3).reshape(B, Q, K)
        log_p50 = F.log_softmax((t50 @ C.T) / self.temperature, dim=-1)
        bwd_losses = []
        for k in self.offsets:
            pos = 4 * t_idx + k - 1
            bwd_losses.append(-(q_mu * log_p50[:, pos, :]).sum(dim=-1).mean())
        l_bwd = torch.stack(bwd_losses).mean()

        total = 0.30 * l_ctr + 0.40 * l_fut + 0.30 * l_bwd
        with torch.no_grad():
            p_mean = F.softmax(logits0, dim=-1).mean(dim=(0, 1)).clamp_min(1e-8)
            perp_mu = float(torch.exp(-(p_mean * p_mean.log()).sum()).item())
            acc_ctr = (logits0.argmax(dim=-1) == q_12[:, :Q, :].argmax(dim=-1)).float().mean().item()
            qk2 = F.normalize(mu_q + self.delta_heads[0](mu_q), dim=-1)
            acc_k2 = ((qk2 @ C.T).argmax(dim=-1) == q_50[:, 4 * t_idx + 1, :].argmax(dim=-1)).float().mean().item()
        metrics = {
            "prmel_loss_ctr": round(float(l_ctr.item()), 4),
            "prmel_loss_fut": round(float(l_fut.item()), 4),
            "prmel_perp_mu": round(perp_mu, 2),
            "prmel_acc_ctr": round(100.0 * acc_ctr, 2),
            "prmel_acc_k2": round(100.0 * acc_k2, 2),
        }
        return total, metrics


# ---------------------------------------------------------------------------
# Exp 14: Option A Scaled Pure Neural CPC (VTLP-Warped Future Targets +
#         Right-Looking Conv g_mel + Longer Horizon k=2..8 + Mixed Negatives)
# ---------------------------------------------------------------------------

class _VTLPLogMel50Hz(nn.Module):
    """50 Hz 80-bin CMVN Log-Mel with vectorized GPU VTLP formant warping & SpecAugment.

    Zero phase-vocoder artifacts, 0.00 ms temporal misalignment, <0.3 ms on GPU:
      - Computes STFT magnitude once; each view applies an independent per-clip
        piecewise-linear Vocal Tract Length Perturbation (VTLP, alpha in [0.80, 1.25])
        shifting pitch & formants up/down by +-20-25% while keeping exact frame timing.
      - Adds non-linear dynamic perturbations (broadband noise floor + spectral gamma)
        before log + SpecAugment frequency masking after CMVN so neither static EQ nor
        recording noise floor can leak speaker identity across batch negatives.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop: int = 480,
        n_mels: int = 80,
        f_hi: float = 4800.0,
        f_max: float = 8000.0,
        freq_mask_max: int = 8,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop = hop
        self.n_mels = n_mels
        self.f_hi = f_hi
        self.f_max = f_max
        self.freq_mask_max = freq_mask_max
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        fb = build_mel_filterbank(sample_rate, n_fft, n_mels, f_min=64.0, f_max=f_max)
        self.register_buffer("mel_fb", fb, persistent=False)
        n_freq = n_fft // 2 + 1
        self.register_buffer(
            "f_bins", torch.linspace(0.0, sample_rate / 2.0, n_freq, dtype=torch.float32), persistent=False
        )

    @torch.no_grad()
    def stft_mag(self, wav_24k: torch.Tensor) -> tuple[torch.Tensor, int]:
        device = wav_24k.device
        target_t = wav_24k.shape[-1] // self.hop
        spec = torch.stft(
            wav_24k.squeeze(1).float(),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window.to(device=device, dtype=torch.float32),
            center=True,
            return_complex=True,
        )
        return spec.abs(), target_t  # [B, F, T_in]

    @torch.no_grad()
    def sample_view(
        self,
        spec_mag: torch.Tensor,
        target_t: int,
        alpha_min: float = 0.80,
        alpha_max: float = 1.25,
        use_noise_gamma: bool = True,
        aug_mode: str = "vtlp",
        eq_max_db: float = 0.35,
        domain_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, F_bins, T_in = spec_mag.shape
        device = spec_mag.device

        if aug_mode == "pitch_safe":
            # Zero frequency warping (0.00 semitone pitch preservation for music + speech!)
            warped = spec_mag
            use_eq_mask = torch.ones(B, dtype=torch.bool, device=device)
        else:
            nyq = self.sample_rate / 2.0
            # Per-clip VTLP warp factor alpha_b
            alpha = torch.empty(B, 1, device=device).uniform_(alpha_min, alpha_max)
            if aug_mode == "domain_aware" and domain_ids is not None:
                # Speech (domain_id == 0) gets VTLP; Music/Env (domain_id != 0) get exact alpha=1.0 + pitch-safe EQ!
                is_speech = (domain_ids.to(device) == 0).view(B, 1)
                alpha = torch.where(is_speech, alpha, torch.ones_like(alpha))
                use_eq_mask = ~is_speech.view(B)
            else:
                use_eq_mask = torch.zeros(B, dtype=torch.bool, device=device)

            f_row = self.f_bins.to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, F]

            # Piecewise-linear VTLP mapping: f_hi*1.25 = 6000 < f_max = 8000 -> always strictly monotonic
            f_low = f_row * alpha
            f_mid = self.f_hi * alpha + (f_row - self.f_hi) * (self.f_max - self.f_hi * alpha) / (self.f_max - self.f_hi)
            f_src = torch.where(f_row <= self.f_hi, f_low, torch.where(f_row <= self.f_max, f_mid, f_row))

            bin_pos = ((f_src / nyq) * (F_bins - 1)).clamp(0.0, float(F_bins - 1) - 1e-4)
            idx0 = bin_pos.long()
            idx1 = idx0 + 1
            frac = (bin_pos - idx0.float()).unsqueeze(-1)  # [B, F, 1]

            s0 = torch.gather(spec_mag, 1, idx0.unsqueeze(-1).expand(-1, -1, T_in))
            s1 = torch.gather(spec_mag, 1, idx1.unsqueeze(-1).expand(-1, -1, T_in))
            warped = (1.0 - frac) * s0 + frac * s1  # [B, F, T_in]
            if aug_mode == "domain_aware" and domain_ids is not None:
                # Guarantee bit-exact identity (zero interp rounding) for non-speech items
                warped = torch.where(use_eq_mask.view(B, 1, 1), spec_mag, warped)

        mel = torch.einsum("bft,fm->btm", warped, self.mel_fb.to(device=device, dtype=torch.float32))
        if mel.shape[1] >= target_t:
            mel = mel[:, :target_t]
        else:
            mel = F.pad(mel, (0, 0, 0, target_t - mel.shape[1]), mode="replicate")

        if use_eq_mask.any():
            # Apply pitch-safe mild noise + smooth random EQ spline on pitch-safe items
            mel_rms = mel.mean(dim=(1, 2), keepdim=True).clamp_min(1e-5)
            eps = torch.empty(B, 1, 1, device=device).uniform_(0.0, 0.015)
            mel_noisy = mel + eps * mel_rms * torch.rand_like(mel)
            mel = torch.where(use_eq_mask.view(B, 1, 1), mel_noisy, mel)
            log_mel = torch.log(mel.clamp_min(1e-5))
            if eq_max_db > 0.0:
                knots = torch.empty(B, 1, 6, device=device).uniform_(-eq_max_db, eq_max_db)
                eq_curve = F.interpolate(knots, size=self.n_mels, mode="linear", align_corners=True)
                log_mel = torch.where(use_eq_mask.view(B, 1, 1), log_mel + eq_curve, log_mel)
            lm = _clip_cmvn(log_mel)
        else:
            # Optional non-linear dynamic perturbation before log (for mixed cross-batch negs)
            if use_noise_gamma:
                mel_rms = mel.mean(dim=(1, 2), keepdim=True).clamp_min(1e-5)
                eps = torch.empty(B, 1, 1, device=device).uniform_(0.0, 0.02)
                mel = mel + eps * mel_rms * torch.rand_like(mel)
                gamma = torch.empty(B, 1, 1, device=device).uniform_(0.80, 1.20)
                mel = mel.clamp_min(1e-5).pow(gamma)

            lm = _clip_cmvn(torch.log(mel.clamp_min(1e-5)))  # [B, target_t, n_mels]

        # Light SpecAugment frequency masking (1 random band of 0..freq_mask_max bins per clip)
        if self.freq_mask_max > 0:
            widths = torch.randint(0, self.freq_mask_max + 1, (B,), device=device)
            starts = (torch.rand(B, device=device) * (self.n_mels - widths.float()).clamp_min(1.0)).long()
            m_idx = torch.arange(self.n_mels, device=device)[None, :]  # [1, M]
            fmask = (m_idx >= starts[:, None]) & (m_idx < (starts + widths)[:, None])  # [B, M]
            lm = lm.masked_fill(fmask.unsqueeze(1), 0.0)
        return lm


class RiviereMelV2CPCLoss(nn.Module):
    """Exp 14 (Option A): VTLP-Invariant Pure Neural CPC for Pocket TTS latent scaling.

    100% pure single-stage neural CPC (zero MFCCs, zero clusters, zero SpeechRank,
    zero speaker IDs, zero pretrained teacher):
      1. VTLP-warped future targets: Pocket TTS encodes clean audio -> `mu`, while
         decoder-free `g_mel` encodes a randomly vocal-tract-warped + noise/gamma/SpecAug
         copy of the 50 Hz Log-Mel (`alpha ~ U[0.80, 1.25]`). Because `mu` cannot know
         `alpha`, both `mu` and `g_mel` must discard speaker vocal-tract length & timbre!
      2. Right-looking 3-frame Conv `g_mel` (`[s, s+1, s+2]`, 60 ms local dynamics):
         captures formant slopes & plosive bursts with ZERO backward leak into `mu_t`!
      3. Strictly-causal centered 80 ms anchor (`l_ctr`): averages `sg(z50[4t], z50[4t+1])`,
         covering `[4t..4t+3]` with center-weighted `[1,2,2,1]` weights and zero future peek.
      4. Extended horizon `k = 2..8` (+40..160 ms), optional mixed (same-clip + cross-speaker
         batch) negatives, and optional stratified dual VTLP views (`n_vtlp_views=2`).
    """

    def __init__(
        self,
        latent_dim: int = 32,
        hidden_dim: int = 128,
        sample_rate: int = 24000,
        frame_rate: float = 12.5,
        g_mel_kernel: int | None = None,
        offsets_50hz: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8),
        temperature: float = 0.1,
        exclude_radius: int = 2,
        neg_mode: str = "same",
        n_vtlp_views: int = 1,
        alpha_min: float = 0.80,
        alpha_max: float = 1.25,
        freq_mask_max: int = 8,
        use_noise_gamma: bool = True,
        ctr_weight: float = 0.30,
        fut_weight: float = 0.70,
        aug_mode: str = "vtlp",
    ):
        super().__init__()
        assert neg_mode in ("same", "mixed"), f"Unsupported neg_mode: {neg_mode}"
        assert n_vtlp_views in (1, 2), f"Unsupported n_vtlp_views: {n_vtlp_views}"
        assert aug_mode in ("vtlp", "pitch_safe", "domain_aware"), f"Unsupported aug_mode: {aug_mode}"
        self.aug_mode = aug_mode
        sub_f = 50.0 / float(frame_rate)
        assert abs(sub_f - round(sub_f)) < 1e-6 and int(round(sub_f)) >= 1, (
            f"50 Hz mel grid must be an integer multiple of frame_rate={frame_rate}"
        )
        self.frame_rate = float(frame_rate)
        self.sub = int(round(sub_f))  # 4 @ 12.5Hz, 2 @ 25Hz, 1 @ 50Hz
        if g_mel_kernel is None:
            self.g_mel_kernel = 3 if self.sub >= 4 else (2 if self.sub == 2 else 1)
        else:
            self.g_mel_kernel = int(g_mel_kernel)
        # Physical-time +-40ms neighbor exclusion for l_ctr (0 @ 12.5Hz, 1 @ 25Hz, 2 @ 50Hz)
        self.ctr_exclude_radius = 0 if self.frame_rate <= 12.5 else max(1, int(round(0.040 * self.frame_rate)))
        self.offsets = offsets_50hz
        self.temperature = temperature
        self.exclude_radius = exclude_radius
        self.neg_mode = neg_mode
        self.n_vtlp_views = n_vtlp_views
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.use_noise_gamma = use_noise_gamma
        self.ctr_weight = ctr_weight
        self.fut_weight = fut_weight
        self.mel = _VTLPLogMel50Hz(sample_rate=sample_rate, n_mels=80, freq_mask_max=freq_mask_max)
        # Right-looking conv (output s sees ONLY [s .. s+gk-1] -> 0.000 backward leak!)
        self.conv_in = nn.Conv1d(80, hidden_dim, kernel_size=self.g_mel_kernel)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.proj = nn.Linear(hidden_dim, latent_dim, bias=False)
        self.delta_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in offsets_50hz])
        for h in self.delta_heads:
            nn.init.zeros_(h.weight)
        self.last_metrics: dict[str, float] = {}

    def forward(
        self, mu: torch.Tensor, wav_24k: torch.Tensor, domain_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """DDP-safe forward returning only the scalar loss tensor (metrics cached in self.last_metrics)."""
        loss, metrics = self.forward_with_metrics(mu, wav_24k, domain_ids=domain_ids)
        self.last_metrics = metrics
        return loss

    def _encode_mel(self, lm50: torch.Tensor) -> torch.Tensor:
        # lm50: [B, T50, 80] -> right-pad (gk-1) frames so conv_in output[s] depends ONLY on [s .. s+gk-1]
        x = lm50.transpose(1, 2)
        if self.g_mel_kernel > 1:
            x = F.pad(x, (0, self.g_mel_kernel - 1), mode="replicate")
        h = self.conv_in(x).transpose(1, 2)  # [B, T50, H]
        h = F.gelu(self.ln1(h))
        h = h + F.gelu(self.ln2(self.fc2(h)))
        return self.proj(h)  # [B, T50, D]

    def _loss_for_view(
        self, mu_q: torch.Tensor, q0: torch.Tensor, qk_list: list[torch.Tensor], lm50: torch.Tensor, T: int
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, Q, D = mu_q.shape
        device = mu_q.device
        sub = self.sub

        z50_raw = self._encode_mel(lm50)  # [B, sub*T, D]
        z50 = _clip_cmvn(z50_raw)
        # Strictly-causal centered anchor covering token t's exact [sub*t .. sub*t+sub-1] window:
        # 12.5Hz (sub=4, gk=3) -> subframes 0..1; 25Hz (sub=2, gk=2) -> subframe 0; 50Hz (sub=1, gk=1) -> subframe 0
        n_valid_sub = max(1, sub - self.g_mel_kernel + 1)
        z_anc_det = _clip_cmvn(z50_raw.detach().reshape(B, T, sub, D)[:, :, :n_valid_sub, :].mean(dim=2))

        t50 = F.normalize(z50[:, sub:, :], dim=-1)  # [B, C50, D]
        t_anc = F.normalize(z_anc_det[:, 1:, :], dim=-1)  # [B, C_anc, D] (detached!)
        C50 = t50.shape[1]
        C_anc = t_anc.shape[1]

        t_idx = torch.arange(1, 1 + Q, device=device)  # [Q]
        metrics: dict[str, float] = {}

        if self.neg_mode == "same":
            logits0 = (q0 @ t_anc.transpose(1, 2)) / self.temperature
            if self.ctr_exclude_radius > 0:
                q_pos0 = torch.arange(Q, device=device)[:, None]
                c_pos0 = torch.arange(C_anc, device=device)[None, :]
                d0 = (c_pos0 - q_pos0).abs()
                logits0 = logits0.masked_fill(((d0 > 0) & (d0 <= self.ctr_exclude_radius)).unsqueeze(0), -1e4)
            labels0 = torch.arange(Q, device=device).repeat(B)
            l_ctr = F.cross_entropy(logits0.reshape(B * Q, C_anc), labels0)
            with torch.no_grad():
                acc_ctr = (logits0.reshape(B * Q, C_anc).argmax(dim=-1) == labels0).float().mean().item()

            c_idx = torch.arange(C50, device=device)[None, :]
            t50_t = t50.transpose(1, 2)
            fut_losses = []
            for qk, k in zip(qk_list, self.offsets):
                logits_k = (qk @ t50_t) / self.temperature
                pos = sub * t_idx + k - 1
                dist = (c_idx - pos[:, None]).abs()
                logits_k = logits_k.masked_fill(((dist > 0) & (dist <= self.exclude_radius)).unsqueeze(0), -1e4)
                fl = logits_k.reshape(B * Q, C50)
                fy = pos.repeat(B)
                fut_losses.append(F.cross_entropy(fl, fy))
                if len(self.offsets) <= 4 or k in (2, 3, 5, 8):
                    with torch.no_grad():
                        metrics[f"rmv2_acc_k{k}"] = round(100.0 * (fl.argmax(dim=-1) == fy).float().mean().item(), 2)
        else:
            # Mixed negatives: same-clip + cross-speaker batch negatives (VTLP blocks speaker shortcut!)
            q0_flat = q0.reshape(B * Q, D)
            t_anc_flat = t_anc.reshape(B * C_anc, D)
            logits0 = (q0_flat @ t_anc_flat.T) / self.temperature  # [B*Q, B*C_anc]
            b_q = torch.arange(B, device=device).repeat_interleave(Q)
            q_local = torch.arange(Q, device=device).repeat(B)
            labels0 = b_q * C_anc + q_local
            if self.ctr_exclude_radius > 0:
                b_a = torch.arange(B, device=device).repeat_interleave(C_anc)
                a_local = torch.arange(C_anc, device=device).repeat(B)
                d0 = (a_local[None, :] - q_local[:, None]).abs()
                excl0 = (b_q[:, None] == b_a[None, :]) & (d0 > 0) & (d0 <= self.ctr_exclude_radius)
                logits0 = logits0.masked_fill(excl0, -1e4)
            l_ctr = F.cross_entropy(logits0, labels0)
            with torch.no_grad():
                acc_ctr = (logits0.argmax(dim=-1) == labels0).float().mean().item()

            t50_flat = t50.reshape(B * C50, D)
            b_c = torch.arange(B, device=device).repeat_interleave(C50)  # [B*C50]
            c_local = torch.arange(C50, device=device).repeat(B)  # [B*C50]
            same_clip_mat = b_q[:, None] == b_c[None, :]  # [B*Q, B*C50]

            fut_losses = []
            for qk, k in zip(qk_list, self.offsets):
                qk_flat = qk.reshape(B * Q, D)
                logits_k = (qk_flat @ t50_flat.T) / self.temperature  # [B*Q, B*C50]
                pos_local = (sub * t_idx + k - 1).repeat(B)  # [B*Q]
                fy = b_q * C50 + pos_local
                dist = (c_local[None, :] - pos_local[:, None]).abs()
                excl = same_clip_mat & (dist > 0) & (dist <= self.exclude_radius)
                logits_k = logits_k.masked_fill(excl, -1e4)
                fut_losses.append(F.cross_entropy(logits_k, fy))
                if len(self.offsets) <= 4 or k in (2, 3, 5, 8):
                    with torch.no_grad():
                        metrics[f"rmv2_acc_k{k}"] = round(100.0 * (logits_k.argmax(dim=-1) == fy).float().mean().item(), 2)

        l_fut = torch.stack(fut_losses).mean()
        total = self.ctr_weight * l_ctr + self.fut_weight * l_fut
        with torch.no_grad():
            metrics["rmv2_acc_ctr"] = round(100.0 * acc_ctr, 2)
            metrics["rmv2_loss_ctr"] = round(float(l_ctr.item()), 4)
            metrics["rmv2_loss_fut"] = round(float(l_fut.item()), 4)
        return total, metrics

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor, domain_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, float]]:
        _, T, _ = mu.shape
        spec_mag, target_t = self.mel.stft_mag(wav_24k)

        # Reserve enough tail frames so max offset + right-looking conv stay strictly in bounds
        max_t = (self.sub * (T - 1) - max(self.offsets) - self.g_mel_kernel + 1) // self.sub
        t_end = min(T - 1, max_t + 1)
        mu_q = mu[:, 1:t_end, :].float()
        q0 = F.normalize(mu_q, dim=-1)
        qk_list = [F.normalize(mu_q + head(mu_q), dim=-1) for head in self.delta_heads]

        if self.n_vtlp_views == 1:
            lm50 = self.mel.sample_view(
                spec_mag,
                target_t,
                alpha_min=self.alpha_min,
                alpha_max=self.alpha_max,
                use_noise_gamma=self.use_noise_gamma,
                aug_mode=self.aug_mode,
                domain_ids=domain_ids,
            )
            return self._loss_for_view(mu_q, q0, qk_list, lm50, T)

        # Stratified dual VTLP views: guaranteed both shorter-vocal-tract (up) & longer-vocal-tract (down)!
        lm_up = self.mel.sample_view(
            spec_mag, target_t, alpha_min=self.alpha_min, alpha_max=1.02,
            use_noise_gamma=self.use_noise_gamma, aug_mode=self.aug_mode, domain_ids=domain_ids,
        )
        lm_dn = self.mel.sample_view(
            spec_mag, target_t, alpha_min=0.98, alpha_max=self.alpha_max,
            use_noise_gamma=self.use_noise_gamma, aug_mode=self.aug_mode, domain_ids=domain_ids,
        )
        l1, m1 = self._loss_for_view(mu_q, q0, qk_list, lm_up, T)
        l2, m2 = self._loss_for_view(mu_q, q0, qk_list, lm_dn, T)
        total = 0.5 * (l1 + l2)
        metrics = {k: round(0.5 * (m1[k] + m2[k]), 4 if "loss" in k else 2) for k in m1}
        return total, metrics


# ---------------------------------------------------------------------------
# Exp 16: Audio-Only Dense Stride-4 Sub-Frame Distillation Losses (Audit §5.1)
# ---------------------------------------------------------------------------

class DensePhaseSlotLoss(nn.Module):
    """Exp 16 Test #2: Predicts the 3 past-only 20 ms dense slots from native 12.5 Hz mu.

    Uses the shared causal downsample conv evaluated at stride 4 (`mu_dense`, 50 Hz) in the
    exact same forward pass, with gradients stopped on `mu_dense`. Each native 12.5 Hz token
    `mu_t` (identical to dense slot `4t+3`) is expanded via a tiny training-only linear head
    `Linear(32 -> 3*32)` to predict normalized slots `(4t+0, 4t+1, 4t+2)` via cosine loss.
    Slot 3 (`4t+3`) is omitted so it cannot become a trivial identity copy.
    Zero external weights, zero transcripts, zero deployment change!
    """

    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.slot_head = nn.Linear(latent_dim, 3 * latent_dim, bias=False)

    def forward_with_metrics(
        self, mu: torch.Tensor, mu_dense: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        # Drop t=0 (left-edge replicate padding)
        B, T, D = mu.shape
        u = F.normalize(mu[:, 1:, :].float(), dim=-1)  # [B, T-1, 32]
        preds = self.slot_head(u).reshape(B, T - 1, 3, D)
        preds = F.normalize(preds, dim=-1)

        with torch.no_grad():
            tgts = mu_dense.detach()[:, 4:, :].float().reshape(B, T - 1, 4, D)[:, :, :3, :]
            tgts = F.normalize(tgts, dim=-1)

        cos = (preds * tgts).sum(dim=-1)  # [B, T-1, 3]
        loss = (1.0 - cos).mean()
        with torch.no_grad():
            c_slot = cos.mean(dim=(0, 1))
            metrics = {
                "dense_slot_loss": round(float(loss.item()), 4),
                "dense_slot0_cos": round(float(c_slot[0].item()), 4),
                "dense_slot1_cos": round(float(c_slot[1].item()), 4),
                "dense_slot2_cos": round(float(c_slot[2].item()), 4),
            }
        return loss, metrics


class DenseDistanceMatchLoss(nn.Module):
    """Exp 16 Test #3: Matches native 12.5 Hz cosine distances to 50 Hz dense window distances.

    Zero extra parameters, zero external weights, zero transcripts, zero deployment change:
      - For pairs of 80 ms windows `(i, j)` across the micro-batch (within-clip & cross-speaker),
        computes the mean cosine distance across their 4 aligned dense 20 ms readings
        `D_tgt(i, j) = mean_{r=0..3} (1 - cos(mu_dense[4i+r], mu_dense[4j+r]))` with stop-grad.
      - Trains native cosine distance `D_nat(i, j) = 1 - cos(mu_i, mu_j)` to match `D_tgt(i, j)`,
        weighting 50% on the top-K most-similar windows per query (phonetic precision) and
        50% on all off-diagonal pairs (global scale & anti-collapse).
    """

    def __init__(self, top_k_sim: int = 16):
        super().__init__()
        self.top_k_sim = top_k_sim

    def forward_with_metrics(
        self, mu: torch.Tensor, mu_dense: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu.shape
        u = F.normalize(mu[:, 1:, :].float(), dim=-1).reshape(-1, D)  # [N, 32]
        N = u.shape[0]
        d_nat = 1.0 - (u @ u.T)  # [N, N]

        with torch.no_grad():
            v = F.normalize(mu_dense.detach()[:, 4:, :].float().reshape(N, 4, D), dim=-1)  # [N, 4, 32]
            sim4 = torch.einsum("ird,jrd->ijr", v, v)  # [N, N, 4]
            d_tgt = (1.0 - sim4).mean(dim=-1)  # [N, N]
            eye_mask = torch.eye(N, dtype=torch.bool, device=u.device)
            off_mask = ~eye_mask
            k = min(self.top_k_sim, max(1, N - 1))
            d_tgt_for_topk = d_tgt.masked_fill(eye_mask, 1e4)
            _, sim_idx = torch.topk(d_tgt_for_topk, k=k, dim=-1, largest=False)  # [N, k]

        # 50% hard/similar pairs + 50% all off-diagonal pairs (prevents collapse)
        d_nat_sim = torch.gather(d_nat, 1, sim_idx)
        d_tgt_sim = torch.gather(d_tgt, 1, sim_idx)
        l_sim = F.mse_loss(d_nat_sim, d_tgt_sim)
        l_all = F.mse_loss(d_nat[off_mask], d_tgt[off_mask])
        loss = 0.5 * l_sim + 0.5 * l_all

        with torch.no_grad():
            dn = d_nat[off_mask]
            dt = d_tgt[off_mask]
            dn_c = dn - dn.mean()
            dt_c = dt - dt.mean()
            corr = float((dn_c * dt_c).sum() / (dn_c.norm() * dt_c.norm()).clamp_min(1e-8))
            metrics = {
                "dense_dist_loss": round(float(loss.item()), 5),
                "dense_dist_sim_mae": round(float((d_nat_sim - d_tgt_sim).abs().mean().item()), 4),
                "dense_dist_all_mae": round(float((dn - dt).abs().mean().item()), 4),
                "dense_dist_corr": round(corr, 4),
            }
        return loss, metrics


# ---------------------------------------------------------------------------
# Exp 19: Multi-Timescale Self-Supervised CPC for Universal Audio (Speech + Music)
# ---------------------------------------------------------------------------

class MultiTimescaleMelCPCLoss(nn.Module):
    """Exp 19E: Strictly-causal Multi-Timescale CPC across Short, Medium, and Long horizons.

    All three timescales share a single pitch-safe augmented 50 Hz Log-Mel STFT and have
    exact 0.000 backward leak into causal `mu_t`:
      - Current anchor (`l_ctr`, w=0.25): 40 ms right-looking detached anchor (same-clip, ±40 ms excl)
      - Short (`l_short`, w=0.40): 40-100 ms ahead (50 Hz frames k=2,3,4,5; phonemes & attacks)
      - Medium (`l_mid`, w=0.20): 160-600 ms ahead (160 ms right-looking pooled mel windows,
        offsets d=(4, 8, 12) latent frames @ 25 Hz; mixed clip+batch negs -> syllables, notes, motifs)
      - Long (`l_long`, w=0.15): 0.80-2.52 s ahead (480 ms right-looking pooled mel windows,
        offsets d=(20, 36, 52) latent frames @ 25 Hz; mixed clip+batch negs on 6.25 Hz candidate grid
        -> prevents RoPE clock cheat while learning beats, bars, harmonic progressions & prosody!)
    """

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        sample_rate: int = 24000,
        frame_rate: float = 25.0,
        short_offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        mid_offsets_lat: tuple[int, ...] = (4, 8, 12),
        long_offsets_lat: tuple[int, ...] = (20, 36, 52),
        temperature: float = 0.1,
        aug_mode: str = "pitch_safe",
        freq_mask_max: int = 4,
        w_ctr: float = 0.25,
        w_short: float = 0.40,
        w_mid: float = 0.20,
        w_long: float = 0.15,
    ):
        super().__init__()
        self.short_cpc = RiviereMelV2CPCLoss(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            sample_rate=sample_rate,
            frame_rate=frame_rate,
            offsets_50hz=short_offsets_50hz,
            temperature=temperature,
            neg_mode="same",
            n_vtlp_views=1,
            freq_mask_max=freq_mask_max,
            use_noise_gamma=False,
            ctr_weight=w_ctr / max(w_ctr + w_short, 1e-6),
            fut_weight=w_short / max(w_ctr + w_short, 1e-6),
            aug_mode=aug_mode,
        )
        self.sub = self.short_cpc.sub  # 2 @ 25 Hz
        self.temperature = temperature
        self.aug_mode = aug_mode
        self.mid_offsets = mid_offsets_lat
        self.long_offsets = long_offsets_lat
        self.w_ctr = w_ctr
        self.w_short = w_short
        self.w_mid = w_mid
        self.w_long = w_long

        # Medium-horizon target encoder (160 ms right-looking pooled mel -> D)
        self.mid_win_50hz = 8   # 8 x 20 ms = 160 ms
        self.g_mid = nn.Sequential(
            nn.Linear(80, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim, bias=False),
        )
        self.mid_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in mid_offsets_lat])
        for h in self.mid_heads:
            nn.init.zeros_(h.weight)

        # Long-horizon target encoder (480 ms right-looking pooled mel -> D)
        self.long_win_50hz = 24  # 24 x 20 ms = 480 ms (~1 beat @ 125 BPM)
        self.g_long = nn.Sequential(
            nn.Linear(80, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim, bias=False),
        )
        self.long_heads = nn.ModuleList([nn.Linear(latent_dim, latent_dim, bias=False) for _ in long_offsets_lat])
        for h in self.long_heads:
            nn.init.zeros_(h.weight)

        self.last_metrics: dict[str, float] = {}

    def _pooled_mixed_cpc(
        self,
        mu: torch.Tensor,
        lm50: torch.Tensor,
        win_50hz: int,
        offsets_lat: tuple[int, ...],
        g_net: nn.Module,
        heads: nn.ModuleList,
        cand_stride_lat: int,
        excl_radius_cand: int,
        prefix: str,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Strictly causal right-looking pooled CPC with mixed (same-clip + cross-batch) negatives.

        Target index u (in latent units) pools lm50[sub*u : sub*u + win_50hz], starting strictly at
        time u / frame_rate with 0.000 backward leak into mu_t whenever offset d >= 1!
        """
        B, T, D = mu.shape
        device = mu.device
        sub = self.sub

        # Compute right-looking pooled mel windows aligned to latent grid u = 0 .. U-1
        # lm50: [B, T50, 80] -> [B, 80, T50]
        lm_t = lm50.transpose(1, 2)
        pooled = F.avg_pool1d(lm_t, kernel_size=win_50hz, stride=sub).transpose(1, 2)  # [B, U, 80]
        U = pooled.shape[1]
        max_d = max(offsets_lat)
        if U <= max_d + 2:
            zero = mu.sum() * 0.0
            return zero, {f"{prefix}_loss": 0.0}

        # Encode all pooled windows -> clip-CMVN -> unit norm
        z_all = F.normalize(_clip_cmvn(g_net(pooled)), dim=-1)  # [B, U, D]

        # Subsample query & candidate indices by cand_stride_lat (keeps 8s clips fast & low VRAM!)
        # All offsets_lat are multiples of cand_stride_lat so positives land exactly on candidate grid!
        q_start = max(1, cand_stride_lat)
        q_end = min(T, U - max_d)
        q_lat_idx = torch.arange(q_start, q_end, cand_stride_lat, device=device)  # [Q]
        c_lat_idx = torch.arange(q_start, U, cand_stride_lat, device=device)      # [C]
        if len(q_lat_idx) < 2 or len(c_lat_idx) < 4:
            zero = mu.sum() * 0.0
            return zero, {f"{prefix}_loss": 0.0}

        mu_q = mu[:, q_lat_idx, :].float()  # [B, Q, D]
        t_cand = z_all[:, c_lat_idx, :]     # [B, C, D]
        Q, C = mu_q.shape[1], t_cand.shape[1]

        t_flat = t_cand.reshape(B * C, D)
        b_q = torch.arange(B, device=device).repeat_interleave(Q)
        b_c = torch.arange(B, device=device).repeat_interleave(C)
        same_clip = b_q[:, None] == b_c[None, :]  # [B*Q, B*C]
        c_local = torch.arange(C, device=device).repeat(B)  # [B*C]

        losses = []
        metrics: dict[str, float] = {}
        for head, d in zip(heads, offsets_lat):
            assert d % cand_stride_lat == 0, f"offset {d} must be divisible by cand_stride_lat={cand_stride_lat}"
            shift_c = d // cand_stride_lat
            qk = F.normalize(mu_q + head(mu_q), dim=-1).reshape(B * Q, D)
            logits = (qk @ t_flat.T) / self.temperature  # [B*Q, B*C]
            pos_local = (torch.arange(Q, device=device) + shift_c).repeat(B)
            fy = b_q * C + pos_local
            dist = (c_local[None, :] - pos_local[:, None]).abs()
            excl = same_clip & (dist > 0) & (dist <= excl_radius_cand)
            logits = logits.masked_fill(excl, -1e4)
            losses.append(F.cross_entropy(logits, fy))
            with torch.no_grad():
                metrics[f"{prefix}_acc_d{d}"] = round(100.0 * (logits.argmax(dim=-1) == fy).float().mean().item(), 2)

        loss = torch.stack(losses).mean()
        metrics[f"{prefix}_loss"] = round(float(loss.item()), 4)
        return loss, metrics

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        _, T, _ = mu.shape
        spec_mag, target_t = self.short_cpc.mel.stft_mag(wav_24k)
        lm50 = self.short_cpc.mel.sample_view(
            spec_mag,
            target_t,
            alpha_min=1.0,
            alpha_max=1.0,
            use_noise_gamma=False,
            aug_mode=self.aug_mode,
        )

        # 1. Current + Short (40-100 ms) using the shared augmented lm50 view
        sc = self.short_cpc
        max_t = (sc.sub * (T - 1) - max(sc.offsets) - sc.g_mel_kernel + 1) // sc.sub
        t_end = min(T - 1, max_t + 1)
        mu_q = mu[:, 1:t_end, :].float()
        q0 = F.normalize(mu_q, dim=-1)
        qk_list = [F.normalize(mu_q + head(mu_q), dim=-1) for head in sc.delta_heads]
        l_short_bundle, m_short = sc._loss_for_view(mu_q, q0, qk_list, lm50, T)

        # 2. Medium (160-600 ms, 160 ms windows, 12.5 Hz grid stride=2, +-2 excl = +-160 ms)
        l_mid, m_mid = self._pooled_mixed_cpc(
            mu, lm50, win_50hz=self.mid_win_50hz, offsets_lat=self.mid_offsets,
            g_net=self.g_mid, heads=self.mid_heads, cand_stride_lat=2, excl_radius_cand=2, prefix="ms_mid",
        )

        # 3. Long (0.80-2.52 s, 480 ms windows, 6.25 Hz grid stride=4, +-3 excl = +-480 ms)
        l_long, m_long = self._pooled_mixed_cpc(
            mu, lm50, win_50hz=self.long_win_50hz, offsets_lat=self.long_offsets,
            g_net=self.g_long, heads=self.long_heads, cand_stride_lat=4, excl_radius_cand=3, prefix="ms_long",
        )

        total = (self.w_ctr + self.w_short) * l_short_bundle + self.w_mid * l_mid + self.w_long * l_long
        metrics = {**m_short, **m_mid, **m_long}
        return total, metrics

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor) -> torch.Tensor:
        loss, metrics = self.forward_with_metrics(mu, wav_24k)
        self.last_metrics = metrics
        return loss


# ---------------------------------------------------------------------------
# Exp 20C: Strict Single-Variable Additive Causal-GRU Mid-Horizon CPC on 19D
# ---------------------------------------------------------------------------

class AdditiveGRUMidCPCLoss(nn.Module):
    """Exp 20C: Preserves 19D's exact short-term objective (w_ctr=0.30, w_fut=0.70, untouched!)
    and adds an additive causal-GRU medium-horizon CPC head (+ mid_weight * l_mid_gru).

    Unlike Exp 19E (which diluted w_short 0.70->0.40 and predicted 0.8-2.5s from single-frame mu_t),
    this summarizes causal history c_t = GRU(mu_{<=t}) (strictly causal, 0.000 future peek!) and
    predicts right-looking 160 ms mel windows at d=(4, 8, 12) latent steps (+160, +320, +480 ms)
    with same-clip negatives (matching RiviereMelV2CPCLoss's clean intra-clip discrimination,
    excluding +-2 = +-160 ms around positive) so it learns genuine medium-scale musical/syllabic
    transitions without cross-clip speaker/genre shortcuts!
    """

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dim: int = 256,
        sample_rate: int = 24000,
        frame_rate: float = 25.0,
        short_offsets_50hz: tuple[int, ...] = (2, 3, 4, 5),
        mid_offsets_lat: tuple[int, ...] = (4, 8, 12),
        temperature: float = 0.1,
        aug_mode: str = "pitch_safe",
        freq_mask_max: int = 4,
        ctr_weight: float = 0.30,
        fut_weight: float = 0.70,
        mid_weight: float = 0.25,
        alpha_min: float = 0.80,
        alpha_max: float = 1.25,
        mid_ctx_type: str = "gru",
    ):
        super().__init__()
        assert mid_ctx_type in ("gru", "mlp"), f"Unsupported mid_ctx_type: {mid_ctx_type}"
        self.mid_ctx_type = mid_ctx_type
        self.short_cpc = RiviereMelV2CPCLoss(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            sample_rate=sample_rate,
            frame_rate=frame_rate,
            offsets_50hz=short_offsets_50hz,
            temperature=temperature,
            neg_mode="same",
            n_vtlp_views=1,
            alpha_min=alpha_min,
            alpha_max=alpha_max,
            freq_mask_max=freq_mask_max,
            use_noise_gamma=False,
            ctr_weight=ctr_weight,
            fut_weight=fut_weight,
            aug_mode=aug_mode,
        )
        self.sub = self.short_cpc.sub  # 2 @ 25 Hz
        self.temperature = temperature
        self.aug_mode = aug_mode
        self.mid_offsets = mid_offsets_lat
        self.mid_weight = mid_weight
        self.mid_win_50hz = 8  # 160 ms right-looking window

        # Context summarizer over mu: either strictly causal 1-layer GRU (mu_{<=t})
        # or param-matched single-frame MLP (mu_t only, zero temporal recurrence) for Exp 21C ablation
        if mid_ctx_type == "gru":
            self.ctx_gru = nn.GRU(latent_dim, hidden_dim, num_layers=1, batch_first=True)
            self.ctx_mlp = None
        else:
            mlp_w = int(round(hidden_dim * 1.40625))  # 360 @ hidden_dim=256 -> 247.7K params (~GRU 247.3K)
            self.ctx_gru = None
            self.ctx_mlp = nn.Sequential(
                nn.Linear(latent_dim, mlp_w),
                nn.LayerNorm(mlp_w),
                nn.GELU(),
                nn.Linear(mlp_w, mlp_w),
                nn.LayerNorm(mlp_w),
                nn.GELU(),
                nn.Linear(mlp_w, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
        self.mid_heads = nn.ModuleList([nn.Linear(hidden_dim, latent_dim, bias=False) for _ in mid_offsets_lat])

        # Target encoder over right-looking 160 ms pooled mel windows
        self.g_mid = nn.Sequential(
            nn.Linear(80, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim, bias=False),
        )
        self.last_metrics: dict[str, float] = {}

    def forward_with_metrics(
        self, mu: torch.Tensor, wav_24k: torch.Tensor, domain_ids: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B, T, D = mu.shape
        device = mu.device
        sc = self.short_cpc
        spec_mag, target_t = sc.mel.stft_mag(wav_24k)
        lm50 = sc.mel.sample_view(
            spec_mag,
            target_t,
            alpha_min=sc.alpha_min,
            alpha_max=sc.alpha_max,
            use_noise_gamma=False,
            aug_mode=self.aug_mode,
            domain_ids=domain_ids,
        )

        # 1. Exact untouched 19D short-term CPC (w_ctr=0.30, w_fut=0.70)
        max_t = (sc.sub * (T - 1) - max(sc.offsets) - sc.g_mel_kernel + 1) // sc.sub
        t_end = min(T - 1, max_t + 1)
        mu_q = mu[:, 1:t_end, :].float()
        q0 = F.normalize(mu_q, dim=-1)
        qk_list = [F.normalize(mu_q + head(mu_q), dim=-1) for head in sc.delta_heads]
        l_short, m_short = sc._loss_for_view(mu_q, q0, qk_list, lm50, T)

        # 2. Mid-horizon context c_t (strictly causal GRU over mu_{<=t} OR single-frame MLP on mu_t)
        if self.mid_ctx_type == "gru":
            assert self.ctx_gru is not None
            c_seq, _ = self.ctx_gru(mu.float())  # [B, T, H], strictly causal!
        else:
            assert self.ctx_mlp is not None
            c_seq = self.ctx_mlp(mu.float())     # [B, T, H], strictly single-frame (zero recurrence!)
        pooled = F.avg_pool1d(lm50.transpose(1, 2), kernel_size=self.mid_win_50hz, stride=self.sub).transpose(1, 2)  # [B, U, 80]
        U = pooled.shape[1]
        z_mid = F.normalize(_clip_cmvn(self.g_mid(pooled)), dim=-1)  # [B, U, D]

        max_d = max(self.mid_offsets)
        # Drop t=0 and tail so all offsets stay strictly in bounds
        Q = min(T - 1, U - max_d - 1)
        c_q = c_seq[:, 1 : 1 + Q, :]          # [B, Q, H]
        t_cand = z_mid[:, 1:, :]              # [B, C, D] (index u_local = u - 1)
        C = t_cand.shape[1]
        t_cand_t = t_cand.transpose(1, 2)     # [B, D, C]
        c_idx = torch.arange(C, device=device)[None, :]  # [1, C]

        mid_losses = []
        m_mid: dict[str, float] = {}
        for head, d in zip(self.mid_heads, self.mid_offsets):
            qk = F.normalize(head(c_q), dim=-1)  # [B, Q, D]
            logits = (qk @ t_cand_t) / self.temperature  # [B, Q, C]
            pos = torch.arange(Q, device=device) + d  # positive index inside t_cand
            dist = (c_idx - pos[:, None]).abs()
            # Exclude +-4 latent frames (+-160 ms = exact window width!) around positive
            logits = logits.masked_fill(((dist > 0) & (dist <= 4)).unsqueeze(0), -1e4)
            fl = logits.reshape(B * Q, C)
            fy = pos.repeat(B)
            mid_losses.append(F.cross_entropy(fl, fy))
            with torch.no_grad():
                m_mid[f"gru_mid_acc_d{d}"] = round(100.0 * (fl.argmax(dim=-1) == fy).float().mean().item(), 2)

        l_mid = torch.stack(mid_losses).mean()
        m_mid["gru_mid_loss"] = round(float(l_mid.item()), 4)
        total = l_short + self.mid_weight * l_mid
        return total, {**m_short, **m_mid}

    def forward(self, mu: torch.Tensor, wav_24k: torch.Tensor, domain_ids: torch.Tensor | None = None) -> torch.Tensor:
        loss, metrics = self.forward_with_metrics(mu, wav_24k, domain_ids=domain_ids)
        self.last_metrics = metrics
        return loss
