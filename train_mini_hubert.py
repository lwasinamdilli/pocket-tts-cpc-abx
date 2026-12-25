"""Teacher-free Bidirectional Mini-HuBERT trained from scratch on train-clean-100 (~10 min on 1 A100).

Zero pretrained weights, zero labels, zero external data:
  - Input: 24 kHz audio -> 50 Hz 80-bin log-Mel (per-clip CMVN) -> 3-layer Conv1d stem
    -> 8-layer Bidirectional Transformer (d_model=384, 6 heads, ~15M params).
  - Exact HuBERT training: 100% MASKED-ONLY cross-entropy loss (no unmasked memorization!),
    masking ~50% of 50 Hz frames in contiguous 8-12 frame (160-240 ms) spans.
  - Iter 1: predicts K=100 k-means clusters of 50 Hz 39-D CMVN MFCCs (5,000 steps @ bs=64).
  - Iter 2: fits K=500 k-means on Iter-1 layer-6 features (CMVN) and retrains from scratch (6,000 steps @ bs=64).
  - Evaluates 12.5 Hz (4x avg-pooled) dev-clean ABX directly after each iteration!
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import DEFAULT_DATA_DIR, DeterministicCropDataset, list_audio_files, load_wav_24k
from eval_abx import compute_abx_scores
from fit_kmeans import fit_kmeans_gpu
from losses import build_mel_filterbank


class LogMel50Hz(nn.Module):
    """50 Hz (20 ms hop) 80-bin log-Mel with per-utterance CMVN."""

    def __init__(self, sample_rate: int = 24000, n_fft: int = 1024, hop: int = 480, n_mels: int = 80):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        fb = build_mel_filterbank(sample_rate, n_fft, n_mels, f_min=64.0, f_max=8000.0)
        self.register_buffer("mel_fb", fb, persistent=False)

    @torch.no_grad()
    def forward(self, wav_24k: torch.Tensor) -> torch.Tensor:
        # wav_24k: [B, 1, L] -> [B, T_50, 80]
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
        log_mel = torch.log(mel.clamp_min(1e-5))
        if log_mel.shape[1] >= target_t:
            log_mel = log_mel[:, :target_t]
        else:
            log_mel = F.pad(log_mel, (0, 0, 0, target_t - log_mel.shape[1]), mode="replicate")
        mean = log_mel.mean(dim=1, keepdim=True)
        std = log_mel.std(dim=1, keepdim=True).clamp_min(1e-5)
        return (log_mel - mean) / std


class CMVNMFCC50Hz(nn.Module):
    """50 Hz 39-D CMVN MFCCs (13 MFCC + delta + delta-delta) for Iter-1 k-means."""

    def __init__(self, sample_rate: int = 24000, n_mels: int = 64, n_mfcc: int = 13, hop: int = 480):
        super().__init__()
        self.mel = LogMel50Hz(sample_rate=sample_rate, hop=hop, n_mels=n_mels)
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
        lm = self.mel(wav_24k)  # [B, T_50, 64]
        mfcc = lm @ self.dct.to(lm.device)
        d1 = self._delta(mfcc)
        d2 = self._delta(d1)
        feat = torch.cat([mfcc, d1, d2], dim=-1)  # [B, T_50, 39]
        mean = feat.mean(dim=1, keepdim=True)
        std = feat.std(dim=1, keepdim=True).clamp_min(1e-5)
        return (feat - mean) / std


class MiniHuBERT(nn.Module):
    """Lightweight 8-layer Bidirectional HuBERT (~15M params) operating at 50 Hz."""

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 8,
        num_clusters: int = 100,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_clusters = num_clusters
        self.mel_extractor = LogMel50Hz(n_mels=n_mels)

        self.conv_stem = nn.Sequential(
            nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
        )
        self.stem_norm = nn.LayerNorm(d_model)
        # Conv positional embedding (exact wav2vec2/HuBERT grouped conv pos emb!)
        self.pos_conv = nn.Conv1d(d_model, d_model, kernel_size=65, padding=32, groups=16)
        self.mask_emb = nn.Parameter(torch.randn(d_model) * 0.02)

        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=d_model * 4,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_clusters)

    def encode_features(
        self,
        wav_24k: torch.Tensor,
        mask: torch.Tensor | None = None,
        extract_layer: int = 6,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (final_hidden [B, T_50, D], layer_hidden [B, T_50, D])."""
        x = self.mel_extractor(wav_24k)  # [B, T_50, 80]
        h = self.conv_stem(x.transpose(1, 2)).transpose(1, 2)  # [B, T_50, D]
        h = self.stem_norm(h)
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_emb.to(h.dtype).view(1, 1, -1), h)
        pos = F.gelu(self.pos_conv(h.transpose(1, 2)).transpose(1, 2))
        h = h + pos

        layer_out = h
        for idx, layer in enumerate(self.layers, start=1):
            h = layer(h)
            if idx == extract_layer:
                layer_out = h
        return self.final_norm(h), layer_out

    def extract_12hz(
        self, wav_24k: torch.Tensor, target_frames: int, extract_layer: int = 6
    ) -> torch.Tensor:
        """Extract non-causal 4x average-pooled 12.5 Hz features [B, target_frames, D] (matches WavLM pooling!)."""
        _, feat_50 = self.encode_features(wav_24k, mask=None, extract_layer=extract_layer)
        feats_t = feat_50.float().transpose(1, 2)  # [B, D, T_50]
        needed = (target_frames - 1) * 4 + 8
        pad_tot = max(0, needed - feats_t.shape[-1])
        if pad_tot > 0:
            feats_t = F.pad(feats_t, (pad_tot // 2, pad_tot - pad_tot // 2), mode="replicate")
        pooled = F.avg_pool1d(feats_t, kernel_size=8, stride=4)
        return pooled[..., :target_frames].transpose(1, 2).contiguous()


def sample_hubert_mask(batch: int, t_len: int, device: torch.device, mask_prob: float = 0.50) -> torch.Tensor:
    """Contiguous 8-12 frame (160-240 ms) span masking at 50 Hz (exact HuBERT style)."""
    mask = torch.zeros(batch, t_len, dtype=torch.bool, device=device)
    target = int(round(t_len * mask_prob))
    for b in range(batch):
        covered = 0
        attempts = 0
        while covered < target and attempts < 40:
            span = int(torch.randint(8, 13, (1,)).item())
            start = int(torch.randint(0, max(1, t_len - span + 1), (1,)).item())
            mask[b, start : start + span] = True
            covered = int(mask[b].sum().item())
            attempts += 1
    return mask


@torch.no_grad()
def eval_hubert_abx(
    model: MiniHuBERT, data_dir: str, device: torch.device, extract_layer: int = 6
) -> dict[str, float]:
    model.eval()
    root = Path(data_dir)
    files = list_audio_files(root / "LibriSpeech" / "dev-clean")
    item_file = root / "ABX_data" / "dev-clean.item"
    feats_by_id: dict[str, np.ndarray] = {}
    for p in files:
        wav_np = load_wav_24k(p, target_sr=24000)
        rem = len(wav_np) % 1920
        if rem != 0:
            wav_np = np.pad(wav_np, (0, 1920 - rem))
        t_12 = len(wav_np) // 1920
        w = torch.from_numpy(wav_np).view(1, 1, -1).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            f12 = model.extract_12hz(w, target_frames=t_12, extract_layer=extract_layer)
        feats_by_id[p.stem] = f12[0].cpu().numpy().astype(np.float32)
    abx = compute_abx_scores(feats_by_id, item_file, frame_rate=12.5, align_mode="floor")
    abx["speaker_gap_abx"] = round(float(abx["across_abx"]) - float(abx["within_abx"]), 4)
    model.train()
    return abx


def fit_50hz_codebook(
    extractor_fn,
    data_dir: str,
    n_files: int,
    k: int,
    device: torch.device,
    seed: int = 42,
) -> torch.Tensor:
    files = list_audio_files(Path(data_dir) / "LibriSpeech" / "train-clean-100")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(files), size=min(n_files, len(files)), replace=False)
    feats = []
    with torch.no_grad():
        for i, idx in enumerate(chosen):
            wav = load_wav_24k(files[int(idx)], target_sr=24000)
            L = (len(wav) // 1920) * 1920
            if L < 1920 * 5:
                continue
            w = torch.from_numpy(wav[:L]).view(1, 1, L).to(device)
            f = extractor_fn(w)[0].float()  # [T_50, D]
            # Per-utterance CMVN
            f = (f - f.mean(dim=0, keepdim=True)) / f.std(dim=0, keepdim=True).clamp_min(1e-5)
            # Subsample 2x during k-means fit so 2000 files (~600k frames) fits in ~15s
            feats.append(f[::2].cpu())
            if (i + 1) % 500 == 0:
                print(f"  [km-50hz] extracted {i+1}/{len(chosen)} files...", flush=True)
    all_f = torch.cat(feats, dim=0).to(device)
    print(f"  [km-50hz] Fitting K={k} on {all_f.shape[0]} frames ({all_f.shape[1]}-D)...", flush=True)
    return fit_kmeans_gpu(all_f, k=k, iters=50, seed=seed)


def train_iteration(
    iter_num: int,
    target_fn,
    centroids: torch.Tensor,
    steps: int,
    batch_size: int,
    data_dir: str,
    out_dir: Path,
    device: torch.device,
    extract_layer: int = 6,
    seed: int = 42,
) -> tuple[MiniHuBERT, Path, dict]:
    torch.manual_seed(seed + iter_num * 100)
    k = centroids.shape[0]
    model = MiniHuBERT(d_model=384, nhead=6, num_layers=8, num_clusters=k).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"\n=== Mini-HuBERT Iter {iter_num} (K={k}, {n_params:.2f}M params, {steps} steps @ bs={batch_size}) ===", flush=True)

    c = centroids.to(device).float()
    c_norm = c.pow(2).sum(dim=-1)

    ds = DeterministicCropDataset(
        Path(data_dir) / "LibriSpeech" / "train-clean-100",
        crop_sec=4.0,
        sample_rate=24000,
        total_samples=steps * batch_size,
        seed=seed + iter_num * 17,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=8, pin_memory=True, drop_last=True)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.98), weight_decay=0.01)
    warmup = min(500, steps // 10)
    t0 = time.time()
    t_log = time.time()

    model.train()
    for step, wav in enumerate(loader, start=1):
        if step > steps:
            break
        wav = wav.to(device, non_blocking=True)
        # Cosine LR with warmup
        if step <= warmup:
            lr = 5e-4 * step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr = 1e-5 + 0.5 * (5e-4 - 1e-5) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        with torch.no_grad():
            tf = target_fn(wav).float()  # [B, T_50, D]
            tf = (tf - tf.mean(dim=1, keepdim=True)) / tf.std(dim=1, keepdim=True).clamp_min(1e-5)
            dists = tf.pow(2).sum(dim=-1, keepdim=True) + c_norm[None, None, :] - 2.0 * (tf @ c.T)
            targets = dists.argmin(dim=-1)  # [B, T_50]

        mask = sample_hubert_mask(wav.shape[0], targets.shape[1], device, mask_prob=0.50)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            h_final, _ = model.encode_features(wav, mask=mask, extract_layer=extract_layer)
            logits = model.classifier(h_final)  # [B, T_50, K]
            # 100% MASKED-ONLY HuBERT loss!
            loss = F.cross_entropy(logits[mask].float(), targets[mask])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if step == 1 or step % 500 == 0 or step == steps:
            with torch.no_grad():
                acc = (logits[mask].argmax(dim=-1) == targets[mask]).float().mean().item() * 100.0
            dt = time.time() - t_log
            t_log = time.time()
            print(
                f"  [Iter{iter_num}] step={step:5d}/{steps} loss={loss.item():.4f} "
                f"mask_acc={acc:5.2f}% lr={lr:.5f} ({dt:.1f}s)",
                flush=True,
            )

    t_eval = time.time()
    abx = eval_hubert_abx(model, data_dir, device, extract_layer=extract_layer)
    print(
        f"  [Iter{iter_num}] EVAL dev-clean (12.5 Hz, layer {extract_layer}): "
        f"within={abx['within_abx']:.2f}% across={abx['across_abx']:.2f}% "
        f"gap={abx['speaker_gap_abx']:.2f}% (eval {time.time()-t_eval:.1f}s, total {(time.time()-t0)/60:.1f}m)",
        flush=True,
    )

    ckpt_path = out_dir / f"mini_hubert_iter{iter_num}.pt"
    torch.save(
        {
            "iter": iter_num,
            "d_model": model.d_model,
            "nhead": 6,
            "num_layers": model.num_layers,
            "num_clusters": k,
            "extract_layer": extract_layer,
            "model": model.state_dict(),
            "abx": abx,
        },
        ckpt_path,
    )
    print(f"  [Iter{iter_num}] Saved -> {ckpt_path}", flush=True)
    return model, ckpt_path, abx


def main():
    p = argparse.ArgumentParser(description="Train teacher-free Mini-HuBERT (Iter 1 -> Iter 2) on train-clean-100.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=str, default="/dev/shm/abx_data/mini_hubert")
    p.add_argument("--iter1-steps", type=int, default=5000)
    p.add_argument("--iter2-steps", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--extract-layer", type=int, default=6)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Iteration 1: K=100 on 50 Hz 39-D CMVN MFCCs ---
    mfcc50 = CMVNMFCC50Hz().to(device)
    c1_path = out_dir / "centroids_iter1_k100.pt"
    if c1_path.exists():
        c1 = torch.load(c1_path, map_location="cpu", weights_only=False)["centroids"]
    else:
        c1 = fit_50hz_codebook(mfcc50, args.data_dir, n_files=2000, k=100, device=device, seed=42)
        torch.save({"centroids": c1.cpu()}, c1_path)

    m1, ckpt1, abx1 = train_iteration(
        iter_num=1,
        target_fn=mfcc50,
        centroids=c1,
        steps=args.iter1_steps,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        out_dir=out_dir,
        device=device,
        extract_layer=args.extract_layer,
    )

    # --- Iteration 2: K=500 on Iter-1 layer-6 50 Hz hidden states ---
    m1.eval()
    for p_ in m1.parameters():
        p_.requires_grad_(False)

    def iter1_feat_fn(w: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, f = m1.encode_features(w, mask=None, extract_layer=args.extract_layer)
        return f.float()

    c2_path = out_dir / "centroids_iter2_k500.pt"
    c2 = fit_50hz_codebook(iter1_feat_fn, args.data_dir, n_files=2000, k=500, device=device, seed=43)
    torch.save({"centroids": c2.cpu()}, c2_path)

    m2, ckpt2, abx2 = train_iteration(
        iter_num=2,
        target_fn=iter1_feat_fn,
        centroids=c2,
        steps=args.iter2_steps,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        out_dir=out_dir,
        device=device,
        extract_layer=args.extract_layer,
    )

    summary = {"iter1_abx": abx1, "iter2_abx": abx2, "ckpt1": str(ckpt1), "ckpt2": str(ckpt2)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== MINI-HUBERT COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
