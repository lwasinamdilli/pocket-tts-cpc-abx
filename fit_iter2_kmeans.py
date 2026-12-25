"""Fit a teacher-free HuBERT Iteration-2 k-means codebook (K=256) on our own Iter-1 tokenizer's 32-D mu.

100% teacher-free self-distillation:
  - Loads our own Exp 4 `exp4_cmvn_kmeans` EMA encoder (trained from scratch with zero pretrained nets).
  - Extracts 32-D posterior means `mu` on 2,000 `train-clean-100` clips.
  - Applies per-utterance CMVN `(mu - mean) / std` to strip constant speaker bias from the pseudo-labels.
  - Fits K=256 k-means centroids on GPU (~25 seconds).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from data import DEFAULT_DATA_DIR, list_audio_files, load_wav_24k
from fit_kmeans import fit_kmeans_gpu
from mimi_vae import MimiVAEConfig, PocketMimiVAE


def main():
    p = argparse.ArgumentParser(description="Fit HuBERT Iter-2 k-means codebook from Iter-1 checkpoint.")
    p.add_argument(
        "--iter1-ckpt",
        type=str,
        default="/dev/shm/abx_runs/exp4_clustering/exp4_cmvn_kmeans/checkpoints/best_abx.pt",
    )
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--split", type=str, default="train-clean-100")
    p.add_argument("--n-files", type=int, default=2000)
    p.add_argument("--k", type=int, default=256)
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="/dev/shm/abx_data/iter2_kmeans256.pt")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.iter1_ckpt, map_location="cpu", weights_only=False)
    state_key = "ema_model" if "ema_model" in ckpt else "model"
    has_spk = any(k.startswith("spk_proj.") for k in ckpt[state_key].keys())
    cfg = MimiVAEConfig.pocket(use_speaker_branch=has_spk)
    teacher = PocketMimiVAE(cfg).to(device).eval()
    teacher.load_state_dict(ckpt[state_key])
    print(
        f"[iter2-km] Loaded Iter-1 teacher from {args.iter1_ckpt} "
        f"(step={ckpt.get('step')}, across_abx={ckpt.get('metrics', {}).get('across_abx')}%)",
        flush=True,
    )

    split_dir = Path(args.data_dir) / "LibriSpeech" / args.split
    files = list_audio_files(split_dir)
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(files), size=min(args.n_files, len(files)), replace=False)

    feats = []
    print(f"[iter2-km] Extracting CMVN-normalized 32-D mu from {len(chosen)} files...", flush=True)
    with torch.no_grad():
        for i, idx in enumerate(chosen):
            wav = load_wav_24k(files[int(idx)], target_sr=24000)
            L = (len(wav) // 1920) * 1920
            if L < 1920 * 5:
                continue
            w_t = torch.from_numpy(wav[:L]).view(1, 1, L).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                mu, _ = teacher.encode_posterior(w_t)
            mu = mu[0].float()  # [T, 32]
            # Per-utterance CMVN strips residual constant speaker identity from Iter-1 pseudo-labels
            mu = (mu - mu.mean(dim=0, keepdim=True)) / mu.std(dim=0, keepdim=True).clamp_min(1e-5)
            feats.append(mu.cpu())
            if (i + 1) % 500 == 0:
                print(f"  processed {i+1}/{len(chosen)} files...", flush=True)

    all_feats = torch.cat(feats, dim=0).to(device)  # [N, 32]
    print(f"[iter2-km] Fitting K={args.k} on {all_feats.shape[0]} frames (32-D)...", flush=True)
    centroids = fit_kmeans_gpu(all_feats, k=args.k, iters=args.iters, seed=args.seed)

    c_norm = centroids.pow(2).sum(dim=-1)
    dists = all_feats.pow(2).sum(dim=-1, keepdim=True) + c_norm[None, :] - 2.0 * (all_feats @ centroids.T)
    assign = dists.argmin(dim=-1)
    counts = torch.bincount(assign, minlength=args.k).float()
    probs = (counts / counts.sum()).clamp_min(1e-12)
    ppl = float(torch.exp(-(probs * probs.log()).sum()).item())
    print(
        f"[iter2-km] Done! Cluster perplexity = {ppl:.1f} / {args.k} "
        f"(min_cnt={int(counts.min())}, max_cnt={int(counts.max())})"
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "centroids": centroids.cpu(),
            "k": args.k,
            "dim": all_feats.shape[1],
            "n_frames": all_feats.shape[0],
            "perplexity": ppl,
            "iter1_ckpt": str(args.iter1_ckpt),
            "split": args.split,
            "seed": args.seed,
        },
        args.out,
    )
    print(f"[iter2-km] Saved -> {args.out}")


if __name__ == "__main__":
    main()
