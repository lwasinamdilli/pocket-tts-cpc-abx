"""Fit a teacher-free K=100 k-means codebook on 39-D CMVN MFCCs (HuBERT Iter-1 style).

Zero pretrained neural networks, zero labels: extracts 13 MFCCs + delta + delta-delta
at 12.5 Hz (per-utterance CMVN normalized to strip constant speaker/channel bias)
from train-clean-100 and runs fast GPU k-means++ / Lloyd iterations (~15 seconds).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from data import DEFAULT_DATA_DIR, list_audio_files, load_wav_24k
from losses import CMVNMFCCExtractor


@torch.no_grad()
def fit_kmeans_gpu(
    x: torch.Tensor, k: int = 100, iters: int = 50, seed: int = 42
) -> torch.Tensor:
    """Fast GPU k-means++ initialization + Lloyd iterations. x: [N, D] -> centroids [K, D]."""
    device = x.device
    N, D = x.shape
    g = torch.Generator(device=device).manual_seed(seed)

    # k-means++ initialization
    centroids = torch.empty((k, D), device=device, dtype=torch.float32)
    idx0 = int(torch.randint(0, N, (1,), generator=g, device=device).item())
    centroids[0] = x[idx0]
    min_sq = (x - centroids[0]).pow(2).sum(dim=-1)
    for c in range(1, k):
        probs = min_sq / min_sq.sum().clamp_min(1e-12)
        next_idx = int(torch.multinomial(probs, 1, generator=g).item())
        centroids[c] = x[next_idx]
        d_new = (x - centroids[c]).pow(2).sum(dim=-1)
        min_sq = torch.minimum(min_sq, d_new)

    # Lloyd iterations
    for it in range(iters):
        # Compute squared distances in chunks to keep memory tiny
        assign = torch.empty(N, dtype=torch.long, device=device)
        c_norm = centroids.pow(2).sum(dim=-1)  # [K]
        for s in range(0, N, 32768):
            xb = x[s : s + 32768]
            dists = xb.pow(2).sum(dim=-1, keepdim=True) + c_norm[None, :] - 2.0 * (xb @ centroids.T)
            assign[s : s + 32768] = dists.argmin(dim=-1)

        new_c = torch.zeros_like(centroids)
        counts = torch.bincount(assign, minlength=k).float()
        new_c.index_add_(0, assign, x)
        non_empty = counts > 0
        new_c[non_empty] /= counts[non_empty].unsqueeze(-1)
        # Re-seed any empty cluster with a random point
        if not non_empty.all():
            n_empty = int((~non_empty).sum().item())
            rand_idx = torch.randint(0, N, (n_empty,), generator=g, device=device)
            new_c[~non_empty] = x[rand_idx]
        shift = (new_c - centroids).pow(2).sum(dim=-1).sqrt().max().item()
        centroids = new_c
        if (it + 1) % 10 == 0 or it == 0:
            inertia = (x - centroids[assign]).pow(2).sum(dim=-1).mean().item()
            print(f"  iter {it+1:2d}/{iters}: inertia={inertia:.4f} max_shift={shift:.4f} active={int(non_empty.sum())}/{k}")
        if shift < 1e-4:
            break
    return centroids


def main():
    p = argparse.ArgumentParser(description="Fit CMVN-MFCC K-means codebook for Exp 4.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--split", type=str, default="train-clean-100")
    p.add_argument("--n-files", type=int, default=2000)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="/dev/shm/abx_data/cmvn_mfcc_kmeans100.pt")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    split_dir = Path(args.data_dir) / "LibriSpeech" / args.split
    files = list_audio_files(split_dir)
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(files), size=min(args.n_files, len(files)), replace=False)

    extractor = CMVNMFCCExtractor(sample_rate=24000).to(device)
    feats = []
    print(f"[kmeans] Extracting 39-D CMVN MFCCs from {len(chosen)} files in {args.split}...", flush=True)
    for i, idx in enumerate(chosen):
        wav = load_wav_24k(files[int(idx)], target_sr=24000)
        L = (len(wav) // 1920) * 1920
        if L < 1920 * 5:
            continue
        w_t = torch.from_numpy(wav[:L]).view(1, 1, L).to(device)
        f = extractor(w_t)[0]  # [T, 39]
        feats.append(f.cpu())
        if (i + 1) % 500 == 0:
            print(f"  processed {i+1}/{len(chosen)} files...", flush=True)

    all_feats = torch.cat(feats, dim=0).to(device)  # [N, 39]
    print(f"[kmeans] Fitting K={args.k} on {all_feats.shape[0]} frames ({all_feats.shape[1]}-D)...", flush=True)
    centroids = fit_kmeans_gpu(all_feats, k=args.k, iters=args.iters, seed=args.seed)

    # Check final cluster distribution entropy
    c_norm = centroids.pow(2).sum(dim=-1)
    dists = all_feats.pow(2).sum(dim=-1, keepdim=True) + c_norm[None, :] - 2.0 * (all_feats @ centroids.T)
    assign = dists.argmin(dim=-1)
    counts = torch.bincount(assign, minlength=args.k).float()
    probs = (counts / counts.sum()).clamp_min(1e-12)
    ppl = float(torch.exp(-(probs * probs.log()).sum()).item())
    print(f"[kmeans] Done! Cluster perplexity = {ppl:.1f} / {args.k} (min_cnt={int(counts.min())}, max_cnt={int(counts.max())})")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "centroids": centroids.cpu(),
            "k": args.k,
            "dim": all_feats.shape[1],
            "n_frames": all_feats.shape[0],
            "perplexity": ppl,
            "split": args.split,
            "seed": args.seed,
        },
        args.out,
    )
    print(f"[kmeans] Saved -> {args.out}")


if __name__ == "__main__":
    main()
