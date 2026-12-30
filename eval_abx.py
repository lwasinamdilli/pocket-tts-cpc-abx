"""Held-out evaluation suite (Check #2 in README (4).md).

Evaluates a PocketMimiVAE checkpoint on LibriSpeech dev-clean + Libri-Light dev-clean.item:
  1. Within-speaker and across-speaker ABX on the actual 32-D posterior means `mu` (12.5 Hz)
     using cosine distance + DTW, with fixed frame alignment and explicit skipped-segment reporting.
  2. Reconstruction quality on held-out dev-clean clips:
     - STOI (pystoi)
     - Speaker similarity (cosine sim of frozen WavLM speaker embeddings)
     - Mel-L1 & SI-SNR (auxiliary diagnostics)
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from pystoi import stoi as compute_stoi

from data import DEFAULT_DATA_DIR, list_audio_files, load_wav_24k
from losses import MultiScaleMelLoss, _resample_24k_to_16k_fft
from mimi_vae import MimiVAEConfig, PocketMimiVAE


# ---------------------------------------------------------------------------
# Fast exact Cosine + DTW on short phone sequences (1..8 frames at 12.5 Hz)
# ---------------------------------------------------------------------------

def cosine_dtw_matrix(
    seqs_a: list[np.ndarray], seqs_b: list[np.ndarray]
) -> np.ndarray:
    """Compute [len(seqs_a), len(seqs_b)] exact normalized cosine DTW distance matrix.

    Vectorized across all (na, nb) pairs simultaneously; at 12.5 Hz Lmax is typically 2..5
    so the DP loop takes only ~10 vectorized numpy ops per group.
    """
    na, nb = len(seqs_a), len(seqs_b)
    la = np.array([s.shape[0] for s in seqs_a], dtype=np.int32)
    lb = np.array([s.shape[0] for s in seqs_b], dtype=np.int32)
    max_a, max_b = int(la.max()), int(lb.max())
    dim = seqs_a[0].shape[1]

    a_pad = np.zeros((na, max_a, dim), dtype=np.float32)
    for i, s in enumerate(seqs_a):
        a_pad[i, : s.shape[0]] = s
    b_pad = np.zeros((nb, max_b, dim), dtype=np.float32)
    for j, s in enumerate(seqs_b):
        b_pad[j, : s.shape[0]] = s

    # All pairwise frame cosine distances: [na, nb, max_a, max_b]
    cost = 1.0 - np.einsum("iad,jbd->ijab", a_pad, b_pad, optimize=True)

    dp = np.full((na, nb, max_a, max_b), np.inf, dtype=np.float32)
    plen = np.zeros((na, nb, max_a, max_b), dtype=np.int32)
    dp[:, :, 0, 0] = cost[:, :, 0, 0]
    plen[:, :, 0, 0] = 1

    for r in range(1, max_a):
        dp[:, :, r, 0] = dp[:, :, r - 1, 0] + cost[:, :, r, 0]
        plen[:, :, r, 0] = r + 1
    for c in range(1, max_b):
        dp[:, :, 0, c] = dp[:, :, 0, c - 1] + cost[:, :, 0, c]
        plen[:, :, 0, c] = c + 1

    for r in range(1, max_a):
        for c in range(1, max_b):
            c_diag = dp[:, :, r - 1, c - 1]
            c_up = dp[:, :, r - 1, c]
            c_left = dp[:, :, r, c - 1]
            choose_diag = (c_diag <= c_up) & (c_diag <= c_left)
            choose_up = (~choose_diag) & (c_up <= c_left)
            best_cost = np.where(choose_diag, c_diag, np.where(choose_up, c_up, c_left))
            best_len = np.where(
                choose_diag,
                plen[:, :, r - 1, c - 1],
                np.where(choose_up, plen[:, :, r - 1, c], plen[:, :, r, c - 1]),
            )
            dp[:, :, r, c] = best_cost + cost[:, :, r, c]
            plen[:, :, r, c] = best_len + 1

    idx_i = np.arange(na)[:, None]
    idx_j = np.arange(nb)[None, :]
    end_r = la[:, None] - 1
    end_c = lb[None, :] - 1
    return (dp[idx_i, idx_j, end_r, end_c] / plen[idx_i, idx_j, end_r, end_c]).astype(np.float32)


# ---------------------------------------------------------------------------
# Parse Libri-Light .item file & slice features with fixed frame alignment
# ---------------------------------------------------------------------------

def slice_segment(
    feat: np.ndarray, onset: float, offset: float, frame_rate: float, align_mode: str = "floor"
) -> np.ndarray | None:
    """Slice [T, D] feature array for [onset, offset] seconds.

    align_mode:
      - 'floor': start = int(onset * frame_rate), end = int(offset * frame_rate)
                 (Libri-Light eval_ABX.py convention; segments with end <= start are skipped)
      - 'center': frames whose center (i + 0.5) / frame_rate lies in [onset, offset]
    """
    t_len = feat.shape[0]
    if align_mode == "floor":
        s = int(onset * frame_rate)
        e = int(offset * frame_rate)
    elif align_mode == "center":
        s = int(math.ceil(onset * frame_rate - 0.5))
        e = int(math.floor(offset * frame_rate - 0.5)) + 1
    else:
        raise ValueError(f"Unknown align_mode={align_mode}")

    s = max(0, s)
    e = min(t_len, e)
    if e <= s:
        return None
    return feat[s:e]


def compute_abx_scores(
    features_by_id: dict[str, np.ndarray],
    item_file: str | Path,
    frame_rate: float = 12.5,
    align_mode: str = "floor",
    max_per_group: int = 10,
    max_x_across: int = 5,
    seed: int = 0,
) -> dict[str, float | int]:
    """Compute balanced within-speaker and across-speaker ABX error rates (0..100%).

    Uses deterministic subsampling seeded by `seed` so Runs A, B, and C are evaluated
    on the exact same ABX triplets.
    """
    # Normalize every utterance feature along D once
    norm_feats: dict[str, np.ndarray] = {}
    for uid, f in features_by_id.items():
        norms = np.linalg.norm(f, axis=-1, keepdims=True)
        norm_feats[uid] = (f / np.maximum(norms, 1e-8)).astype(np.float32)

    # Group valid segments by context=(prev, next) -> speaker -> phone -> list[segment]
    # Also track skipped segments explicitly
    groups: dict[tuple[str, str], dict[str, dict[str, list[np.ndarray]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    total_items = 0
    missing_file = 0
    skipped_short = 0
    kept_items = 0
    frame_lens: list[int] = []

    with open(item_file, "r") as fp:
        header = fp.readline()
        assert header.startswith("#file"), f"Unexpected .item header: {header}"
        for line in fp:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            uid, onset_s, offset_s, phone, prev_p, next_p, spk = parts[:7]
            total_items += 1
            feat = norm_feats.get(uid)
            if feat is None:
                missing_file += 1
                continue
            seg = slice_segment(feat, float(onset_s), float(offset_s), frame_rate, align_mode)
            if seg is None:
                skipped_short += 1
                continue
            kept_items += 1
            frame_lens.append(seg.shape[0])
            groups[(prev_p, next_p)][spk][phone].append(seg)

    rng = np.random.default_rng(seed)

    # Deterministically cap each (context, speaker, phone) list to max_per_group
    sorted_contexts = sorted(groups.keys())
    capped: dict[tuple[str, str], dict[str, dict[str, list[np.ndarray]]]] = {}
    for ctx in sorted_contexts:
        capped[ctx] = {}
        for spk in sorted(groups[ctx].keys()):
            capped[ctx][spk] = {}
            for ph in sorted(groups[ctx][spk].keys()):
                segs = groups[ctx][spk][ph]
                if len(segs) > max_per_group:
                    idxs = rng.choice(len(segs), size=max_per_group, replace=False)
                    segs = [segs[i] for i in sorted(idxs)]
                capped[ctx][spk][ph] = segs

    # --- Within-speaker ABX ---
    # Cell: (phone_a, phone_b) -> list of context-speaker scores
    within_by_pair: dict[tuple[str, str], list[float]] = defaultdict(list)
    within_triplets = 0

    for ctx in sorted_contexts:
        for spk, ph_dict in capped[ctx].items():
            phones = sorted(ph_dict.keys())
            if len(phones) < 2:
                continue
            # Precompute within-phone and cross-phone DTW matrices for this (ctx, spk)
            d_self: dict[str, np.ndarray] = {}
            for ph in phones:
                if len(ph_dict[ph]) >= 2:
                    d_self[ph] = cosine_dtw_matrix(ph_dict[ph], ph_dict[ph])

            for i, pa in enumerate(phones):
                if pa not in d_self:
                    continue
                d_aa = d_self[pa]  # [na, na]
                na = d_aa.shape[0]
                for j, pb in enumerate(phones):
                    if i == j:
                        continue
                    d_ab = cosine_dtw_matrix(ph_dict[pa], ph_dict[pb])  # [na, nb]
                    nb = d_ab.shape[1]
                    # For every X=k in [0..na-1], A=m != k in [0..na-1], B=n in [0..nb-1]:
                    # error = (d(A, X) > d(B, X)) + 0.5 * (d(A, X) == d(B, X))
                    err_sum = 0.0
                    cnt = 0
                    for x_idx in range(na):
                        d_ax = np.delete(d_aa[:, x_idx], x_idx)  # [na - 1]
                        d_bx = d_ab[x_idx, :]  # [nb]
                        cmp_gt = (d_ax[:, None] > d_bx[None, :]).astype(np.float32)
                        cmp_eq = (d_ax[:, None] == d_bx[None, :]).astype(np.float32)
                        err_sum += float((cmp_gt + 0.5 * cmp_eq).sum())
                        cnt += (na - 1) * nb
                    within_by_pair[(pa, pb)].append(err_sum / cnt)
                    within_triplets += cnt

    within_abx = (
        100.0 * float(np.mean([np.mean(v) for v in within_by_pair.values()]))
        if within_by_pair
        else float("nan")
    )

    # --- Across-speaker ABX ---
    # A (phone_a, spk1), B (phone_b, spk1), X (phone_a, spk2 != spk1)
    across_by_pair: dict[tuple[str, str], list[float]] = defaultdict(list)
    across_triplets = 0

    for ctx in sorted_contexts:
        spks = sorted(capped[ctx].keys())
        if len(spks) < 2:
            continue
        # Map phone -> list of (spk, segs)
        phone_to_spks: dict[str, list[str]] = defaultdict(list)
        for spk in spks:
            for ph in capped[ctx][spk]:
                phone_to_spks[ph].append(spk)

        for spk1 in spks:
            ph_dict1 = capped[ctx][spk1]
            phones1 = sorted(ph_dict1.keys())
            if len(phones1) < 2:
                continue
            for pa in phones1:
                other_spks = [s for s in phone_to_spks[pa] if s != spk1]
                if not other_spks:
                    continue
                if len(other_spks) > max_x_across:
                    sel = rng.choice(len(other_spks), size=max_x_across, replace=False)
                    other_spks = [other_spks[i] for i in sorted(sel)]

                # Collect X segments from other speakers
                x_segs = [seg for s2 in other_spks for seg in capped[ctx][s2][pa]]
                if len(x_segs) > max_per_group:
                    sel = rng.choice(len(x_segs), size=max_per_group, replace=False)
                    x_segs = [x_segs[i] for i in sorted(sel)]

                a_segs = ph_dict1[pa]
                d_ax = cosine_dtw_matrix(a_segs, x_segs)  # [na, nx]
                na, nx = d_ax.shape

                for pb in phones1:
                    if pb == pa:
                        continue
                    b_segs = ph_dict1[pb]
                    d_bx = cosine_dtw_matrix(b_segs, x_segs)  # [nb, nx]
                    nb = d_bx.shape[0]
                    # Broadcast over [na, nb, nx]
                    diff = d_ax[:, None, :] - d_bx[None, :, :]
                    err = ((diff > 0).astype(np.float32) + 0.5 * (diff == 0).astype(np.float32)).mean()
                    across_by_pair[(pa, pb)].append(float(err))
                    across_triplets += na * nb * nx

    across_abx = (
        100.0 * float(np.mean([np.mean(v) for v in across_by_pair.values()]))
        if across_by_pair
        else float("nan")
    )

    return {
        "within_abx": round(within_abx, 4),
        "across_abx": round(across_abx, 4),
        "within_triplets": int(within_triplets),
        "across_triplets": int(across_triplets),
        "total_items": int(total_items),
        "kept_items": int(kept_items),
        "skipped_short_items": int(skipped_short),
        "skipped_short_pct": round(100.0 * skipped_short / max(total_items - missing_file, 1), 3),
        "missing_file_items": int(missing_file),
        "mean_seg_frames": round(float(np.mean(frame_lens)) if frame_lens else 0.0, 3),
        "align_mode": align_mode,
    }


# ---------------------------------------------------------------------------
# Speaker Similarity (frozen WavLM speaker verification model) + STOI + Mel
# ---------------------------------------------------------------------------

class SpeakerSimilarityScorer:
    """Computes cosine similarity between ground-truth & reconstructed speaker embeddings."""

    def __init__(
        self,
        model_name: str = "microsoft/wavlm-base-plus-sv",
        device: torch.device = torch.device("cpu"),
        cache_dir: str | None = None,
    ):
        from transformers import WavLMForXVector

        self.device = device
        self.model = WavLMForXVector.from_pretrained(model_name, cache_dir=cache_dir).to(device)
        self.model.eval()

    @torch.no_grad()
    def embed_24k(self, wav_24k: torch.Tensor) -> torch.Tensor:
        # wav_24k: [1, 1, L]
        wav_16k = _resample_24k_to_16k_fft(wav_24k.squeeze(1))
        mean = wav_16k.mean(dim=-1, keepdim=True)
        var = wav_16k.var(dim=-1, keepdim=True, unbiased=False)
        wav_16k = (wav_16k - mean) / torch.sqrt(var + 1e-7)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=wav_16k.is_cuda):
            emb = self.model(wav_16k).embeddings  # [1, 512]
        return F.normalize(emb.float(), dim=-1)

    @torch.no_grad()
    def similarity(self, wav_ref: torch.Tensor, wav_hat: torch.Tensor) -> float:
        e1 = self.embed_24k(wav_ref)
        e2 = self.embed_24k(wav_hat)
        return float((e1 * e2).sum(dim=-1).item())


def compute_si_snr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref - ref.mean()
    est = est - est.mean()
    dot = float(np.dot(est, ref))
    s_target = (dot / (float(np.dot(ref, ref)) + 1e-8)) * ref
    e_noise = est - s_target
    return float(10.0 * np.log10((np.dot(s_target, s_target) + 1e-8) / (np.dot(e_noise, e_noise) + 1e-8)))


@torch.no_grad()
def evaluate_model(
    model: PocketMimiVAE,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    device: torch.device = torch.device("cuda:0"),
    align_mode: str = "floor",
    max_recon_clips: int = 200,
    spk_scorer: SpeakerSimilarityScorer | None = None,
    hf_cache: str | None = None,
    return_audio_samples: int = 0,
) -> dict[str, float | int | str] | tuple[dict[str, float | int | str], list[dict]]:
    """Run full held-out evaluation (ABX + STOI + Speaker Sim + Mel-L1 + SI-SNR)."""
    was_training = model.training
    model.eval()

    data_root = Path(data_dir)
    dev_dir = data_root / "LibriSpeech" / "dev-clean"
    item_file = data_root / "ABX_data" / "dev-clean.item"
    files = list_audio_files(dev_dir)

    if spk_scorer is None:
        spk_scorer = SpeakerSimilarityScorer(
            device=device, cache_dir=hf_cache or str(data_root / "hf_cache")
        )
    mel_fn = MultiScaleMelLoss(sample_rate=model.sample_rate).to(device)

    # Deterministically choose held-out subset for reconstruction metrics (STOI, spk sim)
    rng = np.random.default_rng(12345)
    recon_list = sorted(
        rng.choice(len(files), size=min(max_recon_clips, len(files)), replace=False).tolist()
    )
    recon_indices = set(recon_list)
    sample_indices = set(recon_list[:return_audio_samples]) if return_audio_samples > 0 else set()

    features_by_id: dict[str, np.ndarray] = {}
    stois: list[float] = []
    spk_sims: list[float] = []
    mel_losses: list[float] = []
    si_snrs: list[float] = []
    audio_samples: list[dict] = []

    for idx, path in enumerate(files):
        uid = path.stem  # e.g. 6295-244435-0009
        wav_np = load_wav_24k(path, target_sr=model.sample_rate)
        wav = torch.from_numpy(wav_np).unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, L]

        mu, _ = model.encode_posterior(wav)  # [1, T, 32]
        features_by_id[uid] = mu[0].detach().cpu().numpy().astype(np.float32)

        if idx in recon_indices and len(wav_np) >= model.sample_rate:
            spk_cond = model.extract_speaker_cond(wav) if getattr(model, "use_speaker_branch", False) else None
            x_hat = model.decode_from_latent(mu, spk_cond=spk_cond)[..., : wav.shape[-1]]
            x_hat_np = x_hat[0, 0].detach().cpu().numpy().astype(np.float32)

            clip_stoi = float(compute_stoi(wav_np, x_hat_np, model.sample_rate, extended=False))
            clip_spk = spk_scorer.similarity(wav, x_hat)
            stois.append(clip_stoi)
            spk_sims.append(clip_spk)
            mel_losses.append(float(mel_fn(wav, x_hat).item()))
            si_snrs.append(compute_si_snr(wav_np, x_hat_np))
            if idx in sample_indices:
                # Cap audio sample length at 6s for compact W&B upload
                max_s = 6 * model.sample_rate
                audio_samples.append(
                    {
                        "uid": uid,
                        "sr": model.sample_rate,
                        "ref": wav_np[:max_s],
                        "hat": np.clip(x_hat_np[:max_s], -1.0, 1.0),
                        "stoi": round(clip_stoi, 3),
                        "spk_sim": round(clip_spk, 3),
                    }
                )

    abx = compute_abx_scores(
        features_by_id=features_by_id,
        item_file=item_file,
        frame_rate=model.frame_rate,
        align_mode=align_mode,
    )

    results = {
        **abx,
        "speaker_gap_abx": round(float(abx["across_abx"]) - float(abx["within_abx"]), 4),
        "stoi": round(float(np.mean(stois)), 4) if stois else float("nan"),
        "spk_sim": round(float(np.mean(spk_sims)), 4) if spk_sims else float("nan"),
        "mel_loss": round(float(np.mean(mel_losses)), 4) if mel_losses else float("nan"),
        "si_snr": round(float(np.mean(si_snrs)), 3) if si_snrs else float("nan"),
        "n_recon_clips": len(stois),
    }

    if was_training:
        model.train()
    if return_audio_samples > 0:
        return results, audio_samples
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate a PocketMimiVAE checkpoint on dev-clean.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-size", type=str, default="pocket", choices=["pocket", "calm"])
    parser.add_argument("--align-mode", type=str, default="floor", choices=["floor", "center"])
    parser.add_argument("--max-recon-clips", type=int, default=200)
    parser.add_argument("--use-ema", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_size = ckpt.get("model_size", args.model_size)
    frame_rate = float(ckpt.get("frame_rate", 12.5))
    ds_k = ckpt.get("downsample_kernel_size", None)
    latent_dim = int(ckpt.get("latent_dim", ckpt.get("args", {}).get("latent_dim", 32)))
    context = int(ckpt.get("context", ckpt.get("args", {}).get("context", 250)))
    cfg = (
        MimiVAEConfig.pocket(frame_rate=frame_rate, downsample_kernel_size=ds_k, latent_dim=latent_dim, context=context)
        if model_size == "pocket"
        else MimiVAEConfig.calm_speech(frame_rate=frame_rate, downsample_kernel_size=ds_k, latent_dim=latent_dim, context=context)
    )
    model = PocketMimiVAE(cfg).to(device)
    state_key = "ema_model" if (args.use_ema and "ema_model" in ckpt) else "model"
    model.load_state_dict(ckpt[state_key])

    res = evaluate_model(
        model,
        data_dir=args.data_dir,
        device=device,
        align_mode=args.align_mode,
        max_recon_clips=args.max_recon_clips,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
