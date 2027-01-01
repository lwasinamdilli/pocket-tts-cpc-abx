"""Universal Multi-Domain Audio Evaluation Suite (Exp 19).

Evaluates any PocketMimiVAE checkpoint across BOTH Speech and Music without using any
labels during training:
  1. Held-out Real Music Reconstruction (80 FMA-small held-out 6s tracks):
       - music_mel_loss, music_si_snr, music_stft_sc (+ 3 playable WAV samples)
  2. Musical Structure ABX Suite (zero training labels, fast ~3s on GPU):
       - Pitch ABX (1, 2, 5, 12 semitones — same & cross-timbre, matching tone_test.py)
       - Timbre ABX (across 1-semitone pitch shifts, matching tone_test.py)
       - Chord Quality ABX (Major / Minor / Dim / Sus4 across different instruments, same root)
       - Rhythm Pattern ABX (6 distinct rhythmic/tempo grooves across different drum/bass kits)
  3. Held-out Speech Eval (optional, via eval_abx.evaluate_model on LibriSpeech dev-clean).
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from eval_abx import compute_si_snr, cosine_dtw_matrix
from losses import MultiScaleMelLoss
from mimi_vae import PocketMimiVAE
from music_data import DEFAULT_ENV_DIR, DEFAULT_MUSIC_DIR, load_heldout_esc50, load_heldout_music_clips


def _abx_cosine_triplets(rows: list[list[np.ndarray]]) -> float:
    """rows: list of [a, b, x] unit-norm vectors -> ABX error %."""
    arr = np.asarray(rows, dtype=np.float32)  # [M, 3, D]
    a, b, x = arr[:, 0], arr[:, 1], arr[:, 2]
    # cos(a, x) > cos(b, x)  <=>  (a - b) . x > 0
    d = np.sum((a - b) * x, axis=-1)
    return float(np.mean((d < 0.0) + 0.5 * (d == 0.0)) * 100.0)


@torch.inference_mode()
def evaluate_pitch_and_timbre_abx(model: PocketMimiVAE, device: torch.device) -> dict[str, float]:
    """Exact replica of /root/work/abx_audit/tone_test.py (25 pitches x 3 timbres x 4 phases)."""
    rng = np.random.default_rng(42)
    N, R, T, sr = 25, 4, 3, 24000
    t = np.arange(int(sr * 0.40)) / sr
    env = np.clip(np.minimum(t, t[-1] - t) / 0.012, 0, 1)
    harm = np.arange(1, 11)
    a = []
    for p in range(N):
        f = 110.0 * 2.0 ** (p / 12.0)
        for w in [harm ** (-1.9), harm ** (-0.65), np.where(harm % 2 == 1, harm ** (-0.85), 0.0)]:
            for _ in range(R):
                s = env * (np.sin(2 * np.pi * f * t[:, None] * harm + rng.uniform(0, 2 * np.pi, 10)) @ w)
                s *= rng.uniform(0.05, 0.12) / np.sqrt((s ** 2).mean())
                a.append(s)
    x = torch.tensor(np.array(a), dtype=torch.float32).unsqueeze(1).to(device)
    h = torch.cat([model.encode_posterior(b)[0] for b in x.split(30)], dim=0)  # [300, F, D]
    fr = model.frame_rate
    i0 = int(round(0.12 * fr))
    i1 = max(i0 + 1, int(round(0.36 * fr)))
    hv = F.normalize(h[:, i0:i1].mean(dim=1), dim=-1).cpu().numpy().reshape(N, T, R, -1)

    out: dict[str, float] = {}
    for k in (1, 2, 5, 12):
        for cross in (False, True):
            rows = []
            for p in range(N - k):
                for s in range(T):
                    for r in range(R):
                        for tt in (set(range(T)) - {s} if cross else [s]):
                            for pa, pb in [(p, p + k), (p + k, p)]:
                                rows.append([hv[pa, s, r], hv[pb, s, r], hv[pa, tt, (r + 1) % R]])
            out[f"music_pitch_{k}st_{'cross' if cross else 'same'}"] = round(_abx_cosine_triplets(rows), 2)

    rows = []
    for p, s, tt, r in itertools.product(range(N), range(T), range(T), range(R)):
        if s != tt:
            for j in (p - 1, p + 1):
                if 0 <= j < N:
                    rows.append([hv[p, s, r], hv[p, tt, r], hv[j, s, (r + 1) % R]])
    out["music_timbre_1st"] = round(_abx_cosine_triplets(rows), 2)
    return out


@torch.inference_mode()
def evaluate_chord_quality_abx(model: PocketMimiVAE, device: torch.device) -> dict[str, float]:
    """Polyphonic chord quality ABX (Major / Minor / Dim / Sus4) across different instruments (same root)."""
    rng = np.random.default_rng(123)
    sr = 24000
    t = np.arange(int(sr * 0.60)) / sr
    env = np.clip(t / 0.015, 0, 1) * np.exp(-1.8 * t)
    harm = np.arange(1, 9)
    chords = [
        (0, 4, 7),  # Major
        (0, 3, 7),  # Minor
        (0, 3, 6),  # Diminished
        (0, 5, 7),  # Sus4
    ]
    timbres = [
        harm ** (-1.8),                              # warm electric piano
        harm ** (-0.7),                              # bright saw/strings
        np.where(harm % 2 == 1, harm ** (-0.9), 0),  # hollow organ/clarinet
    ]
    roots = 12  # C3 (130.8 Hz) .. B3
    C, I, R = len(chords), len(timbres), 3
    clips = []
    for root in range(roots):
        f0 = 130.81 * 2.0 ** (root / 12.0)
        for ch in chords:
            for w_h in timbres:
                for _ in range(R):
                    sig = np.zeros_like(t)
                    for semi in ch:
                        f = f0 * 2.0 ** (semi / 12.0)
                        phases = rng.uniform(0, 2 * np.pi, len(harm))
                        sig += np.sin(2 * np.pi * f * t[:, None] * harm + phases) @ w_h
                    sig = env * sig
                    sig *= rng.uniform(0.06, 0.12) / (np.sqrt(np.mean(sig * sig)) + 1e-8)
                    clips.append(sig)
    x = torch.tensor(np.array(clips), dtype=torch.float32).unsqueeze(1).to(device)
    h = torch.cat([model.encode_posterior(b)[0] for b in x.split(36)], dim=0)
    fr = model.frame_rate
    i0, i1 = int(round(0.12 * fr)), max(int(round(0.12 * fr)) + 1, int(round(0.52 * fr)))
    hv = F.normalize(h[:, i0:i1].mean(dim=1), dim=-1).cpu().numpy().reshape(roots, C, I, R, -1)

    rows_same, rows_cross, rows_trans = [], [], []
    for root in range(roots):
        for c1 in range(C):
            for c2 in range(C):
                if c1 == c2:
                    continue
                for inst in range(I):
                    for r in range(R):
                        rows_same.append([hv[root, c1, inst, r], hv[root, c2, inst, r], hv[root, c1, inst, (r + 1) % R]])
                        for inst2 in range(I):
                            if inst2 != inst:
                                rows_cross.append([hv[root, c1, inst, r], hv[root, c2, inst, r], hv[root, c1, inst2, (r + 1) % R]])
                                # Transposed query (different root AND different instrument — audit check!)
                                root2 = (root + 5) % roots
                                rows_trans.append([hv[root, c1, inst, r], hv[root, c2, inst, r], hv[root2, c1, inst2, (r + 1) % R]])
    return {
        "music_chord_same_inst": round(_abx_cosine_triplets(rows_same), 2),
        "music_chord_cross_inst": round(_abx_cosine_triplets(rows_cross), 2),
        "music_chord_transposed": round(_abx_cosine_triplets(rows_trans), 2),
    }


@torch.inference_mode()
def evaluate_rhythm_abx(model: PocketMimiVAE, device: torch.device) -> dict[str, float]:
    """Rhythm/tempo pattern ABX across completely different percussion/bass kits (4.0s grooves, DTW on mu)."""
    rng = np.random.default_rng(777)
    sr = 24000
    dur = 4.0
    n_samp = int(sr * dur)
    t = np.arange(n_samp) / sr

    # 6 distinct rhythmic patterns: (bpm, accent_steps_in_bar, steps_per_bar)
    # 0=kick/low, 1=snare/mid, 2=hat/high
    patterns = [
        ("four_floor_100", 100.0, 4, [(0, 0), (1, 2), (2, 0), (3, 2)]),
        ("four_floor_138", 138.0, 4, [(0, 0), (1, 2), (2, 0), (3, 2)]),
        ("backbeat_120", 120.0, 8, [(0, 0), (2, 1), (3, 2), (4, 0), (6, 1), (7, 2)]),
        ("waltz_3_4_120", 120.0, 6, [(0, 0), (2, 1), (4, 1)]),
        ("double_16th_115", 115.0, 8, [(0, 0), (1, 2), (2, 1), (3, 2), (4, 0), (5, 0), (6, 1), (7, 2)]),
        ("syncopated_110", 110.0, 8, [(0, 0), (1.5, 1), (3, 0), (4.5, 1), (6, 2), (7, 1)]),
    ]

    def synth_hit(kit: int, voice: int, length: int) -> np.ndarray:
        tt = np.arange(length) / sr
        if kit == 0:  # Acoustic-ish drums
            if voice == 0:
                return 0.9 * np.exp(-16 * tt) * np.sin(2 * np.pi * (110 * np.exp(-12 * tt) + 48) * tt)
            elif voice == 1:
                return 0.65 * np.exp(-22 * tt) * (0.6 * rng.standard_normal(length) + 0.4 * np.sin(2 * np.pi * 190 * tt))
            else:
                return 0.35 * np.exp(-55 * tt) * rng.standard_normal(length)
        elif kit == 1:  # Electronic synth perc
            if voice == 0:
                return 0.9 * np.exp(-10 * tt) * np.sin(2 * np.pi * (75 * np.exp(-8 * tt) + 38) * tt)
            elif voice == 1:
                return 0.6 * np.exp(-28 * tt) * np.sin(2 * np.pi * 420 * tt + 2.0 * np.sin(2 * np.pi * 140 * tt))
            else:
                return 0.4 * np.exp(-40 * tt) * np.sin(2 * np.pi * 3200 * tt)
        else:  # Melodic bass + woodblock + shaker
            if voice == 0:
                return 0.85 * np.exp(-8 * tt) * (np.sin(2 * np.pi * 98 * tt) + 0.4 * np.sin(2 * np.pi * 196 * tt))
            elif voice == 1:
                return 0.7 * np.exp(-32 * tt) * np.sin(2 * np.pi * 780 * tt)
            else:
                return 0.35 * np.exp(-30 * tt) * np.sin(2 * np.pi * 2100 * tt) * (0.5 + 0.5 * rng.standard_normal(length))

    P, K, R = len(patterns), 3, 4
    clips = []
    for _pname, bpm, spb, hits in patterns:
        step_sec = (60.0 / bpm) * (4.0 / spb)
        bar_sec = step_sec * spb
        for kit in range(K):
            for _ in range(R):
                sig = np.zeros(n_samp, dtype=np.float32)
                n_bars = int(math.ceil(dur / bar_sec)) + 1
                # Small random micro-phase offset (0..25ms) so trivial sample-exact phase alignment fails
                t_off = rng.uniform(0.0, 0.025)
                for b in range(n_bars):
                    for pos, voice in hits:
                        onset = int((t_off + b * bar_sec + pos * step_sec) * sr)
                        if 0 <= onset < n_samp:
                            hlen = min(int(0.22 * sr), n_samp - onset)
                            sig[onset : onset + hlen] += synth_hit(kit, voice, hlen).astype(np.float32)
                sig *= rng.uniform(0.08, 0.14) / (np.sqrt(np.mean(sig * sig)) + 1e-8)
                clips.append(sig)

    x = torch.tensor(np.array(clips), dtype=torch.float32).unsqueeze(1).to(device)
    # Extract normalized mu sequences + temporal autocorrelation descriptors (explicitly probes rhythm!)
    seqs = []
    ac_vecs = []
    for b in x.split(12):
        mu, _ = model.encode_posterior(b)  # [b, T, D]
        mu_n = F.normalize(mu, dim=-1).cpu().numpy()
        # Self-similarity temporal lag profile (lags 2..36 @ 25Hz = 80ms..1.44s): measures rhythmic periodicity!
        for m in mu_n:
            seqs.append(m)
            # Compute mean cosine similarity at lags 1..min(40, T//2)
            Tlen = len(m)
            max_lag = min(40, Tlen // 2)
            lags = np.array([float(np.mean(np.sum(m[:-l] * m[l:], axis=-1))) for l in range(1, max_lag + 1)], dtype=np.float32)
            lags = lags - lags.mean()
            lags = lags / (np.linalg.norm(lags) + 1e-8)
            ac_vecs.append(lags)

    # Reshape into [P, K, R]
    seqs_grid = [[[seqs[(p * K + k) * R + r] for r in range(R)] for k in range(K)] for p in range(P)]
    ac_grid = np.array(ac_vecs).reshape(P, K, R, -1)

    # 1. Self-similarity lag profile ABX across kits (measures emergent beat/periodicity structure in mu!)
    ac_same, ac_cross = [], []
    for p1 in range(P):
        for p2 in range(P):
            if p1 == p2:
                continue
            for k1 in range(K):
                for r in range(R):
                    ac_same.append([ac_grid[p1, k1, r], ac_grid[p2, k1, r], ac_grid[p1, k1, (r + 1) % R]])
                    for k2 in range(K):
                        if k2 != k1:
                            ac_cross.append([ac_grid[p1, k1, r], ac_grid[p2, k1, r], ac_grid[p1, k2, (r + 1) % R]])

    # 2. Direct DTW ABX on frame-by-frame latent sequences across kits (subsampled 1.5s-3.5s)
    # Use cosine_dtw_matrix over all P*K*R sequences
    all_seqs = [seqs_grid[p][k][r] for p in range(P) for k in range(K) for r in range(R)]
    D_mat = cosine_dtw_matrix(all_seqs, all_seqs)
    idx_of = lambda p, k, r: (p * K + k) * R + r
    dtw_errs_cross = []
    for p1 in range(P):
        for p2 in range(P):
            if p1 == p2:
                continue
            for k1 in range(K):
                for r in range(R):
                    ia, ib = idx_of(p1, k1, r), idx_of(p2, k1, r)
                    for k2 in range(K):
                        if k2 != k1:
                            ix = idx_of(p1, k2, (r + 1) % R)
                            da, db = D_mat[ia, ix], D_mat[ib, ix]
                            dtw_errs_cross.append(1.0 if da > db else (0.5 if da == db else 0.0))

    return {
        "music_rhythm_period_same_kit": round(_abx_cosine_triplets(ac_same), 2),
        "music_rhythm_period_cross_kit": round(_abx_cosine_triplets(ac_cross), 2),
        "music_rhythm_dtw_cross_kit": round(float(np.mean(dtw_errs_cross) * 100.0), 2),
    }


@torch.inference_mode()
def evaluate_music_suite(
    model: PocketMimiVAE,
    device: torch.device,
    music_val_dir: str | Path = Path(DEFAULT_MUSIC_DIR) / "val",
    n_recon_clips: int = 60,
    return_audio_samples: int = 0,
    cached_music_clips: list[tuple[str, np.ndarray]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run full held-out real music reconstruction + synthetic musical structure ABX suite."""
    was_training = model.training
    model.eval()

    mel_fn = MultiScaleMelLoss(sample_rate=model.sample_rate).to(device)
    clips = (
        cached_music_clips
        if cached_music_clips is not None
        else load_heldout_music_clips(music_val_dir, n_clips=n_recon_clips, clip_sec=6.0, sample_rate=model.sample_rate)
    )

    mels, sisnrs, scs = [], [], []
    audio_samples = []
    sample_idxs = set(np.linspace(0, max(0, min(60, len(clips)) - 1), min(return_audio_samples, len(clips)), dtype=int).tolist()) if return_audio_samples > 0 else set()
    win = torch.hann_window(1024, device=device)

    for idx, (uid, wav_np) in enumerate(clips):
        wav = torch.from_numpy(wav_np)[None, None].to(device)
        mu, _ = model.encode_posterior(wav)
        spk_cond = model.extract_speaker_cond(wav) if getattr(model, "use_speaker_branch", False) else None
        x_hat = model.decode_from_latent(mu, spk_cond=spk_cond)[..., : wav.shape[-1]]
        x_hat_np = x_hat[0, 0].detach().cpu().numpy().astype(np.float32)

        m_loss = float(mel_fn(wav, x_hat).item())
        snr = compute_si_snr(wav_np, x_hat_np)
        # Spectral convergence at 1024-pt STFT
        s_ref = torch.stft(wav.squeeze(1), 1024, 256, 1024, window=win, return_complex=True).abs()
        s_hat = torch.stft(x_hat.squeeze(1), 1024, 256, 1024, window=win, return_complex=True).abs()
        sc = float((torch.norm(s_ref - s_hat) / torch.norm(s_ref).clamp_min(1e-6)).item())

        mels.append(m_loss)
        sisnrs.append(snr)
        scs.append(sc)
        if idx in sample_idxs:
            audio_samples.append({
                "uid": uid,
                "sr": model.sample_rate,
                "ref": wav_np,
                "hat": np.clip(x_hat_np, -1.0, 1.0),
                "mel": round(m_loss, 3),
                "si_snr": round(snr, 2),
            })

    pitch_timbre = evaluate_pitch_and_timbre_abx(model, device)
    chord_abx = evaluate_chord_quality_abx(model, device)
    rhythm_abx = evaluate_rhythm_abx(model, device)

    # First-60 metrics keep 100% parity with Exp 19/20 logs; full-set metrics cover all disjoint tracks (442)
    k60 = min(60, len(mels))
    results = {
        "music_mel_loss": round(float(np.mean(mels[:k60])), 4) if mels else float("nan"),
        "music_si_snr": round(float(np.mean(sisnrs[:k60])), 3) if sisnrs else float("nan"),
        "music_stft_sc": round(float(np.mean(scs[:k60])), 4) if scs else float("nan"),
        "music_all_mel_loss": round(float(np.mean(mels)), 4) if mels else float("nan"),
        "music_all_si_snr": round(float(np.mean(sisnrs)), 3) if sisnrs else float("nan"),
        "music_all_stft_sc": round(float(np.mean(scs)), 4) if scs else float("nan"),
        "n_music_clips": len(mels),
        **pitch_timbre,
        **chord_abx,
        **rhythm_abx,
    }
    if was_training:
        model.train()
    return results, audio_samples


@torch.inference_mode()
def evaluate_env_suite(
    model: PocketMimiVAE,
    device: torch.device,
    esc_dir: str | Path = Path(DEFAULT_ENV_DIR) / "esc50",
    n_recon_clips: int = 100,
    return_audio_samples: int = 0,
    cached_esc_clips: list[tuple[str, int, str, np.ndarray]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate real-world Environmental Audio reconstruction + 50-class Sound ABX on ESC-50 Fold 5."""
    was_training = model.training
    model.eval()

    mel_fn = MultiScaleMelLoss(sample_rate=model.sample_rate).to(device)
    clips = (
        cached_esc_clips
        if cached_esc_clips is not None
        else load_heldout_esc50(esc_dir, fold=5, sample_rate=model.sample_rate)
    )

    # Encode all 400 ESC-50 Fold-5 clips in batches on GPU for fast 50-class ABX
    all_wavs = np.stack([c[3] for c in clips], axis=0)  # [400, 120000]
    embs = []
    for i in range(0, len(all_wavs), 20):
        bx = torch.from_numpy(all_wavs[i : i + 20]).unsqueeze(1).to(device)
        mu, _ = model.encode_posterior(bx)  # [b, T, D]
        # Concatenate mean + std across time (captures both timbre and temporal texture of sound events!)
        feat = torch.cat([mu.mean(dim=1), mu.std(dim=1)], dim=-1)
        embs.append(F.normalize(feat, dim=-1).cpu().numpy())
    emb_mat = np.concatenate(embs, axis=0)  # [400, 2D]

    # Exact 50-class environmental sound ABX across strictly different recordings (chance = 50%)
    by_cls: dict[int, list[int]] = {}
    for idx, (_fn, tgt, _cat, _w) in enumerate(clips):
        by_cls.setdefault(tgt, []).append(idx)
    classes = sorted(by_cls.keys())
    sim_mat = emb_mat @ emb_mat.T  # [400, 400] cosine similarity matrix
    pair_errs = []
    for c1 in classes:
        idxs1 = by_cls[c1]
        for c2 in classes:
            if c1 == c2:
                continue
            idxs2 = by_cls[c2]
            # Vectorized over all (a != x in c1, b in c2)
            errs = []
            for ii, a in enumerate(idxs1):
                for jj, x in enumerate(idxs1):
                    if ii == jj:
                        continue
                    s_ax = sim_mat[a, x]
                    s_bx = sim_mat[idxs2, x]
                    errs.append(float(np.mean((s_ax < s_bx) + 0.5 * (s_ax == s_bx))))
            pair_errs.append(float(np.mean(errs)))
    env_class_abx = float(np.mean(pair_errs) * 100.0)

    # Reconstruction fidelity on balanced clips across all 50 classes (up to all 400 clips = 8/class)
    per_cls = max(1, (n_recon_clips + len(classes) - 1) // max(1, len(classes)))
    recon_idxs = []
    for c in classes:
        recon_idxs.extend(by_cls[c][:per_cls])
    recon_idxs = recon_idxs[:n_recon_clips]
    sample_set = set(recon_idxs[:: max(1, len(recon_idxs) // max(1, return_audio_samples))][:return_audio_samples]) if return_audio_samples > 0 else set()

    mels, sisnrs, scs = [], [], []
    audio_samples = []
    win = torch.hann_window(1024, device=device)
    for idx in recon_idxs:
        fname, _tgt, cat, wav_np = clips[idx]
        wav = torch.from_numpy(wav_np)[None, None].to(device)
        mu, _ = model.encode_posterior(wav)
        spk_cond = model.extract_speaker_cond(wav) if getattr(model, "use_speaker_branch", False) else None
        x_hat = model.decode_from_latent(mu, spk_cond=spk_cond)[..., : wav.shape[-1]]
        x_hat_np = x_hat[0, 0].detach().cpu().numpy().astype(np.float32)

        m_loss = float(mel_fn(wav, x_hat).item())
        snr = compute_si_snr(wav_np, x_hat_np)
        s_ref = torch.stft(wav.squeeze(1), 1024, 256, 1024, window=win, return_complex=True).abs()
        s_hat = torch.stft(x_hat.squeeze(1), 1024, 256, 1024, window=win, return_complex=True).abs()
        sc = float((torch.norm(s_ref - s_hat) / torch.norm(s_ref).clamp_min(1e-6)).item())

        mels.append(m_loss)
        sisnrs.append(snr)
        scs.append(sc)
        if idx in sample_set:
            audio_samples.append({
                "uid": f"esc50_{cat}_{Path(fname).stem}",
                "sr": model.sample_rate,
                "ref": wav_np,
                "hat": np.clip(x_hat_np, -1.0, 1.0),
                "mel": round(m_loss, 3),
                "si_snr": round(snr, 2),
            })

    results = {
        "env_mel_loss": round(float(np.mean(mels)), 4),
        "env_si_snr": round(float(np.mean(sisnrs)), 3),
        "env_stft_sc": round(float(np.mean(scs)), 4),
        "env_class_abx": round(env_class_abx, 2),
        "n_env_clips": len(mels),
    }
    if was_training:
        model.train()
    return results, audio_samples
