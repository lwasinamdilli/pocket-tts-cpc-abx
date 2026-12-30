"""Generate final Exp 18 (100k vs 60k vs Exp 15) listening & VC pack + synthetic music test + tone ABX."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from pystoi import stoi as compute_stoi

sys.path.insert(0, "/root/abx")
from data import DEFAULT_DATA_DIR  # noqa: E402
from eval_abx import SpeakerSimilarityScorer, compute_si_snr  # noqa: E402
from losses import MultiScaleMelLoss  # noqa: E402
from test_listen_vc import latent_adain, latent_wct, load_ema_model, pick_diverse_clips, save_wav  # noqa: E402


def make_synth_music(sr: int = 24000) -> list[tuple[str, np.ndarray]]:
    """Generate two clean 4.8s synthetic musical test clips (polyphonic chords + bass/percussion)."""
    t = np.arange(int(sr * 4.8)) / sr
    harm = np.arange(1, 10)

    # 1. Polyphonic Cmaj -> Am -> Fmaj -> Gmaj piano-like arpeggio + sustained chord
    chords = [
        [261.63, 329.63, 392.00, 523.25],  # C4 E4 G4 C5
        [220.00, 261.63, 329.63, 440.00],  # A3 C4 E4 A4
        [174.61, 220.00, 261.63, 349.23],  # F3 A3 C4 F4
        [196.00, 246.94, 293.66, 392.00],  # G3 B3 D4 G4
    ]
    sig1 = np.zeros_like(t)
    for ci, freqs in enumerate(chords):
        t0 = ci * 1.2
        mask = (t >= t0) & (t < t0 + 1.2)
        dt = t[mask] - t0
        env = np.minimum(dt / 0.015, 1.0) * np.exp(-2.2 * dt)
        w_h = harm ** (-1.4)
        for fi, f in enumerate(freqs):
            # Slight arpeggio stagger
            dt_n = np.maximum(0.0, dt - fi * 0.06)
            env_n = (dt >= fi * 0.06) * np.minimum(dt_n / 0.012, 1.0) * np.exp(-2.0 * dt_n)
            sig1[mask] += env_n * (np.sin(2 * np.pi * f * dt_n[:, None] * harm) @ w_h)
    sig1 = 0.25 * sig1 / (np.max(np.abs(sig1)) + 1e-8)

    # 2. Rhythmic bass + bright lead melody + hi-hat/kick pulses at 120 BPM (0.5s beat)
    rng = np.random.default_rng(7)
    sig2 = np.zeros_like(t)
    melody = [440.0, 493.88, 523.25, 659.25, 587.33, 523.25, 493.88, 440.0, 392.0]
    for bi in range(9):
        t0 = bi * 0.5
        mask = (t >= t0) & (t < min(4.8, t0 + 0.5))
        dt = t[mask] - t0
        # Kick-like downward chirp
        kick = 0.5 * np.exp(-18.0 * dt) * np.sin(2 * np.pi * (120.0 * np.exp(-12.0 * dt) + 45.0) * dt)
        # Hi-hat on off-beat (+0.25s)
        dt_hh = np.maximum(0.0, dt - 0.25)
        hh = (dt >= 0.25) * 0.18 * np.exp(-45.0 * dt_hh) * rng.standard_normal(len(dt))
        # Lead harmonic note
        f_m = melody[bi % len(melody)]
        w_m = np.where(harm % 2 == 1, harm ** (-0.9), 0.3 * harm ** (-1.5))
        lead = 0.35 * np.minimum(dt / 0.01, 1.0) * np.exp(-3.5 * dt) * (np.sin(2 * np.pi * f_m * dt[:, None] * harm) @ w_m)
        sig2[mask] += kick + hh + lead
    sig2 = 0.30 * sig2 / (np.max(np.abs(sig2)) + 1e-8)

    return [("synth_chords_piano", sig1.astype(np.float32)), ("synth_120bpm_beat_melody", sig2.astype(np.float32))]


@torch.inference_mode()
def run_tone_test(models: dict[str, torch.nn.Module], device: torch.device) -> dict:
    """Replicate /root/work/abx_audit/tone_test.py exactly across multiple checkpoints."""
    rng = np.random.default_rng(42)
    N, R, T, sr = 25, 4, 3, 24000
    t = np.arange(int(sr * 0.40)) / sr
    env = np.clip(np.minimum(t, t[-1] - t) / 0.012, 0, 1)
    harm = np.arange(1, 11)
    a = []
    for p in range(N):
        f = 110 * 2 ** (p / 12)
        for w in [harm ** (-1.9), harm ** (-0.65), np.where(harm % 2 == 1, harm ** (-0.85), 0)]:
            for _ in range(R):
                s = env * (np.sin(2 * np.pi * f * t[:, None] * harm + rng.uniform(0, 2 * np.pi, 10)) @ w)
                s *= rng.uniform(0.05, 0.12) / np.sqrt((s ** 2).mean())
                a.append(s)
    x = torch.tensor(np.array(a), dtype=torch.float32).unsqueeze(1).to(device)

    def score_triplets(arr):
        aa, bb, zz = arr.transpose(1, 0, 2)
        d = np.sum((aa - bb) * zz, axis=-1)
        return float(np.mean((d < 0) + 0.5 * (d == 0)) * 100.0)

    out = {}
    for name, m in models.items():
        h = torch.cat([m.encode_posterior(b)[0] for b in x.split(25)], dim=0)
        # Pool center steady region (~120ms..360ms regardless of 12.5Hz vs 25Hz!)
        fr = m.frame_rate
        i0 = int(round(0.12 * fr))
        i1 = int(round(0.36 * fr))
        hv = torch.nn.functional.normalize(h[:, i0:i1].mean(1), dim=-1).cpu().numpy().reshape(N, T, R, -1)
        res = {}
        for k in (1, 2, 5, 12):
            for cross in (False, True):
                rows = []
                for p in range(N - k):
                    for s in range(T):
                        for r in range(R):
                            for tt in (set(range(T)) - {s} if cross else [s]):
                                for pa, pb in [(p, p + k), (p + k, p)]:
                                    rows.append([hv[pa, s, r], hv[pb, s, r], hv[pa, tt, (r + 1) % R]])
                res[f"pitch_{k}st_{'cross' if cross else 'same'}"] = round(score_triplets(np.array(rows)), 2)
        rows = []
        for p, s, tt, r in itertools.product(range(N), range(T), range(T), range(R)):
            if s != tt:
                for j in [p - 1, p + 1]:
                    if 0 <= j < N:
                        rows.append([hv[p, s, r], hv[p, tt, r], hv[j, s, (r + 1) % R]])
        res["timbre_across_1st"] = round(score_triplets(np.array(rows)), 2)
        out[name] = res
    return out


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path("/dev/shm/abx_samples/exp18_final_100k")
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache = str(Path(DEFAULT_DATA_DIR) / "hf_cache")

    m100, meta100 = load_ema_model("/dev/shm/abx_runs/exp18_scale_25hz_cpc/checkpoints/ema_step_100000.pt", device)
    m60, meta60 = load_ema_model("/dev/shm/abx_runs/exp18_scale_25hz_cpc/checkpoints/ema_step_60000.pt", device)
    m55, meta55 = load_ema_model("/dev/shm/abx_runs/exp18_scale_25hz_cpc/checkpoints/best_abx.pt", device)
    m15, meta15 = load_ema_model("/dev/shm/abx_runs/exp15_scale_optA_cpc/checkpoints/best_abx.pt", device)

    # 1. Tone test across 55k / 60k / 100k / Exp15 (isolating scaling & rate effect!)
    tone_res = run_tone_test(
        {"exp18_55k": m55, "exp18_60k": m60, "exp18_100k": m100, "exp15_40k_12hz": m15},
        device,
    )
    print("=== TONE TEST COMPARISON (Synthetic Pitch & Timbre ABX ↓) ===")
    for k, v in tone_res.items():
        print(f"  {k:<16}: 1st(same/cross)={v['pitch_1st_same']:.2f}%/{v['pitch_1st_cross']:.2f}% | 2st(same/cross)={v['pitch_2st_same']:.2f}%/{v['pitch_2st_cross']:.2f}% | 5st_cross={v['pitch_5st_cross']:.2f}% | timbre_1st={v['timbre_across_1st']:.2f}%")

    # 2. Speech reconstruction & zero-shot VC (100k vs 60k vs Exp15)
    spk_scorer = SpeakerSimilarityScorer(device=device, cache_dir=hf_cache)
    mel_fn = MultiScaleMelLoss(sample_rate=24000).to(device)
    clips = pick_diverse_clips(Path(DEFAULT_DATA_DIR) / "LibriSpeech/dev-clean", n_speakers=6)

    recon_rows = []
    lat100, wav_t = {}, {}
    for spk, uid, _, w in clips:
        x = torch.from_numpy(w)[None, None].to(device)
        wav_t[uid] = x
        save_wav(out_dir / "recon" / f"{uid}_0_ref.wav", w)

        mu100, _ = m100.encode_posterior(x)
        lat100[uid] = mu100
        xh100 = m100.decode_from_latent(mu100)[..., : x.shape[-1]]
        w100 = xh100[0, 0].cpu().numpy()
        save_wav(out_dir / "recon" / f"{uid}_1_exp18_100k.wav", w100)

        mu60, _ = m60.encode_posterior(x)
        xh60 = m60.decode_from_latent(mu60)[..., : x.shape[-1]]
        w60 = xh60[0, 0].cpu().numpy()
        save_wav(out_dir / "recon" / f"{uid}_2_exp18_60k.wav", w60)

        mu15, _ = m15.encode_posterior(x)
        xh15 = m15.decode_from_latent(mu15)[..., : x.shape[-1]]
        w15 = xh15[0, 0].cpu().numpy()
        save_wav(out_dir / "recon" / f"{uid}_3_exp15_12hz.wav", w15)

        recon_rows.append({
            "uid": uid,
            "s100_stoi": round(float(compute_stoi(w, w100, 24000, extended=False)), 3),
            "s100_spk": round(spk_scorer.similarity(x, xh100), 3),
            "s100_mel": round(float(mel_fn(x, xh100).item()), 3),
            "s100_sisnr": round(compute_si_snr(w, w100), 2),
            "s60_stoi": round(float(compute_stoi(w, w60, 24000, extended=False)), 3),
            "s60_spk": round(spk_scorer.similarity(x, xh60), 3),
            "s60_mel": round(float(mel_fn(x, xh60).item()), 3),
            "s60_sisnr": round(compute_si_snr(w, w60), 2),
        })

    print("\n=== SPEECH RECONSTRUCTION: EXP 18 100k vs 60k ===")
    for r in recon_rows:
        print(
            f"  {r['uid']:<18} | 100k: STOI={r['s100_stoi']:.3f} Spk={r['s100_spk']:.3f} Mel={r['s100_mel']:.3f} SI-SNR={r['s100_sisnr']:+5.2f} "
            f"| 60k: STOI={r['s60_stoi']:.3f} Spk={r['s60_spk']:.3f} Mel={r['s60_mel']:.3f} SI-SNR={r['s60_sisnr']:+5.2f}"
        )

    # 3. Synthetic music reconstruction stress-test (OOD music through speech-only 25Hz x 32-D codec!)
    music_rows = []
    for mname, mw in make_synth_music():
        x = torch.from_numpy(mw)[None, None].to(device)
        save_wav(out_dir / "music" / f"{mname}_0_ref.wav", mw)
        mu100, _ = m100.encode_posterior(x)
        xh100 = m100.decode_from_latent(mu100)[..., : x.shape[-1]]
        w100 = xh100[0, 0].cpu().numpy()
        save_wav(out_dir / "music" / f"{mname}_1_exp18_100k.wav", w100)
        mu60, _ = m60.encode_posterior(x)
        xh60 = m60.decode_from_latent(mu60)[..., : x.shape[-1]]
        w60 = xh60[0, 0].cpu().numpy()
        save_wav(out_dir / "music" / f"{mname}_2_exp18_60k.wav", w60)
        music_rows.append({
            "clip": mname,
            "s100_mel": round(float(mel_fn(x, xh100).item()), 3),
            "s100_sisnr": round(compute_si_snr(mw, w100), 2),
            "s60_mel": round(float(mel_fn(x, xh60).item()), 3),
            "s60_sisnr": round(compute_si_snr(mw, w60), 2),
        })
    print("\n=== OOD SYNTHETIC MUSIC RECONSTRUCTION (Speech-Only 25Hz x 32-D) ===")
    for mr in music_rows:
        print(f"  {mr['clip']:<26} | 100k: Mel={mr['s100_mel']:.3f} SI-SNR={mr['s100_sisnr']:+5.2f} | 60k: Mel={mr['s60_mel']:.3f} SI-SNR={mr['s60_sisnr']:+5.2f}")

    # 4. Zero-shot VC on 100k (AdaIN + WCT + 50% blended WCT for cleaner STOI!)
    pair_sims = []
    for i in range(len(clips)):
        for j in range(len(clips)):
            if i != j:
                pair_sims.append((spk_scorer.similarity(wav_t[clips[i][1]], wav_t[clips[j][1]]), i, j))
    pair_sims.sort(key=lambda t: t[0])
    vc_pairs, used_src = [], set()
    for sim, i, j in pair_sims:
        if i not in used_src:
            vc_pairs.append((sim, i, j))
            used_src.add(i)
        if len(vc_pairs) >= 4:
            break

    vc_rows = []
    for pidx, (base_sim, i, j) in enumerate(vc_pairs):
        spk_s, uid_s, _, w_s = clips[i]
        spk_t, uid_t, _, w_t = clips[j]
        tag = f"pair{pidx}_{spk_s}_to_{spk_t}"
        save_wav(out_dir / "vc" / f"{tag}_0_src.wav", w_s)
        save_wav(out_dir / "vc" / f"{tag}_1_tgt.wav", w_t)

        mu_wct = latent_wct(lat100[uid_s], lat100[uid_t], reg=0.05)
        mu_blend = 0.65 * mu_wct + 0.35 * latent_adain(lat100[uid_s], lat100[uid_t])
        x_wct = m100.decode_from_latent(mu_wct)[..., : len(w_s)]
        x_bl = m100.decode_from_latent(mu_blend)[..., : len(w_s)]
        w_wct = x_wct[0, 0].cpu().numpy()
        w_bl = x_bl[0, 0].cpu().numpy()
        save_wav(out_dir / "vc" / f"{tag}_2_100k_wct.wav", w_wct)
        save_wav(out_dir / "vc" / f"{tag}_3_100k_wct_blend.wav", w_bl)

        vc_rows.append({
            "pair": tag,
            "base_sim": round(base_sim, 3),
            "wct_tgt": round(spk_scorer.similarity(x_wct, wav_t[uid_t]), 3),
            "wct_src": round(spk_scorer.similarity(x_wct, wav_t[uid_s]), 3),
            "wct_stoi": round(float(compute_stoi(w_s, w_wct, 24000, extended=False)), 3),
            "bl_tgt": round(spk_scorer.similarity(x_bl, wav_t[uid_t]), 3),
            "bl_src": round(spk_scorer.similarity(x_bl, wav_t[uid_s]), 3),
            "bl_stoi": round(float(compute_stoi(w_s, w_bl, 24000, extended=False)), 3),
        })

    print("\n=== ZERO-SHOT VC ON FINAL 100k CHECKPOINT ===")
    for v in vc_rows:
        print(
            f"  {v['pair']:<22} (base={v['base_sim']:.2f}) | "
            f"WCT: tgt={v['wct_tgt']:.3f} src={v['wct_src']:.3f} STOI={v['wct_stoi']:.3f} | "
            f"Blend: tgt={v['bl_tgt']:.3f} src={v['bl_src']:.3f} STOI={v['bl_stoi']:.3f}"
        )

    with open(out_dir / "summary.json", "w") as f:
        json.dump({"tone_test": tone_res, "recon": recon_rows, "music": music_rows, "vc": vc_rows}, f, indent=2)

    # Log playable audio tables to W&B
    import wandb
    run = wandb.init(
        project="pocket-tts-cpc-abx",
        group="listening_and_vc_demos",
        name="listen_final_exp18_100k_vs_60k",
        dir=str(out_dir / "wandb"),
        tags=["demo", "listening", "final-100k", "music-probe", "exp18"],
    )
    t_recon = wandb.Table(columns=["uid", "Ground Truth", "Exp 18 FINAL (100k)", "Exp 18 (60k best-mel)", "Exp 15 (12.5Hz 40k)", "100k STOI/Spk/SI-SNR", "60k STOI/Spk/Mel/SI-SNR"])
    for r in recon_rows:
        u = r["uid"]
        t_recon.add_data(
            u,
            wandb.Audio(str(out_dir / "recon" / f"{u}_0_ref.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "recon" / f"{u}_1_exp18_100k.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "recon" / f"{u}_2_exp18_60k.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "recon" / f"{u}_3_exp15_12hz.wav"), sample_rate=24000),
            f"{r['s100_stoi']} / {r['s100_spk']} / {r['s100_sisnr']:+.2f} dB",
            f"{r['s60_stoi']} / {r['s60_spk']} / {r['s60_mel']} / {r['s60_sisnr']:+.2f} dB",
        )
    t_music = wandb.Table(columns=["clip", "Ground Truth (Synth Music)", "Exp 18 FINAL (100k)", "Exp 18 (60k)", "100k Mel/SI-SNR", "60k Mel/SI-SNR"])
    for mr in music_rows:
        c = mr["clip"]
        t_music.add_data(
            c,
            wandb.Audio(str(out_dir / "music" / f"{c}_0_ref.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "music" / f"{c}_1_exp18_100k.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "music" / f"{c}_2_exp18_60k.wav"), sample_rate=24000),
            f"{mr['s100_mel']} / {mr['s100_sisnr']:+.2f} dB",
            f"{mr['s60_mel']} / {mr['s60_sisnr']:+.2f} dB",
        )
    t_vc = wandb.Table(columns=["pair", "Source", "Target Voice", "100k WCT-32 VC", "100k WCT+AdaIN Blend", "WCT tgt/src/STOI", "Blend tgt/src/STOI"])
    for v in vc_rows:
        tag = v["pair"]
        t_vc.add_data(
            tag,
            wandb.Audio(str(out_dir / "vc" / f"{tag}_0_src.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "vc" / f"{tag}_1_tgt.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "vc" / f"{tag}_2_100k_wct.wav"), sample_rate=24000),
            wandb.Audio(str(out_dir / "vc" / f"{tag}_3_100k_wct_blend.wav"), sample_rate=24000),
            f"{v['wct_tgt']:.2f} / {v['wct_src']:.2f} / {v['wct_stoi']:.2f}",
            f"{v['bl_tgt']:.2f} / {v['bl_src']:.2f} / {v['bl_stoi']:.2f}",
        )
    run.log({
        "demo/final_speech_recon": t_recon,
        "demo/ood_music_stress_test": t_music,
        "demo/final_100k_vc": t_vc,
    })
    print(f"\nW&B Final 100k Listening URL: {run.url}", flush=True)
    run.finish()


if __name__ == "__main__":
    main()
