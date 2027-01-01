"""Generate and log side-by-side W&B listening samples for Exp 22 Universal 64-D checkpoint.

Compares Ground Truth vs. Exp 22 (current checkpoint, 64-D Universal) vs.
Exp 21C (10k pre-scale 64-D) vs. Exp 18 (100k speech-only 32-D) across:
  - 6 held-out LibriSpeech dev-clean speech clips (diverse speakers)
  - 6 held-out artist-disjoint FMA music clips (diverse tracks)
  - 6 zero-shot held-out ESC-50 Fold-5 environmental sound clips (distinct classes)
  - 3 zero-shot WCT-64 latent voice conversion pairs on Exp 22
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import wandb

from pystoi import stoi as compute_stoi
from data import list_audio_files
from eval_abx import SpeakerSimilarityScorer, compute_si_snr
from losses import MultiScaleMelLoss
from mimi_vae import MimiVAEConfig, PocketMimiVAE
from music_data import load_heldout_esc50, load_heldout_music_clips
from stream_data import _resample_to_24k


def load_codec(ckpt_path: str, device: torch.device) -> tuple[PocketMimiVAE, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args_d = ck.get("args") or {}
    dim = int(ck.get("latent_dim", args_d.get("latent_dim", 32)))
    fr = float(ck.get("frame_rate", args_d.get("frame_rate", 25.0)))
    ds_k = ck.get("downsample_kernel_size", args_d.get("downsample_kernel", 16))
    ctx = int(ck.get("context", args_d.get("context", 250)))
    cfg = MimiVAEConfig.pocket(frame_rate=fr, downsample_kernel_size=ds_k, latent_dim=dim, context=ctx)
    model = PocketMimiVAE(cfg).to(device)
    sd = ck.get("ema_model") or ck.get("model")
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, int(ck.get("step", -1))


@torch.inference_mode()
def recon_wav(model: PocketMimiVAE, wav_np: np.ndarray, device: torch.device, mel_fn: MultiScaleMelLoss) -> tuple[np.ndarray, float, float]:
    w = torch.from_numpy(wav_np)[None, None].to(device)
    mu, _ = model.encode_posterior(w)
    x_hat = model.decode_from_latent(mu)[..., : w.shape[-1]]
    hat_np = np.clip(x_hat[0, 0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)
    mel = float(mel_fn(w, x_hat).item())
    snr = compute_si_snr(wav_np, hat_np)
    return hat_np, mel, snr


@torch.inference_mode()
def wct_convert(model: PocketMimiVAE, src_np: np.ndarray, tgt_np: np.ndarray, device: torch.device, eps: float = 1e-3) -> np.ndarray:
    """Zero-shot linear covariance transfer (WCT-D) in continuous VAE latent space."""
    ws = torch.from_numpy(src_np)[None, None].to(device)
    wt = torch.from_numpy(tgt_np)[None, None].to(device)
    ms, _ = model.encode_posterior(ws)  # [1, Ts, D]
    mt, _ = model.encode_posterior(wt)  # [1, Tt, D]
    xs = ms[0].float()
    xt = mt[0].float()
    mu_s = xs.mean(dim=0, keepdim=True)
    mu_t = xt.mean(dim=0, keepdim=True)
    xc_s = xs - mu_s
    xc_t = xt - mu_t
    D = xs.shape[-1]
    eye = torch.eye(D, device=device) * eps
    cov_s = (xc_s.T @ xc_s) / max(1, xs.shape[0] - 1) + eye
    cov_t = (xc_t.T @ xc_t) / max(1, xt.shape[0] - 1) + eye
    es, vs = torch.linalg.eigh(cov_s)
    et, vt = torch.linalg.eigh(cov_t)
    w_inv = vs @ torch.diag(es.clamp_min(1e-5).rsqrt()) @ vs.T
    w_fwd = vt @ torch.diag(et.clamp_min(1e-5).sqrt()) @ vt.T
    z_vc = ((xc_s @ w_inv) @ w_fwd + mu_t).unsqueeze(0)
    y = model.decode_from_latent(z_vc)[..., : ws.shape[-1]]
    return np.clip(y[0, 0].detach().cpu().numpy().astype(np.float32), -1.0, 1.0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="/dev/shm/abx_runs/exp22_scale_universal_64d/checkpoints/best_abx.pt")
    p.add_argument("--out-dir", type=str, default="/dev/shm/abx_runs/exp22_scale_universal_64d/samples_step25k")
    p.add_argument("--device", type=str, default="cuda:1")
    p.add_argument("--wandb-project", type=str, default="pocket-tts-cpc-abx")
    p.add_argument("--wandb-group", type=str, default="exp22_scale_universal_64d")
    p.add_argument("--run-name", type=str, default="exp22_step25k_listening_showcase")
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mel_fn = MultiScaleMelLoss(sample_rate=24000).to(device)
    spk_scorer = SpeakerSimilarityScorer(device=device, cache_dir="/dev/shm/abx_data/hf_cache")

    print("[listen] Loading checkpoints...", flush=True)
    m_exp22, step22 = load_codec(args.ckpt, device)
    m_exp21c, step21c = load_codec("/dev/shm/abx_runs/exp21_combo_64d/exp21c_combo_nogru_mlp/checkpoints/best_abx.pt", device)
    m_exp18, step18 = load_codec("/dev/shm/abx_runs/exp18_scale_25hz_cpc/checkpoints/ema_step_100000.pt", device)
    print(f"[listen] Loaded Exp22(step={step22}, 64D), Exp21C(step={step21c}, 64D), Exp18(step={step18}, 32D)", flush=True)

    run = wandb.init(
        project=args.wandb_project,
        group=args.wandb_group,
        name=args.run_name,
        dir=str(out_dir / "wandb"),
        config={"exp22_step": step22, "exp21c_step": step21c, "exp18_step": step18, "ckpt": args.ckpt},
        tags=["listening", "exp22", f"step_{step22}", "universal_64d"],
    )
    print(f"[listen] W&B URL: {run.url}", flush=True)

    # ---- 1. Speech: 6 distinct speakers from held-out LibriSpeech dev-clean (5-8s clips) ----
    dev_files = list_audio_files("/dev/shm/abx_data/LibriSpeech/dev-clean")
    seen_spk = set()
    speech_clips = []
    for fp in dev_files:
        spk = fp.parent.parent.name
        if spk in seen_spk:
            continue
        wav, sr = sf.read(str(fp), dtype="float32", always_2d=False)
        dur = len(wav) / sr
        if 4.5 <= dur <= 8.5:
            seen_spk.add(spk)
            wav24 = _resample_to_24k(wav, sr, 24000)
            speech_clips.append((f"spk{spk}_{fp.stem}", wav24))
            if len(speech_clips) >= 6:
                break

    def spk_sim(a_np: np.ndarray, b_np: np.ndarray) -> float:
        ta = torch.from_numpy(a_np)[None, None].to(device)
        tb = torch.from_numpy(b_np)[None, None].to(device)
        return spk_scorer.similarity(ta, tb)

    sp_table = wandb.Table(columns=["clip", "ground_truth", f"exp22_step{step22}_64d", "exp21c_10k_64d", "exp18_100k_32d", "exp22_metrics", "exp18_metrics"])
    log_dict = {}
    for i, (uid, wav) in enumerate(speech_clips):
        hat22, mel22, snr22 = recon_wav(m_exp22, wav, device, mel_fn)
        hat21, mel21, snr21 = recon_wav(m_exp21c, wav, device, mel_fn)
        hat18, mel18, snr18 = recon_wav(m_exp18, wav, device, mel_fn)
        stoi22 = float(compute_stoi(wav, hat22, 24000, extended=False))
        stoi18 = float(compute_stoi(wav, hat18, 24000, extended=False))
        spk22 = spk_sim(wav, hat22)
        spk18 = spk_sim(wav, hat18)

        sf.write(out_dir / f"speech_{i}_{uid}_gt.wav", wav, 24000)
        sf.write(out_dir / f"speech_{i}_{uid}_exp22.wav", hat22, 24000)
        sf.write(out_dir / f"speech_{i}_{uid}_exp18.wav", hat18, 24000)

        m22_s = f"STOI={stoi22:.3f} Spk={spk22:.3f} Mel={mel22:.3f} SNR={snr22:+.2f}dB"
        m18_s = f"STOI={stoi18:.3f} Spk={spk18:.3f} Mel={mel18:.3f} SNR={snr18:+.2f}dB"
        print(f"  [SPEECH {i}] {uid}: Exp22({m22_s}) | Exp18({m18_s})", flush=True)
        sp_table.add_data(
            uid,
            wandb.Audio(wav, sample_rate=24000, caption=f"GT {uid}"),
            wandb.Audio(hat22, sample_rate=24000, caption=f"Exp22 @{step22} | {m22_s}"),
            wandb.Audio(hat21, sample_rate=24000, caption=f"Exp21C @10k | Mel={mel21:.3f} SNR={snr21:+.2f}dB"),
            wandb.Audio(hat18, sample_rate=24000, caption=f"Exp18 @100k | {m18_s}"),
            m22_s,
            m18_s,
        )
        log_dict[f"speech/s{i}_0_gt"] = wandb.Audio(wav, sample_rate=24000, caption=f"GT {uid}")
        log_dict[f"speech/s{i}_1_exp22_s{step22}"] = wandb.Audio(hat22, sample_rate=24000, caption=f"Exp22 @{step22} | {m22_s}")
        log_dict[f"speech/s{i}_2_exp18_100k"] = wandb.Audio(hat18, sample_rate=24000, caption=f"Exp18 @100k | {m18_s}")

    # ---- 2. Real Music: 6 diverse strictly artist-disjoint FMA clips (8 seconds each!) ----
    fma_clips = load_heldout_music_clips(
        val_dir="/dev/shm/abx_data/music/val",
        n_clips=60,
        clip_sec=8.0,
        sample_rate=24000,
        exclude_train_artists_dir="/dev/shm/abx_data/music/train",
    )
    pick_m = [fma_clips[k] for k in np.linspace(0, len(fma_clips) - 1, 6, dtype=int)]
    mu_table = wandb.Table(columns=["track", "ground_truth", f"exp22_step{step22}_64d", "exp21c_10k_64d", "exp18_100k_32d", "exp22_metrics", "exp18_metrics"])
    for i, (uid, wav) in enumerate(pick_m):
        hat22, mel22, snr22 = recon_wav(m_exp22, wav, device, mel_fn)
        hat21, mel21, snr21 = recon_wav(m_exp21c, wav, device, mel_fn)
        hat18, mel18, snr18 = recon_wav(m_exp18, wav, device, mel_fn)

        sf.write(out_dir / f"music_{i}_{uid}_gt.wav", wav, 24000)
        sf.write(out_dir / f"music_{i}_{uid}_exp22.wav", hat22, 24000)
        sf.write(out_dir / f"music_{i}_{uid}_exp18.wav", hat18, 24000)

        m22_s = f"Mel={mel22:.3f} SNR={snr22:+.2f}dB"
        m18_s = f"Mel={mel18:.3f} SNR={snr18:+.2f}dB"
        print(f"  [MUSIC  {i}] {uid}: Exp22({m22_s}) | Exp21C(Mel={mel21:.3f} SNR={snr21:+.2f}dB) | Exp18({m18_s})", flush=True)
        mu_table.add_data(
            uid,
            wandb.Audio(wav, sample_rate=24000, caption=f"GT {uid}"),
            wandb.Audio(hat22, sample_rate=24000, caption=f"Exp22 @{step22} | {m22_s}"),
            wandb.Audio(hat21, sample_rate=24000, caption=f"Exp21C @10k | Mel={mel21:.3f} SNR={snr21:+.2f}dB"),
            wandb.Audio(hat18, sample_rate=24000, caption=f"Exp18 @100k | {m18_s}"),
            m22_s,
            m18_s,
        )
        log_dict[f"music/m{i}_0_gt"] = wandb.Audio(wav, sample_rate=24000, caption=f"GT {uid}")
        log_dict[f"music/m{i}_1_exp22_s{step22}"] = wandb.Audio(hat22, sample_rate=24000, caption=f"Exp22 @{step22} | {m22_s}")
        log_dict[f"music/m{i}_2_exp18_100k"] = wandb.Audio(hat18, sample_rate=24000, caption=f"Exp18 @100k | {m18_s}")

    # ---- 3. Zero-Shot Environmental Audio: 6 distinct classes from ESC-50 Fold 5 ----
    esc_clips = load_heldout_esc50("/dev/shm/abx_data/env/esc50", fold=5, sample_rate=24000)
    preferred_cats = ["dog", "rain", "crackling_fire", "chirping_birds", "siren", "footsteps", "thunderstorm", "sea_waves"]
    picked_env = []
    used_cats = set()
    for cat in preferred_cats:
        for fn, _t, c, w in esc_clips:
            if c == cat and c not in used_cats and float(np.sqrt(np.mean(w * w))) > 0.02:
                picked_env.append((f"{c}_{Path(fn).stem}", w))
                used_cats.add(c)
                break
        if len(picked_env) >= 6:
            break
    env_table = wandb.Table(columns=["sound", "ground_truth", f"exp22_step{step22}_64d", "exp21c_10k_64d", "exp18_100k_32d", "exp22_metrics", "exp18_metrics"])
    for i, (uid, wav) in enumerate(picked_env):
        hat22, mel22, snr22 = recon_wav(m_exp22, wav, device, mel_fn)
        hat21, mel21, snr21 = recon_wav(m_exp21c, wav, device, mel_fn)
        hat18, mel18, snr18 = recon_wav(m_exp18, wav, device, mel_fn)

        sf.write(out_dir / f"env_{i}_{uid}_gt.wav", wav, 24000)
        sf.write(out_dir / f"env_{i}_{uid}_exp22.wav", hat22, 24000)
        sf.write(out_dir / f"env_{i}_{uid}_exp18.wav", hat18, 24000)

        m22_s = f"Mel={mel22:.3f} SNR={snr22:+.2f}dB"
        m18_s = f"Mel={mel18:.3f} SNR={snr18:+.2f}dB"
        print(f"  [ENV    {i}] {uid}: Exp22({m22_s}) | Exp21C(Mel={mel21:.3f} SNR={snr21:+.2f}dB) | Exp18({m18_s})", flush=True)
        env_table.add_data(
            uid,
            wandb.Audio(wav, sample_rate=24000, caption=f"GT {uid}"),
            wandb.Audio(hat22, sample_rate=24000, caption=f"Exp22 @{step22} | {m22_s}"),
            wandb.Audio(hat21, sample_rate=24000, caption=f"Exp21C @10k | Mel={mel21:.3f} SNR={snr21:+.2f}dB"),
            wandb.Audio(hat18, sample_rate=24000, caption=f"Exp18 @100k | {m18_s}"),
            m22_s,
            m18_s,
        )
        log_dict[f"env/e{i}_0_gt"] = wandb.Audio(wav, sample_rate=24000, caption=f"GT {uid}")
        log_dict[f"env/e{i}_1_exp22_s{step22}"] = wandb.Audio(hat22, sample_rate=24000, caption=f"Exp22 @{step22} | {m22_s}")
        log_dict[f"env/e{i}_2_exp18_100k"] = wandb.Audio(hat18, sample_rate=24000, caption=f"Exp18 @100k | {m18_s}")

    # ---- 4. Zero-shot WCT-64 Latent Voice Conversion on Exp 22 ----
    vc_table = wandb.Table(columns=["pair", "source", "target", "wct64_converted", "sim_src_to_tgt", "sim_vc_to_tgt", "sim_vc_to_src"])
    for p_i, (si, ti) in enumerate([(0, 1), (2, 3), (4, 5)]):
        s_uid, s_wav = speech_clips[si]
        t_uid, t_wav = speech_clips[ti]
        vc_wav = wct_convert(m_exp22, s_wav, t_wav, device)
        sim_base = spk_sim(s_wav, t_wav)
        sim_tgt = spk_sim(vc_wav, t_wav)
        sim_src = spk_sim(vc_wav, s_wav)
        sf.write(out_dir / f"vc_{p_i}_{s_uid}_to_{t_uid}.wav", vc_wav, 24000)
        print(f"  [WCT-64 {p_i}] {s_uid} -> {t_uid}: tgt_sim {sim_base:.3f} -> {sim_tgt:.3f} (src_sim={sim_src:.3f})", flush=True)
        vc_table.add_data(
            f"{s_uid} -> {t_uid}",
            wandb.Audio(s_wav, sample_rate=24000, caption=f"Source {s_uid}"),
            wandb.Audio(t_wav, sample_rate=24000, caption=f"Target {t_uid}"),
            wandb.Audio(vc_wav, sample_rate=24000, caption=f"WCT-64 VC | tgt_sim={sim_tgt:.3f}"),
            round(sim_base, 3),
            round(sim_tgt, 3),
            round(sim_src, 3),
        )
        log_dict[f"vc_wct64/p{p_i}_0_src"] = wandb.Audio(s_wav, sample_rate=24000, caption=f"Source {s_uid}")
        log_dict[f"vc_wct64/p{p_i}_1_tgt"] = wandb.Audio(t_wav, sample_rate=24000, caption=f"Target {t_uid}")
        log_dict[f"vc_wct64/p{p_i}_2_converted"] = wandb.Audio(vc_wav, sample_rate=24000, caption=f"WCT-64 VC | tgt_sim={sim_tgt:.3f} (base {sim_base:.3f})")

    log_dict["tables/speech_comparison"] = sp_table
    log_dict["tables/music_comparison"] = mu_table
    log_dict["tables/env_comparison"] = env_table
    log_dict["tables/vc_wct64"] = vc_table
    wandb.log(log_dict)
    run.finish()
    print(f"[listen] DONE! Saved WAVs to {out_dir} and uploaded to W&B: {run.url}", flush=True)


if __name__ == "__main__":
    main()
