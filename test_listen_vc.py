"""Generate listening samples & test zero-shot voice conversion on CPU (zero GPU impact).

Tests:
  1. Reconstruction comparison: Exp 18 (25 Hz, latest EMA) vs Exp 15 (12.5 Hz, 40k EMA)
  2. Zero-shot latent VC on Exp 18 (plain Pocket TTS, no speaker branch):
       - AdaIN (per-dim mean/std transfer on 32-D mu)
       - WCT   (full 32x32 whitening & coloring covariance transfer on 32-D mu)
  3. Direct Speaker-Branch VC on Exp 13 (riviere_mel_cpc_20k, +SpkBranch):
       - decode_from_latent(mu_src, spk_cond=extract_speaker_cond(wav_tgt))

Computes quantitative metrics (STOI, Mel-L1, SpkSim to source & target via WavLM-SV on CPU),
saves WAV files locally, logs an interactive W&B Audio Table, and prints a clean summary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
from pystoi import stoi as compute_stoi

sys.path.insert(0, "/root/abx")
from data import DEFAULT_DATA_DIR, list_audio_files, load_wav_24k  # noqa: E402
from eval_abx import SpeakerSimilarityScorer, compute_si_snr  # noqa: E402
from losses import MultiScaleMelLoss  # noqa: E402
from mimi_vae import MimiVAEConfig, PocketMimiVAE  # noqa: E402


def load_ema_model(ckpt_path: str, device: torch.device) -> Tuple[PocketMimiVAE, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck.get("args", {})
    fr = float(ck.get("frame_rate", args.get("frame_rate", 12.5)))
    dsk = ck.get("downsample_kernel_size", args.get("downsample_kernel", None))
    if dsk is not None:
        dsk = int(dsk)
    model_size = ck.get("model_size", args.get("model_size", "pocket"))
    state = ck.get("ema_model", ck.get("model"))
    use_spk = any(k.startswith("spk_proj.") or k.startswith("speaker_branch.") for k in state.keys())
    cfg = (
        MimiVAEConfig.pocket(use_speaker_branch=use_spk, frame_rate=fr, downsample_kernel_size=dsk)
        if model_size == "pocket"
        else MimiVAEConfig.calm_speech(use_speaker_branch=use_spk, frame_rate=fr, downsample_kernel_size=dsk)
    )
    model = PocketMimiVAE(cfg).to(device).eval()
    model.load_state_dict(state, strict=True)
    meta = {
        "step": int(ck.get("step", -1)),
        "frame_rate": fr,
        "downsample_kernel": dsk,
        "use_speaker_branch": use_spk,
    }
    return model, meta


def latent_adain(mu_src: torch.Tensor, mu_tgt: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Transfer per-dimension mean & std of target latent onto source latent [1, T, D]."""
    m_s = mu_src.mean(dim=1, keepdim=True)
    s_s = mu_src.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    m_t = mu_tgt.mean(dim=1, keepdim=True)
    s_t = mu_tgt.std(dim=1, keepdim=True, unbiased=False).clamp_min(eps)
    return (mu_src - m_s) / s_s * s_t + m_t


def latent_wct(mu_src: torch.Tensor, mu_tgt: torch.Tensor, reg: float = 1e-2) -> torch.Tensor:
    """Full 32x32 Whitening & Coloring Transform (mean + covariance transfer) on [1, T, D]."""
    xs = mu_src[0].double()  # [Ts, D]
    xt = mu_tgt[0].double()  # [Tt, D]
    ms = xs.mean(dim=0, keepdim=True)
    mt = xt.mean(dim=0, keepdim=True)
    xs_c = xs - ms
    xt_c = xt - mt
    D = xs.shape[-1]
    eye = torch.eye(D, dtype=torch.float64, device=xs.device)
    cs = (xs_c.T @ xs_c) / max(len(xs) - 1, 1) + reg * eye
    ct = (xt_c.T @ xt_c) / max(len(xt) - 1, 1) + reg * eye

    es, vs = torch.linalg.eigh(cs)
    et, vt = torch.linalg.eigh(ct)
    cs_inv_sqrt = vs @ torch.diag(es.clamp_min(1e-6).rsqrt()) @ vs.T
    ct_sqrt = vt @ torch.diag(et.clamp_min(1e-6).sqrt()) @ vt.T
    x_vc = (xs_c @ cs_inv_sqrt @ ct_sqrt) + mt
    return x_vc.float().unsqueeze(0)


def pick_diverse_clips(dev_dir: Path, n_speakers: int = 6) -> List[Tuple[str, str, Path, np.ndarray]]:
    """Pick 1 clean 4.5-7.5s utterance per distinct speaker from dev-clean."""
    files = list_audio_files(dev_dir)
    by_spk: Dict[str, List[Path]] = {}
    for p in files:
        spk = p.stem.split("-")[0]
        by_spk.setdefault(spk, []).append(p)

    chosen = []
    # Deterministic spread across sorted speakers to cover varied voices (male & female)
    spks = sorted(by_spk.keys())
    step = max(1, len(spks) // (n_speakers + 2))
    for spk in spks[::step]:
        for p in sorted(by_spk[spk]):
            w = load_wav_24k(p)
            dur = len(w) / 24000.0
            if 4.2 <= dur <= 7.0:
                chosen.append((spk, p.stem, p, w))
                break
        if len(chosen) >= n_speakers:
            break
    return chosen


def save_wav(path: Path, wav: np.ndarray, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wav, -1.0, 1.0).astype(np.float32), sr)


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp18-ckpt", default="/dev/shm/abx_runs/exp18_scale_25hz_cpc/checkpoints/latest.pt")
    ap.add_argument("--exp15-ckpt", default="/dev/shm/abx_runs/exp15_scale_optA_cpc/checkpoints/best_abx.pt")
    ap.add_argument("--exp13-ckpt", default="/dev/shm/abx_runs/exp13_pure_cpc_20k/exp13_riviere_mel_cpc_20k/checkpoints/best_abx.pt")
    ap.add_argument("--out-dir", default="/dev/shm/abx_samples/exp18_listen_vc")
    ap.add_argument("--wandb-project", default="pocket-tts-cpc-abx")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache = str(Path(DEFAULT_DATA_DIR) / "hf_cache")

    print("Loading models on CPU...", flush=True)
    m18, meta18 = load_ema_model(args.exp18_ckpt, device)
    m15, meta15 = load_ema_model(args.exp15_ckpt, device)
    m13, meta13 = load_ema_model(args.exp13_ckpt, device)
    print(f"  Exp 18: {meta18}", flush=True)
    print(f"  Exp 15: {meta15}", flush=True)
    print(f"  Exp 13: {meta13}", flush=True)

    spk_scorer = SpeakerSimilarityScorer(device=device, cache_dir=hf_cache)
    mel_fn = MultiScaleMelLoss(sample_rate=24000).to(device)

    clips = pick_diverse_clips(Path(DEFAULT_DATA_DIR) / "LibriSpeech/dev-clean", n_speakers=6)
    print(f"Selected {len(clips)} speakers: {[(s, u, round(len(w)/24000, 2)) for s, u, _, w in clips]}", flush=True)

    # 1. Reconstruction comparison (Exp 18 25Hz vs Exp 15 12.5Hz vs Exp 13 12.5Hz+SpkBranch)
    recon_rows = []
    latents_18: Dict[str, torch.Tensor] = {}
    latents_13: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    wav_tensors: Dict[str, torch.Tensor] = {}

    for spk, uid, _p, w in clips:
        x = torch.from_numpy(w)[None, None].to(device)
        wav_tensors[uid] = x
        save_wav(out_dir / "recon" / f"{uid}_0_ref.wav", w)

        # Exp 18 (25 Hz)
        mu18, _ = m18.encode_posterior(x)
        latents_18[uid] = mu18
        xh18 = m18.decode_from_latent(mu18)[..., : x.shape[-1]]
        w18 = xh18[0, 0].cpu().numpy()
        save_wav(out_dir / "recon" / f"{uid}_1_exp18_25hz.wav", w18)

        # Exp 15 (12.5 Hz)
        mu15, _ = m15.encode_posterior(x)
        xh15 = m15.decode_from_latent(mu15)[..., : x.shape[-1]]
        w15 = xh15[0, 0].cpu().numpy()
        save_wav(out_dir / "recon" / f"{uid}_2_exp15_12hz.wav", w15)

        # Exp 13 (12.5 Hz + SpkBranch)
        mu13, _ = m13.encode_posterior(x)
        sc13 = m13.extract_speaker_cond(x) if m13.use_speaker_branch else None
        latents_13[uid] = (mu13, sc13)
        xh13 = m13.decode_from_latent(mu13, spk_cond=sc13)[..., : x.shape[-1]]
        w13 = xh13[0, 0].cpu().numpy()
        save_wav(out_dir / "recon" / f"{uid}_3_exp13_spkbranch.wav", w13)

        row = {
            "speaker": spk,
            "uid": uid,
            "dur_s": round(len(w) / 24000.0, 2),
            "exp18_stoi": round(float(compute_stoi(w, w18, 24000, extended=False)), 3),
            "exp18_spksim": round(spk_scorer.similarity(x, xh18), 3),
            "exp18_mel": round(float(mel_fn(x, xh18).item()), 3),
            "exp18_sisnr": round(compute_si_snr(w, w18), 2),
            "exp15_stoi": round(float(compute_stoi(w, w15, 24000, extended=False)), 3),
            "exp15_spksim": round(spk_scorer.similarity(x, xh15), 3),
            "exp15_mel": round(float(mel_fn(x, xh15).item()), 3),
            "exp15_sisnr": round(compute_si_snr(w, w15), 2),
            "exp13_stoi": round(float(compute_stoi(w, w13, 24000, extended=False)), 3),
            "exp13_spksim": round(spk_scorer.similarity(x, xh13), 3),
        }
        recon_rows.append(row)

    # 2. Voice Conversion across 6 distinct cross-speaker pairs (chosen for diverse speaker distance!)
    # Compute pairwise speaker similarities so we pick the MOST different pairs (e.g. M<->F)
    pair_sims = []
    for i in range(len(clips)):
        for j in range(len(clips)):
            if i == j:
                continue
            sim = spk_scorer.similarity(wav_tensors[clips[i][1]], wav_tensors[clips[j][1]])
            pair_sims.append((sim, i, j))
    pair_sims.sort(key=lambda t: t[0])

    # Pick 6 distinct directional pairs with lowest src-tgt speaker similarity (maximally different voices!)
    vc_pairs = []
    used_src = set()
    for sim, i, j in pair_sims:
        if i not in used_src:
            vc_pairs.append((sim, i, j))
            used_src.add(i)
        if len(vc_pairs) >= 6:
            break

    vc_rows = []
    for pair_idx, (base_sim, i, j) in enumerate(vc_pairs):
        spk_s, uid_s, _, w_s = clips[i]
        spk_t, uid_t, _, w_t = clips[j]
        x_s = wav_tensors[uid_s]
        x_t = wav_tensors[uid_t]
        tag = f"pair{pair_idx}_{spk_s}_to_{spk_t}"
        save_wav(out_dir / "vc" / f"{tag}_0_src.wav", w_s)
        save_wav(out_dir / "vc" / f"{tag}_1_tgt.wav", w_t)

        # Exp 18 AdaIN VC
        mu_adain = latent_adain(latents_18[uid_s], latents_18[uid_t])
        x_adain = m18.decode_from_latent(mu_adain)[..., : x_s.shape[-1]]
        w_adain = x_adain[0, 0].cpu().numpy()
        save_wav(out_dir / "vc" / f"{tag}_2_exp18_adain.wav", w_adain)

        # Exp 18 WCT (full 32x32 covariance) VC
        mu_wct = latent_wct(latents_18[uid_s], latents_18[uid_t])
        x_wct = m18.decode_from_latent(mu_wct)[..., : x_s.shape[-1]]
        w_wct = x_wct[0, 0].cpu().numpy()
        save_wav(out_dir / "vc" / f"{tag}_3_exp18_wct.wav", w_wct)

        # Exp 13 Speaker-Branch architectural VC (mu_src + spk_cond_tgt)
        mu13_s, _ = latents_13[uid_s]
        _, sc13_t = latents_13[uid_t]
        x_spkbr = m13.decode_from_latent(mu13_s, spk_cond=sc13_t)[..., : x_s.shape[-1]]
        w_spkbr = x_spkbr[0, 0].cpu().numpy()
        save_wav(out_dir / "vc" / f"{tag}_4_exp13_spkbranch.wav", w_spkbr)

        # Exp 13 Speaker-Branch + AdaIN combined VC
        mu13_t, _ = latents_13[uid_t]
        mu13_adain = latent_adain(mu13_s, mu13_t)
        x_spkbr_adain = m13.decode_from_latent(mu13_adain, spk_cond=sc13_t)[..., : x_s.shape[-1]]
        w_spkbr_adain = x_spkbr_adain[0, 0].cpu().numpy()
        save_wav(out_dir / "vc" / f"{tag}_5_exp13_spkbranch_adain.wav", w_spkbr_adain)

        vrow = {
            "pair": tag,
            "src_uid": uid_s,
            "tgt_uid": uid_t,
            "src_tgt_baseline_sim": round(base_sim, 3),
            # Exp 18 AdaIN
            "e18_adain_stoi": round(float(compute_stoi(w_s, w_adain, 24000, extended=False)), 3),
            "e18_adain_sim_src": round(spk_scorer.similarity(x_adain, x_s), 3),
            "e18_adain_sim_tgt": round(spk_scorer.similarity(x_adain, x_t), 3),
            # Exp 18 WCT
            "e18_wct_stoi": round(float(compute_stoi(w_s, w_wct, 24000, extended=False)), 3),
            "e18_wct_sim_src": round(spk_scorer.similarity(x_wct, x_s), 3),
            "e18_wct_sim_tgt": round(spk_scorer.similarity(x_wct, x_t), 3),
            # Exp 13 SpkBranch
            "e13_sb_stoi": round(float(compute_stoi(w_s, w_spkbr, 24000, extended=False)), 3),
            "e13_sb_sim_src": round(spk_scorer.similarity(x_spkbr, x_s), 3),
            "e13_sb_sim_tgt": round(spk_scorer.similarity(x_spkbr, x_t), 3),
            # Exp 13 SpkBranch + AdaIN
            "e13_sba_stoi": round(float(compute_stoi(w_s, w_spkbr_adain, 24000, extended=False)), 3),
            "e13_sba_sim_src": round(spk_scorer.similarity(x_spkbr_adain, x_s), 3),
            "e13_sba_sim_tgt": round(spk_scorer.similarity(x_spkbr_adain, x_t), 3),
        }
        vc_rows.append(vrow)

    summary = {
        "meta": {"exp18": meta18, "exp15": meta15, "exp13": meta13},
        "recon": recon_rows,
        "vc": vc_rows,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== RECONSTRUCTION SUMMARY ===")
    for r in recon_rows:
        print(
            f"  {r['uid']:<18} | Exp18(25Hz): STOI={r['exp18_stoi']:.3f} Spk={r['exp18_spksim']:.3f} SI-SNR={r['exp18_sisnr']:+5.2f} "
            f"| Exp15(12.5Hz): STOI={r['exp15_stoi']:.3f} Spk={r['exp15_spksim']:.3f} SI-SNR={r['exp15_sisnr']:+5.2f}"
        )

    print("\n=== ZERO-SHOT VOICE CONVERSION SUMMARY (sim_tgt ↑, sim_src ↓, STOI ↑) ===")
    for v in vc_rows:
        print(
            f"  {v['pair']:<24} (base={v['src_tgt_baseline_sim']:.2f}) | "
            f"E18-AdaIN: tgt={v['e18_adain_sim_tgt']:.3f} src={v['e18_adain_sim_src']:.3f} STOI={v['e18_adain_stoi']:.3f} | "
            f"E18-WCT: tgt={v['e18_wct_sim_tgt']:.3f} src={v['e18_wct_sim_src']:.3f} STOI={v['e18_wct_stoi']:.3f} | "
            f"E13-SpkBr: tgt={v['e13_sb_sim_tgt']:.3f} src={v['e13_sb_sim_src']:.3f} STOI={v['e13_sb_stoi']:.3f} | "
            f"E13-SB+AdaIN: tgt={v['e13_sba_sim_tgt']:.3f} src={v['e13_sba_sim_src']:.3f} STOI={v['e13_sba_stoi']:.3f}"
        )

    def avg(rows, k):
        return float(np.mean([r[k] for r in rows]))

    print("\n=== AVERAGES ===")
    print(f"  Baseline src<->tgt SpkSim : {avg(vc_rows, 'src_tgt_baseline_sim'):.3f}")
    print(f"  Exp18 (25Hz) AdaIN VC     : sim_tgt={avg(vc_rows, 'e18_adain_sim_tgt'):.3f} | sim_src={avg(vc_rows, 'e18_adain_sim_src'):.3f} | STOI={avg(vc_rows, 'e18_adain_stoi'):.3f}")
    print(f"  Exp18 (25Hz) WCT-32 VC    : sim_tgt={avg(vc_rows, 'e18_wct_sim_tgt'):.3f} | sim_src={avg(vc_rows, 'e18_wct_sim_src'):.3f} | STOI={avg(vc_rows, 'e18_wct_stoi'):.3f}")
    print(f"  Exp13 (+SpkBranch) VC     : sim_tgt={avg(vc_rows, 'e13_sb_sim_tgt'):.3f} | sim_src={avg(vc_rows, 'e13_sb_sim_src'):.3f} | STOI={avg(vc_rows, 'e13_sb_stoi'):.3f}")
    print(f"  Exp13 (+SpkBr + AdaIN) VC : sim_tgt={avg(vc_rows, 'e13_sba_sim_tgt'):.3f} | sim_src={avg(vc_rows, 'e13_sba_sim_src'):.3f} | STOI={avg(vc_rows, 'e13_sba_stoi'):.3f}")

    # Log playable audio tables to W&B so user can click Play directly in browser!
    if args.wandb_project:
        import wandb

        run = wandb.init(
            project=args.wandb_project,
            group="listening_and_vc_demos",
            name=f"listen_vc_exp18_step{meta18['step']}",
            dir=str(out_dir / "wandb"),
            config=summary["meta"],
            tags=["demo", "listening", "voice-conversion", "exp18"],
        )
        recon_tbl = wandb.Table(
            columns=[
                "uid",
                "Ground Truth",
                f"Exp 18 (25Hz s{meta18['step']})",
                "Exp 15 (12.5Hz s40k)",
                "Exp 13 (12.5Hz+SpkBr)",
                "E18 STOI",
                "E18 SpkSim",
                "E18 SI-SNR",
                "E15 STOI",
                "E15 SpkSim",
            ]
        )
        for r in recon_rows:
            uid = r["uid"]
            recon_tbl.add_data(
                uid,
                wandb.Audio(str(out_dir / "recon" / f"{uid}_0_ref.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "recon" / f"{uid}_1_exp18_25hz.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "recon" / f"{uid}_2_exp15_12hz.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "recon" / f"{uid}_3_exp13_spkbranch.wav"), sample_rate=24000),
                r["exp18_stoi"],
                r["exp18_spksim"],
                r["exp18_sisnr"],
                r["exp15_stoi"],
                r["exp15_spksim"],
            )

        vc_tbl = wandb.Table(
            columns=[
                "pair",
                "Source Audio",
                "Target Voice",
                "Exp18 AdaIN VC",
                "Exp18 WCT VC",
                "Exp13 SpkBranch VC",
                "Exp13 SpkBr+AdaIN VC",
                "Base Sim",
                "E18 AdaIN tgt/src/STOI",
                "E18 WCT tgt/src/STOI",
                "E13 SpkBr tgt/src/STOI",
                "E13 SB+AdaIN tgt/src/STOI",
            ]
        )
        for v in vc_rows:
            tag = v["pair"]
            vc_tbl.add_data(
                tag,
                wandb.Audio(str(out_dir / "vc" / f"{tag}_0_src.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "vc" / f"{tag}_1_tgt.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "vc" / f"{tag}_2_exp18_adain.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "vc" / f"{tag}_3_exp18_wct.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "vc" / f"{tag}_4_exp13_spkbranch.wav"), sample_rate=24000),
                wandb.Audio(str(out_dir / "vc" / f"{tag}_5_exp13_spkbranch_adain.wav"), sample_rate=24000),
                v["src_tgt_baseline_sim"],
                f"{v['e18_adain_sim_tgt']:.2f} / {v['e18_adain_sim_src']:.2f} / {v['e18_adain_stoi']:.2f}",
                f"{v['e18_wct_sim_tgt']:.2f} / {v['e18_wct_sim_src']:.2f} / {v['e18_wct_stoi']:.2f}",
                f"{v['e13_sb_sim_tgt']:.2f} / {v['e13_sb_sim_src']:.2f} / {v['e13_sb_stoi']:.2f}",
                f"{v['e13_sba_sim_tgt']:.2f} / {v['e13_sba_sim_src']:.2f} / {v['e13_sba_stoi']:.2f}",
            )

        run.log({"demo/reconstruction_comparison": recon_tbl, "demo/voice_conversion": vc_tbl})
        print(f"\nW&B Listening & VC Demo URL: {run.url}", flush=True)
        run.finish()


if __name__ == "__main__":
    main()
