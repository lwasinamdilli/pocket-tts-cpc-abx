"""Controlled training script for Runs A (none), B (WavLM), and C (CPC).

All three runs share:
  - Identical randomly initialized codec & discriminator weights (via --init-checkpoint)
  - Identical data order and 4-second crops (via DeterministicCropDataset)
  - Identical optimizer (AdamW lr=8e-4, betas=(0.5, 0.9), transformer wd=0.05, cosine LR)
  - Identical codec losses (MS-STFT hinge adv + feat matching + multi-scale mel + L1 + KL)
  - Identical EMA (decay=0.99) and evaluation checkpoints (dev-clean ABX + STOI + SpkSim)

Only the auxiliary objective on the encoder posterior mean `mu` changes:
  - Run A (--mode none):  none
  - Run B (--mode wavlm): lambda_wavlm * WavLMDistillLoss(mu, wav)
  - Run C (--mode cpc):   lambda_cpc   * CPCLoss(mu)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import DEFAULT_DATA_DIR, DeterministicCropDataset
from eval_abx import SpeakerSimilarityScorer, evaluate_model
from losses import (
    AdditiveGRUMidCPCLoss,
    BestRQLoss,
    CMVNMFCC50CPCLoss,
    CMVNMFCCKMeansLoss,
    CPCLoss,
    DenseDistanceMatchLoss,
    DensePhaseSlotLoss,
    DirectCenteredCPCLoss,
    Iter2KMeansLoss,
    MaskedContextMFCCLoss,
    MaskedContextNCELoss,
    MaskedEMAPredictionLoss,
    MiniHuBERTDistillLoss,
    MuToHConv50CPCLoss,
    MultiScaleMelLoss,
    MultiScaleSTFTDiscriminator,
    MultiTimescaleMelCPCLoss,
    RiviereChannelNormCPCLoss,
    RiviereMelCPCLoss,
    RiviereMelProtoCPCLoss,
    RiviereMelV2CPCLoss,
    SinkhornMFCC50CPCLoss,
    SinkhornProtoCPCLoss,
    VoiceShiftContrastiveLoss,
    VoiceShiftCosineLoss,
    WavLMDistillLoss,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
)
from mimi_vae import MimiVAEConfig, PocketMimiVAE, count_params
from eval_universal import evaluate_env_suite, evaluate_music_suite
from music_data import (
    DEFAULT_ENV_DIR,
    DEFAULT_MUSIC_DIR,
    UniversalAudioCropDataset,
    load_heldout_esc50,
    load_heldout_music_clips,
)
from speech_rank import SpeechRankEMASelfLoss, SpeechRankLoss, SpeechRankXSpkLoss


def _count_triples(triples) -> int:
    if triples is None:
        return 0
    if isinstance(triples, tuple):
        return sum(int(len(t)) for t in triples)
    return int(len(triples))


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1.0 - decay)


def compute_latent_diagnostics(mu: torch.Tensor, logvar: torch.Tensor) -> dict[str, float]:
    """First-principles geometry & collapse diagnostics on the 32-D bottleneck."""
    with torch.no_grad():
        mu_f = mu.detach().float()  # [B, T, 32]
        lv_f = logvar.detach().float()
        per_dim_std = mu_f.std(dim=(0, 1))  # [32]
        active_dims = int((per_dim_std > 0.1).sum().item())
        posterior_std = torch.exp(0.5 * lv_f).mean().item()

        # Effective rank via spectral entropy of centered latent covariance
        flat = mu_f.reshape(-1, mu_f.shape[-1])
        flat_c = flat - flat.mean(dim=0, keepdim=True)
        try:
            s = torch.linalg.svdvals(flat_c)
            p = (s.pow(2) / s.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
            eff_rank = float(torch.exp(-(p * p.log()).sum()).item())
        except RuntimeError:
            eff_rank = float("nan")

        # Temporal smoothness / autocorrelation at lag 1 (80ms) and lag 2 (160ms)
        mu_n = F.normalize(mu_f, dim=-1)
        lag1 = float((mu_n[:, :-1] * mu_n[:, 1:]).sum(dim=-1).mean().item())
        lag2 = float((mu_n[:, :-2] * mu_n[:, 2:]).sum(dim=-1).mean().item())

        return {
            "mu_std": round(float(mu_f.std().item()), 4),
            "mu_dim_std_min": round(float(per_dim_std.min().item()), 4),
            "mu_dim_std_max": round(float(per_dim_std.max().item()), 4),
            "active_dims": active_dims,
            "effective_rank": round(eff_rank, 2),
            "posterior_std": round(float(posterior_std), 4),
            "temporal_cos_lag1": round(lag1, 4),
            "temporal_cos_lag2": round(lag2, 4),
        }


def measure_encoder_grad_norms(
    model: PocketMimiVAE,
    ema_model: PocketMimiVAE,
    disc: MultiScaleSTFTDiscriminator,
    mel_fn: MultiScaleMelLoss,
    aux_module: nn.Module | None,
    mode: str,
    x: torch.Tensor,
    args: argparse.Namespace,
    speakers: torch.Tensor | None = None,
    rank_lambda_now: float = 1.0,
    rank_triples: torch.Tensor | None = None,
    domain_ids: torch.Tensor | None = None,
) -> dict[str, float]:
    """Non-destructively measure ||grad_enc(codec_loss)||, ||grad_enc(weighted_aux)||, and their cosine alignment."""
    # Cap micro-batch to 4 items (except speech_rank modes which need full micro-batch speakers)
    use_rank = mode in (
        "speech_rank", "rank_ctx_nce", "rank_ctx_mfcc", "hubert_rank",
        "rank_xspk", "cpc50_rank_xspk", "cpc50_rank_ema",
    )
    x_sub = x if use_rank else x[: min(4, x.shape[0])]
    dom_sub = None if domain_ids is None else (domain_ids if use_rank else domain_ids[: x_sub.shape[0]])
    enc_params = model.encoder_parameters()
    model.zero_grad(set_to_none=True)
    if aux_module is not None:
        aux_module.zero_grad(set_to_none=True)

    use_amp = args.bf16 and x_sub.is_cuda
    use_pre_tr = mode == "cpc" and args.cpc_target == "pre_tr"
    need_h_conv = mode in (
        "rank_ctx_nce", "rank_ctx_mfcc", "cpc50", "cpc50_rank_xspk", "cpc50_rank_ema",
        "direct_cpc", "proto_cpc",
    )
    need_h_tr = mode in ("direct_cpc", "proto_cpc")
    need_mu_dense = mode in ("riviere_mel_v2_slots", "riviere_mel_v2_dist")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out = model(
            x_sub,
            return_pre_tr=use_pre_tr,
            return_h_conv=need_h_conv,
            return_h_tr=need_h_tr,
            return_mu_dense=need_mu_dense,
        )
    x_hat = out["x_hat"].float()
    mu = out["mu"].float()
    l_kl = out["kl_loss"].float()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        _, real_fmaps = disc(x_sub)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        fake_logits, fake_fmaps = disc(x_hat)

    l_adv = hinge_gen_loss(fake_logits)
    l_feat = feature_matching_loss(real_fmaps, fake_fmaps)
    codec_loss = args.w_adv * l_adv + args.w_feat * l_feat + args.w_kl * l_kl
    if not args.no_recon_loss:
        l_mel = mel_fn(x_sub, x_hat)
        l_l1 = (x_sub - x_hat).abs().mean()
        codec_loss = codec_loss + args.w_mel * l_mel + args.w_l1 * l_l1

    grads_codec = torch.autograd.grad(
        codec_loss, enc_params, retain_graph=(mode not in ("none", "masked")), allow_unused=True
    )
    gn_codec = math.sqrt(
        sum(g.detach().float().pow(2).sum().item() for g in grads_codec if g is not None)
    )

    gn_aux = 0.0
    grad_cos = 0.0
    if mode != "none":
        if mode == "cpc":
            assert aux_module is not None
            cpc_in = out["h_pre_tr"].float() if use_pre_tr else mu
            aux_loss = args.lambda_cpc * aux_module(cpc_in)
        elif mode == "wavlm":
            assert aux_module is not None
            aux_loss = args.lambda_wavlm * aux_module(mu, x_sub)
        elif mode == "mini_hubert":
            assert aux_module is not None
            aux_loss = args.lambda_wavlm * aux_module(mu, x_sub)
        elif mode == "vshift":
            assert aux_module is not None
            v_l, _ = aux_module.forward_with_metrics(mu, x_sub, ema_model, use_amp=use_amp)
            aux_loss = args.lambda_vshift * v_l
        elif mode == "demean":
            aux_loss = args.lambda_demean * mu.mean(dim=1).pow(2).mean()
        elif mode == "vshift_demean":
            assert aux_module is not None
            v_l, _ = aux_module.forward_with_metrics(mu, x_sub, ema_model, use_amp=use_amp)
            aux_loss = args.lambda_vshift * v_l + args.lambda_demean * mu.mean(dim=1).pow(2).mean()
        elif mode == "masked":
            assert aux_module is not None
            m_l, _ = aux_module.forward_with_metrics(x_sub, model, ema_model, use_amp=use_amp)
            aux_loss = args.lambda_mask * m_l
        elif mode == "vshift_cos":
            assert aux_module is not None
            v_l, _ = aux_module.forward_with_metrics(mu, x_sub, ema_model, use_amp=use_amp)
            aux_loss = args.lambda_vshift_cos * v_l + args.lambda_demean * mu.mean(dim=1).pow(2).mean()
        elif mode == "best_rq":
            assert aux_module is not None
            b_l, _ = aux_module.forward_with_metrics(mu, x_sub, model, use_amp=use_amp)
            aux_loss = args.lambda_cluster * b_l
        elif mode == "cmvn_kmeans":
            assert aux_module is not None
            k_l, _ = aux_module.forward_with_metrics(mu, x_sub, model, use_amp=use_amp)
            aux_loss = args.lambda_cluster * k_l
        elif mode == "kmeans_vshift":
            assert isinstance(aux_module, nn.ModuleDict)
            k_l, _ = aux_module["km"].forward_with_metrics(mu, x_sub, model, use_amp=use_amp)
            v_l, _ = aux_module["vs"].forward_with_metrics(mu, x_sub, ema_model, use_amp=use_amp)
            aux_loss = (
                args.lambda_cluster * k_l
                + args.lambda_vshift_cos * v_l
                + args.lambda_demean * mu.mean(dim=1).pow(2).mean()
            )
        elif mode == "iter2_kmeans":
            assert aux_module is not None
            k_l, _ = aux_module.forward_with_metrics(mu, x_sub, model, use_amp=use_amp)
            aux_loss = args.lambda_cluster * k_l
        elif mode == "iter2_demean":
            assert aux_module is not None
            k_l, _ = aux_module.forward_with_metrics(mu, x_sub, model, use_amp=use_amp)
            aux_loss = args.lambda_cluster * k_l + args.lambda_demean * mu.mean(dim=1).pow(2).mean()
        elif mode == "iter2_vshift":
            assert isinstance(aux_module, nn.ModuleDict)
            k_l, _ = aux_module["km"].forward_with_metrics(mu, x_sub, model, use_amp=use_amp)
            v_l, _ = aux_module["vs"].forward_with_metrics(mu, x_sub, ema_model, use_amp=use_amp)
            aux_loss = (
                args.lambda_cluster * k_l
                + args.lambda_vshift_cos * v_l
                + args.lambda_demean * mu.mean(dim=1).pow(2).mean()
            )
        elif mode == "speech_rank" or mode == "rank_xspk":
            assert isinstance(aux_module, SpeechRankLoss)
            triples = rank_triples if rank_triples is not None else aux_module.mine(x_sub, speakers)
            aux_loss = max(rank_lambda_now, 1.0) * aux_module.rank(mu, triples)
        elif mode == "cpc50":
            assert isinstance(aux_module, MuToHConv50CPCLoss)
            l_c50, _ = aux_module.forward_with_metrics(mu, out["h_conv"])
            aux_loss = args.lambda_cpc50 * l_c50
        elif mode == "direct_cpc":
            assert isinstance(aux_module, DirectCenteredCPCLoss)
            l_dc, _ = aux_module.forward_with_metrics(mu, out["h_conv"], out["h_tr"])
            aux_loss = args.lambda_cpc50 * l_dc
        elif mode == "proto_cpc":
            assert isinstance(aux_module, SinkhornProtoCPCLoss)
            l_pc, _ = aux_module.forward_with_metrics(mu, out["h_conv"], out["h_tr"])
            aux_loss = args.lambda_cpc50 * l_pc
        elif mode == "cpc50_rank_xspk" or mode == "cpc50_rank_ema":
            assert isinstance(aux_module, nn.ModuleDict)
            triples = rank_triples if rank_triples is not None else aux_module["rank"].mine(x_sub, speakers)
            l_r = aux_module["rank"].rank(mu, triples)
            l_c50, _ = aux_module["cpc50"].forward_with_metrics(mu, out["h_conv"])
            aux_loss = rank_lambda_now * l_r + args.lambda_cpc50 * l_c50
        elif mode == "cpc_mfcc50":
            assert isinstance(aux_module, CMVNMFCC50CPCLoss)
            l_m50, _ = aux_module.forward_with_metrics(mu, x_sub)
            aux_loss = args.lambda_cpc50 * l_m50
        elif mode == "cpc_riviere":
            assert isinstance(aux_module, RiviereChannelNormCPCLoss)
            l_rv, _ = aux_module.forward_with_metrics(mu, x_sub)
            aux_loss = args.lambda_cpc50 * l_rv
        elif mode == "proto_mfcc50":
            assert isinstance(aux_module, SinkhornMFCC50CPCLoss)
            l_pm, _ = aux_module.forward_with_metrics(mu, x_sub)
            aux_loss = args.lambda_cpc50 * l_pm
        elif mode == "riviere_mel":
            assert isinstance(aux_module, RiviereMelCPCLoss)
            l_rm, _ = aux_module.forward_with_metrics(mu, x_sub)
            aux_loss = args.lambda_cpc50 * l_rm
        elif mode == "riviere_mel_proto":
            assert isinstance(aux_module, RiviereMelProtoCPCLoss)
            l_rmp, _ = aux_module.forward_with_metrics(mu, x_sub)
            aux_loss = args.lambda_cpc50 * l_rmp
        elif mode == "riviere_mel_v2":
            assert isinstance(aux_module, RiviereMelV2CPCLoss)
            l_rm2, _ = aux_module.forward_with_metrics(mu, x_sub, domain_ids=dom_sub)
            aux_loss = args.lambda_cpc50 * l_rm2
        elif mode == "riviere_mel_v2_addmid":
            assert isinstance(aux_module, AdditiveGRUMidCPCLoss)
            l_am, _ = aux_module.forward_with_metrics(mu, x_sub, domain_ids=dom_sub)
            aux_loss = args.lambda_cpc50 * l_am
        elif mode == "multi_timescale_cpc":
            assert isinstance(aux_module, MultiTimescaleMelCPCLoss)
            l_ms, _ = aux_module.forward_with_metrics(mu, x_sub)
            aux_loss = args.lambda_cpc50 * l_ms
        elif mode in ("riviere_mel_v2_slots", "riviere_mel_v2_dist"):
            assert isinstance(aux_module, nn.ModuleDict)
            l_rm2, _ = aux_module["cpc"].forward_with_metrics(mu, x_sub)
            l_dn, _ = aux_module["dense"].forward_with_metrics(mu, out["mu_dense"])
            aux_loss = args.lambda_cpc50 * l_rm2 + args.lambda_dense * l_dn
        elif mode == "rank_ctx_nce":
            assert isinstance(aux_module, nn.ModuleDict)
            triples = rank_triples if rank_triples is not None else aux_module["rank"].mine(x_sub, speakers)
            l_r = aux_module["rank"].rank(mu, triples)
            l_c, _ = aux_module["ctx"].forward_with_metrics(mu, out["h_conv"], model, use_amp=use_amp)
            aux_loss = rank_lambda_now * l_r + args.lambda_ctx * l_c
        elif mode == "rank_ctx_mfcc":
            assert isinstance(aux_module, nn.ModuleDict)
            triples = rank_triples if rank_triples is not None else aux_module["rank"].mine(x_sub, speakers)
            l_r = aux_module["rank"].rank(mu, triples)
            l_c, _ = aux_module["ctx"].forward_with_metrics(mu, out["h_conv"], x_sub, model, use_amp=use_amp)
            aux_loss = rank_lambda_now * l_r + args.lambda_ctx * l_c
        elif mode == "hubert_rank":
            assert isinstance(aux_module, nn.ModuleDict)
            triples = rank_triples if rank_triples is not None else aux_module["rank"].mine(x_sub, speakers)
            l_r = aux_module["rank"].rank(mu, triples)
            l_h = aux_module["hubert"](mu, x_sub)
            aux_loss = rank_lambda_now * l_r + args.lambda_wavlm * l_h
        else:
            raise ValueError(f"Unknown mode={mode}")

        if aux_loss.requires_grad:
            grads_aux = torch.autograd.grad(aux_loss, enc_params, allow_unused=True)
            gn_aux = math.sqrt(
                sum(g.detach().float().pow(2).sum().item() for g in grads_aux if g is not None)
            )
            dot = sum(
                (gc.detach().float() * ga.detach().float()).sum().item()
                for gc, ga in zip(grads_codec, grads_aux)
                if gc is not None and ga is not None
            )
            grad_cos = dot / max(gn_codec * gn_aux, 1e-12)
            del grads_aux

    del out, x_hat, mu, real_fmaps, fake_logits, fake_fmaps, grads_codec
    model.zero_grad(set_to_none=True)
    if aux_module is not None:
        aux_module.zero_grad(set_to_none=True)

    return {
        "gn_enc_codec": round(gn_codec, 5),
        "gn_enc_aux": round(gn_aux, 5),
        "gn_enc_ratio": round(gn_aux / max(gn_codec, 1e-8), 5),
        "gn_enc_cos": round(grad_cos, 4),
    }


def create_shared_init(init_path: Path, model_size: str, seed: int) -> None:
    init_path.parent.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    cfg = MimiVAEConfig.pocket() if model_size == "pocket" else MimiVAEConfig.calm_speech()
    model = PocketMimiVAE(cfg)
    disc = MultiScaleSTFTDiscriminator()
    torch.save(
        {
            "model_size": model_size,
            "seed": seed,
            "model": model.state_dict(),
            "disc": disc.state_dict(),
        },
        init_path,
    )
    print(
        f"[init] Saved shared init checkpoint -> {init_path} "
        f"(model={count_params(model)/1e6:.2f}M, disc={count_params(disc)/1e6:.2f}M, seed={seed})"
    )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Pocket TTS Mimi VAE (Runs A / B / C & Fixes).")
    p.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=[
            "none",
            "wavlm",
            "cpc",
            "vshift",
            "demean",
            "masked",
            "vshift_demean",
            "vshift_cos",
            "best_rq",
            "cmvn_kmeans",
            "kmeans_vshift",
            "iter2_kmeans",
            "iter2_demean",
            "iter2_vshift",
            "mini_hubert",
            "speech_rank",
            "rank_ctx_nce",
            "rank_ctx_mfcc",
            "hubert_rank",
            "cpc50",
            "rank_xspk",
            "cpc50_rank_xspk",
            "cpc50_rank_ema",
            "direct_cpc",
            "proto_cpc",
            "cpc_mfcc50",
            "cpc_riviere",
            "proto_mfcc50",
            "riviere_mel",
            "riviere_mel_proto",
            "riviere_mel_v2",
            "riviere_mel_v2_slots",
            "riviere_mel_v2_dist",
            "riviere_mel_v2_addmid",
            "multi_timescale_cpc",
        ],
    )
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="/dev/shm/abx_runs")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--train-split", type=str, default="train-clean-100")
    p.add_argument("--init-checkpoint", type=str, default=None)
    p.add_argument("--create-init-only", action="store_true")

    # Model & data
    p.add_argument("--model-size", type=str, default="pocket", choices=["pocket", "calm"])
    p.add_argument("--frame-rate", type=float, default=12.5, help="Codec latent frame rate in Hz (12.5, 25.0, 50.0)")
    p.add_argument("--downsample-kernel", type=int, default=0, help="Explicit encoder downsample kernel size (0 = default 2*stride)")
    p.add_argument("--latent-dim", type=int, default=32, help="Continuous Gaussian latent dimensionality (32 or 64)")
    p.add_argument("--context", type=int, default=250, help="Causal Transformer sliding-window context in 200 Hz frames (250=1.25s, 1000=5.0s)")
    p.add_argument("--speaker-branch", action="store_true", help="Separate clip-level speaker summary feeding decoder")
    p.add_argument("--crop-sec", type=float, default=4.0)
    p.add_argument("--music-ratio", type=float, default=0.0, help="Share of music crops (0.0=speech only, 0.5=50/50 joint, 1.0=music only)")
    p.add_argument("--music-dir", type=str, default=DEFAULT_MUSIC_DIR, help="Root dir containing music/train and music/val Parquet shards")
    p.add_argument("--env-ratio", type=float, default=0.0, help="Share of environmental audio crops (e.g. 0.333 for 3-domain universal)")
    p.add_argument("--env-dir", type=str, default=DEFAULT_ENV_DIR, help="Root dir containing env/train and env/esc50 Parquet shards")
    p.add_argument("--eval-music", action="store_true", help="Also run held-out artist-disjoint music recon + Pitch/Timbre/Chord/Rhythm ABX suite")
    p.add_argument("--eval-env", action="store_true", help="Also run held-out ESC-50 environmental recon + 50-class Sound ABX suite")
    p.add_argument("--cpc-aug-mode", type=str, default="vtlp", choices=["vtlp", "pitch_safe", "domain_aware"], help="Target mel augmentation mode")
    p.add_argument("--mid-weight", type=float, default=0.25, help="Additive medium-horizon CPC weight (riviere_mel_v2_addmid)")
    p.add_argument("--mid-ctx-type", type=str, default="gru", choices=["gru", "mlp"], help="Mid-horizon context head: causal gru or single-frame mlp")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2, help="Micro-batch accumulation steps")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)

    # Optimization (Moshi Sec 3.3.1 & CALM Tab 13)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--transformer-wd", type=float, default=5e-2)
    p.add_argument("--ema-decay", type=float, default=0.99)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_false", dest="bf16")

    # Codec loss weights (Audiocraft default.yaml + CALM Tab 13)
    p.add_argument("--w-mel", type=float, default=2.0)
    p.add_argument("--w-l1", type=float, default=0.1)
    p.add_argument("--w-adv", type=float, default=4.0)
    p.add_argument("--w-feat", type=float, default=4.0)
    p.add_argument("--w-kl", type=float, default=0.01)
    p.add_argument("--no-recon-loss", action="store_true", help="Adversarial-only mode (Moshi Sec 3.3.1)")
    p.add_argument("--disc-every", type=int, default=1)

    # Auxiliary weights (README (4).md & CALM Tab 13)
    p.add_argument("--lambda-cpc", type=float, default=0.1)
    p.add_argument("--lambda-wavlm", type=float, default=25.0)
    p.add_argument("--wavlm-layer", type=int, default=-1)
    p.add_argument("--cpc-hidden", type=int, default=128)
    p.add_argument("--cpc-steps", type=int, default=2)
    p.add_argument("--cpc-temp", type=float, default=0.1)
    p.add_argument("--cpc-neg-mode", type=str, default="same", choices=["same", "xbatch", "mixed"])
    p.add_argument("--cpc-target", type=str, default="mu", choices=["mu", "pre_tr"])
    p.add_argument("--lambda-vshift", type=float, default=0.2)
    p.add_argument("--lambda-vshift-cos", type=float, default=5.0)
    p.add_argument("--lambda-demean", type=float, default=0.5)
    p.add_argument("--lambda-mask", type=float, default=0.2)
    p.add_argument("--lambda-cluster", type=float, default=1.0)
    p.add_argument("--kmeans-path", type=str, default="/dev/shm/abx_data/cmvn_mfcc_kmeans100.pt")
    p.add_argument("--iter2-kmeans-path", type=str, default="/dev/shm/abx_data/iter2_kmeans256.pt")
    p.add_argument("--mini-hubert-path", type=str, default="/dev/shm/abx_data/mini_hubert/mini_hubert_iter2.pt")
    p.add_argument("--clean-weight", type=float, default=0.5, help="Weight on unmasked cluster CE (0.0 = 100% masked-only HuBERT)")
    p.add_argument("--bidir-mask-head", action="store_true", help="Training-only 2-layer bidirectional Transformer head for masked cluster prediction")
    # SpeechRankLoss & Joint Context Prediction (Exp 8)
    p.add_argument("--rank-threshold", type=float, default=0.30)
    p.add_argument("--rank-margin", type=float, default=0.15)
    p.add_argument("--rank-draws", type=int, default=32)
    p.add_argument("--rank-warmup", type=int, default=500)
    p.add_argument("--rank-ramp", type=int, default=500)
    p.add_argument("--rank-target-ratio", type=float, default=0.10, help="Target rank/codec grad norm ratio after warmup")
    p.add_argument("--rank-min-lambda", type=float, default=0.5, help="Lower clamp for auto-calibrated lambda_rank")
    p.add_argument("--rank-fixed-lambda", type=float, default=0.0, help="If >0, use this exact target lambda_rank after warmup (skips auto-calib)")
    p.add_argument("--rank-ema-start", type=int, default=1500, help="Step to enable online EMA-mu agreement mining in cpc50_rank_ema")
    p.add_argument("--lambda-ctx", type=float, default=0.5)
    p.add_argument("--lambda-cpc50", type=float, default=0.5, help="Weight on MuToHConv50CPCLoss (Exp 9)")
    p.add_argument("--aux-lr-mult", type=float, default=1.0, help="LR multiplier for auxiliary module params")
    p.add_argument("--vtlp-views", type=int, default=1, choices=[1, 2], help="Number of VTLP target views in riviere_mel_v2")
    p.add_argument("--aux-hidden", type=int, default=128, help="Hidden width for RiviereMelV2CPCLoss g_mel")
    p.add_argument("--cpc-offsets", type=str, default="2,3,4,5,6,7,8", help="50 Hz future offsets for riviere_mel_v2")
    p.add_argument("--vtlp-min", type=float, default=0.80)
    p.add_argument("--vtlp-max", type=float, default=1.25)
    p.add_argument("--freq-mask-max", type=int, default=8)
    p.add_argument("--no-noise-gamma", action="store_true", help="Disable extra broadband noise/gamma in VTLP")
    p.add_argument("--cpc-ctr-weight", type=float, default=0.30, help="Current-position CPC weight inside riviere_mel_v2")
    p.add_argument("--cpc-fut-weight", type=float, default=0.70, help="Future CPC weight inside riviere_mel_v2")
    p.add_argument("--cpc-start-step", type=int, default=0, help="Optional delay before ramping cpc50/dense losses")
    p.add_argument("--cpc-ramp-end", type=int, default=0, help="Optional ramp end step (>0 overrides warmup_steps)")
    p.add_argument("--lambda-dense", type=float, default=0.0, help="Weight on DensePhaseSlotLoss or DenseDistanceMatchLoss")
    p.add_argument("--rank-hard-weight", type=float, default=0.5, help="Share of hard cross-spk-pos vs same-spk-neg triples")

    # Logging, eval & device
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-steps", type=str, default="", help="Comma-separated extra eval steps (e.g. 500,1000)")
    p.add_argument("--eval-at-zero", action="store_true", help="Evaluate random init at step 0")
    p.add_argument("--max-recon-clips", type=int, default=200)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--hf-cache", type=str, default=None)

    # Weights & Biases
    p.add_argument("--wandb-project", type=str, default="")
    p.add_argument("--wandb-group", type=str, default="")
    p.add_argument("--wandb-dir", type=str, default="/dev/shm/abx_runs/wandb")
    return p


def main():
    args = build_argparser().parse_args()

    if args.create_init_only:
        assert args.init_checkpoint is not None, "--init-checkpoint required with --create-init-only"
        create_shared_init(Path(args.init_checkpoint), args.model_size, args.seed)
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device(args.device)
    hf_cache = args.hf_cache or str(Path(args.data_dir) / "hf_cache")
    run_name = args.run_name or f"run_{args.mode}_s{args.seed}"
    run_dir = Path(args.out_dir) / run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save exact experiment config for reproducibility
    with open(run_dir / "config.json", "w") as fp:
        json.dump(vars(args), fp, indent=2)

    wb_run = None
    if args.wandb_project:
        import wandb

        Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group or Path(args.out_dir).name,
            name=run_name,
            dir=args.wandb_dir,
            config=vars(args),
            tags=[args.mode, args.model_size, args.train_split],
        )
        print(f"[{run_name}] W&B run initialized: {wb_run.url}", flush=True)

    # Build model & discriminator with shared initial weights
    set_seed(args.seed)
    ds_k = args.downsample_kernel if args.downsample_kernel > 0 else None
    cfg = (
        MimiVAEConfig.pocket(
            use_speaker_branch=args.speaker_branch,
            frame_rate=args.frame_rate,
            downsample_kernel_size=ds_k,
            latent_dim=args.latent_dim,
            context=args.context,
        )
        if args.model_size == "pocket"
        else MimiVAEConfig.calm_speech(
            use_speaker_branch=args.speaker_branch,
            frame_rate=args.frame_rate,
            downsample_kernel_size=ds_k,
            latent_dim=args.latent_dim,
            context=args.context,
        )
    )
    model = PocketMimiVAE(cfg).to(device)
    disc = MultiScaleSTFTDiscriminator().to(device)

    if args.init_checkpoint and Path(args.init_checkpoint).exists():
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        cur_sd = model.state_dict()
        matched = {
            k: v for k, v in init_ckpt["model"].items() if k in cur_sd and cur_sd[k].shape == v.shape
        }
        skipped = [k for k in cur_sd if k not in matched]
        model.load_state_dict(matched, strict=False)
        disc.load_state_dict(init_ckpt["disc"])
        extra_msg = f" (skipped shape-changed/new params: {skipped})" if skipped else ""
        print(f"[{run_name}] Loaded shared init from {args.init_checkpoint}{extra_msg}", flush=True)
    else:
        print(f"[{run_name}] Using fresh seeded init (seed={args.seed})", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Auxiliary objective module (included in generator optimizer!)
    aux_module: nn.Module | None = None
    aux_params: list[nn.Parameter] = []
    if args.mode == "cpc":
        set_seed(args.seed + 1001)
        cpc_dim = cfg.dimension if args.cpc_target == "pre_tr" else cfg.latent_dim
        aux_module = CPCLoss(
            latent_dim=cpc_dim,
            hidden_dim=args.cpc_hidden,
            num_steps=args.cpc_steps,
            temperature=args.cpc_temp,
            neg_mode=args.cpc_neg_mode,
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "wavlm":
        set_seed(args.seed + 2002)
        aux_module = WavLMDistillLoss(
            latent_dim=cfg.latent_dim,
            layer=args.wavlm_layer,
            cache_dir=hf_cache,
        ).to(device)
        aux_params = aux_module.trainable_parameters()
    elif args.mode in ("vshift", "vshift_demean"):
        aux_module = VoiceShiftContrastiveLoss(temperature=0.1, max_offset_frames=12, frame_size=model.frame_size).to(device)
    elif args.mode == "masked":
        set_seed(args.seed + 3003)
        aux_module = MaskedEMAPredictionLoss(
            latent_dim=cfg.latent_dim, hidden_dim=128, frame_size=model.frame_size
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "vshift_cos":
        aux_module = VoiceShiftCosineLoss(max_offset_frames=12, frame_size=model.frame_size).to(device)
    elif args.mode == "best_rq":
        set_seed(args.seed + 4004)
        aux_module = BestRQLoss(
            latent_dim=cfg.latent_dim, sample_rate=cfg.sample_rate, frame_size=model.frame_size
        ).to(device)
        aux_params = list(aux_module.classifier.parameters())
    elif args.mode == "cmvn_kmeans":
        set_seed(args.seed + 5005)
        aux_module = CMVNMFCCKMeansLoss(
            centroids_path=args.kmeans_path,
            latent_dim=cfg.latent_dim,
            sample_rate=cfg.sample_rate,
            frame_size=model.frame_size,
            clean_weight=args.clean_weight,
            bidir_mask_head=args.bidir_mask_head,
        ).to(device)
        aux_params = aux_module.trainable_parameters()
    elif args.mode == "kmeans_vshift":
        set_seed(args.seed + 6006)
        km = CMVNMFCCKMeansLoss(
            centroids_path=args.kmeans_path,
            latent_dim=cfg.latent_dim,
            sample_rate=cfg.sample_rate,
            frame_size=model.frame_size,
            clean_weight=args.clean_weight,
            bidir_mask_head=args.bidir_mask_head,
        ).to(device)
        vs = VoiceShiftCosineLoss(max_offset_frames=12, frame_size=model.frame_size).to(device)
        aux_module = nn.ModuleDict({"km": km, "vs": vs})
        aux_params = km.trainable_parameters()
    elif args.mode in ("iter2_kmeans", "iter2_demean"):
        set_seed(args.seed + 7007)
        aux_module = Iter2KMeansLoss(
            centroids_path=args.iter2_kmeans_path,
            latent_dim=cfg.latent_dim,
            frame_size=model.frame_size,
            clean_weight=args.clean_weight,
            bidir_mask_head=args.bidir_mask_head,
        ).to(device)
        aux_params = aux_module.trainable_parameters()
    elif args.mode == "iter2_vshift":
        set_seed(args.seed + 8008)
        km = Iter2KMeansLoss(
            centroids_path=args.iter2_kmeans_path,
            latent_dim=cfg.latent_dim,
            frame_size=model.frame_size,
            clean_weight=args.clean_weight,
            bidir_mask_head=args.bidir_mask_head,
        ).to(device)
        vs = VoiceShiftCosineLoss(max_offset_frames=12, frame_size=model.frame_size).to(device)
        aux_module = nn.ModuleDict({"km": km, "vs": vs})
        aux_params = km.trainable_parameters()
    elif args.mode == "mini_hubert":
        set_seed(args.seed + 9009)
        aux_module = MiniHuBERTDistillLoss(
            ckpt_path=args.mini_hubert_path,
            latent_dim=cfg.latent_dim,
        ).to(device)
        aux_params = aux_module.trainable_parameters()
    elif args.mode == "speech_rank":
        aux_module = SpeechRankLoss(
            threshold=args.rank_threshold, margin=args.rank_margin, draws=args.rank_draws
        ).to(device)
    elif args.mode == "rank_ctx_nce":
        set_seed(args.seed + 9101)
        rk = SpeechRankLoss(
            threshold=args.rank_threshold, margin=args.rank_margin, draws=args.rank_draws
        ).to(device)
        ctx = MaskedContextNCELoss(latent_dim=cfg.latent_dim).to(device)
        aux_module = nn.ModuleDict({"rank": rk, "ctx": ctx})
        aux_params = list(ctx.parameters())
    elif args.mode == "rank_ctx_mfcc":
        set_seed(args.seed + 9202)
        rk = SpeechRankLoss(
            threshold=args.rank_threshold, margin=args.rank_margin, draws=args.rank_draws
        ).to(device)
        ctx = MaskedContextMFCCLoss(
            centroids_path=args.kmeans_path,
            latent_dim=cfg.latent_dim,
            sample_rate=cfg.sample_rate,
            frame_size=model.frame_size,
        ).to(device)
        aux_module = nn.ModuleDict({"rank": rk, "ctx": ctx})
        aux_params = list(ctx.head.parameters())
    elif args.mode == "hubert_rank":
        set_seed(args.seed + 9303)
        rk = SpeechRankLoss(
            threshold=args.rank_threshold, margin=args.rank_margin, draws=args.rank_draws
        ).to(device)
        mh = MiniHuBERTDistillLoss(
            ckpt_path=args.mini_hubert_path,
            latent_dim=cfg.latent_dim,
        ).to(device)
        aux_module = nn.ModuleDict({"rank": rk, "hubert": mh})
        aux_params = mh.trainable_parameters()
    elif args.mode == "cpc50":
        set_seed(args.seed + 9404)
        aux_module = MuToHConv50CPCLoss(
            latent_dim=cfg.latent_dim, conv_dim=cfg.dimension, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "direct_cpc":
        set_seed(args.seed + 9606)
        aux_module = DirectCenteredCPCLoss(
            latent_dim=cfg.latent_dim, conv_dim=cfg.dimension, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "proto_cpc":
        set_seed(args.seed + 9707)
        aux_module = SinkhornProtoCPCLoss(
            latent_dim=cfg.latent_dim, conv_dim=cfg.dimension, num_prototypes=128, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "rank_xspk":
        aux_module = SpeechRankXSpkLoss(
            threshold=args.rank_threshold,
            margin=args.rank_margin,
            draws=args.rank_draws,
            hard_draws=64,
            hard_weight=args.rank_hard_weight,
        ).to(device)
    elif args.mode == "cpc50_rank_xspk":
        set_seed(args.seed + 9505)
        rk = SpeechRankXSpkLoss(
            threshold=args.rank_threshold,
            margin=args.rank_margin,
            draws=args.rank_draws,
            hard_draws=64,
            hard_weight=args.rank_hard_weight,
        ).to(device)
        c50 = MuToHConv50CPCLoss(
            latent_dim=cfg.latent_dim, conv_dim=cfg.dimension, temperature=args.cpc_temp
        ).to(device)
        aux_module = nn.ModuleDict({"rank": rk, "cpc50": c50})
        aux_params = list(c50.parameters())
    elif args.mode == "cpc50_rank_ema":
        set_seed(args.seed + 9555)
        rk = SpeechRankEMASelfLoss(
            threshold=args.rank_threshold,
            margin=args.rank_margin,
            draws=args.rank_draws,
            hard_draws=64,
            hard_weight=args.rank_hard_weight,
        ).to(device)
        c50 = MuToHConv50CPCLoss(
            latent_dim=cfg.latent_dim, conv_dim=cfg.dimension, temperature=args.cpc_temp
        ).to(device)
        aux_module = nn.ModuleDict({"rank": rk, "cpc50": c50})
        aux_params = list(c50.parameters())
    elif args.mode == "cpc_mfcc50":
        set_seed(args.seed + 9808)
        aux_module = CMVNMFCC50CPCLoss(
            latent_dim=cfg.latent_dim, sample_rate=cfg.sample_rate, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "cpc_riviere":
        set_seed(args.seed + 9909)
        aux_module = RiviereChannelNormCPCLoss(
            latent_dim=cfg.latent_dim, hidden_dim=128, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "proto_mfcc50":
        set_seed(args.seed + 9910)
        aux_module = SinkhornMFCC50CPCLoss(
            latent_dim=cfg.latent_dim, sample_rate=cfg.sample_rate, num_prototypes=128, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "riviere_mel":
        set_seed(args.seed + 9911)
        aux_module = RiviereMelCPCLoss(
            latent_dim=cfg.latent_dim, hidden_dim=128, sample_rate=cfg.sample_rate, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "riviere_mel_proto":
        set_seed(args.seed + 9912)
        aux_module = RiviereMelProtoCPCLoss(
            latent_dim=cfg.latent_dim, hidden_dim=128, sample_rate=cfg.sample_rate, num_prototypes=128, temperature=args.cpc_temp
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode in ("riviere_mel_v2", "riviere_mel_v2_slots", "riviere_mel_v2_dist"):
        set_seed(args.seed + 9914)
        offsets_v2 = tuple(int(x) for x in args.cpc_offsets.split(",") if x.strip())
        cpc_v2 = RiviereMelV2CPCLoss(
            latent_dim=cfg.latent_dim,
            hidden_dim=args.aux_hidden,
            sample_rate=cfg.sample_rate,
            frame_rate=cfg.frame_rate,
            offsets_50hz=offsets_v2,
            temperature=args.cpc_temp,
            neg_mode=args.cpc_neg_mode,
            n_vtlp_views=args.vtlp_views,
            alpha_min=args.vtlp_min,
            alpha_max=args.vtlp_max,
            freq_mask_max=args.freq_mask_max,
            use_noise_gamma=not args.no_noise_gamma,
            ctr_weight=args.cpc_ctr_weight,
            fut_weight=args.cpc_fut_weight,
            aug_mode=args.cpc_aug_mode,
        ).to(device)
        if args.mode == "riviere_mel_v2":
            aux_module = cpc_v2
            aux_params = list(cpc_v2.parameters())
        elif args.mode == "riviere_mel_v2_slots":
            dense_mod = DensePhaseSlotLoss(latent_dim=cfg.latent_dim).to(device)
            aux_module = nn.ModuleDict({"cpc": cpc_v2, "dense": dense_mod})
            aux_params = list(cpc_v2.parameters()) + list(dense_mod.parameters())
        else:
            dense_mod = DenseDistanceMatchLoss(top_k_sim=16).to(device)
            aux_module = nn.ModuleDict({"cpc": cpc_v2, "dense": dense_mod})
            aux_params = list(cpc_v2.parameters())
    elif args.mode == "riviere_mel_v2_addmid":
        # Match riviere_mel_v2's exact aux seed (+9914) so short_cpc initializes bit-identically to 19D/20B!
        set_seed(args.seed + 9914)
        offsets_v2 = tuple(int(x) for x in args.cpc_offsets.split(",") if x.strip())
        aux_module = AdditiveGRUMidCPCLoss(
            latent_dim=cfg.latent_dim,
            hidden_dim=args.aux_hidden,
            sample_rate=cfg.sample_rate,
            frame_rate=cfg.frame_rate,
            short_offsets_50hz=offsets_v2,
            temperature=args.cpc_temp,
            aug_mode=args.cpc_aug_mode,
            freq_mask_max=args.freq_mask_max,
            ctr_weight=args.cpc_ctr_weight,
            fut_weight=args.cpc_fut_weight,
            mid_weight=args.mid_weight,
            alpha_min=args.vtlp_min,
            alpha_max=args.vtlp_max,
            mid_ctx_type=args.mid_ctx_type,
        ).to(device)
        aux_params = list(aux_module.parameters())
    elif args.mode == "multi_timescale_cpc":
        set_seed(args.seed + 9919)
        offsets_v2 = tuple(int(x) for x in args.cpc_offsets.split(",") if x.strip())
        aux_module = MultiTimescaleMelCPCLoss(
            latent_dim=cfg.latent_dim,
            hidden_dim=args.aux_hidden,
            sample_rate=cfg.sample_rate,
            frame_rate=cfg.frame_rate,
            short_offsets_50hz=offsets_v2,
            temperature=args.cpc_temp,
            aug_mode=args.cpc_aug_mode,
            freq_mask_max=args.freq_mask_max,
        ).to(device)
        aux_params = list(aux_module.parameters())

    mel_fn = MultiScaleMelLoss(sample_rate=cfg.sample_rate).to(device)

    # Optimizers (Moshi Sec 3.3.1: AdamW betas=(0.5, 0.9), transformer wd=0.05)
    gen_groups = model.parameter_groups(lr=args.lr, transformer_wd=args.transformer_wd)
    for pg in gen_groups:
        pg["lr_mult"] = 1.0
    if aux_params:
        gen_groups.append(
            {"params": aux_params, "lr": args.lr * args.aux_lr_mult, "weight_decay": 0.0, "lr_mult": args.aux_lr_mult}
        )
    opt_g = torch.optim.AdamW(gen_groups, lr=args.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.5, 0.9), weight_decay=0.0)

    # Deterministic crop dataset (exact same order & crops across A, B, C)
    use_rank_mode = args.mode in (
        "speech_rank", "rank_ctx_nce", "rank_ctx_mfcc", "hubert_rank",
        "rank_xspk", "cpc50_rank_xspk", "cpc50_rank_ema",
    )
    split_dir = Path(args.data_dir) / "LibriSpeech" / args.train_split
    need_domain = args.cpc_aug_mode == "domain_aware"
    if args.music_ratio > 0.0 or args.env_ratio > 0.0:
        assert not use_rank_mode, "SpeechRank modes do not support music_ratio/env_ratio > 0"
        dataset = UniversalAudioCropDataset(
            speech_dir=split_dir,
            music_dir=Path(args.music_dir) / "train",
            env_dir=Path(args.env_dir) / "train",
            music_ratio=args.music_ratio,
            env_ratio=args.env_ratio,
            crop_sec=args.crop_sec,
            sample_rate=cfg.sample_rate,
            seed=args.seed,
            return_domain=need_domain,
        )
        data_desc = (
            f"mix(sp={dataset.speech_ratio:.2f},mu={args.music_ratio:.2f},env={args.env_ratio:.2f} "
            f"| sp={len(dataset.speech_files)},mu_sh={len(dataset.music_shards)},env_sh={len(dataset.env_shards)})"
        )
    else:
        dataset = DeterministicCropDataset(
            split_dir=split_dir,
            crop_sec=args.crop_sec,
            sample_rate=cfg.sample_rate,
            total_samples=args.steps * args.batch_size * args.grad_accum,
            seed=args.seed,
            return_speaker=use_rank_mode,
        )
        data_desc = f"files={len(dataset.entries)}"
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,  # Deterministic per-index RNG handles shuffling identically across runs!
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )

    print(
        f"[{run_name}] mode={args.mode} device={device} rate={cfg.frame_rate:g}Hz dim={cfg.latent_dim} ctx={cfg.context} "
        f"aug={args.cpc_aug_mode} model={count_params(model)/1e6:.2f}M "
        f"disc={count_params(disc)/1e6:.2f}M aux={sum(p.numel() for p in aux_params)/1e3:.1f}K "
        f"steps={args.steps} bs={args.batch_size}x{args.grad_accum}={args.batch_size*args.grad_accum} "
        f"crop={args.crop_sec}s {data_desc} bf16={args.bf16}",
        flush=True,
    )

    train_log_path = run_dir / "train.jsonl"
    eval_log_path = run_dir / "eval.jsonl"
    spk_scorer: SpeakerSimilarityScorer | None = None
    cached_music_clips = None
    cached_esc_clips = None
    best_across_abx = float("inf")

    def run_eval_and_save(step_num: int) -> None:
        nonlocal spk_scorer, cached_music_clips, cached_esc_clips, best_across_abx
        if args.skip_eval:
            return
        t0 = time.time()
        if spk_scorer is None:
            spk_scorer = SpeakerSimilarityScorer(device=device, cache_dir=hf_cache)
        n_audio = 3 if wb_run is not None else 0
        eval_out = evaluate_model(
            ema_model,
            data_dir=args.data_dir,
            device=device,
            max_recon_clips=args.max_recon_clips,
            spk_scorer=spk_scorer,
            hf_cache=hf_cache,
            return_audio_samples=n_audio,
        )
        if n_audio > 0:
            metrics, audio_samples = eval_out
        else:
            metrics, audio_samples = eval_out, []

        music_samples = []
        if args.eval_music:
            if cached_music_clips is None:
                cached_music_clips = load_heldout_music_clips(
                    Path(args.music_dir) / "val",
                    n_clips=500,  # loads all 442 strictly artist-disjoint held-out FMA tracks!
                    clip_sec=6.0,
                    sample_rate=cfg.sample_rate,
                    exclude_train_artists_dir=Path(args.music_dir) / "train",
                )
            music_metrics, music_samples = evaluate_music_suite(
                ema_model,
                device=device,
                music_val_dir=Path(args.music_dir) / "val",
                return_audio_samples=n_audio,
                cached_music_clips=cached_music_clips,
            )
            metrics.update(music_metrics)

        env_samples = []
        if args.eval_env:
            if cached_esc_clips is None:
                cached_esc_clips = load_heldout_esc50(
                    Path(args.env_dir) / "esc50", fold=5, sample_rate=cfg.sample_rate
                )
            env_metrics, env_samples = evaluate_env_suite(
                ema_model,
                device=device,
                esc_dir=Path(args.env_dir) / "esc50",
                n_recon_clips=400,  # all 400 ESC-50 Fold-5 clips (8/class)
                return_audio_samples=2 if wb_run is not None else 0,
                cached_esc_clips=cached_esc_clips,
            )
            metrics.update(env_metrics)

        metrics["step"] = step_num
        metrics["mode"] = args.mode
        metrics["run_name"] = run_name
        metrics["eval_sec"] = round(time.time() - t0, 1)
        with open(eval_log_path, "a") as fp:
            fp.write(json.dumps(metrics) + "\n")
        music_str = ""
        if args.eval_music:
            music_str = (
                f" | MUSIC(60/all{metrics.get('n_music_clips', 60)}) "
                f"Mel={metrics['music_mel_loss']:.3f}/{metrics.get('music_all_mel_loss', metrics['music_mel_loss']):.3f} "
                f"SNR={metrics['music_si_snr']:+.2f}/{metrics.get('music_all_si_snr', metrics['music_si_snr']):+.2f} "
                f"P2x={metrics['music_pitch_2st_cross']:.1f}% Timb={metrics['music_timbre_1st']:.1f}% "
                f"Chord(x)={metrics['music_chord_cross_inst']:.1f}%"
            )
        env_str = ""
        if args.eval_env:
            env_str = (
                f" | ENV Mel={metrics['env_mel_loss']:.3f} SNR={metrics['env_si_snr']:+.2f} "
                f"ESC50-ABX={metrics['env_class_abx']:.1f}%"
            )
        print(
            f"[{run_name}] EVAL step={step_num} | "
            f"within_ABX={metrics['within_abx']:.2f}% across_ABX={metrics['across_abx']:.2f}% "
            f"(gap={metrics['speaker_gap_abx']:.2f}%, skipped={metrics['skipped_short_pct']:.1f}%) | "
            f"STOI={metrics['stoi']:.3f} SpkSim={metrics['spk_sim']:.3f} "
            f"Mel={metrics['mel_loss']:.3f} SI-SNR={metrics['si_snr']:.2f}{music_str}{env_str} ({metrics['eval_sec']}s)",
            flush=True,
        )

        if wb_run is not None:
            import wandb

            wb_eval = {
                "eval/within_abx": metrics["within_abx"],
                "eval/across_abx": metrics["across_abx"],
                "eval/speaker_gap_abx": metrics["speaker_gap_abx"],
                "eval/stoi": metrics["stoi"],
                "eval/spk_sim": metrics["spk_sim"],
                "eval/mel_loss": metrics["mel_loss"],
                "eval/si_snr": metrics["si_snr"],
                "eval/skipped_short_pct": metrics["skipped_short_pct"],
                "eval/mean_seg_frames": metrics["mean_seg_frames"],
                "eval/time_sec": metrics["eval_sec"],
            }
            if args.eval_music:
                for mk in (
                    "music_mel_loss",
                    "music_si_snr",
                    "music_stft_sc",
                    "music_all_mel_loss",
                    "music_all_si_snr",
                    "music_all_stft_sc",
                    "music_pitch_1st_same",
                    "music_pitch_1st_cross",
                    "music_pitch_2st_same",
                    "music_pitch_2st_cross",
                    "music_pitch_5st_cross",
                    "music_timbre_1st",
                    "music_chord_same_inst",
                    "music_chord_cross_inst",
                    "music_chord_transposed",
                    "music_rhythm_period_same_kit",
                    "music_rhythm_period_cross_kit",
                    "music_rhythm_dtw_cross_kit",
                ):
                    if mk in metrics:
                        wb_eval[f"music/{mk}"] = metrics[mk]
            if args.eval_env:
                for ek in ("env_mel_loss", "env_si_snr", "env_stft_sc", "env_class_abx"):
                    if ek in metrics:
                        wb_eval[f"env/{ek}"] = metrics[ek]
            for i, s in enumerate(audio_samples):
                wb_eval[f"eval/audio_{i}_recon"] = wandb.Audio(
                    s["hat"],
                    sample_rate=s["sr"],
                    caption=f"{s['uid']} | step={step_num} STOI={s['stoi']} SpkSim={s['spk_sim']}",
                )
                if step_num <= max(args.eval_every, 2000):
                    wb_eval[f"eval/audio_{i}_ref"] = wandb.Audio(
                        s["ref"], sample_rate=s["sr"], caption=f"{s['uid']} (ground truth)"
                    )
            for i, s in enumerate(music_samples):
                wb_eval[f"music/audio_{i}_recon"] = wandb.Audio(
                    s["hat"],
                    sample_rate=s["sr"],
                    caption=f"{s['uid']} | step={step_num} Mel={s['mel']} SI-SNR={s['si_snr']:+.2f}dB",
                )
                if step_num <= max(args.eval_every, 2000):
                    wb_eval[f"music/audio_{i}_ref"] = wandb.Audio(
                        s["ref"], sample_rate=s["sr"], caption=f"{s['uid']} (ground truth)"
                    )
            for i, s in enumerate(env_samples):
                wb_eval[f"env/audio_{i}_recon"] = wandb.Audio(
                    s["hat"],
                    sample_rate=s["sr"],
                    caption=f"{s['uid']} | step={step_num} Mel={s['mel']} SI-SNR={s['si_snr']:+.2f}dB",
                )
                if step_num <= max(args.eval_every, 2000):
                    wb_eval[f"env/audio_{i}_ref"] = wandb.Audio(
                        s["ref"], sample_rate=s["sr"], caption=f"{s['uid']} (ground truth)"
                    )
            wb_run.log(wb_eval, step=step_num)

        # Save latest & best checkpoints
        payload = {
            "step": step_num,
            "model_size": args.model_size,
            "frame_rate": cfg.frame_rate,
            "downsample_kernel_size": cfg.downsample_kernel_size,
            "latent_dim": cfg.latent_dim,
            "context": cfg.context,
            "mode": args.mode,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "metrics": metrics,
            "args": vars(args),
        }
        torch.save(payload, ckpt_dir / "latest.pt")
        if metrics["across_abx"] < best_across_abx:
            best_across_abx = metrics["across_abx"]
            torch.save(payload, ckpt_dir / "best_abx.pt")

    if args.eval_at_zero:
        run_eval_and_save(0)

    extra_eval_steps = {int(s) for s in args.eval_steps.split(",") if s.strip()}
    grad_check_steps = {1, 50, 100, 250, 500, 1000, 2000, 4000, 6000, 8000, 10000, 15000, 20000}
    t_start = time.time()
    t_log = time.time()
    use_amp = args.bf16 and device.type == "cuda"
    loader_iter = iter(loader)
    g_params_all = [p for pg in opt_g.param_groups for p in pg["params"]]

    # Separate RNG & auto-calibration state for SpeechRankLoss (speech_rank_notes.md)
    rank_sampling_gen = torch.Generator(device=device).manual_seed(args.seed + 1000)
    rank_target_lambda: float | None = None
    rank_calib_ratios: list[float] = []
    need_h_conv = args.mode in (
        "rank_ctx_nce", "rank_ctx_mfcc", "cpc50", "cpc50_rank_xspk", "cpc50_rank_ema",
        "direct_cpc", "proto_cpc",
    )
    need_h_tr = args.mode in ("direct_cpc", "proto_cpc")
    need_mu_dense = args.mode in ("riviere_mel_v2_slots", "riviere_mel_v2_dist")

    for step in range(1, args.steps + 1):
        # Update cosine LR
        lr_now = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in opt_g.param_groups:
            pg["lr"] = lr_now * pg.get("lr_mult", 1.0)
        for pg in opt_d.param_groups:
            pg["lr"] = lr_now

        # Fetch grad_accum micro-batches deterministically
        micro_batches = []
        micro_speakers: list[torch.Tensor | None] = []
        micro_domains: list[torch.Tensor | None] = []
        for _ in range(args.grad_accum):
            item = next(loader_iter)
            if use_rank_mode:
                w_mb, spk_mb = item
                micro_batches.append(w_mb.to(device, non_blocking=True))
                micro_speakers.append(spk_mb.to(device, non_blocking=True))
                micro_domains.append(None)
            elif need_domain and (args.music_ratio > 0.0 or args.env_ratio > 0.0):
                w_mb, dom_mb = item
                micro_batches.append(w_mb.to(device, non_blocking=True))
                micro_speakers.append(None)
                micro_domains.append(dom_mb.to(device, non_blocking=True))
            else:
                micro_batches.append(item.to(device, non_blocking=True))
                micro_speakers.append(None)
                micro_domains.append(None)

        # Pre-mine SpeechRank triples once per micro-batch (shared by grad diagnostics & update)
        micro_triples: list[torch.Tensor | None] = [None] * args.grad_accum
        if use_rank_mode:
            rk_mod = aux_module if isinstance(aux_module, SpeechRankLoss) else aux_module["rank"]
            use_ema_mine = args.mode == "cpc50_rank_ema" and step > args.rank_ema_start
            for mb_i in range(args.grad_accum):
                if use_ema_mine and isinstance(rk_mod, SpeechRankEMASelfLoss):
                    micro_triples[mb_i] = rk_mod.mine_with_ema(
                        micro_batches[mb_i], micro_speakers[mb_i], ema_model=ema_model, generator=rank_sampling_gen
                    )
                else:
                    micro_triples[mb_i] = rk_mod.mine(
                        micro_batches[mb_i], micro_speakers[mb_i], generator=rank_sampling_gen
                    )

        # SpeechRank warmup (steps 1..rank_warmup), calibration at step rank_warmup, ramp over rank_ramp
        rank_lambda_now = 0.0
        if use_rank_mode:
            if args.rank_fixed_lambda > 0.0:
                if step == args.rank_warmup and rank_target_lambda is None:
                    rank_target_lambda = float(args.rank_fixed_lambda)
                    print(
                        f"[{run_name}] SpeechRank fixed target lambda_rank={rank_target_lambda:.3f} "
                        f"(ramping over steps {args.rank_warmup+1}..{args.rank_warmup+args.rank_ramp})",
                        flush=True,
                    )
            elif args.rank_warmup - 4 <= step <= args.rank_warmup and _count_triples(micro_triples[0]) > 0:
                # Calibrate codec / rank grad norm ratio over the last 5 warmup steps
                c_diag = measure_encoder_grad_norms(
                    model, ema_model, disc, mel_fn, rk_mod, "speech_rank",
                    micro_batches[0], args, speakers=micro_speakers[0],
                    rank_lambda_now=1.0, rank_triples=micro_triples[0],
                )
                if c_diag["gn_enc_aux"] > 1e-6:
                    rank_calib_ratios.append(c_diag["gn_enc_codec"] / c_diag["gn_enc_aux"])
                if step == args.rank_warmup:
                    if rank_calib_ratios:
                        med = sorted(rank_calib_ratios)[len(rank_calib_ratios) // 2]
                        rank_target_lambda = float(max(args.rank_min_lambda, min(50.0, args.rank_target_ratio * med)))
                    else:
                        rank_target_lambda = 5.0
                    print(
                        f"[{run_name}] SpeechRank calibrated at step {step}: "
                        f"median(codec/rank)={med if rank_calib_ratios else -1:.2f} -> "
                        f"frozen target lambda_rank={rank_target_lambda:.3f}",
                        flush=True,
                    )
            if step > args.rank_warmup and rank_target_lambda is not None:
                ramp_frac = min(1.0, (step - args.rank_warmup) / max(1, args.rank_ramp))
                rank_lambda_now = rank_target_lambda * ramp_frac

        # Linear warmup ramp for cpc50 & dense losses (supports optional delayed start)
        ramp_end = args.cpc_ramp_end if args.cpc_ramp_end > 0 else max(1, args.warmup_steps)
        if step <= args.cpc_start_step:
            ramp_mult = 0.0
        else:
            ramp_mult = min(1.0, (step - args.cpc_start_step) / max(1, ramp_end - args.cpc_start_step))
        cpc50_lambda_now = args.lambda_cpc50 * ramp_mult
        dense_lambda_now = args.lambda_dense * ramp_mult

        # Optional periodic encoder gradient norm diagnostic (on first micro-batch)
        gn_diag: dict[str, float] | None = None
        if step in grad_check_steps:
            gn_diag = measure_encoder_grad_norms(
                model, ema_model, disc, mel_fn, aux_module, args.mode, micro_batches[0], args,
                speakers=micro_speakers[0],
                rank_lambda_now=rank_lambda_now,
                rank_triples=micro_triples[0],
                domain_ids=micro_domains[0],
            )

        # ---- 1. Discriminator update (bf16 convs, detached fakes, zero extra graph) ----
        d_loss_val = 0.0
        if step % args.disc_every == 0:
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            for wav in micro_batches:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    fake_d = model(wav)["x_hat"].float()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    real_logits, _ = disc(wav)
                    fake_logits_d, _ = disc(fake_d)
                d_loss = hinge_disc_loss(real_logits, fake_logits_d) / args.grad_accum
                d_loss.backward()
                d_loss_val += float(d_loss.item())
                del fake_d, real_logits, fake_logits_d, d_loss
            torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
            opt_d.step()

        # ---- 2. Generator (+ aux module) update with gradient accumulation ----
        for p in disc.parameters():
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)

        m_total = m_codec = m_mel = m_l1 = m_adv = m_feat = m_kl = 0.0
        m_aux_raw = m_aux_w = 0.0
        aux_extra: dict[str, float] = {}
        latent_diag: dict[str, float] | None = None
        should_log = step == 1 or step % args.log_every == 0 or gn_diag is not None

        use_pre_tr = args.mode == "cpc" and args.cpc_target == "pre_tr"
        for mb_i, wav in enumerate(micro_batches):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model(
                    wav,
                    return_pre_tr=use_pre_tr,
                    return_h_conv=need_h_conv,
                    return_h_tr=need_h_tr,
                    return_mu_dense=need_mu_dense,
                )
            x_hat = out["x_hat"].float()
            mu = out["mu"].float()
            logvar = out["logvar"].float()
            l_kl = out["kl_loss"].float()

            if should_log and mb_i == 0:
                latent_diag = compute_latent_diagnostics(mu, logvar)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                _, real_fmaps = disc(wav)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                fake_logits_g, fake_fmaps = disc(x_hat)

            l_adv = hinge_gen_loss(fake_logits_g)
            l_feat = feature_matching_loss(real_fmaps, fake_fmaps)
            l_mel = mel_fn(wav, x_hat)
            l_l1 = (wav - x_hat).abs().mean()

            codec_loss = args.w_adv * l_adv + args.w_feat * l_feat + args.w_kl * l_kl
            if not args.no_recon_loss:
                codec_loss = codec_loss + args.w_mel * l_mel + args.w_l1 * l_l1

            l_aux_raw = torch.zeros((), device=device)
            l_aux_weighted = torch.zeros((), device=device)
            if args.mode == "cpc":
                assert aux_module is not None
                cpc_in = out["h_pre_tr"].float() if use_pre_tr else mu
                l_aux_raw, cpc_m = aux_module.forward_with_metrics(cpc_in)
                l_aux_weighted = args.lambda_cpc * l_aux_raw
                if mb_i == 0:
                    aux_extra = cpc_m
            elif args.mode == "wavlm":
                assert aux_module is not None
                l_aux_raw = aux_module(mu, wav)
                l_aux_weighted = args.lambda_wavlm * l_aux_raw
                if mb_i == 0:
                    aux_extra = {"wavlm_cos_sim": round(1.0 - float(l_aux_raw.item()), 4)}
            elif args.mode == "mini_hubert":
                assert aux_module is not None
                l_aux_raw = aux_module(mu, wav)
                l_aux_weighted = args.lambda_wavlm * l_aux_raw
                if mb_i == 0:
                    aux_extra = {"hubert_cos_sim": round(1.0 - float(l_aux_raw.item()), 4)}
            elif args.mode in ("speech_rank", "rank_xspk"):
                assert isinstance(aux_module, SpeechRankLoss)
                triples = micro_triples[mb_i]
                assert triples is not None
                l_aux_raw = aux_module.rank(mu, triples)
                l_aux_weighted = rank_lambda_now * l_aux_raw if rank_lambda_now > 0.0 else torch.zeros((), device=device)
                if mb_i == 0:
                    aux_extra = {
                        "rank_loss": round(float(l_aux_raw.item()), 4),
                        "rank_triples": _count_triples(triples),
                        "rank_lambda": round(rank_lambda_now, 4),
                    }
            elif args.mode == "cpc50":
                assert isinstance(aux_module, MuToHConv50CPCLoss)
                l_aux_raw, c50_m = aux_module.forward_with_metrics(mu, out["h_conv"])
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**c50_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "direct_cpc":
                assert isinstance(aux_module, DirectCenteredCPCLoss)
                l_aux_raw, dc_m = aux_module.forward_with_metrics(mu, out["h_conv"], out["h_tr"])
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**dc_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "proto_cpc":
                assert isinstance(aux_module, SinkhornProtoCPCLoss)
                l_aux_raw, pc_m = aux_module.forward_with_metrics(mu, out["h_conv"], out["h_tr"])
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**pc_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode in ("cpc50_rank_xspk", "cpc50_rank_ema"):
                assert isinstance(aux_module, nn.ModuleDict)
                triples = micro_triples[mb_i]
                assert triples is not None
                l_r = aux_module["rank"].rank(mu, triples)
                l_c50, c50_m = aux_module["cpc50"].forward_with_metrics(mu, out["h_conv"])
                l_aux_raw = l_c50
                l_aux_weighted = cpc50_lambda_now * l_c50 + (rank_lambda_now * l_r if rank_lambda_now > 0.0 else 0.0)
                if mb_i == 0:
                    aux_extra = {
                        **c50_m,
                        "cpc50_lambda": round(cpc50_lambda_now, 4),
                        "rank_loss": round(float(l_r.item()), 4),
                        "rank_triples": _count_triples(triples),
                        "rank_lambda": round(rank_lambda_now, 4),
                    }
            elif args.mode == "cpc_mfcc50":
                assert isinstance(aux_module, CMVNMFCC50CPCLoss)
                l_aux_raw, m50_m = aux_module.forward_with_metrics(mu, wav)
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**m50_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "cpc_riviere":
                assert isinstance(aux_module, RiviereChannelNormCPCLoss)
                l_aux_raw, rv_m = aux_module.forward_with_metrics(mu, wav)
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**rv_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "proto_mfcc50":
                assert isinstance(aux_module, SinkhornMFCC50CPCLoss)
                l_aux_raw, pm_m = aux_module.forward_with_metrics(mu, wav)
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**pm_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "riviere_mel":
                assert isinstance(aux_module, RiviereMelCPCLoss)
                l_aux_raw, rm_m = aux_module.forward_with_metrics(mu, wav)
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**rm_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "riviere_mel_proto":
                assert isinstance(aux_module, RiviereMelProtoCPCLoss)
                l_aux_raw, rmp_m = aux_module.forward_with_metrics(mu, wav)
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**rmp_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "riviere_mel_v2":
                assert isinstance(aux_module, RiviereMelV2CPCLoss)
                l_aux_raw, rm2_m = aux_module.forward_with_metrics(mu, wav, domain_ids=micro_domains[mb_i])
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**rm2_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "riviere_mel_v2_addmid":
                assert isinstance(aux_module, AdditiveGRUMidCPCLoss)
                l_aux_raw, am_m = aux_module.forward_with_metrics(mu, wav, domain_ids=micro_domains[mb_i])
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**am_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode == "multi_timescale_cpc":
                assert isinstance(aux_module, MultiTimescaleMelCPCLoss)
                l_aux_raw, ms_m = aux_module.forward_with_metrics(mu, wav)
                l_aux_weighted = cpc50_lambda_now * l_aux_raw
                if mb_i == 0:
                    aux_extra = {**ms_m, "cpc50_lambda": round(cpc50_lambda_now, 4)}
            elif args.mode in ("riviere_mel_v2_slots", "riviere_mel_v2_dist"):
                assert isinstance(aux_module, nn.ModuleDict)
                l_cpc_v2, rm2_m = aux_module["cpc"].forward_with_metrics(mu, wav)
                l_dn, dn_m = aux_module["dense"].forward_with_metrics(mu, out["mu_dense"])
                l_aux_raw = l_cpc_v2
                l_aux_weighted = cpc50_lambda_now * l_cpc_v2 + dense_lambda_now * l_dn
                if mb_i == 0:
                    aux_extra = {
                        **rm2_m,
                        **dn_m,
                        "cpc50_lambda": round(cpc50_lambda_now, 4),
                        "dense_lambda": round(dense_lambda_now, 4),
                    }
            elif args.mode == "rank_ctx_nce":
                assert isinstance(aux_module, nn.ModuleDict)
                triples = micro_triples[mb_i]
                assert triples is not None
                l_r = aux_module["rank"].rank(mu, triples)
                l_c, c_m = aux_module["ctx"].forward_with_metrics(mu, out["h_conv"], model, use_amp=use_amp)
                l_aux_raw = l_c
                l_aux_weighted = args.lambda_ctx * l_c + (rank_lambda_now * l_r if rank_lambda_now > 0.0 else 0.0)
                if mb_i == 0:
                    aux_extra = {
                        **c_m,
                        "rank_loss": round(float(l_r.item()), 4),
                        "rank_triples": int(len(triples)),
                        "rank_lambda": round(rank_lambda_now, 4),
                    }
            elif args.mode == "rank_ctx_mfcc":
                assert isinstance(aux_module, nn.ModuleDict)
                triples = micro_triples[mb_i]
                assert triples is not None
                l_r = aux_module["rank"].rank(mu, triples)
                l_c, c_m = aux_module["ctx"].forward_with_metrics(mu, out["h_conv"], wav, model, use_amp=use_amp)
                l_aux_raw = l_c
                l_aux_weighted = args.lambda_ctx * l_c + (rank_lambda_now * l_r if rank_lambda_now > 0.0 else 0.0)
                if mb_i == 0:
                    aux_extra = {
                        **c_m,
                        "rank_loss": round(float(l_r.item()), 4),
                        "rank_triples": int(len(triples)),
                        "rank_lambda": round(rank_lambda_now, 4),
                    }
            elif args.mode == "hubert_rank":
                assert isinstance(aux_module, nn.ModuleDict)
                triples = micro_triples[mb_i]
                assert triples is not None
                l_r = aux_module["rank"].rank(mu, triples)
                l_h = aux_module["hubert"](mu, wav)
                l_aux_raw = l_h
                l_aux_weighted = args.lambda_wavlm * l_h + (rank_lambda_now * l_r if rank_lambda_now > 0.0 else 0.0)
                if mb_i == 0:
                    aux_extra = {
                        "hubert_cos_sim": round(1.0 - float(l_h.item()), 4),
                        "rank_loss": round(float(l_r.item()), 4),
                        "rank_triples": int(len(triples)),
                        "rank_lambda": round(rank_lambda_now, 4),
                    }
            elif args.mode == "vshift":
                assert aux_module is not None
                l_aux_raw, v_m = aux_module.forward_with_metrics(mu, wav, ema_model, use_amp=use_amp)
                l_aux_weighted = args.lambda_vshift * l_aux_raw
                if mb_i == 0:
                    aux_extra = v_m
            elif args.mode == "demean":
                l_aux_raw = mu.mean(dim=1).pow(2).mean()
                l_aux_weighted = args.lambda_demean * l_aux_raw
                if mb_i == 0:
                    aux_extra = {"demean_sq": round(float(l_aux_raw.item()), 4)}
            elif args.mode == "vshift_demean":
                assert aux_module is not None
                l_vs, v_m = aux_module.forward_with_metrics(mu, wav, ema_model, use_amp=use_amp)
                l_dm = mu.mean(dim=1).pow(2).mean()
                l_aux_raw = l_vs
                l_aux_weighted = args.lambda_vshift * l_vs + args.lambda_demean * l_dm
                if mb_i == 0:
                    aux_extra = {**v_m, "demean_sq": round(float(l_dm.item()), 4)}
            elif args.mode == "masked":
                assert aux_module is not None
                l_aux_raw, m_m = aux_module.forward_with_metrics(wav, model, ema_model, use_amp=use_amp)
                l_aux_weighted = args.lambda_mask * l_aux_raw
                if mb_i == 0:
                    aux_extra = m_m
            elif args.mode == "vshift_cos":
                assert aux_module is not None
                l_vs, v_m = aux_module.forward_with_metrics(mu, wav, ema_model, use_amp=use_amp)
                l_dm = mu.mean(dim=1).pow(2).mean()
                l_aux_raw = l_vs
                l_aux_weighted = args.lambda_vshift_cos * l_vs + args.lambda_demean * l_dm
                if mb_i == 0:
                    aux_extra = {**v_m, "demean_sq": round(float(l_dm.item()), 4)}
            elif args.mode == "best_rq":
                assert aux_module is not None
                l_aux_raw, b_m = aux_module.forward_with_metrics(mu, wav, model, use_amp=use_amp)
                l_aux_weighted = args.lambda_cluster * l_aux_raw
                if mb_i == 0:
                    aux_extra = b_m
            elif args.mode == "cmvn_kmeans":
                assert aux_module is not None
                l_aux_raw, k_m = aux_module.forward_with_metrics(mu, wav, model, use_amp=use_amp)
                l_aux_weighted = args.lambda_cluster * l_aux_raw
                if mb_i == 0:
                    aux_extra = k_m
            elif args.mode == "kmeans_vshift":
                assert isinstance(aux_module, nn.ModuleDict)
                l_km, k_m = aux_module["km"].forward_with_metrics(mu, wav, model, use_amp=use_amp)
                l_vs, v_m = aux_module["vs"].forward_with_metrics(mu, wav, ema_model, use_amp=use_amp)
                l_dm = mu.mean(dim=1).pow(2).mean()
                l_aux_raw = l_km
                l_aux_weighted = (
                    args.lambda_cluster * l_km
                    + args.lambda_vshift_cos * l_vs
                    + args.lambda_demean * l_dm
                )
                if mb_i == 0:
                    aux_extra = {**k_m, **v_m, "demean_sq": round(float(l_dm.item()), 4)}
            elif args.mode == "iter2_kmeans":
                assert aux_module is not None
                l_aux_raw, k_m = aux_module.forward_with_metrics(mu, wav, model, use_amp=use_amp)
                l_aux_weighted = args.lambda_cluster * l_aux_raw
                if mb_i == 0:
                    aux_extra = k_m
            elif args.mode == "iter2_demean":
                assert aux_module is not None
                l_km, k_m = aux_module.forward_with_metrics(mu, wav, model, use_amp=use_amp)
                l_dm = mu.mean(dim=1).pow(2).mean()
                l_aux_raw = l_km
                l_aux_weighted = args.lambda_cluster * l_km + args.lambda_demean * l_dm
                if mb_i == 0:
                    aux_extra = {**k_m, "demean_sq": round(float(l_dm.item()), 4)}
            elif args.mode == "iter2_vshift":
                assert isinstance(aux_module, nn.ModuleDict)
                l_km, k_m = aux_module["km"].forward_with_metrics(mu, wav, model, use_amp=use_amp)
                l_vs, v_m = aux_module["vs"].forward_with_metrics(mu, wav, ema_model, use_amp=use_amp)
                l_dm = mu.mean(dim=1).pow(2).mean()
                l_aux_raw = l_km
                l_aux_weighted = (
                    args.lambda_cluster * l_km
                    + args.lambda_vshift_cos * l_vs
                    + args.lambda_demean * l_dm
                )
                if mb_i == 0:
                    aux_extra = {**k_m, **v_m, "demean_sq": round(float(l_dm.item()), 4)}

            total_g_loss = (codec_loss + l_aux_weighted) / args.grad_accum
            total_g_loss.backward()

            inv_ga = 1.0 / args.grad_accum
            m_total += float(total_g_loss.item())
            m_codec += float(codec_loss.item()) * inv_ga
            m_mel += float(l_mel.item()) * inv_ga
            m_l1 += float(l_l1.item()) * inv_ga
            m_adv += float(l_adv.item()) * inv_ga
            m_feat += float(l_feat.item()) * inv_ga
            m_kl += float(l_kl.item()) * inv_ga
            m_aux_raw += float(l_aux_raw.item()) * inv_ga
            m_aux_w += float(l_aux_weighted.item()) * inv_ga
            del out, x_hat, mu, logvar, real_fmaps, fake_logits_g, fake_fmaps, total_g_loss

        g_grad_norm = float(torch.nn.utils.clip_grad_norm_(g_params_all, args.grad_clip).item())
        opt_g.step()

        update_ema(ema_model, model, decay=args.ema_decay)

        # ---- 3. Logging ----
        if should_log:
            dt = time.time() - t_log
            steps_since = args.log_every if step > 1 and step % args.log_every == 0 else 1
            ms_per_step = 1000.0 * dt / max(steps_since, 1)
            if step % args.log_every == 0:
                t_log = time.time()

            vram_gb = (
                torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            )
            rec = {
                "step": step,
                "lr": round(lr_now, 6),
                "g_total": round(m_total, 4),
                "codec": round(m_codec, 4),
                "mel": round(m_mel, 4),
                "l1": round(m_l1, 4),
                "adv": round(m_adv, 4),
                "feat": round(m_feat, 4),
                "kl": round(m_kl, 4),
                "d_loss": round(d_loss_val, 4),
                "aux_raw": round(m_aux_raw, 4),
                "aux_w": round(m_aux_w, 4),
                "g_grad_norm": round(g_grad_norm, 4),
                "ms_step": round(ms_per_step, 1),
                "vram_gb": round(vram_gb, 2),
                "elapsed_s": round(time.time() - t_start, 1),
            }
            if latent_diag:
                rec.update(latent_diag)
            if aux_extra:
                rec.update(aux_extra)
            if gn_diag is not None:
                rec.update(gn_diag)
            with open(train_log_path, "a") as fp:
                fp.write(json.dumps(rec) + "\n")

            if wb_run is not None:
                wb_log = {
                    "train/g_total": m_total,
                    "train/codec_loss": m_codec,
                    "train/mel_loss": m_mel,
                    "train/l1_loss": m_l1,
                    "train/adv_loss": m_adv,
                    "train/feat_loss": m_feat,
                    "train/kl_loss": m_kl,
                    "train/d_loss": d_loss_val,
                    "train/lr": lr_now,
                    "train/g_grad_norm": g_grad_norm,
                    "aux/loss_raw": m_aux_raw,
                    "aux/loss_weighted": m_aux_w,
                    "sys/vram_gb": vram_gb,
                    "sys/ms_per_step": ms_per_step,
                }
                if latent_diag:
                    for k, v in latent_diag.items():
                        wb_log[f"latent/{k}"] = v
                if aux_extra:
                    for k, v in aux_extra.items():
                        wb_log[f"aux/{k}"] = v
                if gn_diag is not None:
                    wb_log["grad/enc_codec_norm"] = gn_diag["gn_enc_codec"]
                    wb_log["grad/enc_aux_norm"] = gn_diag["gn_enc_aux"]
                    wb_log["grad/enc_aux_to_codec_ratio"] = gn_diag["gn_enc_ratio"]
                    wb_log["grad/enc_cos_sim"] = gn_diag["gn_enc_cos"]
                wb_run.log(wb_log, step=step)

            gn_str = (
                f" | gn(codec={gn_diag['gn_enc_codec']:.2f}, aux={gn_diag['gn_enc_aux']:.2f}, "
                f"ratio={gn_diag['gn_enc_ratio']:.2f}, cos={gn_diag['gn_enc_cos']:+.2f})"
                if gn_diag
                else ""
            )
            lat_str = (
                f" rank={latent_diag['effective_rank']:.1f} act={latent_diag['active_dims']}/32"
                if latent_diag
                else ""
            )
            print(
                f"[{run_name}] step={step:5d}/{args.steps} "
                f"codec={rec['codec']:.3f} (mel={rec['mel']:.3f} adv={rec['adv']:.2f} "
                f"feat={rec['feat']:.2f} kl={rec['kl']:.3f}) d={rec['d_loss']:.2f} "
                f"aux={rec['aux_raw']:.3f}({rec['aux_w']:.3f}){lat_str} "
                f"vram={vram_gb:.1f}G {ms_per_step:.0f}ms/st{gn_str}",
                flush=True,
            )

        # ---- 5. Periodic evaluation ----
        if (args.eval_every > 0 and step % args.eval_every == 0) or (step in extra_eval_steps):
            run_eval_and_save(step)

    # Final eval & save if not just evaluated
    if not ((args.eval_every > 0 and args.steps % args.eval_every == 0) or (args.steps in extra_eval_steps)):
        run_eval_and_save(args.steps)
    if wb_run is not None:
        wb_run.finish()
    print(f"[{run_name}] DONE in {(time.time() - t_start)/60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
