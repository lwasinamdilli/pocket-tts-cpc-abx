"""Multi-GPU DDP training script for scaled Option A pure neural CPC Pocket TTS.

Trains plain unmodified Pocket TTS (`20.58M` causal 32-D 12.5 Hz continuous VAE)
with VTLP-invariant pure neural CPC (`RiviereMelV2CPCLoss`) across 2+ GPUs via
`torchrun --nproc_per_node=2 train_ddp.py ...`, streaming ~45,500+ hours of English
speech (MLS-Eng 44k hrs + LibriSpeech 960h + native 24 kHz LibriTTS-R 585h) through
a bounded ~3.8 GB rolling Parquet ring buffer in `/dev/shm`.

Key DDP + GAN safeguards:
  - Discriminator step calls `ddp_disc(...)`; Generator step calls unwrapped `disc(...)`
    with `requires_grad=False` to avoid DDP reducer hook conflicts.
  - `ddp_aux(mu, wav)` returns only the scalar loss tensor (`last_metrics` cached on module).
  - Rank 0 exclusively manages the rolling shard prefetcher, EMA updates, W&B logging,
    dev-clean ABX/STOI/SpkSim evaluation, and atomic checkpointing (`latest.pt` + `best_abx.pt`).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from data import DEFAULT_DATA_DIR
from eval_abx import SpeakerSimilarityScorer, evaluate_model
from eval_universal import evaluate_env_suite, evaluate_music_suite
from losses import (
    AdditiveGRUMidCPCLoss,
    MultiScaleMelLoss,
    MultiScaleSTFTDiscriminator,
    RiviereMelV2CPCLoss,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
)
from mimi_vae import MimiVAEConfig, PocketMimiVAE, count_params
from music_data import DEFAULT_ENV_DIR, DEFAULT_MUSIC_DIR, load_heldout_esc50, load_heldout_music_clips
from stream_data import (
    RollingParquetCropDataset,
    ShardPoolPrefetcher,
    UniversalRollingParquetCropDataset,
    UniversalShardPoolPrefetcher,
)
from train import compute_latent_diagnostics, cosine_lr, set_seed, update_ema


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scaled DDP training of Pocket TTS + Option A Pure Neural CPC.")
    p.add_argument("--run-name", type=str, default="exp15_scale_optA_cpc")
    p.add_argument("--out-dir", type=str, default="/dev/shm/abx_runs/exp15_scale_optA_cpc")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--pool-dir", type=str, default="/dev/shm/abx_stream_pool")
    p.add_argument("--pool-size", type=int, default=8, help="Max concurrent Parquet shards in /dev/shm (~480MB each)")
    p.add_argument("--pool-refresh-sec", type=float, default=70.0, help="Seconds between rolling shard swaps")
    p.add_argument("--pool-warmup", type=int, default=3, help="Initial shards downloaded before step 1")
    p.add_argument("--init-checkpoint", type=str, default="/dev/shm/abx_runs/exp1_librispeech100/init_codec_s42.pt")
    p.add_argument("--resume", type=str, default=None, help="Path to latest.pt to resume training")

    # Model & batching
    p.add_argument("--model-size", type=str, default="pocket", choices=["pocket", "calm"])
    p.add_argument("--frame-rate", type=float, default=12.5, help="Codec output frame rate in Hz (12.5, 25.0, or 50.0)")
    p.add_argument(
        "--downsample-kernel",
        type=int,
        default=None,
        help="Explicit encoder downsample kernel size (default None -> 2*stride, e.g. 16 at 25Hz, 32 at 12.5Hz)",
    )
    p.add_argument("--latent-dim", type=int, default=32, help="Continuous VAE latent dimension (32 or 64)")
    p.add_argument("--context", type=int, default=250, help="Causal Transformer attention context in latent frames")
    p.add_argument("--speaker-branch", action="store_true")
    p.add_argument("--music-ratio", type=float, default=0.0, help="Share of FMA-large music crops (e.g. 0.5 for universal DDP)")
    p.add_argument("--speech-pool-size", type=int, default=4, help="Speech ring-buffer slots when music-ratio > 0")
    p.add_argument("--music-pool-size", type=int, default=4, help="Music FMA-large ring-buffer slots when music-ratio > 0")
    p.add_argument("--music-dir", type=str, default=DEFAULT_MUSIC_DIR)
    p.add_argument("--env-dir", type=str, default=DEFAULT_ENV_DIR)
    p.add_argument("--eval-music", action="store_true", help="Run full 442-clip artist-disjoint FMA music + Pitch/Timbre/Chord/Rhythm eval")
    p.add_argument("--eval-env", action="store_true", help="Run full 400-clip ESC-50 Fold-5 environmental eval")
    p.add_argument("--crop-sec", type=float, default=4.0)
    p.add_argument("--batch-size", type=int, default=32, help="Per-GPU micro-batch size")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--num-workers", type=int, default=6, help="DataLoader workers per GPU")
    p.add_argument("--reservoir-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)

    # Optimization
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--transformer-wd", type=float, default=5e-2)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", action="store_false", dest="bf16")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on model and disc")

    # Codec losses
    p.add_argument("--w-mel", type=float, default=2.0)
    p.add_argument("--w-l1", type=float, default=0.1)
    p.add_argument("--w-adv", type=float, default=4.0)
    p.add_argument("--w-feat", type=float, default=4.0)
    p.add_argument("--w-kl", type=float, default=0.01)

    # Option A VTLP / Domain-Aware Pure Neural CPC (+ optional Exp 21C Additive Mid-CPC)
    p.add_argument("--aux-mode", type=str, default="riviere_mel_v2", choices=["riviere_mel_v2", "riviere_mel_v2_addmid"])
    p.add_argument("--cpc-aug-mode", type=str, default="vtlp", choices=["vtlp", "pitch_safe", "domain_aware"])
    p.add_argument("--mid-weight", type=float, default=0.25)
    p.add_argument("--mid-ctx-type", type=str, default="mlp", choices=["gru", "mlp"])
    p.add_argument("--lambda-cpc50", type=float, default=1.5)
    p.add_argument("--cpc-start-step", type=int, default=200, help="Delay CPC ramp until VAE mu scale warms up")
    p.add_argument("--cpc-ramp-end", type=int, default=1000)
    p.add_argument("--aux-hidden", type=int, default=256)
    p.add_argument("--aux-lr-mult", type=float, default=2.0)
    p.add_argument("--cpc-temp", type=float, default=0.1)
    p.add_argument("--cpc-offsets", type=str, default="2,3,4,5")
    p.add_argument("--vtlp-min", type=float, default=0.85)
    p.add_argument("--vtlp-max", type=float, default=1.18)
    p.add_argument("--freq-mask-max", type=int, default=6)
    p.add_argument("--use-noise-gamma", action="store_true", help="Add broadband noise & gamma perturbation")
    p.add_argument("--cpc-neg-mode", type=str, default="same", choices=["same", "mixed"])
    p.add_argument("--vtlp-views", type=int, default=1, choices=[1, 2])
    p.add_argument("--cpc-ctr-weight", type=float, default=0.30)
    p.add_argument("--cpc-fut-weight", type=float, default=0.70)

    # Logging & evaluation
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--eval-steps", type=str, default="1000,2000,4000,6000,8000")
    p.add_argument("--save-milestones", type=str, default="25000,50000,75000,100000")
    p.add_argument("--max-recon-clips", type=int, default=200)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--hf-cache", type=str, default=None)
    p.add_argument("--wandb-project", type=str, default="pocket-tts-cpc-abx")
    p.add_argument("--wandb-group", type=str, default="exp15_scale_optA_cpc")
    p.add_argument("--wandb-dir", type=str, default=None)
    return p.parse_args()


def measure_grad_alignment_rank0(
    model: PocketMimiVAE,
    disc: MultiScaleSTFTDiscriminator,
    mel_fn: MultiScaleMelLoss,
    aux_mod: nn.Module,
    wav_sub: torch.Tensor,
    cpc_lambda_now: float,
    args: argparse.Namespace,
    dom_sub: torch.Tensor | None = None,
) -> dict[str, float]:
    """Non-destructive encoder grad norm & cosine alignment probe on unwrapped Rank-0 modules."""
    enc_params = model.encoder_parameters()
    model.zero_grad(set_to_none=True)
    aux_mod.zero_grad(set_to_none=True)
    use_amp = args.bf16 and wav_sub.is_cuda

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        out = model(wav_sub)
    x_hat = out["x_hat"].float()
    mu = out["mu"].float()
    l_kl = out["kl_loss"].float()

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        _, real_fmaps = disc(wav_sub)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        fake_logits, fake_fmaps = disc(x_hat)

    l_adv = hinge_gen_loss(fake_logits)
    l_feat = feature_matching_loss(real_fmaps, fake_fmaps)
    l_mel = mel_fn(wav_sub, x_hat)
    l_l1 = (wav_sub - x_hat).abs().mean()
    codec_loss = (
        args.w_adv * l_adv + args.w_feat * l_feat + args.w_kl * l_kl + args.w_mel * l_mel + args.w_l1 * l_l1
    )

    grads_codec = torch.autograd.grad(codec_loss, enc_params, retain_graph=True, allow_unused=True)
    gn_codec = math.sqrt(sum(g.detach().float().pow(2).sum().item() for g in grads_codec if g is not None))

    aux_loss = max(cpc_lambda_now, 1e-4) * aux_mod(mu, wav_sub, dom_sub)
    grads_aux = torch.autograd.grad(aux_loss, enc_params, retain_graph=False, allow_unused=True)
    gn_aux = math.sqrt(sum(g.detach().float().pow(2).sum().item() for g in grads_aux if g is not None))

    dot = sum(
        (gc.detach().float() * ga.detach().float()).sum().item()
        for gc, ga in zip(grads_codec, grads_aux)
        if gc is not None and ga is not None
    )
    cos = dot / max(gn_codec * gn_aux, 1e-12)
    model.zero_grad(set_to_none=True)
    aux_mod.zero_grad(set_to_none=True)
    return {
        "gn_enc_codec": round(gn_codec, 5),
        "gn_enc_aux": round(gn_aux, 5),
        "gn_enc_ratio": round(gn_aux / max(gn_codec, 1e-12), 4),
        "gn_enc_cos": round(cos, 4),
    }


def main() -> None:
    args = parse_args()

    # Distributed setup (works both under torchrun and single-process debug)
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=45), device_id=device)
    else:
        rank, local_rank, world_size = 0, 0, 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    is_main = rank == 0

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    run_dir = Path(args.out_dir)
    ckpt_dir = run_dir / "checkpoints"
    hf_cache = args.hf_cache or str(Path(args.data_dir) / "hf_cache")
    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        Path(args.pool_dir).mkdir(parents=True, exist_ok=True)

    # Start rolling multi-dataset Parquet shard prefetcher on Rank 0 BEFORE spawning workers
    use_universal = args.music_ratio > 0.0
    prefetcher: ShardPoolPrefetcher | UniversalShardPoolPrefetcher | None = None
    if is_main:
        if use_universal:
            prefetcher = UniversalShardPoolPrefetcher(
                pool_dir=args.pool_dir,
                speech_pool_size=args.speech_pool_size,
                music_pool_size=args.music_pool_size,
                refresh_sec=args.pool_refresh_sec,
                seed=args.seed,
            )
            prefetcher.warmup(min_speech=min(2, args.speech_pool_size), min_music=min(2, args.music_pool_size))
        else:
            prefetcher = ShardPoolPrefetcher(
                pool_dir=args.pool_dir,
                pool_size=args.pool_size,
                refresh_sec=args.pool_refresh_sec,
                seed=args.seed,
            )
            prefetcher.warmup(min_ready=args.pool_warmup)
        prefetcher.start()
    if ddp:
        dist.barrier()

    # W&B init (Rank 0 only)
    wb_run = None
    if is_main and args.wandb_project:
        import wandb

        wb_dir = args.wandb_dir or str(run_dir / "wandb")
        Path(wb_dir).mkdir(parents=True, exist_ok=True)
        ds_label = (
            f"{100*(1-args.music_ratio):.0f}% Speech (MLS+LS960+LibriTTS-R) + {100*args.music_ratio:.0f}% FMA-Large (875h, val-disjoint)"
            if use_universal
            else "45% MLS-Eng (44kh) + 35% LibriSpeech-960h + 20% LibriTTS-R (24kHz)"
        )
        cfg_dict = {
            **vars(args),
            "world_size": world_size,
            "global_batch_size": args.batch_size * args.grad_accum * world_size,
            "datasets": ds_label,
        }
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.run_name,
            dir=wb_dir,
            config=cfg_dict,
            tags=[
                "ddp",
                "universal" if use_universal else "speech_only",
                args.aux_mode,
                args.cpc_aug_mode,
                args.mid_ctx_type if args.aux_mode == "riviere_mel_v2_addmid" else "short_only",
                "scaled",
                args.model_size,
                f"{args.frame_rate:g}hz",
                f"{args.latent_dim}d",
                f"K{args.downsample_kernel or int(round(2 * (200.0 / args.frame_rate)))}",
            ],
        )
        print(f"[{args.run_name}] W&B run initialized: {wb_run.url}", flush=True)

    # Build identical seeded model / discriminator / CPC module across all ranks
    set_seed(args.seed)
    cfg = (
        MimiVAEConfig.pocket(
            use_speaker_branch=args.speaker_branch,
            frame_rate=args.frame_rate,
            downsample_kernel_size=args.downsample_kernel,
            latent_dim=args.latent_dim,
            context=args.context,
        )
        if args.model_size == "pocket"
        else MimiVAEConfig.calm_speech(
            use_speaker_branch=args.speaker_branch,
            frame_rate=args.frame_rate,
            downsample_kernel_size=args.downsample_kernel,
            latent_dim=args.latent_dim,
            context=args.context,
        )
    )
    model = PocketMimiVAE(cfg).to(device)
    disc = MultiScaleSTFTDiscriminator().to(device)

    offsets = tuple(int(x) for x in args.cpc_offsets.split(",") if x.strip())
    set_seed(args.seed + 9914)
    if args.aux_mode == "riviere_mel_v2_addmid":
        aux_mod: nn.Module = AdditiveGRUMidCPCLoss(
            latent_dim=cfg.latent_dim,
            hidden_dim=args.aux_hidden,
            sample_rate=cfg.sample_rate,
            frame_rate=cfg.frame_rate,
            short_offsets_50hz=offsets,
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
    else:
        aux_mod = RiviereMelV2CPCLoss(
            latent_dim=cfg.latent_dim,
            hidden_dim=args.aux_hidden,
            sample_rate=cfg.sample_rate,
            frame_rate=cfg.frame_rate,
            offsets_50hz=offsets,
            temperature=args.cpc_temp,
            neg_mode=args.cpc_neg_mode,
            n_vtlp_views=args.vtlp_views,
            alpha_min=args.vtlp_min,
            alpha_max=args.vtlp_max,
            freq_mask_max=args.freq_mask_max,
            use_noise_gamma=args.use_noise_gamma,
            ctr_weight=args.cpc_ctr_weight,
            fut_weight=args.cpc_fut_weight,
            aug_mode=args.cpc_aug_mode,
        ).to(device)
    mel_fn = MultiScaleMelLoss(sample_rate=cfg.sample_rate).to(device)

    start_step = 0
    best_across_abx = float("inf")
    resume_state = None
    if args.resume and Path(args.resume).exists():
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_state["model"])
        disc.load_state_dict(resume_state["disc"])
        aux_mod.load_state_dict(resume_state["aux_module"])
        start_step = int(resume_state["step"])
        best_across_abx = float(resume_state.get("best_across_abx", float("inf")))
        if is_main:
            print(f"[{args.run_name}] Resumed from {args.resume} at step {start_step}", flush=True)
    elif args.init_checkpoint and Path(args.init_checkpoint).exists():
        init_ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
        cur_sd = model.state_dict()
        matched_sd = {}
        skipped_keys = []
        for k, v in init_ckpt["model"].items():
            if k in cur_sd and cur_sd[k].shape == v.shape:
                matched_sd[k] = v
            else:
                skipped_keys.append(k)
        model.load_state_dict(matched_sd, strict=False)
        disc.load_state_dict(init_ckpt["disc"])
        if is_main:
            print(
                f"[{args.run_name}] Loaded shared init from {args.init_checkpoint} "
                f"(matched={len(matched_sd)}/{len(cur_sd)} tensors, skipped={skipped_keys})",
                flush=True,
            )

    ema_model = copy.deepcopy(model).eval() if is_main else None
    if ema_model is not None:
        if resume_state is not None and "ema_model" in resume_state:
            ema_model.load_state_dict(resume_state["ema_model"])
        for p in ema_model.parameters():
            p.requires_grad_(False)

    # Optional torch.compile BEFORE DDP wrap
    model_exec: nn.Module = model
    disc_exec: nn.Module = disc
    if args.compile:
        if is_main:
            print(f"[{args.run_name}] Enabling torch.compile(mode='default') ...", flush=True)
        model_exec = torch.compile(model, mode="default")
        disc_exec = torch.compile(disc, mode="default")

    if ddp:
        ddp_model: nn.Module = DDP(model_exec, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        ddp_disc: nn.Module = DDP(disc_exec, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        ddp_aux: nn.Module = DDP(aux_mod, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    else:
        ddp_model, ddp_disc, ddp_aux = model_exec, disc_exec, aux_mod

    # Optimizers (identical AdamW betas=(0.5, 0.9), transformer wd=0.05)
    gen_groups = model.parameter_groups(lr=args.lr, transformer_wd=args.transformer_wd)
    for pg in gen_groups:
        pg["lr_mult"] = 1.0
    gen_groups.append(
        {"params": list(aux_mod.parameters()), "lr": args.lr * args.aux_lr_mult, "weight_decay": 0.0, "lr_mult": args.aux_lr_mult}
    )
    opt_g = torch.optim.AdamW(gen_groups, lr=args.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr, betas=(0.5, 0.9), weight_decay=0.0)
    if resume_state is not None:
        opt_g.load_state_dict(resume_state["opt_g"])
        opt_d.load_state_dict(resume_state["opt_d"])

    # Streaming rolling Parquet DataLoader (distinct RNG stream per rank & worker)
    if use_universal:
        dataset: torch.utils.data.IterableDataset = UniversalRollingParquetCropDataset(
            pool_dir=args.pool_dir,
            music_ratio=args.music_ratio,
            fallback_speech_dir=Path(args.data_dir) / "LibriSpeech" / "train-clean-100",
            val_exclude_meta_path=Path(args.music_dir) / "val_exclude_meta.json",
            crop_sec=args.crop_sec,
            sample_rate=cfg.sample_rate,
            reservoir_size=max(128, args.reservoir_size // 2),
            seed=args.seed,
            rank=rank,
        )
    else:
        dataset = RollingParquetCropDataset(
            pool_dir=args.pool_dir,
            fallback_dir=Path(args.data_dir) / "LibriSpeech" / "train-clean-100",
            crop_sec=args.crop_sec,
            sample_rate=cfg.sample_rate,
            reservoir_size=args.reservoir_size,
            seed=args.seed,
            rank=rank,
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    loader_iter = iter(loader)

    global_bs = args.batch_size * args.grad_accum * world_size
    ds_k_eff = model.downsample.conv.kernel_size[0] if getattr(model, "downsample", None) is not None else 1
    sc_ref = aux_mod.short_cpc if isinstance(aux_mod, AdditiveGRUMidCPCLoss) else aux_mod
    if is_main:
        print(
            f"[{args.run_name}] DDP world={world_size} rate={cfg.frame_rate:g}Hz(K={ds_k_eff},S={model.downsample_stride}) "
            f"dim={cfg.latent_dim} ctx={cfg.context} mode={args.aux_mode}({args.mid_ctx_type},w={args.mid_weight}) aug={args.cpc_aug_mode} "
            f"music_ratio={args.music_ratio:.2f} model={count_params(model)/1e6:.2f}M disc={count_params(disc)/1e6:.2f}M "
            f"aux={count_params(aux_mod)/1e3:.1f}K(gk={sc_ref.g_mel_kernel},ctr_ex={sc_ref.ctr_exclude_radius}) "
            f"steps={args.steps} bs={args.batch_size}x{args.grad_accum}x{world_size}={global_bs} "
            f"offsets={offsets} vtlp=[{args.vtlp_min},{args.vtlp_max}] lam={args.lambda_cpc50} "
            f"compile={args.compile} bf16={args.bf16}",
            flush=True,
        )

    train_log_path = run_dir / "train.jsonl"
    eval_log_path = run_dir / "eval.jsonl"
    spk_scorer: SpeakerSimilarityScorer | None = None
    cached_music_clips = None
    cached_esc_clips = None
    extra_eval_steps = {int(s) for s in args.eval_steps.split(",") if s.strip()}
    milestone_steps = {int(s) for s in args.save_milestones.split(",") if s.strip()}
    grad_check_steps = {500, 1000, 2000, 5000, 10000, 20000, 40000, 60000, 80000, 100000}

    def save_checkpoint(step_num: int, metrics: dict | None = None, is_best: bool = False) -> None:
        assert is_main and ema_model is not None
        meta_common = {
            "step": step_num,
            "model_size": args.model_size,
            "frame_rate": cfg.frame_rate,
            "downsample_kernel_size": ds_k_eff,
            "latent_dim": cfg.latent_dim,
            "context": cfg.context,
            "mode": f"{args.aux_mode}_ddp",
            "metrics": metrics,
            "args": vars(args),
        }
        payload = {
            **meta_common,
            "model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "disc": disc.state_dict(),
            "aux_module": aux_mod.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "best_across_abx": best_across_abx,
        }
        tmp = ckpt_dir / "latest.pt.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, ckpt_dir / "latest.pt")
        if is_best:
            slim = {**meta_common, "model": model.state_dict(), "ema_model": ema_model.state_dict()}
            tmp_b = ckpt_dir / "best_abx.pt.tmp"
            torch.save(slim, tmp_b)
            os.replace(tmp_b, ckpt_dir / "best_abx.pt")
        if step_num in milestone_steps:
            slim = {**meta_common, "ema_model": ema_model.state_dict()}
            torch.save(slim, ckpt_dir / f"ema_step_{step_num}.pt")

    def run_eval_rank0(step_num: int) -> None:
        nonlocal spk_scorer, cached_music_clips, cached_esc_clips, best_across_abx
        if args.skip_eval or not is_main or ema_model is None:
            return
        torch.cuda.empty_cache()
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
        metrics, audio_samples = eval_out if n_audio > 0 else (eval_out, [])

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
        metrics["mode"] = f"{args.aux_mode}_ddp"
        metrics["run_name"] = args.run_name
        metrics["hours_seen"] = round(step_num * global_bs * args.crop_sec / 3600.0, 2)
        metrics["eval_sec"] = round(time.time() - t0, 1)
        with open(eval_log_path, "a") as fp:
            fp.write(json.dumps(metrics) + "\n")

        mu_str = ""
        if args.eval_music:
            mu_str = (
                f" | MU(60/all{metrics.get('n_music_clips', 60)}) "
                f"Mel={metrics['music_mel_loss']:.3f}/{metrics.get('music_all_mel_loss', metrics['music_mel_loss']):.3f} "
                f"SNR={metrics['music_si_snr']:+.2f}/{metrics.get('music_all_si_snr', metrics['music_si_snr']):+.2f} "
                f"P1x={metrics['music_pitch_1st_cross']:.1f}% P2x={metrics['music_pitch_2st_cross']:.1f}% "
                f"Timb={metrics['music_timbre_1st']:.1f}%"
            )
        env_str = ""
        if args.eval_env:
            env_str = (
                f" | ENV(400) ABX={metrics['env_class_abx']:.1f}% "
                f"Mel={metrics['env_mel_loss']:.3f} SNR={metrics['env_si_snr']:+.2f}"
            )
        print(
            f"[{args.run_name}] EVAL step={step_num} ({metrics['hours_seen']:.0f}h seen) | "
            f"within_ABX={metrics['within_abx']:.2f}% across_ABX={metrics['across_abx']:.2f}% "
            f"(gap={metrics['speaker_gap_abx']:.2f}%) | STOI={metrics['stoi']:.3f} "
            f"SpkSim={metrics['spk_sim']:.3f} Mel={metrics['mel_loss']:.3f} "
            f"SI-SNR={metrics['si_snr']:.2f}{mu_str}{env_str} ({metrics['eval_sec']}s)",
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
                "eval/hours_seen": metrics["hours_seen"],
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
                if step_num <= 2000:
                    wb_eval[f"eval/audio_{i}_ref"] = wandb.Audio(
                        s["ref"], sample_rate=s["sr"], caption=f"{s['uid']} (ground truth)"
                    )
            for i, s in enumerate(music_samples):
                wb_eval[f"music/audio_{i}_recon"] = wandb.Audio(
                    s["hat"],
                    sample_rate=s["sr"],
                    caption=f"{s['uid']} | step={step_num} Mel={s['mel']} SI-SNR={s['si_snr']:+.2f}dB",
                )
                if step_num <= 2000:
                    wb_eval[f"music/audio_{i}_ref"] = wandb.Audio(
                        s["ref"], sample_rate=s["sr"], caption=f"{s['uid']} (ground truth)"
                    )
            for i, s in enumerate(env_samples):
                wb_eval[f"env/audio_{i}_recon"] = wandb.Audio(
                    s["hat"],
                    sample_rate=s["sr"],
                    caption=f"{s['uid']} | step={step_num} Mel={s['mel']} SI-SNR={s['si_snr']:+.2f}dB",
                )
                if step_num <= 2000:
                    wb_eval[f"env/audio_{i}_ref"] = wandb.Audio(
                        s["ref"], sample_rate=s["sr"], caption=f"{s['uid']} (ground truth)"
                    )
            wb_run.log(wb_eval, step=step_num)

        is_best = metrics["across_abx"] < best_across_abx
        if is_best:
            best_across_abx = metrics["across_abx"]
        save_checkpoint(step_num, metrics=metrics, is_best=is_best)

    use_amp = args.bf16 and device.type == "cuda"
    g_params_all = [p for pg in opt_g.param_groups for p in pg["params"]]
    t_start = time.time()
    t_log = time.time()

    try:
        for step in range(start_step + 1, args.steps + 1):
            lr_now = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr, args.min_lr)
            for pg in opt_g.param_groups:
                pg["lr"] = lr_now * pg.get("lr_mult", 1.0)
            for pg in opt_d.param_groups:
                pg["lr"] = lr_now

            # Clean delayed CPC warmup: 0.0 during initial mu stabilization, then linear ramp to lambda_cpc50
            if step <= args.cpc_start_step:
                cpc_lambda_now = 0.0
            else:
                ramp = min(1.0, (step - args.cpc_start_step) / max(1, args.cpc_ramp_end - args.cpc_start_step))
                cpc_lambda_now = args.lambda_cpc50 * ramp

            micro_batches: list[torch.Tensor] = []
            micro_domains: list[torch.Tensor | None] = []
            for _ in range(args.grad_accum):
                item = next(loader_iter)
                if use_universal:
                    w_mb, d_mb = item
                    micro_batches.append(w_mb.to(device, non_blocking=True))
                    micro_domains.append(d_mb.to(device, non_blocking=True))
                else:
                    micro_batches.append(item.to(device, non_blocking=True))
                    micro_domains.append(None)

            # Optional encoder gradient alignment check (Rank 0 only, zero DDP hooks)
            gn_diag: dict[str, float] | None = None
            if step in grad_check_steps:
                if is_main:
                    dom_sub = micro_domains[0][:4] if micro_domains[0] is not None else None
                    gn_diag = measure_grad_alignment_rank0(
                        model, disc, mel_fn, aux_mod, micro_batches[0][:4], cpc_lambda_now, args, dom_sub=dom_sub
                    )
                if ddp:
                    dist.barrier()

            # ---- 1. Discriminator update (uses ddp_disc; unwrapped model under no_grad) ----
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            d_loss_val = 0.0
            for mb_i, wav in enumerate(micro_batches):
                sync_ctx = ddp_disc.no_sync() if (ddp and mb_i < args.grad_accum - 1) else contextlib.nullcontext()
                with sync_ctx:
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        fake_d = model_exec(wav)["x_hat"].float()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        real_logits, _ = ddp_disc(wav)
                        fake_logits_d, _ = ddp_disc(fake_d)
                    d_loss = hinge_disc_loss(real_logits, fake_logits_d) / args.grad_accum
                    d_loss.backward()
                    d_loss_val += float(d_loss.item())
                    del fake_d, real_logits, fake_logits_d, d_loss
            torch.nn.utils.clip_grad_norm_(disc.parameters(), args.grad_clip)
            opt_d.step()

            # ---- 2. Generator + Option A CPC update (uses ddp_model & ddp_aux; unwrapped disc!) ----
            for p in disc.parameters():
                p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)

            m_codec = m_mel = m_l1 = m_adv = m_feat = m_kl = 0.0
            m_aux_raw = m_aux_w = 0.0
            aux_extra: dict[str, float] = {}
            latent_diag: dict[str, float] | None = None
            should_log = is_main and (step == start_step + 1 or step % args.log_every == 0 or gn_diag is not None)

            for mb_i, wav in enumerate(micro_batches):
                with contextlib.ExitStack() as stack:
                    if ddp and mb_i < args.grad_accum - 1:
                        stack.enter_context(ddp_model.no_sync())
                        stack.enter_context(ddp_aux.no_sync())
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        out = ddp_model(wav)
                    x_hat = out["x_hat"].float()
                    mu = out["mu"].float()
                    logvar = out["logvar"].float()
                    l_kl = out["kl_loss"].float()

                    if should_log and mb_i == 0:
                        latent_diag = compute_latent_diagnostics(mu, logvar)

                    # Unwrapped disc_exec avoids DDP reducer interference on frozen disc params!
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        _, real_fmaps = disc_exec(wav)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        fake_logits_g, fake_fmaps = disc_exec(x_hat)

                    l_adv = hinge_gen_loss(fake_logits_g)
                    l_feat = feature_matching_loss(real_fmaps, fake_fmaps)
                    l_mel = mel_fn(wav, x_hat)
                    l_l1 = (wav - x_hat).abs().mean()
                    codec_loss = (
                        args.w_adv * l_adv
                        + args.w_feat * l_feat
                        + args.w_kl * l_kl
                        + args.w_mel * l_mel
                        + args.w_l1 * l_l1
                    )

                    # Always call ddp_aux so DDP reducer stays synced every step (weighted by cpc_lambda_now)
                    l_aux_raw = ddp_aux(mu, wav, micro_domains[mb_i])
                    l_aux_w = cpc_lambda_now * l_aux_raw
                    if should_log and mb_i == 0:
                        aux_extra = {**aux_mod.last_metrics, "cpc50_lambda": round(cpc_lambda_now, 4)}

                    total_loss = (codec_loss + l_aux_w) / args.grad_accum
                    total_loss.backward()

                m_codec += float(codec_loss.item()) / args.grad_accum
                m_mel += float(l_mel.item()) / args.grad_accum
                m_l1 += float(l_l1.item()) / args.grad_accum
                m_adv += float(l_adv.item()) / args.grad_accum
                m_feat += float(l_feat.item()) / args.grad_accum
                m_kl += float(l_kl.item()) / args.grad_accum
                m_aux_raw += float(l_aux_raw.item()) / args.grad_accum
                m_aux_w += float(l_aux_w.item()) / args.grad_accum

            torch.nn.utils.clip_grad_norm_(g_params_all, args.grad_clip)
            opt_g.step()

            if is_main and ema_model is not None:
                update_ema(ema_model, model, args.ema_decay)

            if should_log:
                now = time.time()
                dt_log = max(now - t_log, 1e-6)
                n_log = 1 if step == start_step + 1 else args.log_every
                ms_step = 1000.0 * dt_log / n_log
                samples_sec = global_bs * n_log / dt_log
                hours_seen = step * global_bs * args.crop_sec / 3600.0
                t_log = now
                vram_gb = torch.cuda.max_memory_allocated(device) / 1e9

                shards_fetched = prefetcher.shards_fetched if prefetcher is not None else 0
                rec = {
                    "step": step,
                    "lr": round(lr_now, 7),
                    "codec_loss": round(m_codec, 4),
                    "mel": round(m_mel, 4),
                    "l1": round(m_l1, 4),
                    "adv": round(m_adv, 4),
                    "feat": round(m_feat, 4),
                    "kl": round(m_kl, 4),
                    "d_loss": round(d_loss_val, 4),
                    "aux_raw": round(m_aux_raw, 4),
                    "aux_w": round(m_aux_w, 4),
                    "ms_step": round(ms_step, 1),
                    "samples_sec": round(samples_sec, 1),
                    "hours_seen": round(hours_seen, 2),
                    "shards_fetched": shards_fetched,
                    "vram_gb": round(vram_gb, 2),
                }
                if latent_diag:
                    rec.update(latent_diag)
                if aux_extra:
                    rec.update(aux_extra)
                if gn_diag:
                    rec.update(gn_diag)
                with open(train_log_path, "a") as fp:
                    fp.write(json.dumps(rec) + "\n")

                gn_str = (
                    f" | gn(codec={gn_diag['gn_enc_codec']:.2f}, aux={gn_diag['gn_enc_aux']:.2f}, "
                    f"ratio={gn_diag['gn_enc_ratio']:.2f}, cos={gn_diag['gn_enc_cos']:+.2f})"
                    if gn_diag
                    else ""
                )
                acc_str = (
                    f" ctr={aux_extra.get('rmv2_acc_ctr', 0):.1f}% k2={aux_extra.get('rmv2_acc_k2', 0):.1f}%"
                    if aux_extra
                    else ""
                )
                print(
                    f"[{args.run_name}] step={step:6d}/{args.steps} ({hours_seen:6.1f}h, sh={shards_fetched:3d}) "
                    f"codec={m_codec:.3f}(mel={m_mel:.3f} kl={m_kl:.2f}) d={d_loss_val:.2f} "
                    f"aux={m_aux_raw:.3f}({m_aux_w:.2f}){acc_str} "
                    f"rank={rec.get('effective_rank', 0):.1f} lag1={rec.get('temporal_cos_lag1', 0):.2f} "
                    f"vram={vram_gb:.1f}G {ms_step:.0f}ms/st ({samples_sec:.0f}clip/s){gn_str}",
                    flush=True,
                )
                if wb_run is not None:
                    wb_m = {
                        "train/lr": lr_now,
                        "train/loss_codec": m_codec,
                        "train/loss_mel": m_mel,
                        "train/loss_l1": m_l1,
                        "train/loss_adv": m_adv,
                        "train/loss_feat": m_feat,
                        "train/loss_kl": m_kl,
                        "train/loss_disc": d_loss_val,
                        "aux/loss_raw": m_aux_raw,
                        "aux/loss_weighted": m_aux_w,
                        "perf/ms_per_step": ms_step,
                        "perf/clips_per_sec": samples_sec,
                        "perf/vram_gb": vram_gb,
                        "data/hours_seen": hours_seen,
                        "data/shards_fetched": shards_fetched,
                    }
                    if latent_diag:
                        for k, v in latent_diag.items():
                            wb_m[f"latent/{k}"] = v
                    if aux_extra:
                        for k, v in aux_extra.items():
                            wb_m[f"aux/{k}"] = v
                    if gn_diag:
                        wb_m["grad/enc_codec_norm"] = gn_diag["gn_enc_codec"]
                        wb_m["grad/enc_aux_norm"] = gn_diag["gn_enc_aux"]
                        wb_m["grad/enc_ratio"] = gn_diag["gn_enc_ratio"]
                        wb_m["grad/enc_cos_sim"] = gn_diag["gn_enc_cos"]
                    wb_run.log(wb_m, step=step)

            if step % args.eval_every == 0 or step in extra_eval_steps or step == args.steps:
                if is_main:
                    run_eval_rank0(step)
                if ddp:
                    dist.barrier()

        if is_main:
            elapsed_h = (time.time() - t_start) / 3600.0
            print(f"[{args.run_name}] DONE {args.steps} steps in {elapsed_h:.2f} hrs!", flush=True)
    finally:
        if prefetcher is not None:
            prefetcher.stop()
        if wb_run is not None:
            wb_run.finish()
        if ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
