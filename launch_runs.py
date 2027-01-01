"""Multi-GPU launcher: runs 2 experiments per GPU across 2x A100-40GB GPUs.

Workflow:
  1. Ensures LibriSpeech (dev-clean + train-clean-100), ABX_data, and HF models
     (WavLM-Large + WavLM-base-plus-sv) are cached once before spawning workers.
  2. Creates one shared initial codec/discriminator checkpoint (`init_codec.pt`)
     so Runs A, B, and C start from bit-for-bit identical weights.
  3. Launches up to 4 concurrent runs (2 on GPU 0, 2 on GPU 1):
       - GPU 0: Run A (none) + Run B (wavlm, lambda=25.0)
       - GPU 1: Run C (cpc, lambda=0.1) + Run C2 (cpc, lambda=0.3) [or 3-run mode]
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from data import DEFAULT_DATA_DIR, download_and_extract


def prewarm_hf_models(cache_dir: str, need_wavlm_large: bool = True) -> None:
    from transformers import WavLMForXVector, WavLMModel

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    if need_wavlm_large:
        print("[launch] Pre-caching microsoft/wavlm-large ...", flush=True)
        WavLMModel.from_pretrained("microsoft/wavlm-large", cache_dir=cache_dir)
    print("[launch] Pre-caching microsoft/wavlm-base-plus-sv ...", flush=True)
    WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv", cache_dir=cache_dir)


def main():
    p = argparse.ArgumentParser(description="Launch Runs A/B/C (2 runs per GPU).")
    p.add_argument("--out-dir", type=str, default="/dev/shm/abx_runs/exp1")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--train-split", type=str, default="train-clean-100")
    p.add_argument("--model-size", type=str, default="pocket", choices=["pocket", "calm"])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-steps", type=str, default="500,1000")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lambda-wavlm", type=float, default=25.0)
    p.add_argument("--lambda-cpc", type=float, default=0.1)
    p.add_argument("--lambda-cpc-alt", type=float, default=0.3)
    p.add_argument("--wandb-project", type=str, default="pocket-tts-cpc-abx")
    p.add_argument("--wandb-group", type=str, default="")
    p.add_argument(
        "--grid",
        type=str,
        default="4run",
        choices=[
            "3run",
            "4run",
            "cpc-fixes",
            "exp3-fixes",
            "exp4-clustering",
            "exp5-iter2",
            "exp6-scale",
            "exp7-breakthrough",
            "exp8-rank",
            "exp9-true-cpc",
            "exp10-pure-cpc",
            "exp11-side-by-side",
            "exp12-pure-cpc",
            "exp13-pure-cpc-20k",
            "exp14-optionA-cpc",
            "exp16-audio-only-dense",
            "exp17-rate-25hz",
            "exp19-universal",
            "exp20-universal-64d",
            "exp21-combo-64d",
        ],
        help=(
            "3run..exp20-universal-64d: previous grids. "
            "exp21-combo-64d: Controlled 10k combination of 20B (domain_aware VTLP 0.88-1.14) + "
            "20C (AdditiveGRUMidCPCLoss), plus independent seed=137, param-matched single-frame MLP "
            "isolation ablation, and mid_weight=0.15 sensitivity."
        ),
    )
    p.add_argument("--kmeans-path", type=str, default="/dev/shm/abx_data/cmvn_mfcc_kmeans100.pt")
    p.add_argument("--iter2-kmeans-path", type=str, default="/dev/shm/abx_data/iter2_kmeans256.pt")
    p.add_argument("--mini-hubert-path", type=str, default="/dev/shm/abx_data/mini_hubert/mini_hubert_iter2.pt")
    p.add_argument("--init-checkpoint", type=str, default=None, help="Reuse an existing shared init checkpoint")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--eval-at-zero", action="store_true")
    p.add_argument("--skip-download", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_cache = str(Path(args.data_dir) / "hf_cache")
    py = sys.executable
    script_dir = Path(__file__).resolve().parent

    # 1. Pre-download datasets & HF models once (no race conditions across 4 workers)
    if not args.skip_download:
        for split in ("abx", "dev-clean", args.train_split):
            if split in ("abx", "dev-clean", "train-clean-100"):
                download_and_extract(split, args.data_dir)
        prewarm_hf_models(hf_cache, need_wavlm_large=True)

    # 2. Create or reuse shared initial checkpoint
    init_ckpt = Path(args.init_checkpoint) if args.init_checkpoint else (out_dir / f"init_codec_s{args.seed}.pt")
    if not init_ckpt.exists():
        subprocess.run(
            [
                py,
                str(script_dir / "train.py"),
                "--mode",
                "none",
                "--create-init-only",
                "--init-checkpoint",
                str(init_ckpt),
                "--model-size",
                args.model_size,
                "--seed",
                str(args.seed),
            ],
            check=True,
        )

    # 3. Build job list: 2 per GPU across GPU 0 and GPU 1
    if args.grid == "exp21-combo-64d":
        common_21 = [
            "--mode",
            "riviere_mel_v2_addmid",
            "--frame-rate",
            "25.0",
            "--downsample-kernel",
            "16",
            "--latent-dim",
            "64",
            "--context",
            "250",
            "--crop-sec",
            "4.0",
            "--music-ratio",
            "0.5",
            "--env-ratio",
            "0.0",
            "--lambda-cpc50",
            "2.5",
            "--aux-hidden",
            "256",
            "--aux-lr-mult",
            "2.0",
            "--cpc-offsets",
            "2,3,4,5",
            "--freq-mask-max",
            "4",
            "--no-noise-gamma",
            "--cpc-neg-mode",
            "same",
            "--vtlp-views",
            "1",
            "--cpc-ctr-weight",
            "0.30",
            "--cpc-fut-weight",
            "0.70",
            "--cpc-start-step",
            "200",
            "--cpc-ramp-end",
            "1000",
            "--cpc-aug-mode",
            "domain_aware",
            "--vtlp-min",
            "0.88",
            "--vtlp-max",
            "1.14",
            "--eval-music",
            "--eval-env",
        ]
        jobs = [
            {
                "name": "exp21a_combo_s42",
                "gpu": 0,
                "extra": [
                    "--mid-ctx-type",
                    "gru",
                    "--mid-weight",
                    "0.25",
                    *common_21,
                ],
            },
            {
                "name": "exp21b_combo_s137",
                "gpu": 0,
                "extra": [
                    "--seed",
                    "137",
                    "--init-checkpoint",
                    "",
                    "--mid-ctx-type",
                    "gru",
                    "--mid-weight",
                    "0.25",
                    *common_21,
                ],
            },
            {
                "name": "exp21c_combo_nogru_mlp",
                "gpu": 1,
                "extra": [
                    "--mid-ctx-type",
                    "mlp",
                    "--mid-weight",
                    "0.25",
                    *common_21,
                ],
            },
            {
                "name": "exp21d_combo_mid015",
                "gpu": 1,
                "extra": [
                    "--mid-ctx-type",
                    "gru",
                    "--mid-weight",
                    "0.15",
                    *common_21,
                ],
            },
        ]
    elif args.grid == "exp20-universal-64d":
        common_20 = [
            "--frame-rate",
            "25.0",
            "--downsample-kernel",
            "16",
            "--latent-dim",
            "64",
            "--context",
            "250",
            "--crop-sec",
            "4.0",
            "--lambda-cpc50",
            "2.5",
            "--aux-hidden",
            "256",
            "--aux-lr-mult",
            "2.0",
            "--cpc-offsets",
            "2,3,4,5",
            "--freq-mask-max",
            "4",
            "--no-noise-gamma",
            "--cpc-neg-mode",
            "same",
            "--vtlp-views",
            "1",
            "--cpc-ctr-weight",
            "0.30",
            "--cpc-fut-weight",
            "0.70",
            "--cpc-start-step",
            "200",
            "--cpc-ramp-end",
            "1000",
            "--eval-music",
            "--eval-env",
        ]
        jobs = [
            {
                "name": "exp20a_speech_only_64d",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--music-ratio",
                    "0.0",
                    "--env-ratio",
                    "0.0",
                    "--cpc-aug-mode",
                    "pitch_safe",
                    *common_20,
                ],
            },
            {
                "name": "exp20b_joint_64d_domaug",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--music-ratio",
                    "0.5",
                    "--env-ratio",
                    "0.0",
                    "--cpc-aug-mode",
                    "domain_aware",
                    "--vtlp-min",
                    "0.88",
                    "--vtlp-max",
                    "1.14",
                    *common_20,
                ],
            },
            {
                "name": "exp20c_joint_64d_addmid",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_v2_addmid",
                    "--mid-weight",
                    "0.25",
                    "--music-ratio",
                    "0.5",
                    "--env-ratio",
                    "0.0",
                    "--cpc-aug-mode",
                    "pitch_safe",
                    *common_20,
                ],
            },
            {
                "name": "exp20d_3domain_64d",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--music-ratio",
                    "0.333",
                    "--env-ratio",
                    "0.333",
                    "--cpc-aug-mode",
                    "pitch_safe",
                    *common_20,
                ],
            },
        ]
    elif args.grid == "exp19-universal":
        common_19 = [
            "--frame-rate",
            "25.0",
            "--downsample-kernel",
            "16",
            "--lambda-cpc50",
            "2.5",
            "--aux-hidden",
            "256",
            "--aux-lr-mult",
            "2.0",
            "--cpc-offsets",
            "2,3,4,5",
            "--cpc-aug-mode",
            "pitch_safe",
            "--freq-mask-max",
            "4",
            "--no-noise-gamma",
            "--cpc-neg-mode",
            "same",
            "--vtlp-views",
            "1",
            "--cpc-ctr-weight",
            "0.30",
            "--cpc-fut-weight",
            "0.70",
            "--cpc-start-step",
            "200",
            "--cpc-ramp-end",
            "1000",
            "--eval-music",
        ]
        jobs = [
            {
                "name": "exp19b_music_only_32d",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--latent-dim",
                    "32",
                    "--context",
                    "250",
                    "--crop-sec",
                    "4.0",
                    "--music-ratio",
                    "1.0",
                    *common_19,
                ],
            },
            {
                "name": "exp19c_joint_32d_curr",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--latent-dim",
                    "32",
                    "--context",
                    "250",
                    "--crop-sec",
                    "4.0",
                    "--music-ratio",
                    "0.5",
                    *common_19,
                ],
            },
            {
                "name": "exp19d_joint_64d_short",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--latent-dim",
                    "64",
                    "--context",
                    "250",
                    "--crop-sec",
                    "4.0",
                    "--music-ratio",
                    "0.5",
                    *common_19,
                ],
            },
            {
                "name": "exp19e_joint_64d_multiscale",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "multi_timescale_cpc",
                    "--latent-dim",
                    "64",
                    "--context",
                    "1000",
                    "--crop-sec",
                    "8.0",
                    "--batch-size",
                    "4",
                    "--grad-accum",
                    "2",
                    "--music-ratio",
                    "0.5",
                    *common_19,
                ],
            },
        ]
    elif args.grid == "exp17-rate-25hz":
        common_rate = [
            "--mode",
            "riviere_mel_v2",
            "--aux-hidden",
            "256",
            "--aux-lr-mult",
            "2.0",
            "--cpc-offsets",
            "2,3,4,5",
            "--vtlp-min",
            "0.85",
            "--vtlp-max",
            "1.18",
            "--freq-mask-max",
            "6",
            "--no-noise-gamma",
            "--cpc-neg-mode",
            "same",
            "--vtlp-views",
            "1",
            "--cpc-ctr-weight",
            "0.30",
            "--cpc-fut-weight",
            "0.70",
            "--cpc-start-step",
            "200",
            "--cpc-ramp-end",
            "1000",
        ]
        jobs = [
            {
                "name": "exp17_12hz_ctrl",
                "gpu": 0,
                "extra": [
                    "--frame-rate",
                    "12.5",
                    "--downsample-kernel",
                    "32",
                    "--lambda-cpc50",
                    "1.5",
                    *common_rate,
                ],
            },
            {
                "name": "exp17_25hz_k32",
                "gpu": 0,
                "extra": [
                    "--frame-rate",
                    "25.0",
                    "--downsample-kernel",
                    "32",
                    "--lambda-cpc50",
                    "1.5",
                    *common_rate,
                ],
            },
            {
                "name": "exp17_25hz_k32_lam25",
                "gpu": 1,
                "extra": [
                    "--frame-rate",
                    "25.0",
                    "--downsample-kernel",
                    "32",
                    "--lambda-cpc50",
                    "2.5",
                    *common_rate,
                ],
            },
            {
                "name": "exp17_25hz_k16_native",
                "gpu": 1,
                "extra": [
                    "--frame-rate",
                    "25.0",
                    "--downsample-kernel",
                    "16",
                    "--lambda-cpc50",
                    "1.5",
                    *common_rate,
                ],
            },
        ]
    elif args.grid == "exp16-audio-only-dense":
        common_optA = [
            "--lambda-cpc50",
            "1.5",
            "--aux-hidden",
            "256",
            "--aux-lr-mult",
            "2.0",
            "--cpc-offsets",
            "2,3,4,5",
            "--vtlp-min",
            "0.85",
            "--vtlp-max",
            "1.18",
            "--freq-mask-max",
            "6",
            "--no-noise-gamma",
            "--cpc-neg-mode",
            "same",
            "--vtlp-views",
            "1",
            "--cpc-start-step",
            "200",
            "--cpc-ramp-end",
            "1000",
        ]
        jobs = [
            {
                "name": "exp16_ctrl_optA",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--cpc-ctr-weight",
                    "0.30",
                    "--cpc-fut-weight",
                    "0.70",
                    *common_optA,
                ],
            },
            {
                "name": "exp16_low_ctr",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--cpc-ctr-weight",
                    "0.033333",
                    "--cpc-fut-weight",
                    "0.70",
                    *common_optA,
                ],
            },
            {
                "name": "exp16_dense_slots",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_v2_slots",
                    "--cpc-ctr-weight",
                    "0.30",
                    "--cpc-fut-weight",
                    "0.70",
                    "--lambda-dense",
                    "4.0",
                    *common_optA,
                ],
            },
            {
                "name": "exp16_dense_dist",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_v2_dist",
                    "--cpc-ctr-weight",
                    "0.30",
                    "--cpc-fut-weight",
                    "0.70",
                    "--lambda-dense",
                    "25.0",
                    *common_optA,
                ],
            },
        ]
    elif args.grid == "exp14-optionA-cpc":
        jobs = [
            {
                "name": "exp14_optA_vtlp_plain",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--lambda-cpc50",
                    "1.2",
                    "--aux-lr-mult",
                    "3.0",
                    "--cpc-neg-mode",
                    "same",
                    "--vtlp-views",
                    "1",
                ],
            },
            {
                "name": "exp14_optA_vtlp_spk",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "1.2",
                    "--aux-lr-mult",
                    "3.0",
                    "--cpc-neg-mode",
                    "same",
                    "--vtlp-views",
                    "1",
                ],
            },
            {
                "name": "exp14_optA_vtlp_mixed",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--lambda-cpc50",
                    "1.2",
                    "--aux-lr-mult",
                    "3.0",
                    "--cpc-neg-mode",
                    "mixed",
                    "--vtlp-views",
                    "1",
                ],
            },
            {
                "name": "exp14_optA_vtlp_dual_lam20",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_v2",
                    "--lambda-cpc50",
                    "2.0",
                    "--aux-lr-mult",
                    "3.0",
                    "--cpc-neg-mode",
                    "mixed",
                    "--vtlp-views",
                    "2",
                ],
            },
        ]
    elif args.grid == "exp13-pure-cpc-20k":
        jobs = [
            {
                "name": "exp13_cpc_mfcc50_spk_20k",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cpc_mfcc50",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "1.2",
                ],
            },
            {
                "name": "exp13_cpc_mfcc50_plain_20k",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cpc_mfcc50",
                    "--lambda-cpc50",
                    "1.2",
                ],
            },
            {
                "name": "exp13_cpc_mfcc50_lam20_20k",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "cpc_mfcc50",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "2.0",
                ],
            },
            {
                "name": "exp13_riviere_mel_cpc_20k",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "1.2",
                    "--aux-lr-mult",
                    "3.0",
                ],
            },
        ]
    elif args.grid == "exp12-pure-cpc":
        jobs = [
            {
                "name": "exp12_cpc_mfcc50_lam12",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cpc_mfcc50",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "1.2",
                ],
            },
            {
                "name": "exp12_proto_cpc_mfcc50",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "proto_mfcc50",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "1.5",
                ],
            },
            {
                "name": "exp12_riviere_mel_cpc",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.6",
                    "--aux-lr-mult",
                    "3.0",
                ],
            },
            {
                "name": "exp12_riviere_mel_proto_cpc",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "riviere_mel_proto",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "1.5",
                    "--aux-lr-mult",
                    "3.0",
                ],
            },
        ]
    elif args.grid == "exp11-side-by-side":
        jobs = [
            {
                "name": "exp11_cpc_cmvn_mfcc50",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cpc_mfcc50",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.30",
                ],
            },
            {
                "name": "exp11_cpc_riviere_ch_norm",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cpc_riviere",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.25",
                ],
            },
            {
                "name": "exp11_cpc50_rank20_hard",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "cpc50_rank_xspk",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.25",
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-fixed-lambda",
                    "20.0",
                    "--rank-hard-weight",
                    "0.75",
                ],
            },
            {
                "name": "exp11_cpc50_rank20_ema_self",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "cpc50_rank_ema",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.25",
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-fixed-lambda",
                    "20.0",
                    "--rank-hard-weight",
                    "0.75",
                    "--rank-ema-start",
                    "1500",
                ],
            },
        ]
    elif args.grid == "exp10-pure-cpc":
        jobs = [
            {
                "name": "exp10_direct_cpc_plain",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "direct_cpc",
                    "--lambda-cpc50",
                    "0.25",
                ],
            },
            {
                "name": "exp10_direct_cpc_spk",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "direct_cpc",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.25",
                ],
            },
            {
                "name": "exp10_proto_cpc_plain",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "proto_cpc",
                    "--lambda-cpc50",
                    "0.5",
                ],
            },
            {
                "name": "exp10_proto_cpc_spk",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "proto_cpc",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.5",
                ],
            },
        ]
    elif args.grid == "exp9-true-cpc":
        jobs = [
            {
                "name": "exp9_cpc50_plain",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cpc50",
                    "--lambda-cpc50",
                    "0.5",
                ],
            },
            {
                "name": "exp9_cpc50_spk",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cpc50",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.5",
                ],
            },
            {
                "name": "exp9_rank_hard_xspk_spk",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "rank_xspk",
                    "--speaker-branch",
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-target-ratio",
                    "0.10",
                    "--rank-min-lambda",
                    "2.0",
                ],
            },
            {
                "name": "exp9_cpc50_plus_rank_xspk",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "cpc50_rank_xspk",
                    "--speaker-branch",
                    "--lambda-cpc50",
                    "0.25",
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-target-ratio",
                    "0.10",
                    "--rank-min-lambda",
                    "3.0",
                ],
            },
        ]
    elif args.grid == "exp8-rank":
        km1_path = Path(args.kmeans_path)
        mh_path = Path(args.mini_hubert_path)
        assert mh_path.exists(), f"Missing self-trained Mini-HuBERT at {mh_path}"
        jobs = [
            {
                "name": "exp8_rank_only",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "speech_rank",
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-target-ratio",
                    "0.10",
                ],
            },
            {
                "name": "exp8_joint_rank_ctx_nce",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "rank_ctx_nce",
                    "--lambda-ctx",
                    "0.5",
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-target-ratio",
                    "0.10",
                ],
            },
            {
                "name": "exp8_joint_rank_ctx_mfcc",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "rank_ctx_mfcc",
                    "--lambda-ctx",
                    "1.0",
                    "--kmeans-path",
                    str(km1_path),
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-target-ratio",
                    "0.10",
                ],
            },
            {
                "name": "exp8_self_hubert_plus_rank",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "hubert_rank",
                    "--lambda-wavlm",
                    "25.0",
                    "--mini-hubert-path",
                    str(mh_path),
                    "--rank-warmup",
                    "500",
                    "--rank-ramp",
                    "500",
                    "--rank-target-ratio",
                    "0.10",
                ],
            },
        ]
    elif args.grid == "exp7-breakthrough":
        km1_path = Path(args.kmeans_path)
        km2_path = Path(args.iter2_kmeans_path)
        mh_path = Path(args.mini_hubert_path)
        assert mh_path.exists(), f"Missing self-trained Mini-HuBERT at {mh_path}"
        jobs = [
            {
                "name": "exp7_maskonly_mfcc",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "cmvn_kmeans",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "3.0",
                    "--clean-weight",
                    "0.0",
                    "--bidir-mask-head",
                    "--kmeans-path",
                    str(km1_path),
                ],
            },
            {
                "name": "exp7_maskonly_iter2",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "iter2_kmeans",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "3.0",
                    "--clean-weight",
                    "0.0",
                    "--bidir-mask-head",
                    "--iter2-kmeans-path",
                    str(km2_path),
                ],
            },
            {
                "name": "exp7_self_hubert_plain",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "mini_hubert",
                    "--lambda-wavlm",
                    "25.0",
                    "--mini-hubert-path",
                    str(mh_path),
                ],
            },
            {
                "name": "exp7_self_hubert_spk",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "mini_hubert",
                    "--speaker-branch",
                    "--lambda-wavlm",
                    "25.0",
                    "--mini-hubert-path",
                    str(mh_path),
                ],
            },
        ]
    elif args.grid == "exp6-scale":
        km2_path = Path(args.iter2_kmeans_path)
        assert km2_path.exists(), f"Missing Iter-2 codebook at {km2_path}"
        jobs = [
            {
                "name": "exp6_wavlm_20k",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "wavlm",
                    "--lambda-wavlm",
                    str(args.lambda_wavlm),
                ],
            },
            {
                "name": "exp6_iter2_lam1_20k",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "iter2_kmeans",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "1.0",
                    "--iter2-kmeans-path",
                    str(km2_path),
                ],
            },
            {
                "name": "exp6_iter2_lam3_20k",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "iter2_kmeans",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "3.0",
                    "--iter2-kmeans-path",
                    str(km2_path),
                ],
            },
            {
                "name": "exp6_iter2_bidir_lam3_20k",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "iter2_kmeans",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "3.0",
                    "--bidir-mask-head",
                    "--iter2-kmeans-path",
                    str(km2_path),
                ],
            },
        ]
    elif args.grid == "exp5-iter2":
        km2_path = Path(args.iter2_kmeans_path)
        if not km2_path.exists():
            subprocess.run(
                [
                    py,
                    str(script_dir / "fit_iter2_kmeans.py"),
                    "--data-dir",
                    args.data_dir,
                    "--split",
                    args.train_split,
                    "--out",
                    str(km2_path),
                ],
                check=True,
            )
        jobs = [
            {
                "name": "exp5_wavlm_6k",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "wavlm",
                    "--lambda-wavlm",
                    str(args.lambda_wavlm),
                ],
            },
            {
                "name": "exp5_iter2_km256",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "iter2_kmeans",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "1.0",
                    "--iter2-kmeans-path",
                    str(km2_path),
                ],
            },
            {
                "name": "exp5_iter2_km256_demean",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "iter2_demean",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "1.0",
                    "--lambda-demean",
                    "0.5",
                    "--iter2-kmeans-path",
                    str(km2_path),
                ],
            },
            {
                "name": "exp5_iter2_km256_vshift05",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "iter2_vshift",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "1.0",
                    "--lambda-vshift-cos",
                    "0.5",
                    "--lambda-demean",
                    "0.2",
                    "--iter2-kmeans-path",
                    str(km2_path),
                ],
            },
        ]
    elif args.grid == "exp4-clustering":
        km_path = Path(args.kmeans_path)
        if not km_path.exists():
            subprocess.run(
                [
                    py,
                    str(script_dir / "fit_kmeans.py"),
                    "--data-dir",
                    args.data_dir,
                    "--split",
                    args.train_split,
                    "--out",
                    str(km_path),
                ],
                check=True,
            )
        jobs = [
            {
                "name": "exp4_vshift_cosine",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "vshift_cos",
                    "--speaker-branch",
                    "--lambda-vshift-cos",
                    "5.0",
                    "--lambda-demean",
                    "0.2",
                ],
            },
            {
                "name": "exp4_best_rq",
                "gpu": 0,
                "extra": [
                    "--mode",
                    "best_rq",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "1.0",
                ],
            },
            {
                "name": "exp4_cmvn_kmeans",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "cmvn_kmeans",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "1.0",
                    "--kmeans-path",
                    str(km_path),
                ],
            },
            {
                "name": "exp4_combo_kmeans_vshift",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "kmeans_vshift",
                    "--speaker-branch",
                    "--lambda-cluster",
                    "1.0",
                    "--lambda-vshift-cos",
                    "5.0",
                    "--lambda-demean",
                    "0.2",
                    "--kmeans-path",
                    str(km_path),
                ],
            },
        ]
    elif args.grid == "exp3-fixes":
        jobs = [
            {
                "name": "exp3_vshift",
                "gpu": 0,
                "extra": ["--mode", "vshift", "--lambda-vshift", "0.2"],
            },
            {
                "name": "exp3_demean_spk",
                "gpu": 0,
                "extra": ["--mode", "demean", "--speaker-branch", "--lambda-demean", "0.5"],
            },
            {
                "name": "exp3_masked_ema",
                "gpu": 1,
                "extra": ["--mode", "masked", "--lambda-mask", "0.2"],
            },
            {
                "name": "exp3_combo_vshift_demean",
                "gpu": 1,
                "extra": [
                    "--mode",
                    "vshift_demean",
                    "--speaker-branch",
                    "--lambda-vshift",
                    "0.2",
                    "--lambda-demean",
                    "0.5",
                ],
            },
        ]
    elif args.grid == "cpc-fixes":
        lam = str(args.lambda_cpc)
        jobs = [
            {
                "name": "fix1_xbatch",
                "gpu": 0,
                "extra": ["--mode", "cpc", "--lambda-cpc", lam, "--cpc-target", "mu", "--cpc-neg-mode", "xbatch"],
            },
            {
                "name": "fix2_pre_tr",
                "gpu": 0,
                "extra": ["--mode", "cpc", "--lambda-cpc", lam, "--cpc-target", "pre_tr", "--cpc-neg-mode", "same"],
            },
            {
                "name": "fix3_both_xbatch",
                "gpu": 1,
                "extra": ["--mode", "cpc", "--lambda-cpc", lam, "--cpc-target", "pre_tr", "--cpc-neg-mode", "xbatch"],
            },
            {
                "name": "fix4_pre_tr_mixed",
                "gpu": 1,
                "extra": ["--mode", "cpc", "--lambda-cpc", lam, "--cpc-target", "pre_tr", "--cpc-neg-mode", "mixed"],
            },
        ]
    else:
        jobs = [
            {
                "name": "runA_none",
                "gpu": 0,
                "extra": ["--mode", "none"],
            },
            {
                "name": "runB_wavlm",
                "gpu": 0,
                "extra": ["--mode", "wavlm", "--lambda-wavlm", str(args.lambda_wavlm)],
            },
            {
                "name": f"runC_cpc_{args.lambda_cpc}",
                "gpu": 1,
                "extra": ["--mode", "cpc", "--lambda-cpc", str(args.lambda_cpc)],
            },
        ]
        if args.grid == "4run":
            jobs.append(
                {
                    "name": f"runC_cpc_{args.lambda_cpc_alt}",
                    "gpu": 1,
                    "extra": ["--mode", "cpc", "--lambda-cpc", str(args.lambda_cpc_alt)],
                }
            )

    procs: list[tuple[dict, subprocess.Popen, object]] = []

    def _cleanup(signum, frame):
        print("\n[launch] Caught signal, terminating child runs...", flush=True)
        for _, proc, _ in procs:
            if proc.poll() is None:
                proc.terminate()
        sys.exit(1)

    signal.signal(signal.SIGINT, _cleanup)
    signal.signal(signal.SIGTERM, _cleanup)

    for job in jobs:
        log_path = out_dir / f"{job['name']}.log"
        cmd = [
            py,
            "-u",
            str(script_dir / "train.py"),
            "--run-name",
            job["name"],
            "--out-dir",
            str(out_dir),
            "--data-dir",
            args.data_dir,
            "--train-split",
            args.train_split,
            "--init-checkpoint",
            str(init_ckpt),
            "--model-size",
            args.model_size,
            "--steps",
            str(args.steps),
            "--batch-size",
            str(args.batch_size),
            "--grad-accum",
            str(args.grad_accum),
            "--eval-every",
            str(args.eval_every),
            "--eval-steps",
            args.eval_steps,
            "--log-every",
            str(args.log_every),
            "--seed",
            str(args.seed),
            "--num-workers",
            str(args.num_workers),
            "--hf-cache",
            hf_cache,
            "--wandb-project",
            args.wandb_project,
            "--wandb-group",
            args.wandb_group or out_dir.name,
            "--wandb-dir",
            str(out_dir / "wandb"),
            "--device",
            "cuda:0",  # pinned via CUDA_VISIBLE_DEVICES below
            *job["extra"],
        ]
        if args.eval_at_zero:
            cmd.append("--eval-at-zero")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(job["gpu"])
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"

        log_fp = open(log_path, "w")
        print(f"[launch] Starting {job['name']} on GPU {job['gpu']} -> {log_path}", flush=True)
        proc = subprocess.Popen(cmd, env=env, stdout=log_fp, stderr=subprocess.STDOUT)
        procs.append((job, proc, log_fp))
        time.sleep(1.0)

    print(f"[launch] All {len(procs)} runs launched! Waiting for completion...", flush=True)
    failed = []
    for job, proc, log_fp in procs:
        rc = proc.wait()
        log_fp.close()
        status = "OK" if rc == 0 else f"FAILED (rc={rc})"
        print(f"[launch] {job['name']} (GPU {job['gpu']}) finished: {status}", flush=True)
        if rc != 0:
            failed.append(job["name"])

    # Print comparison summary
    subprocess.run([py, str(script_dir / "compare.py"), "--exp-dir", str(out_dir)], check=False)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
