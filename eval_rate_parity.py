"""Fair rate-parity ABX evaluation using upstream Libri-Light scorer (seed=0, max_size_group=10).

Evaluates checkpoints on:
  - Native grid (12.5 Hz or 25.0 Hz)
  - Common 25.0 Hz grid (12.5 Hz repeated 2x)
  - Common 50.0 Hz grid (12.5 Hz repeated 4x, 25.0 Hz repeated 2x)
matching /root/work/abx_audit/rate_notes.md exactly.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

sys.path.insert(0, "/root/abx")
sys.path.insert(0, "/root/work/abx_audit")

import importlib.util
import types

_dtw_so = "/tmp/ll-build/lib.linux-x86_64-cpython-312/ABX_src/ABX_src/dtw.cpython-312-x86_64-linux-gnu.so"
if os.path.exists(_dtw_so):
    # Pre-register compiled Cython dtw module without requiring pyximport
    _spec = importlib.util.spec_from_file_location("ABX_src.ABX_src.dtw", _dtw_so)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    sys.modules["ABX_src.ABX_src.dtw"] = _mod
else:
    import pyximport
    pyximport.install(
        setup_args={"include_dirs": np.get_include()},
        language_level=3,
        build_dir="/tmp/ll-build",
    )

try:
    import progressbar  # noqa: F401
except ModuleNotFoundError:
    _pb = types.ModuleType("progressbar")
    class _DummyBar:
        def __init__(self, *a, **k): pass
        def start(self): return self
        def update(self, *a, **k): pass
        def finish(self): pass
    _pb.ProgressBar = _DummyBar
    sys.modules["progressbar"] = _pb

import ll_local  # noqa: E402

from data import DEFAULT_DATA_DIR, list_audio_files, load_wav_24k  # noqa: E402
from mimi_vae import MimiVAEConfig, PocketMimiVAE  # noqa: E402


ITEM_FILE = "/dev/shm/abx_data/ABX_data/dev-clean.item"
_GLOBAL_FEATS: Dict[str, np.ndarray] = {}


@torch.inference_mode()
def extract_ema_latents(
    ckpt_path: str,
    wavs: List[Tuple[str, np.ndarray]],
    device: str = "cuda:1",
) -> Tuple[Dict[str, np.ndarray], float, int, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck.get("args", {})
    fr = float(ck.get("frame_rate", args.get("frame_rate", 12.5)))
    dsk = ck.get("downsample_kernel_size", args.get("downsample_kernel", None))
    if dsk is not None:
        dsk = int(dsk)
    model_size = ck.get("model_size", args.get("model_size", "pocket"))
    latent_dim = int(ck.get("latent_dim", args.get("latent_dim", 32)))
    context = int(ck.get("context", args.get("context", 250)))
    step = int(ck.get("step", -1))

    cfg = (
        MimiVAEConfig.pocket(frame_rate=fr, downsample_kernel_size=dsk, latent_dim=latent_dim, context=context)
        if model_size == "pocket"
        else MimiVAEConfig.calm_speech(frame_rate=fr, downsample_kernel_size=dsk, latent_dim=latent_dim, context=context)
    )
    model = PocketMimiVAE(cfg).to(device).eval()
    state = ck.get("ema_model", ck.get("model"))
    model.load_state_dict(state, strict=True)

    feats: Dict[str, np.ndarray] = {}
    for uid, w in wavs:
        x = torch.from_numpy(w)[None, None].to(device)
        mu, _ = model.encode_posterior(x)  # (1, T, D)
        feats[uid] = mu[0].float().cpu().numpy().copy()

    del model, ck
    torch.cuda.empty_cache()
    return feats, fr, (dsk if dsk is not None else int(round(2 * (200.0 / fr)))), step


def _score_one(job: Tuple[str, float, float, List[str]]) -> Tuple[str, float, float, Dict[str, float]]:
    torch.set_num_threads(1)
    name, native_hz, target_hz, modes = job
    d = _GLOBAL_FEATS[name]
    rep = int(round(target_hz / native_hz))
    assert rep >= 1 and abs(native_hz * rep - target_hz) < 1e-6
    random.seed(0)
    keys = sorted(d.keys())

    def loader(k: str) -> torch.Tensor:
        x = d[k]
        if rep > 1:
            x = np.repeat(x, rep, axis=0)
        return torch.from_numpy(x.copy())

    out = ll_local.ABX(
        loader,
        ITEM_FILE,
        [(k, k) for k in keys],
        "cosine",
        target_hz,
        modes,
        max_size_group=10,
    )
    return name, native_hz, target_hz, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--modes", default="within")
    ap.add_argument("ckpts", nargs="+", help="name=path pairs")
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    files = list_audio_files(Path(DEFAULT_DATA_DIR) / "LibriSpeech/dev-clean")
    t_load = time.monotonic()
    wavs = [(p.stem, load_wav_24k(p)) for p in files]
    print(f"Loaded {len(wavs)} dev-clean utterances in {time.monotonic()-t_load:.1f}s.", flush=True)

    meta = {}
    t0 = time.monotonic()
    for spec in args.ckpts:
        name, path = spec.split("=", 1)
        t1 = time.monotonic()
        feats, fr, dsk, step = extract_ema_latents(path, wavs, device=args.device)
        _GLOBAL_FEATS[name] = feats
        meta[name] = (fr, dsk, step)
        print(
            f"Extracted {name}: step={step} rate={fr}Hz K={dsk} "
            f"({len(feats)} utts, {time.monotonic()-t1:.1f}s)",
            flush=True,
        )

    jobs = []
    for name, (fr, _dsk, _step) in meta.items():
        for target_hz in (12.5, 25.0, 50.0):
            if target_hz >= fr - 1e-6:
                jobs.append((name, fr, target_hz, modes))

    print(f"Running {len(jobs)} upstream Libri-Light ABX evaluations in parallel...", flush=True)
    t2 = time.monotonic()
    results = []
    with get_context("fork").Pool(min(len(jobs), 12)) as pool:
        for res in pool.imap_unordered(_score_one, jobs):
            name, native_hz, target_hz, out = res
            print(
                f"  done: {name} ({native_hz}Hz -> {target_hz}Hz): "
                f"within={out['within']*100:.2f}% ({time.monotonic()-t2:.1f}s)",
                flush=True,
            )
            results.append(res)
    print(f"Scored all {len(jobs)} jobs in {time.monotonic()-t2:.1f}s (total {time.monotonic()-t0:.1f}s)\n", flush=True)

    by_name: Dict[str, Dict[float, Dict[str, float]]] = {}
    for name, _fr, target_hz, out in results:
        by_name.setdefault(name, {})[target_hz] = out

    header = f"{'Run':<26} {'Step':>6} {'Rate':>6} {'K':>3} | {'12.5Hz':>8} {'25Hz':>8} {'50Hz':>8}"
    print(header)
    print("-" * len(header))
    for name, (fr, dsk, step) in meta.items():
        r = by_name[name]
        def fmt(hz: float) -> str:
            if hz not in r:
                return "   --   "
            v = r[hz]["within"] * 100.0
            return f"{v:7.2f}%"
        print(f"{name:<26} {step:>6d} {fr:>5.1f}Hz {dsk:>3d} | {fmt(12.5):>8} {fmt(25.0):>8} {fmt(50.0):>8}")


if __name__ == "__main__":
    main()
