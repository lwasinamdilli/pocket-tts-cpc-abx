"""Multi-dataset streaming Parquet ring-buffer loader for scaled Pocket TTS training.

Streams ~45,500+ hours of open English speech from Hugging Face Parquet shards without
filling local disk (strict <= 4 GB rolling ring buffer in /dev/shm/abx_stream_pool/):
  - 45% parler-tts/mls_eng       (1,416 shards, ~44,000 hrs, 5,490+ speakers, 16 kHz Opus)
  - 35% openslr/librispeech_asr  (  126 shards,     960 hrs, 2,338 speakers, 16 kHz FLAC)
  - 20% mythicinfinity/libritts_r(  183 shards,     585 hrs, native 24 kHz studio WAV!)

Architecture:
  1. Rank 0 runs `ShardPoolPrefetcher` in a background thread:
     - Downloads `pool_size` (default 8, ~3.8 GB total) shards into `pool_dir/slot_{i}.parquet`
       via atomic `.tmp -> rename`, then silently rotates 1 fresh shard every `refresh_sec`
       (default 75s -> ~48 shards/hr -> ~900 hours of fresh speech streamed per hour, zero HF
       rate-limit spikes, exponential backoff on transient network errors).
  2. DataLoader workers on EVERY DDP rank run `RollingParquetCropDataset`:
     - Reads random row groups from active `slot_*.parquet` files into a 512-crop in-RAM
       shuffle reservoir per worker so every batch mixes all 3 datasets & hundreds of speakers
       with zero same-speaker clustering and zero network latency on the GPU path.
     - Automatically falls back to local `train-clean-100` if a slot is mid-swap or warming up.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import requests
import soundfile as sf
import torch
from huggingface_hub import HfApi, hf_hub_url
from scipy.signal import resample_poly
from torch.utils.data import IterableDataset, get_worker_info

from data import DEFAULT_DATA_DIR, build_crop_index, list_audio_files


def _resample_to_24k(wav: np.ndarray, sr: int, target_sr: int = 24000) -> np.ndarray:
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        if sr == 16000 and target_sr == 24000:
            wav = resample_poly(wav, 3, 2).astype(np.float32)
        else:
            g = math.gcd(sr, target_sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    else:
        wav = wav.astype(np.float32, copy=False)
    return np.clip(wav, -1.0, 1.0)


def build_or_load_manifest(pool_dir: Path, seed: int = 42) -> list[dict[str, str]]:
    """Build interleaved multi-dataset Parquet shard schedule (45% MLS, 35% LibriSpeech, 20% LibriTTS-R)."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pool_dir / "shard_manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text())
        if len(data) > 100:
            return data

    api = HfApi()
    ls_files = sorted(
        f
        for f in api.list_repo_files("openslr/librispeech_asr", repo_type="dataset")
        if f.endswith(".parquet")
        and (f.startswith("clean/train.100/") or f.startswith("clean/train.360/") or f.startswith("other/train.500/"))
    )
    mls_files = sorted(
        f
        for f in api.list_repo_files("parler-tts/mls_eng", repo_type="dataset")
        if f.endswith(".parquet") and f.startswith("data/train-")
    )
    ltts_files = sorted(
        f
        for f in api.list_repo_files("mythicinfinity/libritts_r", repo_type="dataset")
        if f.endswith(".parquet") and f.startswith("data/train.")
    )

    rng = random.Random(seed)
    rng.shuffle(ls_files)
    rng.shuffle(mls_files)
    rng.shuffle(ltts_files)

    # Interleave 20-slot pattern: 9 MLS (45%) + 7 LibriSpeech (35%) + 4 LibriTTS-R (20%)
    pattern = ["mls"] * 9 + ["ls"] * 7 + ["ltts"] * 4
    rng.shuffle(pattern)

    total_slots = max(len(mls_files) * 2, 2000)
    idx_mls = idx_ls = idx_ltts = 0
    manifest: list[dict[str, str]] = []
    for i in range(total_slots):
        kind = pattern[i % len(pattern)]
        if kind == "mls" and mls_files:
            manifest.append({"repo": "parler-tts/mls_eng", "path": mls_files[idx_mls % len(mls_files)], "tag": "mls"})
            idx_mls += 1
        elif kind == "ls" and ls_files:
            manifest.append({"repo": "openslr/librispeech_asr", "path": ls_files[idx_ls % len(ls_files)], "tag": "ls960"})
            idx_ls += 1
        elif ltts_files:
            manifest.append(
                {"repo": "mythicinfinity/libritts_r", "path": ltts_files[idx_ltts % len(ltts_files)], "tag": "libritts24k"}
            )
            idx_ltts += 1

    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest))
    os.replace(tmp, manifest_path)
    print(
        f"[stream] Manifest ready: {len(mls_files)} MLS + {len(ls_files)} LibriSpeech-960h + "
        f"{len(ltts_files)} LibriTTS-R-24kHz -> {len(manifest)} interleaved slots",
        flush=True,
    )
    return manifest


class ShardPoolPrefetcher:
    """Rank-0 background downloader managing a bounded rolling pool of Parquet shards."""

    def __init__(
        self,
        pool_dir: str | Path,
        pool_size: int = 8,
        refresh_sec: float = 70.0,
        seed: int = 42,
    ):
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.pool_size = pool_size
        self.refresh_sec = refresh_sec
        self.manifest = build_or_load_manifest(self.pool_dir, seed=seed)
        self.cursor = 0
        self.shards_fetched = 0
        self.tag_counts = {"mls": 0, "ls960": 0, "libritts24k": 0}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._session = requests.Session()
        hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if hf_tok:
            self._session.headers["Authorization"] = f"Bearer {hf_tok}"

    def _download_to_slot(self, slot_idx: int, item: dict[str, str]) -> bool:
        url = hf_hub_url(item["repo"], item["path"], repo_type="dataset")
        dst = self.pool_dir / f"slot_{slot_idx}.parquet"
        tmp = self.pool_dir / f"slot_{slot_idx}.parquet.tmp"
        backoff = 3.0
        for attempt in range(5):
            if self._stop.is_set():
                return False
            try:
                t0 = time.time()
                with self._session.get(url, stream=True, timeout=(15, 90)) as r:
                    if r.status_code == 429:
                        wait = min(120.0, backoff * 4.0)
                        print(f"[stream] HTTP 429 on {item['path']}, sleeping {wait:.0f}s", flush=True)
                        time.sleep(wait)
                        backoff *= 2.0
                        continue
                    r.raise_for_status()
                    with open(tmp, "wb") as fp:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            if self._stop.is_set():
                                tmp.unlink(missing_ok=True)
                                return False
                            if chunk:
                                fp.write(chunk)
                # Validate readable Parquet before atomic swap
                pf = pq.ParquetFile(tmp)
                n_rows = pf.metadata.num_rows
                if n_rows <= 0:
                    raise ValueError("Empty parquet shard")
                os.replace(tmp, dst)
                dt = time.time() - t0
                mb = dst.stat().st_size / 1e6
                self.shards_fetched += 1
                self.tag_counts[item["tag"]] = self.tag_counts.get(item["tag"], 0) + 1
                self._write_status(last_item=item, mb=mb, dt=dt, n_rows=n_rows)
                if self.shards_fetched <= self.pool_size or self.shards_fetched % 10 == 0:
                    print(
                        f"[stream] slot_{slot_idx} <- {item['tag']}:{Path(item['path']).name} "
                        f"({mb:.0f} MB, {n_rows} rows, {mb/max(dt,0.1):.1f} MB/s) | total={self.shards_fetched} {self.tag_counts}",
                        flush=True,
                    )
                return True
            except Exception as e:
                tmp.unlink(missing_ok=True)
                if attempt == 4:
                    print(f"[stream] FAILED {item['path']} after 5 tries: {e}", flush=True)
                    return False
                time.sleep(backoff)
                backoff = min(60.0, backoff * 2.0)
        return False

    def _write_status(self, last_item: dict[str, str], mb: float, dt: float, n_rows: int) -> None:
        status = {
            "shards_fetched": self.shards_fetched,
            "tag_counts": self.tag_counts,
            "last": f"{last_item['tag']}:{Path(last_item['path']).name}",
            "last_mb": round(mb, 1),
            "last_sec": round(dt, 1),
            "last_rows": n_rows,
            "updated_ts": time.time(),
        }
        st_path = self.pool_dir / "pool_status.json"
        tmp = self.pool_dir / "pool_status.json.tmp"
        tmp.write_text(json.dumps(status))
        os.replace(tmp, st_path)

    def warmup(self, min_ready: int = 3) -> None:
        """Ensure at least `min_ready` diverse shards exist in pool_dir before training starts."""
        existing = sorted(self.pool_dir.glob("slot_*.parquet"))
        if len(existing) >= min_ready:
            print(f"[stream] Reusing {len(existing)} existing shards in {self.pool_dir}", flush=True)
            self.cursor = len(existing)
            return
        print(f"[stream] Warming up {min_ready} initial shards in {self.pool_dir} ...", flush=True)
        for s in range(min_ready):
            item = self.manifest[self.cursor % len(self.manifest)]
            self.cursor += 1
            self._download_to_slot(s, item)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True, name="shard-prefetcher")
        self._thread.start()

    def _loop(self) -> None:
        # First fill remaining slots 0..pool_size-1 immediately
        for s in range(self.pool_size):
            if self._stop.is_set():
                return
            if not (self.pool_dir / f"slot_{s}.parquet").exists():
                item = self.manifest[self.cursor % len(self.manifest)]
                self.cursor += 1
                self._download_to_slot(s, item)

        # Then continuously rotate oldest slot every refresh_sec
        rot_slot = 0
        while not self._stop.is_set():
            if self._stop.wait(self.refresh_sec):
                break
            item = self.manifest[self.cursor % len(self.manifest)]
            self.cursor += 1
            self._download_to_slot(rot_slot, item)
            rot_slot = (rot_slot + 1) % self.pool_size

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


class RollingParquetCropDataset(IterableDataset):
    """High-throughput shuffled 4s 24 kHz crop streamer reading from the rolling Parquet pool.

    Each DataLoader worker keeps a 512-crop in-RAM shuffle reservoir fed by random row groups
    from all active slots in `pool_dir`, breaking within-shard speaker order and avoiding any
    GPU stalls even while Rank 0 atomically swaps shards in the background.
    """

    def __init__(
        self,
        pool_dir: str | Path,
        fallback_dir: str | Path = Path(DEFAULT_DATA_DIR) / "LibriSpeech" / "train-clean-100",
        crop_sec: float = 4.0,
        sample_rate: int = 24000,
        reservoir_size: int = 512,
        seed: int = 42,
        rank: int = 0,
    ):
        super().__init__()
        self.pool_dir = Path(pool_dir)
        self.fallback_dir = Path(fallback_dir)
        self.sample_rate = sample_rate
        self.crop_samples = int(round(crop_sec * sample_rate))
        assert self.crop_samples % 1920 == 0
        self.min_sec = crop_sec + 0.05
        self.reservoir_size = reservoir_size
        self.seed = seed
        self.rank = rank
        self._fallback_entries: list[tuple[Path, int, int]] | None = None

    def _get_fallback_entries(self) -> list[tuple[Path, int, int]]:
        if self._fallback_entries is None:
            files = list_audio_files(self.fallback_dir)
            self._fallback_entries = build_crop_index(files, min_duration_sec=self.min_sec)
        return self._fallback_entries

    def _sample_fallback_crop(self, rng: np.random.Generator) -> np.ndarray:
        entries = self._get_fallback_entries()
        for _ in range(10):
            path, n_orig, sr_orig = entries[int(rng.integers(0, len(entries)))]
            needed = int(math.ceil(self.crop_samples * sr_orig / self.sample_rate))
            margin = int(0.05 * sr_orig)
            read_len = min(n_orig, needed + 2 * margin)
            start = int(rng.integers(0, max(1, n_orig - read_len + 1)))
            try:
                wav, sr = sf.read(str(path), start=start, frames=read_len, dtype="float32", always_2d=False)
                wav = _resample_to_24k(wav, sr, self.sample_rate)
                if len(wav) >= self.crop_samples:
                    off = int(rng.integers(0, len(wav) - self.crop_samples + 1))
                    return wav[off : off + self.crop_samples]
            except Exception:
                continue
        return np.zeros(self.crop_samples, dtype=np.float32)

    def _read_random_row_group_crops(
        self, rng: np.random.Generator, max_crops: int = 48
    ) -> list[np.ndarray]:
        slots = sorted(self.pool_dir.glob("slot_*.parquet"))
        if not slots:
            return [self._sample_fallback_crop(rng) for _ in range(16)]

        slot_path = slots[int(rng.integers(0, len(slots)))]
        crops: list[np.ndarray] = []
        try:
            pf = pq.ParquetFile(slot_path)
            n_rg = pf.metadata.num_row_groups
            if n_rg <= 0:
                return crops
            rg_idx = int(rng.integers(0, n_rg))
            tbl = pf.read_row_group(rg_idx, columns=["audio"])
            rows = tbl["audio"].to_pylist()
            order = rng.permutation(len(rows))
            for idx in order:
                item = rows[int(idx)]
                if not item or not item.get("bytes"):
                    continue
                try:
                    wav, sr = sf.read(io.BytesIO(item["bytes"]), dtype="float32", always_2d=False)
                except Exception:
                    continue
                if len(wav) < int(self.min_sec * sr):
                    continue
                # Extract up to 2 random crops from long >= 10s clips so fast decode amortizes cleanly
                n_take = 2 if (len(wav) / sr >= 2.3 * (self.crop_samples / self.sample_rate)) else 1
                wav_24k = _resample_to_24k(wav, sr, self.sample_rate)
                if len(wav_24k) < self.crop_samples:
                    continue
                for _ in range(n_take):
                    off = int(rng.integers(0, len(wav_24k) - self.crop_samples + 1))
                    crop = wav_24k[off : off + self.crop_samples]
                    # Skip pure silence / dead audio crops
                    if float(np.mean(crop * crop)) < 1e-6:
                        continue
                    crops.append(crop.copy())
                    if len(crops) >= max_crops:
                        return crops
        except Exception:
            # Slot may have just been atomically swapped; ignore and retry next call
            return crops
        return crops

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        # Distinct RNG stream per (rank, worker, epoch/restart)
        rng = np.random.default_rng(self.seed + 100_003 * self.rank + 1009 * wid + int(time.time() * 1000) % 10000)

        reservoir: list[np.ndarray] = []
        while len(reservoir) < self.reservoir_size:
            batch = self._read_random_row_group_crops(rng, max_crops=64)
            if not batch:
                batch = [self._sample_fallback_crop(rng) for _ in range(16)]
            reservoir.extend(batch)
        reservoir = reservoir[: self.reservoir_size]

        refill_buf: list[np.ndarray] = []
        while True:
            if not refill_buf:
                refill_buf = self._read_random_row_group_crops(rng, max_crops=48)
                if not refill_buf:
                    refill_buf = [self._sample_fallback_crop(rng) for _ in range(16)]
            new_crop = refill_buf.pop()
            # Reservoir swap -> uniform random draw across all active multi-dataset shards!
            r_idx = int(rng.integers(0, len(reservoir)))
            out = reservoir[r_idx]
            reservoir[r_idx] = new_crop
            yield torch.from_numpy(out).unsqueeze(0)  # [1, crop_samples]
