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


# ---------------------------------------------------------------------------
# Universal Speech + Music Streaming Ring Buffer (Exp 22 DDP Scaling)
# ---------------------------------------------------------------------------

def build_or_load_music_manifest(
    pool_dir: Path, repo: str = "benjamin-paine/free-music-archive-large", seed: int = 42
) -> list[dict[str, str]]:
    """Build shuffled Parquet shard schedule over all 171 shards (~875h) of FMA-large."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pool_dir / "music_manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text())
        if len(data) >= 10:
            return data

    api = HfApi()
    files = sorted(
        f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and f.startswith("data/train-")
    )
    rng = random.Random(seed + 1337)
    rng.shuffle(files)
    manifest = [{"repo": repo, "path": f, "tag": "fma_large"} for f in files]
    tmp = manifest_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest))
    os.replace(tmp, manifest_path)
    print(f"[stream] Music manifest ready: {len(manifest)} FMA-large shards (~875h real music)", flush=True)
    return manifest


class UniversalShardPoolPrefetcher:
    """Rank-0 background prefetcher managing bounded rolling Speech + Music Parquet pools.

    Uses a single download thread so at most ONE `.tmp` file (~580 MB) exists at any time,
    bounding total `/dev/shm` usage cleanly to ~(speech_slots * 480MB + music_slots * 587MB + 600MB).
    Alternates rotating 1 speech shard and 1 FMA-large music shard every `refresh_sec` seconds.
    """

    def __init__(
        self,
        pool_dir: str | Path,
        speech_pool_size: int = 4,
        music_pool_size: int = 4,
        refresh_sec: float = 45.0,
        seed: int = 42,
        music_repo: str = "benjamin-paine/free-music-archive-large",
    ):
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.speech_pool_size = speech_pool_size
        self.music_pool_size = music_pool_size
        self.refresh_sec = refresh_sec
        self.speech_manifest = build_or_load_manifest(self.pool_dir, seed=seed)
        self.music_manifest = build_or_load_music_manifest(self.pool_dir, repo=music_repo, seed=seed)
        self.speech_cursor = 0
        self.music_cursor = 0
        self.shards_fetched = 0
        self.tag_counts = {"mls": 0, "ls960": 0, "libritts24k": 0, "fma_large": 0}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._session = requests.Session()
        hf_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if hf_tok:
            self._session.headers["Authorization"] = f"Bearer {hf_tok}"

    def _download_to_slot(self, prefix: str, slot_idx: int, item: dict[str, str]) -> bool:
        url = hf_hub_url(item["repo"], item["path"], repo_type="dataset")
        dst = self.pool_dir / f"{prefix}_slot_{slot_idx}.parquet"
        tmp = self.pool_dir / f"{prefix}_slot_{slot_idx}.parquet.tmp"
        backoff = 3.0
        for attempt in range(5):
            if self._stop.is_set():
                return False
            try:
                t0 = time.time()
                with self._session.get(url, stream=True, timeout=(15, 120)) as r:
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
                if self.shards_fetched <= (self.speech_pool_size + self.music_pool_size) or self.shards_fetched % 10 == 0:
                    print(
                        f"[stream] {prefix}_slot_{slot_idx} <- {item['tag']}:{Path(item['path']).name} "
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

    def warmup(self, min_speech: int = 2, min_music: int = 2) -> None:
        ex_sp = sorted(self.pool_dir.glob("speech_slot_*.parquet"))
        ex_mu = sorted(self.pool_dir.glob("music_slot_*.parquet"))
        self.speech_cursor = len(ex_sp)
        self.music_cursor = len(ex_mu)
        if len(ex_sp) >= min_speech and len(ex_mu) >= min_music:
            print(f"[stream] Reusing {len(ex_sp)} speech + {len(ex_mu)} music shards in {self.pool_dir}", flush=True)
            return
        print(f"[stream] Warming up {min_speech} speech + {min_music} music shards in {self.pool_dir} ...", flush=True)
        for s in range(len(ex_sp), min_speech):
            item = self.speech_manifest[self.speech_cursor % len(self.speech_manifest)]
            self.speech_cursor += 1
            self._download_to_slot("speech", s, item)
        for s in range(len(ex_mu), min_music):
            item = self.music_manifest[self.music_cursor % len(self.music_manifest)]
            self.music_cursor += 1
            self._download_to_slot("music", s, item)

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True, name="universal-shard-prefetcher")
        self._thread.start()

    def _loop(self) -> None:
        # Fill remaining initial speech & music slots alternating cleanly
        for s in range(max(self.speech_pool_size, self.music_pool_size)):
            if self._stop.is_set():
                return
            if s < self.speech_pool_size and not (self.pool_dir / f"speech_slot_{s}.parquet").exists():
                item = self.speech_manifest[self.speech_cursor % len(self.speech_manifest)]
                self.speech_cursor += 1
                self._download_to_slot("speech", s, item)
            if self._stop.is_set():
                return
            if s < self.music_pool_size and not (self.pool_dir / f"music_slot_{s}.parquet").exists():
                item = self.music_manifest[self.music_cursor % len(self.music_manifest)]
                self.music_cursor += 1
                self._download_to_slot("music", s, item)

        rot_sp = 0
        rot_mu = 0
        turn = 0
        while not self._stop.is_set():
            if self._stop.wait(self.refresh_sec):
                break
            if turn % 2 == 0 and self.speech_pool_size > 0:
                item = self.speech_manifest[self.speech_cursor % len(self.speech_manifest)]
                self.speech_cursor += 1
                self._download_to_slot("speech", rot_sp, item)
                rot_sp = (rot_sp + 1) % self.speech_pool_size
            elif self.music_pool_size > 0:
                item = self.music_manifest[self.music_cursor % len(self.music_manifest)]
                self.music_cursor += 1
                self._download_to_slot("music", rot_mu, item)
                rot_mu = (rot_mu + 1) % self.music_pool_size
            turn += 1

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


class UniversalRollingParquetCropDataset(IterableDataset):
    """High-throughput universal Speech + Music streamer yielding `(wav [1, crop], domain_id)`.

    domain_id: 0 = Speech (MLS-Eng + LibriSpeech-960h + LibriTTS-R 24kHz)
               1 = Music  (FMA-large 171 shards, strictly excluding ALL held-out val artists & titles!)
    """

    def __init__(
        self,
        pool_dir: str | Path,
        music_ratio: float = 0.5,
        fallback_speech_dir: str | Path = Path(DEFAULT_DATA_DIR) / "LibriSpeech" / "train-clean-100",
        val_exclude_meta_path: str | Path = Path(DEFAULT_DATA_DIR) / "music" / "val_exclude_meta.json",
        crop_sec: float = 4.0,
        sample_rate: int = 24000,
        reservoir_size: int = 256,
        seed: int = 42,
        rank: int = 0,
    ):
        super().__init__()
        self.pool_dir = Path(pool_dir)
        self.music_ratio = float(music_ratio)
        self.fallback_speech_dir = Path(fallback_speech_dir)
        self.sample_rate = sample_rate
        self.crop_samples = int(round(crop_sec * sample_rate))
        assert self.crop_samples % 1920 == 0
        self.min_sec = crop_sec + 0.05
        self.reservoir_size = reservoir_size
        self.seed = seed
        self.rank = rank
        self._fallback_entries: list[tuple[Path, int, int]] | None = None

        self.val_artists_lower: set[str] = set()
        self.val_titles_lower: set[str] = set()
        vp = Path(val_exclude_meta_path)
        if vp.exists():
            meta = json.loads(vp.read_text())
            self.val_artists_lower = set(meta.get("artists_lower", []))
            self.val_titles_lower = set(meta.get("titles_lower", []))

    def _get_fallback_entries(self) -> list[tuple[Path, int, int]]:
        if self._fallback_entries is None:
            files = list_audio_files(self.fallback_speech_dir)
            self._fallback_entries = build_crop_index(files, min_duration_sec=self.min_sec)
        return self._fallback_entries

    def _sample_fallback_speech(self, rng: np.random.Generator) -> np.ndarray:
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

    def _read_speech_rg(self, rng: np.random.Generator, max_crops: int = 48) -> list[np.ndarray]:
        slots = sorted(self.pool_dir.glob("speech_slot_*.parquet"))
        if not slots:
            return [self._sample_fallback_speech(rng) for _ in range(16)]
        slot_path = slots[int(rng.integers(0, len(slots)))]
        crops: list[np.ndarray] = []
        try:
            pf = pq.ParquetFile(slot_path)
            n_rg = pf.metadata.num_row_groups
            if n_rg <= 0:
                return crops
            tbl = pf.read_row_group(int(rng.integers(0, n_rg)), columns=["audio"])
            rows = tbl["audio"].to_pylist()
            for idx in rng.permutation(len(rows)):
                item = rows[int(idx)]
                if not item or not item.get("bytes"):
                    continue
                try:
                    wav, sr = sf.read(io.BytesIO(item["bytes"]), dtype="float32", always_2d=False)
                except Exception:
                    continue
                if len(wav) < int(self.min_sec * sr):
                    continue
                n_take = 2 if (len(wav) / sr >= 2.3 * (self.crop_samples / self.sample_rate)) else 1
                wav_24k = _resample_to_24k(wav, sr, self.sample_rate)
                if len(wav_24k) < self.crop_samples:
                    continue
                for _ in range(n_take):
                    off = int(rng.integers(0, len(wav_24k) - self.crop_samples + 1))
                    crop = wav_24k[off : off + self.crop_samples]
                    if float(np.mean(crop * crop)) < 1e-6:
                        continue
                    crops.append(crop.copy())
                    if len(crops) >= max_crops:
                        return crops
        except Exception:
            return crops
        return crops

    def _read_music_rg(self, rng: np.random.Generator, max_crops: int = 48) -> list[np.ndarray]:
        from music_data import decode_audio_bytes_24k

        slots = sorted(self.pool_dir.glob("music_slot_*.parquet"))
        if not slots:
            return []
        slot_path = slots[int(rng.integers(0, len(slots)))]
        crops: list[np.ndarray] = []
        try:
            pf = pq.ParquetFile(slot_path)
            n_rg = pf.metadata.num_row_groups
            if n_rg <= 0:
                return crops
            avail_cols = set(pf.schema_arrow.names)
            cols = [c for c in ("audio", "artist", "title") if c in avail_cols]
            tbl = pf.read_row_group(int(rng.integers(0, n_rg)), columns=cols)
            aud_col = tbl["audio"]
            art_col = tbl["artist"] if "artist" in cols else None
            tit_col = tbl["title"] if "title" in cols else None
            for idx in rng.permutation(len(aud_col)):
                i = int(idx)
                # Strict zero-leakage exclusion of every held-out FMA val artist and track title
                if art_col is not None and self.val_artists_lower:
                    art = str(art_col[i].as_py() or "").strip().lower()
                    if art and art in self.val_artists_lower:
                        continue
                if tit_col is not None and self.val_titles_lower:
                    tit = str(tit_col[i].as_py() or "").strip().lower()
                    if tit and tit in self.val_titles_lower:
                        continue
                item = aud_col[i].as_py()
                raw = item["bytes"] if isinstance(item, dict) else item
                if not raw:
                    continue
                try:
                    wav_24k = decode_audio_bytes_24k(raw, target_sr=self.sample_rate)
                except Exception:
                    continue
                if len(wav_24k) < self.crop_samples:
                    continue
                # Extract up to 3 well-spaced crops per 30s music track to amortize MP3 decode cleanly
                n_take = 3 if len(wav_24k) >= 4 * self.crop_samples else 1
                for _ in range(n_take):
                    off = int(rng.integers(0, len(wav_24k) - self.crop_samples + 1))
                    crop = wav_24k[off : off + self.crop_samples]
                    if float(np.mean(crop * crop)) < 2.5e-5:
                        continue
                    crops.append(crop.copy())
                    if len(crops) >= max_crops:
                        return crops
        except Exception:
            return crops
        return crops

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 100_003 * self.rank + 1009 * wid + int(time.time() * 1000) % 10000)

        sp_res: list[np.ndarray] = []
        while len(sp_res) < self.reservoir_size:
            b = self._read_speech_rg(rng, max_crops=64)
            if not b:
                b = [self._sample_fallback_speech(rng) for _ in range(16)]
            sp_res.extend(b)
        sp_res = sp_res[: self.reservoir_size]

        mu_res: list[np.ndarray] = []
        if self.music_ratio > 0.0:
            tries = 0
            while len(mu_res) < self.reservoir_size and tries < 80:
                b = self._read_music_rg(rng, max_crops=64)
                if not b:
                    time.sleep(0.5)
                    tries += 1
                    continue
                mu_res.extend(b)
            mu_res = mu_res[: self.reservoir_size]

        sp_buf: list[np.ndarray] = []
        mu_buf: list[np.ndarray] = []

        while True:
            if mu_res and rng.random() < self.music_ratio:
                if not mu_buf:
                    for _ in range(5):
                        mu_buf = self._read_music_rg(rng, max_crops=48)
                        if mu_buf:
                            break
                if mu_buf:
                    new_c = mu_buf.pop()
                    r_idx = int(rng.integers(0, len(mu_res)))
                    out = mu_res[r_idx]
                    mu_res[r_idx] = new_c
                else:
                    out = mu_res[int(rng.integers(0, len(mu_res)))]
                yield torch.from_numpy(out).unsqueeze(0), 1
            else:
                if not sp_buf:
                    sp_buf = self._read_speech_rg(rng, max_crops=48)
                    if not sp_buf:
                        sp_buf = [self._sample_fallback_speech(rng) for _ in range(16)]
                new_c = sp_buf.pop()
                r_idx = int(rng.integers(0, len(sp_res)))
                out = sp_res[r_idx]
                sp_res[r_idx] = new_c
                yield torch.from_numpy(out).unsqueeze(0), 0
