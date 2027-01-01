"""Music Parquet dataset & balanced Joint Speech+Music dataset for Exp 19 (Universal Audio Tokenizer).

Reads locally downloaded FMA-small Parquet shards (`/dev/shm/abx_data/music/train/*.parquet` and
`/dev/shm/abx_data/music/val/*.parquet`) lazily per DataLoader worker with an in-worker reservoir
of decoded 24 kHz mono tracks so training runs at full GPU speed with minimal RAM overhead.
"""
from __future__ import annotations

import io
import math
import random
from pathlib import Path
from typing import Iterator

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset, IterableDataset

from data import DEFAULT_DATA_DIR, list_audio_files, load_wav_24k

DEFAULT_MUSIC_DIR = "/dev/shm/abx_data/music"
DEFAULT_ENV_DIR = "/dev/shm/abx_data/env"


def decode_audio_bytes_24k(raw_bytes: bytes, target_sr: int = 24000) -> np.ndarray:
    """Decode MP3/FLAC/WAV bytes -> mono float32 waveform resampled cleanly to 24 kHz."""
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        g = math.gcd(int(sr), int(target_sr))
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    else:
        wav = wav.astype(np.float32)
    peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
    if peak > 1.0:
        wav = wav / peak
    return wav


def extract_non_silent_crop(
    wav: np.ndarray,
    crop_samples: int,
    rng: random.Random,
    max_tries: int = 5,
    min_rms: float = 0.005,
) -> np.ndarray:
    """Sample a random crop_samples window, preferring non-silent musical passages."""
    n = len(wav)
    if n < crop_samples:
        pad = crop_samples - n
        wav = np.pad(wav, (0, pad), mode="wrap" if n > 0 else "constant")
        n = len(wav)
    best = None
    best_rms = -1.0
    hi = max(0, n - crop_samples)
    for _ in range(max_tries):
        start = rng.randint(0, hi) if hi > 0 else 0
        seg = wav[start : start + crop_samples]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        if rms >= min_rms:
            return seg.copy()
        if rms > best_rms:
            best_rms = rms
            best = seg
    return best.copy() if best is not None else wav[:crop_samples].copy()


class MusicTrackIndex:
    """Lightweight index over all rows in a directory of Hugging Face Parquet music shards."""

    def __init__(self, shard_dir: str | Path):
        self.shard_dir = Path(shard_dir)
        self.shards = sorted(self.shard_dir.glob("*.parquet"))
        if not self.shards:
            raise FileNotFoundError(f"No .parquet music shards found in {self.shard_dir}")
        self.entries: list[tuple[Path, int, int]] = []  # (shard_path, row_group_idx, row_in_rg)
        for sp in self.shards:
            pf = pq.ParquetFile(sp)
            for rg in range(pf.num_row_groups):
                n_rows = pf.metadata.row_group(rg).num_rows
                for r in range(n_rows):
                    self.entries.append((sp, rg, r))
        self._pf_cache: dict[Path, pq.ParquetFile] = {}
        self._rg_cache: tuple[Path, int, list[bytes]] | None = None

    def __len__(self) -> int:
        return len(self.entries)

    def read_track_24k(self, idx: int, target_sr: int = 24000) -> np.ndarray:
        sp, rg, r = self.entries[idx]
        if self._rg_cache is None or self._rg_cache[0] != sp or self._rg_cache[1] != rg:
            pf = self._pf_cache.get(sp)
            if pf is None:
                pf = pq.ParquetFile(sp)
                self._pf_cache[sp] = pf
            tbl = pf.read_row_group(rg, columns=["audio"])
            aud_col = tbl["audio"]
            raw_list = []
            for k in range(len(aud_col)):
                item = aud_col[k].as_py()
                raw_list.append(item["bytes"] if isinstance(item, dict) else item)
            self._rg_cache = (sp, rg, raw_list)
        return decode_audio_bytes_24k(self._rg_cache[2][r], target_sr=target_sr)


class UniversalAudioCropDataset(IterableDataset):
    """Infinite shuffled stream of equal-length 24 kHz audio crops from Speech and/or Music.

    Supports:
      - `music_ratio = 1.0`: 100% Music (FMA-small Parquet shards)
      - `music_ratio = 0.5`: 50% Speech (LibriSpeech train-clean-100) + 50% Music
      - `music_ratio = 0.0`: 100% Speech (LibriSpeech train-clean-100)

    Each DataLoader worker keeps a small rotating pool of decoded music tracks (~64 x 30s
    = ~180 MB per worker) and draws 4-8 random crops per track before evicting, giving high
    diversity AND fast zero-stall GPU feeding without decoding 30s MP3s on every single crop!
    """

    def __init__(
        self,
        speech_dir: str | Path = Path(DEFAULT_DATA_DIR) / "LibriSpeech" / "train-clean-100",
        music_dir: str | Path = Path(DEFAULT_MUSIC_DIR) / "train",
        env_dir: str | Path = Path(DEFAULT_ENV_DIR) / "train",
        music_ratio: float = 0.5,
        env_ratio: float = 0.0,
        crop_sec: float = 4.0,
        sample_rate: int = 24000,
        seed: int = 42,
        music_pool_tracks: int = 48,
        crops_per_track: int = 6,
        env_pool_tracks: int = 64,
        env_crops_per_track: int = 3,
        return_domain: bool = False,
    ):
        super().__init__()
        self.speech_dir = Path(speech_dir)
        self.music_dir = Path(music_dir)
        self.env_dir = Path(env_dir)
        self.music_ratio = float(music_ratio)
        self.env_ratio = float(env_ratio)
        assert 0.0 <= self.music_ratio + self.env_ratio <= 1.0 + 1e-6, (
            f"music_ratio + env_ratio must be <= 1.0, got {self.music_ratio} + {self.env_ratio}"
        )
        self.speech_ratio = max(0.0, 1.0 - self.music_ratio - self.env_ratio)
        self.crop_samples = int(round(crop_sec * sample_rate))
        self.sample_rate = sample_rate
        self.seed = seed
        self.music_pool_tracks = music_pool_tracks
        self.crops_per_track = crops_per_track
        self.env_pool_tracks = env_pool_tracks
        self.env_crops_per_track = env_crops_per_track
        self.return_domain = return_domain

        self.speech_files: list[Path] = []
        if self.speech_ratio > 1e-6:
            all_sp = list_audio_files(self.speech_dir)
            # Filter to utterances long enough (or >= 4.0s; for 8s crops we concatenate two clips from same speaker!)
            self.speech_files = [p for p in all_sp if p.stat().st_size >= 60_000]
            if not self.speech_files:
                raise RuntimeError(f"No speech files found in {self.speech_dir}")
            # Group by speaker for seamless same-speaker concatenation when crop_sec > clip length (e.g. 8s crops)
            self.by_speaker: dict[str, list[Path]] = {}
            for p in self.speech_files:
                spk = p.stem.split("-")[0]
                self.by_speaker.setdefault(spk, []).append(p)

        self.music_shards: list[Path] = []
        if self.music_ratio > 1e-6:
            self.music_shards = sorted(self.music_dir.glob("*.parquet"))
            if not self.music_shards:
                raise FileNotFoundError(f"No music parquet shards in {self.music_dir}")

        self.env_shards: list[Path] = []
        if self.env_ratio > 1e-6:
            self.env_shards = sorted(self.env_dir.glob("*.parquet"))
            if not self.env_shards:
                raise FileNotFoundError(f"No environmental parquet shards in {self.env_dir}")

    def _sample_speech_crop(self, rng: random.Random) -> np.ndarray:
        """Sample a crop_samples speech segment; seamlessly concatenates same-speaker clips if crop_sec > clip len."""
        for _ in range(10):
            p = self.speech_files[rng.randrange(len(self.speech_files))]
            try:
                wav = load_wav_24k(p)
            except Exception:
                continue
            if len(wav) >= self.crop_samples:
                return extract_non_silent_crop(wav, self.crop_samples, rng, max_tries=3, min_rms=0.003)
            # Concatenate another utterance from the same speaker for long 8s crops
            spk = p.stem.split("-")[0]
            peers = self.by_speaker.get(spk, self.speech_files)
            chunks = [wav]
            total = len(wav)
            for _ in range(4):
                if total >= self.crop_samples:
                    break
                p2 = peers[rng.randrange(len(peers))]
                try:
                    w2 = load_wav_24k(p2)
                    chunks.append(w2)
                    total += len(w2)
                except Exception:
                    continue
            cat = np.concatenate(chunks, axis=0)
            if len(cat) >= self.crop_samples:
                return extract_non_silent_crop(cat, self.crop_samples, rng, max_tries=3, min_rms=0.003)
        return np.zeros(self.crop_samples, dtype=np.float32)

    def _parquet_track_generator(self, shard_list: list[Path], rng: random.Random) -> Iterator[np.ndarray]:
        """Yields decoded 24 kHz mono audio tracks by iterating shuffled Parquet shards & row-groups."""
        while True:
            shards = list(shard_list)
            rng.shuffle(shards)
            for sp in shards:
                try:
                    pf = pq.ParquetFile(sp)
                except Exception:
                    continue
                rgs = list(range(pf.num_row_groups))
                rng.shuffle(rgs)
                for rg in rgs:
                    try:
                        tbl = pf.read_row_group(rg, columns=["audio"])
                    except Exception:
                        continue
                    aud_col = tbl["audio"]
                    idxs = list(range(len(aud_col)))
                    rng.shuffle(idxs)
                    for idx in idxs:
                        item = aud_col[idx].as_py()
                        raw = item["bytes"] if isinstance(item, dict) else item
                        if not raw:
                            continue
                        try:
                            wav = decode_audio_bytes_24k(raw, target_sr=self.sample_rate)
                        except Exception:
                            continue
                        if len(wav) >= self.crop_samples:
                            yield wav

    def __iter__(self) -> Iterator[torch.Tensor | tuple[torch.Tensor, int]]:
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = random.Random(self.seed + 7919 * (wid + 1))

        music_gen = self._parquet_track_generator(self.music_shards, rng) if self.music_ratio > 1e-6 else None
        env_gen = self._parquet_track_generator(self.env_shards, rng) if self.env_ratio > 1e-6 else None
        music_pool: list[list] = []
        env_pool: list[list] = []

        def sample_from_pool(gen, pool, pool_size, uses_per_track, min_rms):
            assert gen is not None
            while len(pool) < pool_size:
                pool.append([next(gen), uses_per_track])
            slot = rng.randrange(len(pool))
            wav, rem = pool[slot]
            crop = extract_non_silent_crop(wav, self.crop_samples, rng, max_tries=4, min_rms=min_rms)
            rem -= 1
            if rem <= 0:
                pool[slot] = [next(gen), uses_per_track]
            else:
                pool[slot][1] = rem
            return crop

        while True:
            u = rng.random()
            if u < self.music_ratio:
                seg = sample_from_pool(music_gen, music_pool, self.music_pool_tracks, self.crops_per_track, 0.005)
                dom = 1
            elif u < self.music_ratio + self.env_ratio:
                seg = sample_from_pool(env_gen, env_pool, self.env_pool_tracks, self.env_crops_per_track, 0.003)
                dom = 2
            else:
                seg = self._sample_speech_crop(rng)
                dom = 0
            t = torch.from_numpy(seg).unsqueeze(0)  # [1, crop_samples]
            if self.return_domain:
                yield t, dom
            else:
                yield t


def load_heldout_music_clips(
    val_dir: str | Path = Path(DEFAULT_MUSIC_DIR) / "val",
    n_clips: int = 60,
    clip_sec: float = 6.0,
    sample_rate: int = 24000,
    exclude_train_artists_dir: str | Path | None = Path(DEFAULT_MUSIC_DIR) / "train",
) -> list[tuple[str, np.ndarray]]:
    """Deterministically load n_clips strictly artist-disjoint held-out 6s real music segments."""
    val_shards = sorted(Path(val_dir).glob("*.parquet"))
    if not val_shards:
        raise FileNotFoundError(f"No held-out music parquet shards in {val_dir}")

    train_artists: set[str] = set()
    if exclude_train_artists_dir is not None and Path(exclude_train_artists_dir).exists():
        for tp in sorted(Path(exclude_train_artists_dir).glob("*.parquet")):
            try:
                atbl = pq.read_table(tp, columns=["artist"])
                train_artists.update(str(a.as_py() or "") for a in atbl["artist"])
            except Exception:
                pass
    if not train_artists:
        for cand in (
            Path(val_dir).parent / "train_artists_fma_small.json",
            (Path(exclude_train_artists_dir).parent / "train_artists_fma_small.json")
            if exclude_train_artists_dir is not None
            else Path("/nonexistent"),
        ):
            if cand.exists():
                import json

                train_artists.update(json.loads(cand.read_text()))
                break
    train_artists.discard("")

    crop_samples = int(round(clip_sec * sample_rate))
    clips: list[tuple[str, np.ndarray]] = []
    pf = pq.ParquetFile(val_shards[0])
    cols = ["audio", "title", "artist"] if "artist" in pf.schema_arrow.names else ["audio", "title"]
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols)
        for i in range(len(tbl)):
            if train_artists and "artist" in cols:
                art = str(tbl["artist"][i].as_py() or "")
                if not art or art in train_artists:
                    continue
            item = tbl["audio"][i].as_py()
            raw = item["bytes"] if isinstance(item, dict) else item
            title = str(tbl["title"][i].as_py() or f"track_{len(clips)}")
            try:
                wav = decode_audio_bytes_24k(raw, target_sr=sample_rate)
            except Exception:
                continue
            if len(wav) < crop_samples + sample_rate * 2:
                continue
            mid = (len(wav) - crop_samples) // 2
            seg = wav[mid : mid + crop_samples]
            if float(np.sqrt(np.mean(seg * seg))) < 0.01:
                continue
            clean_name = "".join(c if c.isalnum() else "_" for c in title)[:24]
            clips.append((f"fma_{len(clips):03d}_{clean_name}", seg.astype(np.float32)))
            if len(clips) >= n_clips:
                return clips
    return clips


def load_heldout_esc50(
    esc_dir: str | Path = Path(DEFAULT_ENV_DIR) / "esc50",
    fold: int = 5,
    sample_rate: int = 24000,
) -> list[tuple[str, int, str, np.ndarray]]:
    """Load strictly held-out ESC-50 Fold `fold` (400 real 5s clips, 50 balanced classes x 8 clips)."""
    shards = sorted(Path(esc_dir).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No ESC-50 parquet shards in {esc_dir}")
    clips: list[tuple[str, int, str, np.ndarray]] = []
    target_len = 5 * sample_rate
    for sp in shards:
        pf = pq.ParquetFile(sp)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["filename", "fold", "target", "category", "audio"])
            for i in range(len(tbl)):
                if int(tbl["fold"][i].as_py()) != fold:
                    continue
                fname = str(tbl["filename"][i].as_py())
                tgt = int(tbl["target"][i].as_py())
                cat = str(tbl["category"][i].as_py())
                item = tbl["audio"][i].as_py()
                raw = item["bytes"] if isinstance(item, dict) else item
                wav = decode_audio_bytes_24k(raw, target_sr=sample_rate)
                if len(wav) >= target_len:
                    wav = wav[:target_len]
                else:
                    wav = np.pad(wav, (0, target_len - len(wav)))
                clips.append((fname, tgt, cat, wav.astype(np.float32)))
    clips.sort(key=lambda x: (x[1], x[0]))
    return clips
