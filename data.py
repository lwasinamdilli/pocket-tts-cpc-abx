"""Dataset preparation and deterministic audio crop loading for LibriSpeech.

Stores downloaded audio in /dev/shm/abx_data by default (avoiding small root overlay).
Guarantees bit-for-bit identical audio order and random 4-second crops across Runs A, B, C
by indexing crops deterministically from (seed, global_sample_idx).
"""

from __future__ import annotations

import argparse
import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import Dataset


DEFAULT_DATA_DIR = "/dev/shm/abx_data"

URLS = {
    "abx": "https://dl.fbaipublicfiles.com/librilight/data/ABX_data.tgz",
    "dev-clean": "https://openslr.elda.org/resources/12/dev-clean.tar.gz",
    "train-clean-100": "https://openslr.elda.org/resources/12/train-clean-100.tar.gz",
}


def download_and_extract(name: str, data_dir: str = DEFAULT_DATA_DIR) -> Path:
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if name == "abx":
        marker = root / "ABX_data" / "dev-clean.item"
    else:
        marker = root / "LibriSpeech" / name

    if marker.exists():
        print(f"[data] {name} already present at {marker}")
        return marker

    url = URLS[name]
    archive = root / os.path.basename(url)
    if not archive.exists():
        print(f"[data] Downloading {name} from {url} -> {archive} ...")
        tmp = archive.with_suffix(archive.suffix + ".part")

        def _reporthook(count, block_size, total_size):
            if total_size > 0 and count % 2000 == 0:
                pct = min(100.0, 100.0 * count * block_size / total_size)
                mb = count * block_size / 1e6
                print(f"  {name}: {mb:.1f} MB ({pct:.1f}%)", flush=True)

        urllib.request.urlretrieve(url, tmp, reporthook=_reporthook)
        tmp.rename(archive)

    print(f"[data] Extracting {archive} -> {root} ...")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(root)
    # Remove archive after extraction to keep /dev/shm tidy
    archive.unlink(missing_ok=True)
    print(f"[data] Ready: {marker}")
    return marker


def list_audio_files(split_dir: str | Path) -> list[Path]:
    split_dir = Path(split_dir)
    files = sorted(
        p for p in split_dir.rglob("*") if p.suffix.lower() in (".flac", ".wav")
    )
    if not files:
        raise FileNotFoundError(f"No .flac/.wav files found under {split_dir}")
    return files


def load_wav_24k(path: str | Path, target_sr: int = 24000) -> np.ndarray:
    """Load mono float32 audio and resample to 24 kHz (exact 3/2 polyphase for 16 kHz)."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        if sr == 16000 and target_sr == 24000:
            wav = resample_poly(wav, 3, 2).astype(np.float32)
        else:
            from math import gcd
            g = gcd(sr, target_sr)
            wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return np.clip(wav, -1.0, 1.0)


def build_crop_index(
    files: list[Path], min_duration_sec: float = 4.0
) -> list[tuple[Path, int, int]]:
    """Return [(path, num_frames_orig, sr)] for files >= min_duration_sec."""
    entries: list[tuple[Path, int, int]] = []
    for p in files:
        info = sf.info(str(p))
        if info.frames / info.samplerate >= min_duration_sec:
            entries.append((p, info.frames, info.samplerate))
    if not entries:
        raise RuntimeError(
            f"No audio files >= {min_duration_sec}s found (checked {len(files)} files)."
        )
    return entries


class DeterministicCropDataset(Dataset):
    """Deterministic step-indexed equal-length audio crop dataset (no padding).

    Every index `idx` maps purely via `seed + idx` to a (file_idx, crop_start),
    so Runs A, B, and C see the exact same sequence of waveforms and crops regardless
    of DataLoader worker count or auxiliary-loss RNG calls.
    """

    def __init__(
        self,
        split_dir: str | Path,
        crop_sec: float = 4.0,
        sample_rate: int = 24000,
        total_samples: int = 1_000_000,
        seed: int = 42,
        return_speaker: bool = False,
    ):
        self.sample_rate = sample_rate
        self.crop_samples = int(round(crop_sec * sample_rate))
        assert self.crop_samples % 1920 == 0, (
            f"crop_samples={self.crop_samples} must be a multiple of 1920 (80 ms frame)"
        )
        self.total_samples = total_samples
        self.seed = seed
        self.return_speaker = return_speaker

        files = list_audio_files(split_dir)
        # Keep only files >= crop_sec so crops never need padding
        self.entries = build_crop_index(files, min_duration_sec=crop_sec + 0.05)

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        file_idx = int(rng.integers(0, len(self.entries)))
        path, n_orig, sr_orig = self.entries[file_idx]

        # Read only the needed slice (+ small margin for polyphase edge) from disk
        needed_orig = int(np.ceil(self.crop_samples * sr_orig / self.sample_rate))
        margin = int(0.05 * sr_orig)
        read_len = min(n_orig, needed_orig + 2 * margin)
        max_start = max(0, n_orig - read_len)
        start_orig = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

        wav, sr = sf.read(
            str(path),
            start=start_orig,
            frames=read_len,
            dtype="float32",
            always_2d=False,
        )
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != self.sample_rate:
            if sr == 16000 and self.sample_rate == 24000:
                wav = resample_poly(wav, 3, 2).astype(np.float32)
            else:
                from math import gcd
                g = gcd(sr, self.sample_rate)
                wav = resample_poly(wav, self.sample_rate // g, sr // g).astype(np.float32)

        # Trim margin and take exact crop_samples
        margin_24k = int(round(margin * self.sample_rate / sr_orig))
        if len(wav) >= margin_24k + self.crop_samples:
            wav = wav[margin_24k : margin_24k + self.crop_samples]
        elif len(wav) >= self.crop_samples:
            wav = wav[: self.crop_samples]
        else:
            # Should not happen given min_duration_sec, safeguard only
            wav = np.pad(wav, (0, self.crop_samples - len(wav)))

        wav = np.clip(wav, -1.0, 1.0)
        wav_t = torch.from_numpy(wav).unsqueeze(0)  # [1, crop_samples]
        if self.return_speaker:
            spk_id = int(path.stem.split("-")[0])
            return wav_t, spk_id
        return wav_t


def main():
    parser = argparse.ArgumentParser(description="Prepare LibriSpeech + Libri-Light ABX data.")
    parser.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["abx", "dev-clean", "train-clean-100"],
        choices=["abx", "dev-clean", "train-clean-100"],
    )
    args = parser.parse_args()
    for s in args.splits:
        download_and_extract(s, args.data_dir)


if __name__ == "__main__":
    main()
