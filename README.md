# Can Teacher-Free Objectives Replace WavLM in the Pocket TTS Tokenizer?

An empirical research log testing whether simple, teacher-free self-supervised losses (starting with CPC, then targeted fixes) can teach a **32-dimensional, 12.5 Hz continuous speech VAE** (the [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) / [CALM](https://arxiv.org/abs/2509.06926) Mimi tokenizer) speaker-invariant phonetic structure **without** distilling from a frozen pretrained teacher (WavLM-Large), while keeping audio reconstruction quality intact.

- Original research proposal: [PROPOSAL.md](PROPOSAL.md)
- W&B Project: `awarri/pocket-tts-cpc-abx`

---

## Experimental Setup (Held Fixed Across All Runs)

- **Architecture (`mimi_vae.py`):** Exact Pocket TTS continuous VAE (`20.58M` params; `10.27M` encoder + `10.31M` decoder):
  - Causal `SEANetEncoder` (`ratios=(6,5,4)`, `n_filters=64`, `dim=512`, `200 Hz`) → 2-layer causal RoPE+LayerScale Transformer (`context=250`, `layer_scale=0.01`) → causal `ConvDownsample1d(stride=16)` → **32-D Gaussian posterior (`mu`, `logvar`) at 12.5 Hz (80 ms/frame)**.
  - Reparameterized `z` → `DummyQuantizer(32→512)` → causal `ConvTrUpsample1d(stride=16)` → 2-layer causal Transformer → causal `SEANetDecoder` → `24 kHz` waveform.
- **Codec Losses (`losses.py`):** Audiocraft/Moshi Multi-Scale STFT Discriminator (`n_ffts=[1024, 2048, 512, 256, 128]`, hinge adv `4.0` + normalized L1 feature matching `4.0`), Multi-Scale Mel (`2.0`) + L1 (`0.1`), and Gaussian KL (`0.01`).
- **Training Data (`data.py`):** LibriSpeech `train-clean-100` (27,238 clips ≥ 4.05 s, resampled to 24 kHz, equal-length 4.0 s = 50-frame crops, zero padding). Every run uses the **exact same randomly initialized weights (`init_codec_s42.pt`)** and deterministic crop sequence (`seed=42`, effective batch size `16 = 8×2` in `bf16`, AdamW `lr=8e-4`, `betas=(0.5, 0.9)`, Transformer `wd=0.05`, EMA `0.99`).
- **Evaluation (`eval_abx.py`):** Held-out LibriSpeech `dev-clean` + official Libri-Light `dev-clean.item` (162,072 triphone items; `0.008%` skipped as `< 1` frame at 12.5 Hz). Measures **within-speaker & across-speaker ABX** (cosine + normalized DTW on the actual 32-D posterior means `mu`), **STOI**, **WavLM-SV speaker similarity**, **Mel-L1**, and **SI-SNR**.
- **Pre-training sanity checks (`checks.py`):** Verified strict `0.0` encoder & decoder causality, exact CPC `k=1, 2` targeting, and `ln(50) = 3.9120` equal-logits baseline before launching.

---

## Research Log: Where We Started → Where We Are

### Experiment 1 — Baseline Proposal: None (A) vs. WavLM (B) vs. Naive Same-Clip CPC (C)

Testing the original proposal verbatim: `GRU(32, 128)` + 2 linear heads (`k=1, 2`, temperature `0.1`, all 50 frames in the same 4 s crop as negatives) directly on the 32-D posterior mean `mu`.

**Results at Step 4,000 (`dev-clean`):**

| Run | Auxiliary Objective | Within ABX (↓) | Across ABX (↓) | Speaker Gap (↓) | STOI (↑) | SpkSim (↑) | Mel (↓) | CPC Acc (k1/k2) | Eff. Rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **A (`none`)** | None | 26.18% | 30.34% | 4.16% | 0.651 | 0.684 | 0.469 | — | 11.5 |
| **B (`wavlm`)** | Frozen WavLM-Large (`λ=25`) | **18.04%** | **22.02%** | 3.98% | **0.652** | **0.698** | **0.451** | — | 17.3 |
| **C (`cpc 0.1`)** | Same-clip CPC on `mu` (`λ=0.1`) | 33.79% | 36.97% | 3.18% | 0.649 | 0.658 | 0.486 | `100% / 100%` | 22.9 |
| **C (`cpc 0.3`)** | Same-clip CPC on `mu` (`λ=0.3`) | 38.97% | 41.48% | 2.51% | 0.631 | 0.655 | 0.488 | `100% / 99.5%` | 25.0 |

**What happened (plain English):**
1. **WavLM worked cleanly (−8.3 pts over Run A)** with zero conflict on the shared encoder (`grad/enc_cos_sim ≈ +0.05`) and improved reconstruction too.
2. **Naive CPC actively hurt ABX (+6.6 to +11.1 pts worse than doing nothing)** while hitting **100% CPC accuracy**!
3. **Why it cheated:**
   - Pocket TTS's encoder has a **causal Transformer with RoPE positional embeddings** — a built-in sense of time and memory. Instead of learning speech sounds, the encoder stamped every slice with a smoothly rotating high-rank "clock" (`effective_rank` jumped to `25/32`, lag-2 cosine dropped to `0.07`), letting the GRU count `10 → 11 → 12` at 100% accuracy.
   - Using the **same 4-second clip for negatives** penalized repeated phonemes within the clip for looking similar, pushing every moment apart.

---

### Experiment 2 — Fixing the CPC Cheat (Cross-Batch Negatives & Pre-Transformer CPC)

We tested a 2×2 matrix of targeted CPC fixes for 6,000 steps (same `init_codec_s42.pt` & data order):
- `fix1_xbatch`: Cross-batch negatives only (wrong answers only from *other* clips), still on `mu` after the Transformer.
- `fix2_pre_tr`: CPC moved **before** the Transformer (on 12.5 Hz pooled local `SEANetEncoder` conv features — ~15 ms receptive field, zero RoPE clock), keeping same-clip negatives.
- `fix3_both_xbatch`: Pre-Transformer CPC + cross-batch negatives only.
- `fix4_pre_tr_mixed`: Pre-Transformer CPC + mixed negatives (all `B×T = 400` frames in the batch, blocking both the clock cheat and speaker-ID shortcuts).

**Results across Steps 1k → 2k → 4k → 6k (`dev-clean`):**

| Run | Across @ 1k | Across @ 2k | Across @ 4k | Across @ 6k | Speaker Gap @ 4k→6k | Best STOI / SpkSim | CPC Acc (k1/k2) |
| --- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| *Run B (WavLM, ref)* | *31.42%* | *26.90%* | *22.02%* | — | *3.98%* | *0.652 / 0.698* | — |
| *Run A (none, ref)* | *40.67%* | *33.98%* | *30.34%* | — | *4.16%* | *0.651 / 0.684* | — |
| `fix1_xbatch` | 43.54% | 41.22% | 41.60% | 43.34% | `3.48% → 3.22%` | 0.742 / 0.822 | `99.2% / 97.9%` |
| `fix2_pre_tr` | **37.23%** | **31.79%** | 32.20% | 35.95% | `5.90% → 6.40%` | **0.782 / 0.839** | `44.6% / 6.8%` |
| `fix3_both_xbatch` | 43.93% | 32.60% | 30.67% | **32.23%** | `5.73% → 5.69%` | 0.754 / 0.815 | `45.2% / 18.2%` |
| `fix4_pre_tr_mixed` | 45.77% | 32.10% | **30.35%** | 32.48% | `5.01% → 5.69%` | 0.763 / 0.824 | `30.4% / 1.3%` |

**What we learned:**
1. **Fix 1 alone (`fix1_xbatch`) failed:** leaving CPC after the Transformer still let it cheat at `99.2%` accuracy (`43.3%` ABX).
2. **Fix 2 (`pre_tr`) killed the clock cheat:** CPC accuracy dropped to an honest `30–45%`, and all three `pre_tr` runs beat naive CPC by 5–10 pts and beat Run A early (`31.8%` vs `34.0%` at step 2k).
3. **New bottleneck problem uncovered at steps 4k → 6k:** as audio reconstruction sharpened (STOI `0.78`, SpkSim `0.84`), the **speaker gap doubled (`2.5% → 5.7–6.4%`)** and across-speaker ABX bounced *back up*! Because CPC sat *before* the Transformer, the Transformer and final 32-D bottleneck were free to fill up with **speaker identity** needed to clone the voice, crowding out speaker-invariant phonemes.

---

### Experiment 3 — Directly Attacking Speaker Entanglement & the Bottleneck Catch-22

To attack all 3 remaining issues directly on the 32-D bottleneck **without any pretrained teacher**, we ran 4 experiments (2 per A100, 6,000 steps, same `init_codec_s42.pt`, W&B group `exp3_new_fixes`):

| Run | Idea | W&B Run |
| --- | --- | --- |
| `exp3_vshift` | **Voice-Shifted Consistency:** Pitch+formant phase-vocoder shift + spectral EQ creates a time-aligned "fake second speaker", plus a random `2–12` frame prefix offset to make RoPE clock cheating impossible. In-batch InfoNCE aligns online `mu(orig)` to EMA `mu(shifted)`. | [9j1g4c9p](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/9j1g4c9p) |
| `exp3_demean_spk` | **Clip De-mean + Separate Speaker Branch:** Feeds a dedicated clip-level voice summary (`spk_proj`) directly to the decoder and penalizes per-clip DC mean in `mu` (`mu.mean(dim=1)^2`), freeing `mu` from storing constant speaker identity while keeping `encode_posterior` 100% causal. | [ii3sfo71](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ii3sfo71) |
| `exp3_masked_ema` | **Masked EMA Prediction (Mini-Data2Vec/HuBERT):** Zeros out contiguous 3–5 frame (240–400 ms) audio spans (~40% of clip) and predicts clean EMA `mu` at masked frames via in-batch InfoNCE. | [huz0qh1z](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/huz0qh1z) |
| `exp3_combo_vshift_demean` | **Combo (#1 + #2):** Voice-shifted InfoNCE pushing speaker identity *out* of `mu` + dedicated decoder speaker branch keeping voice cloning intact. | [vny4t39r](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/vny4t39r) |

**Final Results across Steps 1k → 2k → 4k → 6k (`dev-clean`):**

| Run | Across @ 1k | Across @ 2k | Across @ 4k | Across @ 6k | Speaker Gap @ 6k | Best STOI / SpkSim | Aux Acc | Eff. Rank |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| *Run B (WavLM, ref)* | *31.42%* | *26.90%* | *22.02%* | — | *3.98% (4k)* | *0.652 / 0.698* | — | *15.4* |
| *Run A (none, ref)* | *40.67%* | *33.98%* | *30.34%* | — | *4.16% (4k)* | *0.651 / 0.684* | — | *12.0* |
| `exp3_demean_spk` | 37.62% | 34.14% | **29.73%** | **31.41%** | **3.80%** | 0.747 / 0.803 | — | 15.2 |
| `exp3_vshift` | **32.83%** | 32.63% | 32.52% | 32.26% | 4.46% | 0.750 / 0.815 | `96.8%` | 23.8 |
| `exp3_combo_vshift_demean` | 34.39% | 33.85% | 32.58% | 32.99% | 4.37% | 0.721 / 0.763 | `98.3%` | 24.9 |
| `exp3_masked_ema` | 37.80% | **31.78%** | 32.75% | 34.88% | 5.52% | **0.770 / 0.855** | `8.5%` | 14.7 |

**What we learned across all 12 runs (Exp 1 → Exp 3):**
1. **`exp3_demean_spk` was the cleanest teacher-free winner:** only teacher-free run to beat Run A at step 4k (`29.73%` vs `30.34%`) and kept the lowest speaker gap (`3.80%`) at strong voice cloning (`SpkSim = 0.803`, `STOI = 0.747`).
2. **`exp3_vshift` jumped fast early (`32.8%` @ 1k, within 1.4 pts of WavLM) and never drifted back up (`32.26%` @ 6k),** but plateaued because in-batch InfoNCE negatives still hit `96.8%` accuracy by pushing individual frames into `23.8` orthogonal directions rather than clustering repeated phonemes together.
3. **Every teacher-free contrastive objective hit a ~30% across-ABX wall vs. WavLM's `22.02%`.** Contrastive losses optimize *instance uniqueness* (making every 80 ms frame unique), while WavLM provides *shared phonetic clusters* across speakers.

---

### Experiment 4 (Running Live) — Breaking the 30% Wall via Clustering & Non-Contrastive Invariance

All 4 runs use the dedicated decoder speaker branch (`--speaker-branch`) from Exp 3 so `mu` can focus purely on speaker-invariant speech content, 6,000 steps, same `init_codec_s42.pt`, W&B group `exp4_clustering`:

| Run | Idea | Step-1 Grad Cos | W&B Run |
| --- | --- | :---: | --- |
| `exp4_vshift_cosine` | **Non-Contrastive Voice-Shift (`λ=5.0`):** Pure cosine pull `1 - cos(mu(orig), sg(ema_mu(shifted)))` with random `2–12` frame prefix offset and ZERO contrastive negatives (VAE reconstruction prevents collapse). | `+0.05` | [aqs3qsgy](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/aqs3qsgy) |
| `exp4_best_rq` | **BEST-RQ (`K=512`):** Frozen random projection + random codebook on speaker-normalized (CMVN) 50 Hz log-Mel stacked 4× to 12.5 Hz; masked (`1.0×`) + clean (`0.5×`) cross-entropy on `mu`. | **`+0.30`** | [bq8s1ot0](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/bq8s1ot0) |
| `exp4_cmvn_kmeans` | **HuBERT Iter-1 (`K=100`):** Offline k-means (`fit_kmeans.py`, perplexity `93.2/100` on 321k frames) on 39-D CMVN MFCCs (zero pretrained neural nets); masked (`1.0×`) + clean (`0.5×`) cross-entropy on `mu`. | `-0.02` | [pl1o6236](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/pl1o6236) |
| `exp4_combo_kmeans_vshift` | **Combo (`cmvn_kmeans` + `vshift_cosine`):** HuBERT Iter-1 discrete clusters + non-contrastive voice-shift invariance + decoder speaker branch. | **`+0.17`** | [jmzg6be1](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/jmzg6be1) |

---

## Repository Layout

- `mimi_vae.py` — Pocket TTS 20.58M causal continuous VAE (+ optional decoder speaker branch).
- `losses.py` — MS-STFT Discriminator, Multi-Scale Mel loss, WavLM-Large distillation, CPC (`same`/`xbatch`/`mixed`), Voice-Shifted InfoNCE, and Masked EMA Prediction.
- `data.py` — LibriSpeech + Libri-Light ABX downloader and deterministic step-indexed 4 s crop loader.
- `checks.py` — Pre-training causality, CPC alignment/baseline, and shared-encoder gradient norm checks.
- `eval_abx.py` — Vectorized cosine-DTW within/across-speaker ABX + STOI + WavLM-SV speaker similarity evaluator.
- `train.py` — Controlled training loop with shared init, bf16, EMA, latent geometry diagnostics, and W&B logging.
- `launch_runs.py` — Multi-GPU launcher (2 concurrent runs per GPU across 2× A100-40GB).
- `compare.py` — Side-by-side Markdown comparison table across runs.

## Quickstart

```bash
# 1. Pre-training verification checks
python checks.py --device cuda:0 --check-wavlm

# 2. Launch 4 runs (2 per GPU) — grids: 3run | 4run | cpc-fixes | exp3-fixes
python launch_runs.py \
  --out-dir /dev/shm/abx_runs/exp3_new_fixes \
  --train-split train-clean-100 \
  --steps 6000 --batch-size 8 --grad-accum 2 \
  --eval-every 2000 --eval-steps 500,1000 \
  --grid exp3-fixes \
  --wandb-project pocket-tts-cpc-abx

# 3. Print local comparison table
python compare.py --exp-dir /dev/shm/abx_runs/exp3_new_fixes
```
