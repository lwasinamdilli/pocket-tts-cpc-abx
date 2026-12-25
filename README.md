# Can Teacher-Free Objectives Replace WavLM in the Pocket TTS Tokenizer?

An empirical research log testing whether simple, teacher-free self-supervised losses (starting with CPC, then targeted fixes) can teach a **32-dimensional, 12.5 Hz continuous speech VAE** (the [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) / [CALM](https://arxiv.org/abs/2509.06926) Mimi tokenizer) speaker-invariant phonetic structure **without** distilling from a frozen pretrained teacher (WavLM-Large), while keeping audio reconstruction quality intact.

- Original research proposal: [PROPOSAL.md](PROPOSAL.md)
- W&B Project: `awarri/pocket-tts-cpc-abx`

---

## Progress Timeline: Where We Came From → What We Achieved

Every experiment uses the **exact same Pocket TTS 20.58M Mimi VAE**, **same random initial weights (`init_codec_s42.pt`)**, **same LibriSpeech `train-clean-100` crops**, and **same held-out `dev-clean` ABX / STOI / Speaker-Sim evaluator**.

| Stage | Best Teacher-Free Method | Best Across ABX (↓) | Within ABX (↓) | STOI / SpkSim | Key Discovery |
| --- | --- | ---: | ---: | :---: | --- |
| **Baseline (Run A)** | Codec + KL only (no aux loss) | `30.34%` *(4k)* | `26.18%` | `0.651 / 0.684` | Baseline phonetic structure from reconstruction alone. |
| **Teacher Target (Run B)** | Frozen **WavLM-Large** (300M, 94k hrs) | **`22.02%`** *(4k)* | `18.04%` | `0.652 / 0.698` | Strong teacher target (**−8.3 pts** over Run A). |
| **Exp 1 (Original Proposal)** | Naive same-clip CPC on 32-D `mu` | `36.97%` *(4k)* | `33.79%` | `0.649 / 0.658` | **Worse than doing nothing (+6.6 pts).** RoPE Transformer built a positional "clock" (`100%` fake CPC acc, `rank=25`). |
| **Exp 2 (CPC Fixes)** | Pre-Transformer CPC + mixed negatives | `30.35%` *(4k)* | `25.34%` | `0.763 / 0.824` | Killed the clock cheat (`30%` honest acc, +6.6 pts recovery), but speaker identity crowded the 32-D bottleneck (`gap=5.7%`). |
| **Exp 3 (Speaker/Mask Fixes)** | Separate Decoder Speaker Branch + Clip De-mean | `29.73%` *(4k)* | `25.94%` | `0.747 / 0.803` | First teacher-free run to beat Run A (`gap=3.8%`). Contrastive `vshift` stalled at `32.3%` due to instance-repulsion (`97%` acc). |
| **Exp 4 (Clustering Breakthrough)** | **HuBERT Iter-1 (`CMVN-MFCC K=100`) + Speaker Branch** | `23.97%` *(6k)* (`24.50%` @ 4k) | `17.93%` | `0.745 / 0.834` | **Shattered the 30% wall!** Closed ~70% of the A → WavLM gap with **zero pretrained teacher**. |
| **Exp 5 (Iter-2 vs. Matched 6k WavLM)** | **HuBERT Iter-2 (`K=256`) + Speaker Branch** | **`23.51%`** *(6k)* (`25.02%` @ 2k) | **`18.01%`** | **`0.771 / 0.848`** | **New best teacher-free ABX (`23.51%`) + massively beat matched WavLM-6k on STOI (`0.771` vs `0.706`), SpkSim (`0.848` vs `0.783`), and Mel (`0.337` vs `0.379`).** Matched WavLM-6k hit `19.10%` ABX (trading off audio quality). |
| **Exp 6 (Stopped @ 8k — Ceiling Diagnosis)** | Iter-2 (`λ=1`, `λ=3`, `λ=3` + Bidir Head) vs. **WavLM-20k** | `24.00%` *(6k–8k)* | `18.44%` | `0.740 / 0.815` | **Crucial finding:** Scaling + `λ=3` + bidir head ALL hit an exact `~24.0%` floor (= the ABX of their `23.97%` Iter-1 labeler!) because `0.5×` unmasked loss memorized noisy labels. WavLM-20k plunged to **`17.19%`** @ 8k. |
| **Exp 7 (Live Now — Breaking the 24% Floor)** | **100% Masked-Only** + **Self-Trained 15.8M Mini-HuBERT Distillation** | *running…* | *running…* | *running…* | Pretrained our own 15.8M bidirectional Mini-HuBERT from scratch on `train-clean-100` in 29m (`12.99%` within / `22.11%` across ABX on layer 6 CMVN); distilling it into Pocket TTS + testing 100% masked-only (`clean_weight=0.0`). |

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

### Experiment 4 — Breaking the 30% Wall via Clustering & Non-Contrastive Invariance

All 4 runs used the dedicated decoder speaker branch (`--speaker-branch`) from Exp 3 so `mu` can focus purely on speaker-invariant speech content, 6,000 steps, same `init_codec_s42.pt`, W&B group `exp4_clustering`:

| Run | Within @ 4k | Across @ 4k | Within @ 6k | Across @ 6k | Gap @ 6k | STOI / SpkSim @ 6k | Eff. Rank | W&B Run |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| *Run B (WavLM, ref)* | *18.04%* | *22.02%* | — | — | *3.98% (4k)* | *0.652 / 0.698* | *15.4* | [3n82mqm3](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/3n82mqm3) |
| *Run A (none, ref)* | *26.18%* | *30.34%* | — | — | *4.16% (4k)* | *0.651 / 0.684* | *12.0* | [7c3qajfi](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/7c3qajfi) |
| **`exp4_cmvn_kmeans` (HuBERT Iter-1)** | **18.48%** | **24.50%** | **17.93%** | **23.97%** | 6.04% | **0.745 / 0.834** | **15.4** | [pl1o6236](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/pl1o6236) |
| `exp4_combo_kmeans_vshift` | 24.32% | 27.56% | 25.96% | 28.88% | **2.92%** | 0.739 / 0.820 | 5.3 | [jmzg6be1](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/jmzg6be1) |
| `exp4_best_rq` (`K=512` random) | 24.92% | 28.26% | 25.01% | 28.24% | 3.23% | 0.739 / 0.805 | 9.4 | [bq8s1ot0](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/bq8s1ot0) |
| `exp4_vshift_cosine` (`λ=5.0`) | 28.94% | 33.45% | 29.16% | 34.92% | 5.76% | 0.699 / 0.750 | 2.5 | [aqs3qsgy](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/aqs3qsgy) |

**What we learned in Exp 4:**
1. **`exp4_cmvn_kmeans` (zero pretrained teacher!) smashed through the 30% wall:** `24.50%` at 4k (`23.97%` at 6k, still falling!), closing ~70% of the A → WavLM gap and **matching WavLM on within-speaker ABX (`17.93%` vs `18.04%`)** with identical healthy latent rank (`15.35` vs `15.37`) and strong audio quality (`STOI 0.745`, `SpkSim 0.834`).
2. **`exp4_best_rq`** also broke below 30% (`28.24%`) with a 15-line frozen random codebook and a tiny `3.23%` speaker gap.
3. **`vshift_cosine` at `λ=5.0` was too strong** and collapsed effective rank (`15.4 → 2.5` solo, `15.4 → 5.3` in combo), **yet it cut the speaker gap in half (`6.04% → 2.92%`)**.
4. **The only remaining gap to WavLM is the speaker gap (`6.04%` vs `3.98%`)**, because Iter-1 MFCC clusters still leak speaker acoustics.

---

### Experiment 5 — HuBERT Iteration-2 Self-Distillation vs. Matched 6k WavLM

We fit a second-round k-means codebook (`fit_iter2_kmeans.py`, `K=256`, perplexity `231.2/256` on 321k frames) on **per-clip CMVN-normalized 32-D `mu`** extracted from our own teacher-free `exp4_cmvn_kmeans` checkpoint (`23.97%` ABX), and ran 4 matched 6,000-step runs (2 per A100, same `init_codec_s42.pt`, W&B group `exp5_iter2`):

| Run | Across @ 1k | Across @ 2k | Across @ 4k | Within @ 6k | Across @ 6k | Gap @ 6k | STOI / SpkSim @ 6k | Mel @ 6k | W&B Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| **Matched `exp5_wavlm_6k`** *(300M teacher)* | 31.47% | 26.60% | **20.52%** | **15.81%** | **19.10%** | **3.29%** | 0.706 / 0.783 | 0.379 | [kwcydwiu](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/kwcydwiu) |
| **`exp5_iter2_km256`** *(ZERO teacher)* | 31.57% | **25.02%** | 23.59% | **18.01%** | **23.51%** | 5.49% | **0.771 / 0.848** | **0.337** | [3b6zypg3](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/3b6zypg3) |
| `exp5_iter2_km256_vshift05` *(ZERO teacher)* | 31.85% | 27.60% | 24.59% | 19.81% | 24.19% | 4.38% | 0.738 / 0.812 | 0.359 | [h3ji9pgk](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/h3ji9pgk) |
| `exp5_iter2_km256_demean` *(ZERO teacher)* | **30.48%** | 27.50% | 25.52% | 20.31% | 25.04% | 4.73% | 0.724 / 0.828 | 0.366 | [9t0z45ag](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/9t0z45ag) |

**What we learned in Exp 5:**
1. **New best teacher-free tokenizer (`exp5_iter2_km256`):** Hit **`23.51%` across-ABX** (`18.01%` within-ABX), actually **beating matched WavLM-Large at step 2,000** (`25.02%` vs `26.60%`) and **massively beating WavLM-6k on every audio & voice-cloning metric at step 6,000**: STOI **`0.771`** vs `0.706`, SpkSim **`0.848`** vs `0.783`, Mel **`0.337`** vs `0.379`.
2. **Clear Pareto trade-off exposed:** Matched WavLM-6k (`λ=25`) pulled ABX down to `19.10%` (4.4 pts ahead of Iter-2) by sacrificing `0.065` STOI and `0.065` SpkSim. Our Iter-2 ran at a much gentler `λ_cluster = 1.0`, AND our Iter-1 pseudo-labeler is a **2-layer causal** 20M encoder trained on 100h (vs WavLM-Large's **24-layer bidirectional** 300M model trained on 94k hours).
3. **Why `demean` / `vshift05` didn't beat pure `iter2_km256`:** Both trimmed the speaker gap (`4.38%–4.73%` vs `5.49%`), but dragged within-ABX up by ~2 points (`19.8–20.3%` vs `18.0%`). Pure Iter-2 + `--speaker-branch` won cleanly on both ABX and audio quality.

---

### Experiment 6 (Stopped Early @ 8k) — Scaling + `λ=3` + Bidirectional Head Hit the Teacher's 24% Floor

| Run | Across @ 2k | Across @ 4k | Across @ 6k | Across @ 8k (Within) | STOI / SpkSim (latest) | W&B Run |
| --- | ---: | ---: | ---: | :---: | :---: | --- |
| **`exp6_wavlm_20k`** *(300M teacher)* | 25.69% | **21.49%** | **18.91%** | **17.19%** (**14.14%**) | 0.714 / 0.811 *(8k)* | [tqbfsklm](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/tqbfsklm) |
| `exp6_iter2_lam3_20k` *(no teacher)* | 25.11% | 24.16% | 24.00% | 24.08% (18.44%) | **0.740 / 0.815** *(8k)* | [hdpwhmjw](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/hdpwhmjw) |
| `exp6_iter2_bidir_lam3_20k` *(no teacher)* | **25.06%** | 24.65% | 24.39% | — | 0.733 / 0.813 *(6k)* | [2zdns37r](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/2zdns37r) |
| `exp6_iter2_lam1_20k` *(no teacher)* | 26.85% | 24.98% | 24.63% | — | 0.729 / 0.794 *(6k)* | [luwt1fvs](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/luwt1fvs) |

**Diagnosis:** While both `λ=3` runs beat WavLM early (steps 1k–2k), all three Iter-2 variants plateaued right at **`~24.0%`** — the exact ABX of their Iter-1 labeler (`23.97%`). Supervising unmasked frames (`clean_weight=0.5`) allowed the student to memorize its teacher's noisy cluster boundaries rather than generalizing past them. We stopped Exp 6 early at step 8k to test both fixes directly in Exp 7.

---

### Experiment 7 (Running Live — 6,000 Steps) — 100% Masked-Only & Self-Trained 15.8M Mini-HuBERT Distillation

First, we trained a standalone **15.8M-parameter bidirectional Mini-HuBERT** (`train_mini_hubert.py`) from scratch on `train-clean-100` (zero pretrained weights, zero external data, 100% masked-only loss, 29 min total on 1 A100):
- **Iter 1** (`K=100` on 50 Hz CMVN MFCCs, 5k steps): `42.4%` masked acc → `13.89%` within / `23.06%` across ABX (12.5 Hz layer 6).
- **Iter 2** (`K=500` on Iter-1 layer-6 features, 6k steps): `35.6%` masked acc → **`12.99%` within / `22.11%` across ABX** (12.5 Hz layer 6 + per-clip CMVN).

Then we launched 4 matched 6,000-step Pocket TTS runs (2 per A100, same `init_codec_s42.pt`, W&B group `exp7_breakthrough`):

| Run | GPU | Idea | W&B Run |
| --- | :---: | --- | --- |
| `exp7_maskonly_mfcc` | 0 | **100% Masked-Only (`clean_weight=0.0`)** on `CMVN-MFCC K=100` + bidir masked head + speaker branch (`λ=3.0`). | [ckn7blkb](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ckn7blkb) |
| `exp7_maskonly_iter2` | 0 | **100% Masked-Only (`clean_weight=0.0`)** on `Iter-2 K=256` + bidir masked head + speaker branch (`λ=3.0`) — tests breaking past the `24%` floor directly. | [ds99t6hq](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ds99t6hq) |
| `exp7_self_hubert_plain` | 1 | **Self-Trained 15.8M Mini-HuBERT Distillation (`λ=25.0`, NO speaker branch):** Exact unmodified Pocket TTS architecture (100% identical to Run B WavLM!), replacing 300M WavLM-Large with our 29-min self-trained Mini-HuBERT. | [rg6fibh0](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/rg6fibh0) |
| `exp7_self_hubert_spk` | 1 | **Self-Trained 15.8M Mini-HuBERT Distillation (`λ=25.0`) + Speaker Branch:** Combines our self-trained teacher with the dedicated decoder speaker branch. | [yhytkvjk](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/yhytkvjk) |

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
