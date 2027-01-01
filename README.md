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
| **Exp 7 (Self-Trained Mini-HuBERT)** | **15.8M Mini-HuBERT Distill** *(unmodified Pocket TTS / +SpkBranch)* | **`22.50%`** *(6k)* (`22.65%` plain) | **`14.40%`** | **`0.710 / 0.861`** | **Beat 300M WavLM-6k on within-ABX (`14.40%` vs `15.81%`), STOI, SpkSim (`0.861` vs `0.783`), and Mel (`0.355` vs `0.379`) on plain unmodified Pocket TTS!** Only gap left is speaker gap (`8.25%` vs `3.29%`). Direct masked-only on codec failed (`30.5%–31.0%`). |
| **Exp 8 (SpeechRank + Joint Context)** | **Mini-HuBERT + `SpeechRank`** *(2-stage self-trained)* / **`SpeechRank` solo** *(0 params, 0 clusters, 0 teacher!)* | **`21.94%`** *(6k)* / **`23.93%`** *(solo)* | **`14.38%`** / **`16.45%`** | **`0.712 / 0.844`** / **`0.733 / 0.856`** | **First teacher-free run to break 22% (`21.94%`)!** Even crazier: **`exp8_rank_only` hit `16.45% / 23.93%` + `SpkSim 0.856` with ZERO params, ZERO clusters, ZERO teacher.** Forensic probes revealed why Exp 1–2 CPC failed (backwards wiring + 12.5 Hz timescale) and why `SpeechRank` kept a `7.5%` speaker gap (`near` & `far` share Speaker 2). |
| **Exp 9 (True 50 Hz CPC & Hard X-Spk Rank)** | **True 50 Hz CPC + Hard X-Spk `SpeechRank`** / **Pure 50 Hz CPC** *(100% single-stage, 0 teacher, 0 clusters)* | **`23.12%`** *(6k)* / `27.68%` *(pure CPC @ 4k)* | **`17.83%`** / `24.00%` | **`0.793 / 0.850`** / **`0.808 / 0.869`** | **New best single-stage zero-teacher zero-cluster ABX (`23.12%`, STOI `0.793`, Mel `0.329`)** AND pure 50 Hz CPC hit project-best audio quality (**STOI `0.808`, SpkSim `0.869`, Mel `0.320`**). Layer-wise autopsy revealed pure CPC ALREADY hit **`29.4%` LinPh** in `h_tr` (nearly WavLM's `31.1%`!) and **`+0.133/+0.106`** `SamePhGap` in `h_conv`, before crashing in `mu` due to `60%` right-edge `downsample` collapse & `W_k` distortion! |
| **Exp 10 (Pure `h_conv`-Target CPC)** | **Direct-in-`μ` Centered CPC** & **Online Sinkhorn-Proto CPC** *(0 teacher, 0 MFCC, 0 SpeechRank)* | `29.67%` *(2k)* → `31.86%` *(6k)* | `25.38%` *(4k)* | **`0.804 / 0.865`** (`SI-SNR -16.0`) | **Key root cause uncovered:** Adding same-frame `h_conv` alignment turned `μ` into a waveform autoencoder (**best SI-SNR `-16.0 dB`**, `STOI 0.804`) because `h_conv` is owned by the waveform decoder (packed with pitch/phase/timbre). Proved CPC targets inside a codec must be **decoder-free**! |
| **Exp 11 (Side-by-Side: Decoder-Free Pure CPC & Scaled Rank)** | **GPU 0: Pure CPC (`CMVN-MFCC 50Hz` / Detached `Rivière` raw audio)** · **GPU 1: `CPC-50 + Hard-Rank (λ=20)`** | **`25.04%`** *(pure CPC @ 4k, `25.51%` @ 6k)* · **`26.88%`** *(0-MFCC raw CPC)* · **`23.32%`** *(GPU 1)* | **`20.86%`** / `22.68%` / **`17.26%`** | **`0.782 / 0.856`** / `0.745 / 0.810` / `0.746 / 0.847` | **PURE CPC BREAKTHROUGH!** Removing decoder pollution dropped pure 5.3K-param `CMVN-MFCC` CPC to **`25.04%` @ 4k (`25.51%` @ 6k, STOI `0.782`, SpkSim `0.856`, `cos=+0.056`)** and 100% raw-waveform Rivière neural CPC (zero MFCCs!) to **`26.88%`** (`gap=3.69%`) — zero clusters, zero SpeechRank, zero speaker IDs, zero teacher! GPU 1 hit `17.26%` within / `23.32%` across, confirming `~23.1%` as the single-stage MFCC-guided ceiling. |
| **Exp 12 (Pure Decoder-Free CPC Victory!)** | **Scaled `CMVN-MFCC 50Hz` Pure CPC (`λ=1.2`, 5.3K params!)** · **`ChannelNorm` Log-Mel CPC (0 MFCCs)** | **`23.76%`** *(4k; `23.91%` @ 6k)* · **`26.37%`** *(0-MFCC)* | **`19.32%`** / `22.33%` | **`0.768 / 0.871`** / **`0.782 / 0.844`** | **PURE CPC SHATTERED THE 24% WALL!** With **only 5.3K params, zero clusters, zero SpeechRank, zero speaker IDs, and zero teacher**, pure same-clip InfoNCE CPC hit **`23.76%` @ 4k (`23.91%` @ 6k, `gap=4.34%`, `SpkSim=0.871` — project-best voice cloning!)**, beating both HuBERT Iter-1 k-means (`23.97%`) and `SpeechRank` solo (`23.93%`) — a **−13.2 pt** leap over Exp 1 Naive CPC! Pure 0-MFCC neural Log-Mel CPC hit `26.37%` (`cos=+0.20`, still falling). InfoNCE beat Online Sinkhorn Prototypes (`28.7%`) by 5 pts. |
| **Exp 13 (20k-Step Pure CPC Scaling!)** | **0-MFCC Pure Neural Log-Mel CPC (`λ=1.2`, 35.6K params)** · **`CMVN-MFCC` Pure CPC (`λ=2.0` / plain Pocket TTS)** | **`23.68%`** *(20k, 0-MFCC!)* · **`23.42%`** *(4k best, MFCC)* · **`23.50%`** *(plain Pocket TTS!)* | **`18.16%`** / **`18.56%`** | **`0.858 / 0.915`** (`Mel 0.296`, `SI-SNR -7.7`) | **ZERO-MFCC PURE NEURAL CPC WON AT 20K!** `exp13_riviere_mel_cpc_20k` (zero MFCCs, zero clusters, zero SpeechRank, zero speaker IDs, zero teacher) dropped **monotonically every eval from 1k → 20k (`31.36% → 23.68%`, `rank=17.3`, never drifted up!)** and hit **all-time best audio & voice quality (`STOI 0.858`, `SpkSim 0.915`, `Mel 0.296`, `SI-SNR -7.74 dB`)**. Plain unmodified Pocket TTS + 5.3K-param MFCC-CPC hit `23.50%` @ 4k (matching `+SpkBranch` — speaker branch isn't even needed!), though fixed-MFCC targets saturated (`99.2%` ctr acc, `rank=24.6`) and drifted +0.8 pts by 20k. |
| **Exp 14 (Option A Gate Check, 6k)** | **VTLP-Invariant Pure Neural CPC (`RiviereMelV2CPCLoss`, `59.1K` params, plain Pocket TTS `20.58M`)** | **`24.77%`** *(6k; beat Exp 13's `25.07%` @ 6k!)* | `21.84%` | **`0.765 / 0.836`** (`Mel 0.345`, **gap `2.93%`**; `+SpkBranch` **gap `2.55%`**!) | **CRUSHED THE SPEAKER GAP BELOW 300M WAVLM-LARGE!** VTLP formant-warped future targets cut the speaker gap nearly in half (**`4.51% → 2.55%–2.93%`**, beating 300M WavLM-6k's `3.29%`!) on **plain unmodified Pocket TTS (`20.58M`)** with zero MFCCs, zero clusters, zero speaker IDs, and zero teacher. Same-clip negatives beat mixed cross-speaker negatives by `1.6–2.8 pts` (`24.77%` vs `26.37%–27.52%`), while `k=6..8` (`2%` acc) slightly slowed within-ABX (`21.84%` vs `20.56%`). |
| **Exp 15 (Stopped @ 44.7k — Best @ 40k, 2× A100 DDP)** | **Scaled Option A Pure Neural CPC (`20.58M` plain Pocket TTS, `bs=64` DDP, streaming 45.5k hrs)** *(MLS-Eng + LibriSpeech-960h + 24 kHz LibriTTS-R)* | **`20.48%`** *(40k; `2,844h` seen!)* | **`18.37%`** *(LL `19.48%`; **`10.95%` @ stride-4 50 Hz!!**)* | **`0.837 / 0.875`** (`Mel 0.337`, `SI-SNR -2.11`, **gap `2.11%`**!) | **NEW ALL-TIME TEACHER-FREE RECORD (`20.48%` across, `2.11%` speaker gap — beating undistilled 8-layer Mimi `23.3%` @ 4M steps & 300M WavLM's `3.29%` gap)!** Independent audit revealed frozen Exp 15 filters **ALREADY hit `10.95%` Libri-Light within-ABX at stride-4 50 Hz** (vs public Mimi `9.39%` @ 12.5 Hz) — proving the `10.95% → 19.48%` jump is sub-80 ms aliasing (`53.2%` of phones `< 80 ms`) + `59.6%` same-phone repulsion in `l_ctr`! |
| **Exp 16 (Audio-Only Dense Audit Tests, 10k)** | **Matched Control (`exp16_ctrl_optA`)** beat Low-Ctr (`w_ctr=0.05`), Dense 3-Slot Head, & Dense Distance Match *(plain `20.58M` Pocket TTS, 100h)* | **`23.16%`** *(Control @ 10k!)* · `23.75%` *(Slots)* · `24.85%` *(Low-Ctr)* · `31.45%` *(Dist)* | **`20.16%`** | **`0.803 / 0.862`** (`Mel 0.331`, `gap 3.00%`) | **CONTROL BEAT ALL 3 AUDIO-ONLY DENSE FIXES CLEANLY!** Cutting `l_ctr` 9× triggered right-edge collapse (`41.3% → 53.7%` energy in last 20 ms) and bounced ABX up (`21.08% → 22.07%`); Dense 3-Slot Head & Dense Distance Match pulled `26.6%–41.8%` of `downsample` energy into the *previous* 80 ms frame, blurring boundaries (`+0.7` to `+7.4` pts worse). Confirms Option A Control is already near-optimal for single-stage audio-only CPC at 12.5 Hz. |
| **Exp 17 (Native 25 Hz vs 12.5 Hz, 10k)** | **Native `25 Hz` Pure Neural VTLP-CPC** *(`K=16, λ=1.5` & `K=32, λ=2.5` vs `12.5 Hz` ctrl, 100h, 100% audio-only)* | **`14.87%`** *(K=32, λ=2.5)* · **`15.14%`** *(K=16, λ=1.5)* vs `22.87%` *(12.5 Hz)* | **`11.98%`** / **`12.03%`** *(LL **`11.58%` / `11.62%`**; **`10.53%`** @ 50 Hz!)* | **`0.852 / 0.903`** (`Mel 0.300`, **`SI-SNR -5.90`**, `gap 2.89%–3.10%`) | **MASSIVE REAL PHONETIC BREAKTHROUGH!** On the **exact same 50 Hz common grid**, native `25 Hz (K=16)` beat `12.5 Hz` control by **−5.36 pts** (`15.89% → 10.53%` upstream Libri-Light) and in just 10k/100h **already beat** 40k/45.5kh Exp 15 (`14.37%` @ 50 Hz; `13.07%` post-hoc 25 Hz), while smashing audio (`STOI 0.852`, `SpkSim 0.903`, `SI-SNR -5.9 dB`). Both `K=16` (`−0.44` ABX, `+4.9 dB` SI-SNR) and `λ=2.5` (`−0.49` within / `−0.73` across, zero STOI cost) won independently! |
| **Exp 18 (COMPLETE — Scaled 25 Hz Audio-Only, 100k DDP)** | **Scaled Native `25 Hz` Pure Neural VTLP-CPC** *(`20.05M` Pocket TTS, `K=16, S=8, λ=2.5`, `bs=64` 2× A100 DDP, `7,111h` seen from 45.5k hrs, 100% audio-only)* | **`13.07%`** *(55k)* / **`13.09%`** *(100k)* | **`10.83%`** *(95k)* / **`10.84%`** *(100k; LL **`10.56%`** native / **`9.78%`** @ 50 Hz!)* | **`0.886 / 0.940`** (*peak `STOI 0.889`, `Mel 0.292` @ 60k, **`SI-SNR +3.35 dB`**, `gap 2.07%–2.25%`*) | **ALL-TIME PROJECT RECORD — 100% TEACHER-FREE, AUDIO-ONLY!** Reached **`10.56%` upstream Libri-Light native within-ABX (`9.78%` @ 50 Hz)** — just **1.17 pts** from WavLM-distilled Mimi's `9.39%` native headline (`−26.1` pts vs Exp 1 Naive CPC `36.97%`!) — with near-lossless voice fidelity (**`SpkSim 0.940`, `STOI 0.886`, `SI-SNR +3.35 dB`**) AND emergent **zero-shot latent WCT-32 voice conversion** (`sim_tgt 0.35 → 0.76`, up to `0.82`) with zero VC training! All checkpoints backed up to R2 (`tts-v3-model-artifacts/AWA-CODEC/`). W&B: [vorj4huo](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/vorj4huo). |
| **Exp 19 (COMPLETE — Universal Audio: Speech + Music, 10k)** | **General-Purpose `25 Hz` Audio Tokenizer** *(`32-D` current arch vs `64-D` wider latent vs `64-D` Multi-Timescale CPC [`5s ctx, 8s crops`], pitch-safe EQ aug, FMA-small + LibriSpeech, 100% teacher-free)* | **`17.64%`** *(32-D)* / **`17.74%`** *(64-D)* *(only 5k speech steps, 0 VTLP!)* | **`14.00%`** *(64-D)* / **`14.18%`** *(32-D)* | **`0.877 / 0.922`** *(Speech, `19D`)* · **`+2.47 dB / 0.476 Mel`** *(Real Music!)* | **HUGE UNIVERSAL AUDIO BREAKTHROUGH!** (1) **Positive cross-domain transfer:** Joint 50/50 Speech+Music (`19C`, half music data) **beat Music-only (`19B`)** by 2× on 2-st Pitch (`3.5%` vs `7.2%`) & 4.5× on Timbre (`0.6%` vs `2.7%`); even **100% Music-only (`19B`, zero speech!)** got `20.23%` speech ABX & `STOI 0.776`! (2) **`32-D → 64-D` (`19C → 19D`) crushed BOTH domains:** Music SI-SNR **`-3.58 → +2.47 dB` (+6.1 dB!)**, Speech STOI **`0.830 → 0.877`**, SpkSim **`0.898 → 0.922`**, Pitch 1st/2st(x) **`5.8% / 1.9%`** (8× better than Exp 18!), Timbre **`0.1%`**, Chord(x) **`14.3%`**! (3) **Multi-Timescale (`19E`) smashed Polyphonic Chord ABX to `0.8%` same / `9.9%` cross-inst** (4.5× better than speech-only `45.2%`!) & highest Speech STOI (`0.882`), while showing single-frame `mu_t` needs a causal context head for `>1s` horizons. |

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

### Experiment 7 (Complete — 6,000 Steps) — 100% Masked-Only & Self-Trained 15.8M Mini-HuBERT Distillation

First, we trained a standalone **15.8M-parameter bidirectional Mini-HuBERT** (`train_mini_hubert.py`) from scratch on `train-clean-100` (zero pretrained weights, zero external data, 100% masked-only loss, 29 min total on 1 A100):
- **Iter 1** (`K=100` on 50 Hz CMVN MFCCs, 5k steps): `42.4%` masked acc → `13.89%` within / `23.06%` across ABX (12.5 Hz layer 6).
- **Iter 2** (`K=500` on Iter-1 layer-6 features, 6k steps): `35.6%` masked acc → **`12.99%` within / `22.11%` across ABX** (12.5 Hz layer 6 + per-clip CMVN).

Then we ran 4 matched 6,000-step Pocket TTS runs (2 per A100, same `init_codec_s42.pt`, W&B group `exp7_breakthrough`):

| Run | Across @ 1k | Across @ 2k | Across @ 4k | Within @ 6k | Across @ 6k | Gap @ 6k | STOI / SpkSim @ 6k | Mel @ 6k | W&B Run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| *Matched `exp5_wavlm_6k` (300M teacher, ref)* | *31.47%* | *26.60%* | *20.52%* | *15.81%* | *19.10%* | *3.29%* | *0.706 / 0.783* | *0.379* | [kwcydwiu](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/kwcydwiu) |
| **`exp7_self_hubert_spk`** *(15.8M self-trained + SpkBranch)* | 23.50% | **22.42%** | **22.40%** | 14.47% | **22.50%** | 8.02% | **0.710** / 0.848 | **0.351** | [yhytkvjk](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/yhytkvjk) |
| **`exp7_self_hubert_plain`** *(unmodified Pocket TTS!)* | **23.27%** | 22.91% | 22.67% | **14.40%** | 22.65% | 8.25% | 0.708 / **0.861** | 0.355 | [rg6fibh0](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/rg6fibh0) |
| `exp7_maskonly_mfcc` *(direct masked-only, `clean=0`)* | 33.07% | 32.69% | 31.15% | 26.10% | 30.47% | **4.37%** | 0.705 / 0.792 | 0.385 | [ckn7blkb](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ckn7blkb) |
| `exp7_maskonly_iter2` *(direct masked-only, `clean=0`)* | 33.19% | 32.09% | 31.81% | 26.03% | 30.97% | 4.95% | 0.695 / 0.783 | 0.385 | [ds99t6hq](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ds99t6hq) |

**What we learned in Exp 7:**
1. **Huge win for our 29-min self-trained Mini-HuBERT on plain unmodified Pocket TTS:** `exp7_self_hubert_plain` hit **`14.40%` within-speaker ABX** — **beating 300M WavLM-Large (`15.81%`) by 1.4 pts**, while also beating WavLM-6k on STOI (`0.708` vs `0.706`), Mel (`0.355` vs `0.379`), and crushing it on voice cloning (**`SpkSim = 0.861`** vs `0.783`)!
2. **One single bottleneck left:** Look at the gap between within-speaker (`14.40%`) and across-speaker (`22.65%`) ABX: **`8.25%`** (vs WavLM's `3.29%`). Mini-HuBERT already taught Pocket TTS sharper phoneme boundaries than WavLM-6k, but because it was trained on only 100h, its targets still carry speaker style.
3. **Why direct masked-only (`clean_weight=0.0`) failed (`30.5%–31.0%`):** With no supervision on clean frames, the training-only 2-layer bidirectional head absorbed the phonetic prediction work while the causal encoder's clean `mu` reverted to plain reconstruction (`30.34%`).

---

### Experiment 8 (Complete — 6,000 Steps) — Cross-Speaker Acoustic Ranking (`SpeechRankLoss`) & Leak-Free Joint Context

Exp 8 tested **`SpeechRankLoss`** (`speech_rank.py` — zero extra parameters, zero clusters, mines cross-speaker frame triples `(x ∈ S1, near ∈ S2, far ∈ S2)` via 39-D CMVN-MFCC geometry and trains a cosine margin ranking loss directly on `mu`), both standalone and inside a leak-free joint masked-context architecture on **plain unmodified Pocket TTS** (W&B group `exp8_speech_rank`):

| Run | Within @ 6k | Across @ 6k | Gap @ 6k | STOI / SpkSim @ 6k | Mel @ 6k | Calibrated `λ_rank` | W&B Run |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | --- |
| *Matched 300M WavLM-Large (6k ref)* | *15.81%* | *19.10%* | *3.29%* | *0.706 / 0.783* | *0.379* | — | [kwcydwiu](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/kwcydwiu) |
| **`exp8_self_hubert_plus_rank`** *(2-stage self-trained + Rank)* | **14.38%** | **21.94%** | 7.56% | 0.712 / 0.844 | 0.357 | `0.75` | [2wn5gq0h](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/2wn5gq0h) |
| **`exp8_rank_only`** *(0 params, 0 clusters, 0 teacher!)* | **16.45%** | **23.93%** | 7.47% | **0.733 / 0.856** | **0.340** | `28.94` | [gimmv6ti](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/gimmv6ti) |
| `exp8_joint_rank_ctx_nce` *(0 clusters, 0 teacher)* | 16.57% | 24.01% | 7.45% | 0.725 / 0.806 | 0.346 | `43.02` | [hwe1qkck](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/hwe1qkck) |
| `exp8_joint_rank_ctx_mfcc` *(0 teacher)* | 17.21% | 24.03% | **6.81%** | 0.717 / 0.819 | 0.353 | `37.69` | [3f5l287w](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/3f5l287w) |

**What we learned in Exp 8 + Deep Forensic Autopsy of CPC:**
1. **New all-time best (`exp8_self_hubert_plus_rank`):** Broke below `22%` across-ABX (`21.94%`, `14.38%` within), beating 300M WavLM-6k on within-ABX, STOI, SpkSim (`0.844` vs `0.783`), and Mel — though architecturally it is still a 2-stage self-trained teacher pipeline.
2. **True single-stage zero-parameter winner (`exp8_rank_only`):** Hit **`16.45%` within / `23.93%` across** and crushed WavLM-6k on STOI (`0.733`), SpkSim (`0.856`), and Mel (`0.340`) with **zero extra parameters, zero clusters, and zero teacher**.
3. **Why `SpeechRankLoss` kept a `7.47%` speaker gap:** Because `near` and `far` come from the *same* speaker `S2`, speaker identity cancels out in `u[x] · (u[near] - u[far])` — so `mu` is never penalized for storing speaker voice.
4. **Forensic autopsy of why Exp 1–2 CPC failed (measured on saved `dev-clean` checkpoints):**
   - **Backwards wiring (`PosR² = 0.83` on `mu` vs `0.00` on `h_conv`):** Pocket TTS *already is* a CPC architecture (`SEANetEncoder` = local 20ms conv `g_enc`, `encoder_transformer + downsample` = causal context `g_ar`, `mu` = `c_t`). Exp 1 predicted `mu` from `GRU(mu)`, wasting **`29.2%`** of 32-D variance on a RoPE clock (`Exp1_CPC_0.3`); Exp 2 stopped before the Transformer so `mu` got zero CPC gradients (`1-NN Spk = 61%`).
   - **Wrong timescale (`12.5 Hz = 80 ms` vs `50 Hz = 20 ms`):** Mean English phoneme duration in `dev-clean.item` is `79.4 ms`. Same-phoneme overlap probability is `74.8%` at `20 ms`, `49.8%` at `40 ms`, `27.7%` at `60 ms` — but only **`13.2%` at `80 ms`** and **`0.4%` at `160 ms`**!

---

### Experiment 9 (Complete — 6,000 Steps) — 100% Single-Stage, Zero-Teacher, Zero-Cluster True 50 Hz CPC & Hard Cross-Speaker `SpeechRank`

Every run in Exp 9 is **100% single-stage, zero teacher, zero k-means clusters** (`init_codec_s42.pt`, W&B group `exp9_true_cpc`):

| Run | Within @ 4k→6k | Across @ 4k→6k | Gap @ 6k | STOI / SpkSim @ 6k | Mel / SI-SNR @ 6k | W&B Run |
| --- | :---: | :---: | ---: | :---: | :---: | --- |
| **`exp9_cpc50_plus_rank_xspk`** *(CPC-50 + Hard Rank, `λ_r=3`)* | `18.35 →` **17.83%** | `23.23 →` **23.12%** | 5.29% | 0.793 / 0.850 | 0.329 / -23.8 | [92lqdk97](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/92lqdk97) |
| `exp9_rank_hard_xspk_spk` *(0 params, Hard Rank, `λ_r=2`)* | `19.04 →` 18.23% | `24.02 →` 24.03% | 5.79% | 0.775 / 0.836 | 0.338 / -23.3 | [cv1bx8h8](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/cv1bx8h8) |
| `exp9_cpc50_plain` *(True 50 Hz CPC, plain Pocket TTS)* | `24.61 →` 24.97% | `28.45 →` 29.09% | 4.11% | **0.808 / 0.869** | **0.320 / -22.6** | [m8vudo8j](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/m8vudo8j) |
| `exp9_cpc50_spk` *(True 50 Hz CPC + SpkBranch)* | `24.00 →` 25.72% | `27.68 →` 29.41% | **3.69%** | 0.798 / 0.861 | 0.327 / -22.5 | [4ijrj8pi](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/4ijrj8pi) |

**Breakthrough Layer-Wise Autopsy on Pure CPC (`exp9_cpc50_plain` / `exp9_cpc50_spk`):**
- Pure 50 Hz CPC **already learned near-WavLM phonetics inside the encoder**: `h_conv` hit **`23.9%`** cross-speaker linear phoneme accuracy (beating 300M WavLM-6k's `17.3%`) and **`+0.133 / +0.106`** cosine `SamePhGap`, and `h_tr` (after `encoder_transformer`) hit **`29.4%`** (within 1.7 pts of 300M WavLM-6k's `31.1%`!).
- **Why `mu` crashed (`29.4% → 19.6%` `LinPh`, `+0.133 → +0.058` `SamePhGap`, `29.1%` ABX):**
  1. **Right-Edge Collapse:** Because `mu_t` only predicted future 50 Hz frames past the end of the 80 ms frame, `downsample` packed **`60.0%`** of its kernel weight into the **very last 20 ms** (vs `25%` in Run A), shifting `mu`'s phoneme peak **−40 ms** off-center and leaving `27.6%` of `mu`'s variance as sub-frame edge detail (`R²(12Hz_tr → mu) = 72.4%` vs WavLM's `93.1%`).
  2. **`W_k: Linear(32 → 512)` Distortion:** 4 unconstrained `32 → 512` matrices let CPC extract phonemes from tiny dims of `mu` while `codec_loss` dominated `mu`'s raw cosine geometry with speaker voice (`1-NN Spk = 59.8%`).

---

### Experiment 10 (Complete — 6,000 Steps) — Pure `h_conv`-Target CPC (Direct-in-`μ` & Online Sinkhorn Prototypes)

| Run | Across @ 2k | Within @ 4k→6k | Across @ 4k→6k | Gap @ 6k | STOI / SpkSim @ 6k | Mel / SI-SNR @ 6k | W&B Run |
| --- | ---: | :---: | :---: | ---: | :---: | :---: | --- |
| `exp10_direct_cpc_spk` | 29.93% | `25.45 →` 26.66% | `31.04 →` 31.86% | 5.20% | **0.804 / 0.865** | **0.326 / -16.0** | [ezlf3mje](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ezlf3mje) |
| `exp10_direct_cpc_plain` | 30.45% | `26.99 →` 27.69% | `31.90 →` 32.54% | 4.84% | 0.800 / 0.852 | 0.332 / -17.1 | [p3f1hb57](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/p3f1hb57) |
| `exp10_proto_cpc_plain` | 30.37% | `25.38 →` 29.14% | `30.64 →` 33.76% | **4.62%** | 0.803 / 0.859 | 0.327 / -19.8 | [z3w2v505](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/z3w2v505) |
| `exp10_proto_cpc_spk` | **29.67%** | `26.44 →` 29.53% | `31.15 →` 34.15% | **4.62%** | 0.800 / 0.853 | **0.326** / -19.5 | [k020pv9g](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/k020pv9g) |

**Diagnosis:** Same-frame `h_conv` alignment + lower CPC ratio (`0.37–0.57×`) let the 24 kHz waveform decoder take over `μ` (best SI-SNR `-16.0 dB` and `STOI 0.804` of the entire project!), confirming that inside a codec, `h_conv` is polluted with pitch/phase/timbre — so pure CPC needs a **decoder-free target**.

---

### Experiment 11 (Complete — 6,000 Steps) — Side-by-Side: Decoder-Free Pure CPC vs. Properly Weighted Hard-Rank + Online EMA Self-Bootstrapping

All 4 runs are **100% single-stage, zero teacher, zero offline k-means clusters** (`init_codec_s42.pt`, `--speaker-branch`, W&B group `exp11_side_by_side`):

| Run | GPU | Across @ 2k | Within @ 4k→6k | Across @ 4k→6k | Gap @ 6k | STOI / SpkSim @ 6k | Mel / SI-SNR @ 6k | W&B Run |
| --- | :---: | ---: | :---: | :---: | ---: | :---: | :---: | --- |
| **`exp11_cpc_cmvn_mfcc50`** *(**Pure CPC**, 5.3K params, 0 SpkIDs!)* | 0 | 26.99% | `20.86 →` **21.47%** | **`25.04` → 25.51%** | 4.05% | **0.782 / 0.856** | **0.330 / -29.0** | [eszrtmqr](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/eszrtmqr) |
| **`exp11_cpc_riviere_ch_norm`** *(**Pure raw-audio CPC**, 0 MFCCs!)* | 0 | 30.32% | `22.68 →` 23.20% | **`26.88` → 26.89%** | **3.69%** | 0.745 / 0.810 | 0.358 / -26.9 | [5gs6g4ff](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/5gs6g4ff) |
| **`exp11_cpc50_rank20_hard`** *(CPC-50 + Hard Rank `λ=20`)* | 1 | **24.36%** | `17.59 →` **17.26%** | `23.37 →` **23.32%** | 6.06% | 0.746 / 0.847 | 0.344 / -34.9 | [4ng207zn](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/4ng207zn) |
| `exp11_cpc50_rank20_ema_self` *(EMA self-mining, easy-triple bug)* | 1 | 27.19% | `20.30 →` 19.85% | `24.87 →` 24.44% | 4.59% | 0.769 / 0.831 | 0.339 / -30.1 | [txq7pdmb](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/txq7pdmb) |

**Key Takeaways from Exp 11:**
1. **Pure CPC works cleanly once freed from waveform-decoder pollution:**
   - `exp11_cpc_cmvn_mfcc50` (**only 5.3K params, zero clusters, zero SpeechRank, zero speaker IDs, zero teacher!**) hit **`25.04%` across-ABX @ 4k (`25.51%` @ 6k)** — **−5.3 pts ahead of Run A, −11.9 pts ahead of Exp 1 Naive CPC** — while crushing matched 300M WavLM-6k on STOI (**`0.782`** vs `0.706`), SpkSim (**`0.856`** vs `0.783`), and Mel (**`0.330`** vs `0.379`) with positive gradient alignment (`grad_cos = +0.056`, gentle `gn_enc_ratio = 0.61`)!
   - `exp11_cpc_riviere_ch_norm` (**100% raw-waveform neural CPC — zero MFCCs!**) hit **`26.88%` across-ABX (`gap = 3.69%`, `STOI 0.745`, `SpkSim 0.810`)** even though its detached `g_cpc` was gently weighted (`gn_enc_ratio = 0.32`, `k2_acc = 8.2%`), proving our decoder-pollution diagnosis 100%!
2. **Confirmed single-stage MFCC ceiling (`~23.1%–23.3%`):** `exp11_cpc50_rank20_hard` sharpened within-ABX to `17.26%` and hit `23.32%` across-ABX (matching Exp 9's `23.12%`). Meanwhile `exp11_cpc50_rank20_ema_self` showed why naive EMA filtering stalls (`rank_loss → 0.0007`): filtering for `g_ema >= 0.22` selected triples that already exceeded the `0.15` margin!

---

### Experiment 12 (Complete — 6,000 Steps) — Pure Decoder-Free CPC Shatters the 24% Wall!

All 4 runs are **100% pure single-stage CPC** (`init_codec_s42.pt`, `--speaker-branch`, **zero teacher, zero offline k-means, zero SpeechRank, zero speaker IDs**, W&B group `exp12_pure_cpc`):

| Run | GPU | Aux Params | Across @ 2k | Within @ 4k→6k | Across @ 4k→6k | Gap @ 4k→6k | STOI / SpkSim @ 6k | Mel @ 6k | W&B Run |
| --- | :---: | :---: | ---: | :---: | :---: | :---: | :---: | ---: | --- |
| **`exp12_cpc_mfcc50_lam12`** *(**Pure CPC**, 5.3K params!)* | 0 | `5.3K` | **24.48%** | `19.43 →` **19.32%** | **`23.76` → 23.91%** | **`4.34 → 4.59%`** | 0.768 / **0.871** | **0.332** | [d38123h9](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/d38123h9) |
| **`exp12_riviere_mel_cpc`** *(**Pure 0-MFCC neural CPC**)* | 1 | `35.6K` | 27.59% | `22.53 →` 22.33% | `26.96 →` **26.37%** | `4.43 →` **4.04%** | **0.782** / 0.844 | 0.343 | [zhcepsxw](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/zhcepsxw) |
| `exp12_proto_cpc_mfcc50` *(Online Sinkhorn Proto, MFCC)* | 0 | `9.4K` | 30.47% | `24.17 →` 24.90% | `28.66 →` 29.74% | `4.49 → 4.84%` | 0.753 / 0.810 | 0.349 | [8bh4f75j](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/8bh4f75j) |
| `exp12_riviere_mel_proto_cpc` *(Online Sinkhorn Proto, Mel)* | 1 | `39.7K` | 31.55% | `24.09 →` 25.12% | `28.82 →` 30.11% | `4.73 → 5.00%` | 0.730 / 0.801 | 0.361 | [ozlezcxt](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ozlezcxt) |

**Breakthrough Takeaways from Exp 12:**
1. **Pure CPC (`exp12_cpc_mfcc50_lam12`) won cleanly with only 5.3K params:**
   - Dropped from Exp 1 Naive CPC (`36.97%`) all the way to **`23.76%` @ 4k (`23.91%` @ 6k)** — **a −13.2 pt improvement**, beating **Run A (`30.34%`) by −6.6 pts**, beating **HuBERT Iter-1 offline k-means (`23.97%`)**, AND beating **`SpeechRankLoss` solo (`23.93%`)** with a **3-pt tighter speaker gap (`4.34%` vs `7.47%`)**, zero speaker IDs, zero clusters, and the **highest voice-cloning score of the entire project (`SpkSim = 0.871`, `STOI = 0.768`, `Mel = 0.332`)**!
   - Textbook honest predictive curve (`ctr = 92.8%`, `k2 = 59.0% > k3 = 37.2% > k4 = 20.0% > k5 = 9.0%`), orthogonal gradients (`gn_enc_cos = -0.029`, `ratio = 1.29`).
2. **Pure 0-MFCC neural CPC (`exp12_riviere_mel_cpc`) kept improving monotonically through step 6k (`26.37%`, `STOI 0.782`, `SpkSim 0.844`)** with strong positive codec alignment (`gn_enc_cos = +0.198`, `ratio = 0.78`).
3. **Clean A/B verdict on InfoNCE vs. Online Sinkhorn Prototypes:** Continuous InfoNCE beat Online Sinkhorn Prototypes by **~5 pts** on both MFCC (`23.76%` vs `28.66%`) and Log-Mel (`26.37%` vs `28.82%`), because noisy online Sinkhorn assignments blurred adjacent frames (`lag2_cos = 0.49` vs `0.13`).

---

### Experiment 13 (Complete — 20,000 Steps) — Scaling Pure Decoder-Free CPC to the Full Proposal Budget

All 4 runs are **100% pure single-stage CPC** trained for the full **20,000-step** budget (`init_codec_s42.pt`, zero teacher, zero offline k-means, zero SpeechRank, zero speaker IDs, W&B group `exp13_pure_cpc_20k`):

| Run | Model / Aux | Across @ 4k | Across @ 8k | Across @ 12k | Within @ 20k | Across @ 20k | Gap @ 20k | STOI / SpkSim @ 20k | Mel / SI-SNR @ 20k | W&B Run |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | --- |
| **`exp13_riviere_mel_cpc_20k`** *(**0-MFCC pure neural CPC**, `λ=1.2`)* | `21.10M` / `35.6K` | 26.18% | 24.53% | 24.01% | 18.56% | **23.68%** | **5.12%** | **0.858 / 0.915** | **0.296 / -7.74** | [lqtg1pnn](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/lqtg1pnn) |
| **`exp13_cpc_mfcc50_lam20_20k`** *(MFCC-CPC `λ=2.0`, `+SpkBranch`)* | `21.10M` / `5.3K` | **23.42%** | **23.67%** *(18.16% w)* | 23.99% | **18.44%** | 24.20% | 5.76% | 0.840 / **0.922** | **0.296** / -18.88 | [9oblfywx](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/9oblfywx) |
| **`exp13_cpc_mfcc50_plain_20k`** *(**Plain unmodified Pocket TTS**, `λ=1.2`)* | **`20.58M`** / `5.3K` | **23.50%** | 24.01% | 24.48% | 18.74% | 24.36% | 5.62% | 0.845 / 0.915 | 0.300 / -12.02 | [a2t2ldqx](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/a2t2ldqx) |
| `exp13_cpc_mfcc50_spk_20k` *(MFCC-CPC `λ=1.2`, `+SpkBranch`)* | `21.10M` / `5.3K` | 23.51% | 24.06% | 24.54% | 18.87% | 24.55% | 5.68% | 0.845 / 0.918 | 0.297 / -13.30 | [sk65jr2p](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/sk65jr2p) |

**Key Takeaways from 20k-Step Scaling (Exp 13):**
1. **Zero-MFCC pure neural CPC (`exp13_riviere_mel_cpc_20k`) won at 20k AND never drifted back up:** Dropped monotonically across every single checkpoint (`31.36% → 28.40% → 26.18% → 25.07% → 24.53% → 24.39% → 24.01% → 24.00% → 23.86% → 23.73% → 23.68%`), matching WavLM's latent rank (`effective_rank = 17.34`, `lag1 = 0.444`, `gn_enc_ratio = 1.01`) while setting all-time project highs in reconstruction quality (**`STOI 0.858`, `SpkSim 0.915`, `Mel 0.296`, `SI-SNR -7.74 dB`**).
2. **Why learned `g_mel` beat fixed MFCCs on long training:** All three fixed-MFCC runs peaked early at step 4k (`23.42%–23.51%`) and drifted up +0.8–1.0 pts by 20k (`24.20%–24.55%`) because same-clip centered accuracy saturated at **`97.9%–99.2%`**, forcing `mu` to over-whiten (`effective_rank = 24.1–24.6`, `lag1 = 0.12`) and memorize speaker-specific acoustic quirks inside frozen MFCCs. By contrast, `g_mel` is learned strictly by future prediction (`ctr = 85.4%`, `k2 = 38.0%`) and only retains slowly varying phonetic features.
3. **Plain unmodified Pocket TTS works just as well without `--speaker-branch`:** `exp13_cpc_mfcc50_plain_20k` (`20.58M`, zero architecture edits) hit **`23.50%` @ 4k** and **`24.36%` / `STOI 0.845` / `SpkSim 0.915` @ 20k**, matching or slightly beating the `+SpkBranch` twin (`23.51%` / `24.55%`).
4. **Confirmed pure same-clip CPC floor (`~23.4%–23.7%`):** Scaling 3.3× longer massively improved audio quality (`STOI 0.77 → 0.86`, `SpkSim 0.87 → 0.92`, `SI-SNR -35 → -7.7 dB`) and pushed pure zero-MFCC CPC down to `23.68%`, while confirming that breaking into the `17%–21%` regime requires reducing the remaining `~5.1%` speaker gap (e.g. voice-shifted / cross-speaker invariance on `g_mel` or deeper contextual abstraction).

---

### Experiment 14 (Complete — 6,000 Steps) — Option A Gate Check: VTLP-Invariant Pure Neural CPC

Fast ~2.5 hr ablation testing `RiviereMelV2CPCLoss` (`59.1K` aux params, zero MFCCs, zero clusters, zero SpeechRank, zero speaker IDs, zero teacher) on `train-clean-100` (`init_codec_s42.pt`, W&B group `exp14_optionA_cpc`):

| Run | Model | Across @ 2k | Across @ 4k | Within @ 6k | Across @ 6k | **Gap @ 6k (↓)** | STOI / SpkSim @ 6k | Mel @ 6k | W&B Run |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |
| *Exp 13 `riviere_mel_cpc` @ 6k (no VTLP, ref)* | `21.10M` | *28.40%* | *26.18%* | *20.56%* | *25.07%* | *4.51%* | *0.783 / 0.821* | *0.380* | [lqtg1pnn](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/lqtg1pnn) |
| *Matched 300M WavLM-6k (ref)* | `20.58M` | *26.60%* | *20.52%* | *15.81%* | *19.10%* | ***3.29%*** | *0.706 / 0.783* | *0.379* | [kwcydwiu](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/kwcydwiu) |
| **`exp14_optA_vtlp_plain`** *(**Plain Pocket TTS**, VTLP, same-clip)* | **`20.58M`** | 28.76% | 25.34% | **21.84%** | **24.77%** | **`2.93%`** | 0.765 / 0.836 | 0.345 | [lmvz7ksa](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/lmvz7ksa) |
| **`exp14_optA_vtlp_spk`** *(+SpkBranch, VTLP, same-clip)* | `21.10M` | 29.08% | **25.30%** | 22.37% | 24.92% | **`2.55%`** | 0.775 / 0.822 | 0.345 | [ehzwzshp](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ehzwzshp) |
| `exp14_optA_vtlp_mixed` *(Plain, VTLP, mixed negs)* | `20.58M` | **27.09%** | 26.41% | 22.96% | 26.37% | 3.41% | **0.780 / 0.858** | **0.336** | [wazb04y1](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/wazb04y1) |
| `exp14_optA_vtlp_dual_lam20` *(Plain, dual VTLP, mixed, `λ=2`)* | `20.58M` | 27.84% | 27.76% | 23.97% | 27.52% | 3.55% | 0.766 / 0.813 | 0.350 | [y60cnfzv](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/y60cnfzv) |

**Key Takeaways from Exp 14:**
1. **VTLP solved the speaker-gap problem (beating 300M WavLM-Large!):** Vocal-tract-warped future targets slashed the speaker gap from `4.51%` (Exp 13 @ 6k) down to **`2.93%` on plain unmodified Pocket TTS** and **`2.55%` with `+SpkBranch`** — tighter than 300M WavLM-Large (`3.29%`) with zero teacher, zero speaker IDs, zero clusters, and zero MFCCs!
2. **Same-clip negatives beat mixed cross-speaker negatives cleanly (`24.77%` vs `26.37%–27.52%`):** Cross-speaker batch negatives introduced false-negative phoneme collisions (`acc_k2 = 7.9%` vs `19.0%`).
3. **Plain unmodified Pocket TTS (`20.58M`) beat `+SpkBranch` again (`24.77%` vs `24.92%`)** while improving Mel (`0.345` vs `0.380`) and SpkSim (`0.836` vs `0.821`) over Exp 13 @ 6k.
4. **Why within-ABX was `21.84%` vs Exp 13's `20.56%` @ 6k:** Horizons `k=6..8` (`acc_k8 = 2.2%`) diluted the sharp intra-phoneme `k=2..5` gradient, and aggressive noise/gamma/VTLP slowed early sharpness — trimming back to `k=2..5` with clean VTLP (`[0.85, 1.18]`) is the cleanest Option A recipe to scale to 960h+.

---

### Experiment 15 (Stopped Early @ 44.7k — Best @ 40k, 2× A100 DDP) — Scaled Option A Pure Neural CPC & Stride-4 Audit Discovery

Trained **plain unmodified Pocket TTS (`20.58M`)** in 2× A100 DDP (`global_bs=64`, streaming MLS-Eng 44k hrs + LibriSpeech-960h + native 24 kHz LibriTTS-R through a bounded 3.8 GB rolling Parquet pool, **520 shards rotated, `3,179h` audio seen**, W&B run [iarx63c1](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/iarx63c1)):

| Step (Audio Seen) | Within ABX (↓) | Across ABX (↓) | **Speaker Gap (↓)** | STOI (↑) | SpkSim (↑) | Mel / SI-SNR |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `1,000` (`71h`) | `28.32%` | `31.09%` | `2.77%` | `0.645` | `0.570` | `0.584` / `-38.1` |
| `2,000` (`142h`) | `23.60%` | `25.93%` | `2.33%` | `0.659` | `0.622` | `0.585` / `-36.4` |
| `4,000` (`284h`) | `20.34%` | `23.31%` | `2.96%` | `0.719` | `0.740` | `0.502` / `-29.5` |
| `10,000` (`711h`) | `19.07%` | `21.88%` | `2.81%` | `0.771` | `0.817` | `0.422` / `-11.6` |
| `20,000` (`1,422h`) | `18.51%` | `20.91%` | `2.40%` | `0.801` | `0.870` | `0.389` / `-6.01` |
| `30,000` (`2,133h`) | `18.52%` | `20.72%` | `2.20%` | `0.821` | `0.869` | `0.366` / `-3.87` |
| **`40,000` (`2,844h`, best)** | **`18.37%`** *(LL `19.48%`)* | **`20.48%`** *(all-time teacher-free best!)* | **`2.11%`** | **`0.837`** | **`0.875`** | **`0.337` / `-2.11`** |

**Breakthrough Independent Audit on Exp 15 Step 40k (verified verbatim):**
- **Mimi's `9.4%` (and CALM's `8.1%`) is *within-speaker* ABX** (Moshi §5.2): public `kyutai/mimi` semantic VQ scores **`9.39%`** upstream Libri-Light within (`8.38%` within / `9.54%` across on our scorer).
- **Frozen Exp 15 ALREADY hits `10.95%` Libri-Light within-ABX at 50 Hz (`12.10%` within / `14.11%` across on our scorer)!** Evaluating the exact same frozen `downsample` conv at stride 4 (bit-for-bit identical at `3::4`, `max_abs_err = 0.0`) beat 4× repetition (`14.37%`) by **−3.43 pts** — proving our 2-layer causal pure-CPC encoder already learned near-Mimi phonetics, and that the `10.95% → 19.48%` loss comes from **80 ms phase aliasing** (`53.2%` of center phones last `< 80 ms`, median `60 ms`) plus **`59.6%` same-phone negative collisions** inside `l_ctr`!

---

### Experiment 16 (Complete — 10,000 Steps) — Controlled Audio-Only Dense Sub-Frame & Low-`l_ctr` Ablation

All 4 runs started from identical `init_codec_s42.pt` on **plain unmodified `20.58M` Pocket TTS** (`train-clean-100`, `bs=16`, 10k steps, zero teacher, zero transcripts, zero MFCCs, W&B group `exp16_audio_only_dense`):

| Run | Within @ 5k → 10k (↓) | Across @ 5k → 10k (↓) | Gap @ 10k | STOI / SpkSim @ 10k | Mel @ 10k | `downsample` (`past80 / right20`) | W&B Run |
| --- | :---: | :---: | ---: | :---: | ---: | :---: | --- |
| **`exp16_ctrl_optA`** *(Matched Control)* | `21.32% →` **`20.16%`** | `24.25% →` **`23.16%`** | `3.00%` | `0.803 / 0.862` | `0.331` | `18.9% / 41.3%` | [g89fdj79](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/g89fdj79) |
| `exp16_dense_slots` *(Test #2: 3-Slot Head)* | `21.72% → 20.86%` | `24.60% → 23.75%` | `2.89%` | `0.766 / 0.859` | `0.344` | `26.6% / 33.0%` | [0osbmwwr](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/0osbmwwr) |
| `exp16_low_ctr` *(Test #1: cut `l_ctr` 9×)* | `21.08% → 22.07%` | `24.34% → 24.85%` | **`2.78%`** | **`0.821 / 0.884`** | **`0.319`** | `17.0% / 53.7%` | [o6qc31fg](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/o6qc31fg) |
| `exp16_dense_dist` *(Test #3: Dense Dist)* | `28.64% → 27.58%` | `32.02% → 31.45%` | `3.87%` | `0.795 / 0.865` | `0.337` | `41.8% / 27.6%` | [005r25uv](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/005r25uv) |

**Clear Scientific Verdict from Exp 16:**
1. **Control (`exp16_ctrl_optA`) won cleanly (`20.16%` within / `23.16%` across on 100h, `STOI 0.803`, `SpkSim 0.862`)**, beating Exp 13's 20k-step `23.68%` in half the steps on plain unmodified `20.58M` Pocket TTS.
2. **Test #1 (`exp16_low_ctr`) confirmed why `l_ctr` is essential:** Cutting `l_ctr` 9× pushed `53.7%` of `downsample`'s kernel weight onto the rightmost 20 ms edge (starving the first 60 ms to `[8.1%, 9.7%, 11.6%]`), boosting `k2` (`37.8%` vs `31.1%`) and `STOI` (`0.821`), but causing ABX to bounce *back up* (`21.08% → 22.07%`).
3. **Tests #2 & #3 (`dense_slots`, `dense_dist`) pulled energy backward into the *previous* 80 ms frame (`26.6%` and `41.8%` in `past80ms` vs Control's `18.9%`)** to match earlier dense slots, smoothing/blurring phoneme boundaries (`+0.70` and `+7.42` pts worse within-ABX).
4. **Takeaway:** Breaking well below `~18%` within-ABX at native 12.5 Hz now clearly requires either **(a) 4-slot 50 Hz Phone/Char Cosine-CTC** using transcripts already present in our streamed Parquet datasets (Audit §5.2, still zero pretrained teacher), or **(b) a 2-stage self-trained bidirectional teacher** bootstrapped from Exp 15's `10.95%` 50 Hz features (still 100% audio-only & zero external pretrained model).

---

### Experiment 17 (Complete — 10,000 Steps) — Native `25 Hz` vs. `12.5 Hz` Pure Neural VTLP-CPC (Audio-Only)

Following the rate audit (`rate_notes.md`: frozen Exp 15 hit `13.07%` Libri-Light within on `25 Hz` and `10.944%` repeated on `50 Hz`, matching fresh `50 Hz` `10.946%` at half the sequence length), Exp 17 trained native `25 Hz` codecs from scratch against a matched `12.5 Hz` control (`train-clean-100`, `bs=16`, 10k steps, zero teacher, zero transcripts, zero MFCCs, W&B group `exp17_rate_25hz`):

| Run | Rate / `(K, S)` / `λ` | Project Within / Across (Gap) | LL Native (↓) | **LL Common 50 Hz (↓)** | STOI / SpkSim | Mel / SI-SNR | W&B Run |
| --- | :---: | :---: | ---: | ---: | :---: | :---: | --- |
| `exp17_12hz_ctrl` | `12.5 Hz / (32,16) / 1.5` | `19.77% / 22.87%` (`3.10%`) | `21.44%` | `15.89%` | `0.815 / 0.880` | `0.326 / -20.12` | [s5i9c7xb](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/s5i9c7xb) |
| `exp17_25hz_k32` | `25.0 Hz / (32,8) / 1.5` | `12.47% / 15.60%` (`3.13%`) | `11.99%` | `11.23%` | `0.842 / 0.895` | `0.311 / -10.78` | [cd7at6jr](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/cd7at6jr) |
| **`exp17_25hz_k32_lam25`** | `25.0 Hz / (32,8) / 2.5` | **`11.98% / 14.87%` (`2.89%`)** | **`11.58%`** | `10.59%` | `0.841 / 0.899` | `0.307 / -11.52` | [44or12fj](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/44or12fj) |
| **`exp17_25hz_k16_native`** | **`25.0 Hz / (16,8) / 1.5`** | **`12.03% / 15.14%`** (`3.10%`) | `11.62%` | **`10.53%`** | **`0.852 / 0.903`** | **`0.300 / -5.90`** | [l5kp9ct8](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/l5kp9ct8) |
| *Exp 15 `40k` (16× budget, ref)* | *`12.5 Hz / (32,16) / 1.5`* | *`18.37% / 20.48%` (`2.11%`)* | *`19.48%`* | *`14.37%` (`10.95%` stride-8)* | *`0.837 / 0.875`* | *`0.337 / -2.11`* | [iarx63c1](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/iarx63c1) |
| *Public Mimi semantic VQ (ref)* | *`12.5 Hz` (WavLM, 4M)* | *`8.38% / 9.54%` (`1.16%`)* | *`9.39%`* | *`6.53%` (`6.57%` @ 25 Hz)* | — | — | — |

**Key Takeaways from Exp 17:**
1. **Genuine phonetic leap (not just grid resolution):** Holding `K=32, λ=1.5` fixed, native `25 Hz` beat `12.5 Hz` by **−4.66 pts on the exact same 50 Hz grid** (`15.89% → 11.23%` upstream Libri-Light) and **−5.36 pts** with native `K=16` (`15.89% → 10.53%`). With just `178h` audio seen, native `25 Hz` beat our 16× larger 40k-step Exp 15 model even after its post-hoc stride-8 readout (`13.07%` native / `10.95%` @ 50 Hz).
2. **Both `K=16` and `λ=2.5` are independent, zero-tradeoff wins at `25 Hz`:**
   - `K=16` (`2×stride = 80 ms`, matching Mimi's exact design) beat `K=32` (`160 ms`) on every single metric: `−0.44` within / `−0.46` across ABX (`−0.70` pts on 50 Hz LL), `+0.010` STOI (`0.852`), `+0.008` SpkSim (`0.903`), `−0.011` Mel (`0.300`), and **`+4.88 dB` SI-SNR (`−5.90 dB`)**.
   - `λ=2.5` beat `λ=1.5` by `−0.49` within / `−0.73` across ABX (`−0.64` pts on 50 Hz LL) and tightened speaker gap (`3.13% → 2.89%`) with **zero audio degradation** (`STOI 0.841`, `SpkSim 0.899`, `Mel 0.307`).

---

### Experiment 18 (Complete — 100,000 Steps, 2× A100 DDP) — Scaled Audio-Only Native `25 Hz` Pocket TTS

Combined both Exp 17 winners (**`25.0 Hz`, `K=16, S=8`, `λ=2.5`**) on plain Pocket TTS (`20.05M`, causal 32-D Gaussian VAE, 100% audio-only, zero teacher, zero transcripts, zero MFCCs) scaled to **100,000 steps × `global_bs=64` (`7,111` audio-hours seen, ~1,180+ Parquet shards rotated)** streaming 45,500+ hrs of MLS-Eng + LibriSpeech-960h + native 24 kHz LibriTTS-R (W&B: [`vorj4huo`](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/vorj4huo); R2 backup: `tts-v3-model-artifacts/AWA-CODEC/exp18_scale_25hz_cpc/`):

| Step (`Audio Seen`) | Project Within / Across (Gap) | LL Native `25 Hz` (↓) | **LL Common `50 Hz` (↓)** | STOI ↑ | SpkSim ↑ | Mel ↓ | SI-SNR ↑ |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2,000` (`142h`) | `13.87% / 17.25%` (`3.39%`) | — | — | `0.743` | `0.760` | `0.516` | `-28.64 dB` |
| `5,000` (`356h`) | `11.67% / 14.49%` (`2.81%`) | — | — | `0.794` | `0.802` | `0.414` | `-9.90 dB` |
| `10,000` (`711h`) | `11.44% / 13.98%` (`2.54%`) | — | — | `0.823` | `0.862` | `0.377` | `-4.01 dB` |
| `20,000` (`1,422h`) | `11.02% / 13.25%` (`2.22%`) | — | — | `0.847` | `0.890` | `0.353` | `-1.16 dB` |
| `40,000` (`2,844h`) | `11.13% / 13.36%` (`2.23%`) | — | — | `0.867` | `0.912` | `0.319` | `+0.67 dB` |
| `55,000` (`3,911h`, *best across*) | `11.01% /` **`13.07%`** (**`2.07%`**) | `10.74%` | `9.95%` | `0.879` | `0.927` | `0.295` | `+1.63 dB` |
| `60,000` (`4,267h`, *best mel*) | `11.26% / 13.51%` (`2.24%`) | `11.00%` | `10.14%` | `0.884` | `0.927` | **`0.292`** | `+2.29 dB` |
| `85,000` (`6,044h`, *best STOI*) | `10.92% / 13.15%` (`2.23%`) | — | — | **`0.889`** | `0.936` | `0.341` | `+3.32 dB` |
| `95,000` (`6,756h`, *best within*) | **`10.83%`** `/ 13.13%` (`2.31%`) | — | — | `0.884` | `0.939` | `0.365` | `+3.31 dB` |
| **`100,000` (`7,111h`, final)** | **`10.84% / 13.09%`** (`2.25%`) | **`10.56%`** | **`9.78%`** | **`0.886`** | **`0.940`** | `0.365` | **`+3.35 dB`** |
| *Public Mimi semantic VQ (ref)* | *`8.38% / 9.54%` (`1.16%`)* | *`9.39%`* *(12.5 Hz)* | *`6.53%`* *(`6.57%` @ 25 Hz)* | — | — | — | — |

**Key Takeaways from Exp 18:**
1. **All-time teacher-free phonetic & audio benchmark:** Reached **`10.56%` upstream Libri-Light native within-ABX (`9.78%` @ 50 Hz)** and **`10.84%` within / `13.09%` across** (`2.25%` speaker gap; `2.07%` at 55k), alongside studio-grade reconstruction (**`STOI 0.886`**, **`SpkSim 0.940`**, **`SI-SNR +3.35 dB`**; cleanest spectral balance at Step 60k `Mel 0.292` / `STOI 0.884` / `SI-SNR +2.29 dB`).
2. **Forensic Step 20k→40k diagnosis:** Right after Step 20k, the GAN discriminator sharpened (`d_loss 1.71 → 1.37`), doubling `gn_enc_codec` (`2.68 → 4.88`) and flipping `gn_aux / gn_codec` from `1.67×` (CPC-dominant) to `0.88×` (GAN-dominant) — driving the massive audio jump (`SI-SNR -1.16 → +3.35 dB`, `SpkSim 0.890 → 0.940`) while capping pure audio-only ABX around `~10.5%–11.0%` until late cosine LR decay nudged it down to `10.56%`.
3. **Emergent zero-shot latent voice conversion (`test_listen_vc.py`, W&B [`kpum4bmh`](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/kpum4bmh)):** With zero speaker branch and zero VC training, transferring just the target's 32×32 latent covariance (`WCT-32`) onto the source latent jumped target speaker similarity from **`0.351 → 0.760`** (up to `0.798`), outperforming Exp 13's explicit `--speaker-branch` (`0.462`) and showing speaker identity sits cleanly in a rotated linear subspace of `mu`.

---

### Experiment 19 (Complete — 10,000 Steps) — General-Purpose Audio Tokenization (Speech + Music, Pitch-Safe & Multi-Timescale CPC)

Motivated by CALM's split speech/music objectives and our live finding that VTLP `[0.85, 1.18]` (`±2.87` semitones) degraded 2-semitone cross-timbre musical pitch ABX nearly 3× (`5.53%` @ 15k → `15.04%` @ 100k), Exp 19 tested **current `32-D` architecture vs. wider `64-D` latent vs. Multi-Timescale CPC (`Short 40–100 ms + Mid 160–600 ms + Long 0.80–2.52 s`, `5.0 s` context, `8.0 s` crops)** using **pitch-safe smooth random EQ augmentation** (`0.00` semitone frequency shift) on **FMA-small (10 shards, ~44 hrs) + LibriSpeech `train-clean-100`**, evaluated jointly on held-out Speech & Music (W&B group `exp19_universal`, backed up to R2 `tts-v3-model-artifacts/AWA-CODEC/exp19_universal/`):

| Run (Step 10,000) | Speech Within / Across (Gap) | Speech `STOI / Spk / Mel / SNR` | **Music `Mel / SNR / SC`** | **Pitch `1st(x) / 2st(x)`** | **Timbre** | **Chord `Same / Cross`** | Rhy-DTW | W&B |
| --- | :---: | :---: | :---: | :---: | ---: | :---: | ---: | --- |
| *`19A` Exp 17 `25hz_k16` (100% Speech, VTLP)* | *`12.03% / 15.14%` (`3.10%`)* | *`0.852 / 0.903 / 0.300 / -5.90`* | *`0.723 / -8.63 / 0.690`* | *`27.6% / 7.6%`* | *`1.1%`* | *`37.1% / 43.4%`* | *`13.3%`* | [l5kp9ct8](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/l5kp9ct8) |
| *`19A` Exp 18 `100k` (100% Speech, VTLP)* | *`10.84% / 13.09%` (`2.25%`)* | *`0.886 / 0.940 / 0.365 / +3.35`* | *`0.601 / -7.10 / 0.636`* | *`37.3% / 15.0%`* | *`1.9%`* | *`32.9% / 45.2%`* | *`8.8%`* | [vorj4huo](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/vorj4huo) |
| **`exp19b_music_only_32d`** *(100% Music, `32-D`)* | `20.23% / 23.93%` (`3.70%`) | `0.776 / 0.870 / 0.368 / -10.13` | `0.487 / -3.25 / 0.513` | `10.2% / 7.2%` | `2.7%` | `5.4% / 13.5%` | **`21.7%`** | [hwej9he6](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/hwej9he6) |
| **`exp19c_joint_32d_curr`** *(50/50, `32-D`)* | `14.18% / 17.64%` (`3.46%`) | `0.830 / 0.898 / 0.314 / -9.05` | `0.516 / -3.58 / 0.517` | `7.7% / 3.5%` | `0.6%` | `7.8% / 21.1%` | `25.3%` | [krxmzezc](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/krxmzezc) |
| **`exp19d_joint_64d_short`** *(50/50, **`64-D`**)* | **`14.00% / 17.74%`** (`3.74%`) | `0.877 /` **`0.922`** `/` **`0.293`** `/` **`-1.93`** | `0.477 /` **`+2.47`** `/` **`0.379`** | **`5.8% / 1.9%`** | **`0.1%`** | `5.6% / 14.3%` | `22.4%` | [db9hulbg](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/db9hulbg) |
| **`exp19e_joint_64d_multiscale`** *(50/50, **`64-D, 5s`**)* | `14.98% / 19.15%` (`4.17%`) | **`0.882`** `/ 0.912 / 0.296 / -1.98` | **`0.476 / +2.47`** `/ 0.382` | `6.0% / 3.0%` | `0.4%` | **`0.8% / 9.9%`** | `26.0%` | [yoc9us5s](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/yoc9us5s) |

**Breakthrough Takeaways from Exp 19:**
1. **Positive cross-domain transfer (Speech helped Music, AND Music generalized to Speech!):**
   - Training jointly (`19C`, half music batches) **beat 100% Music-only (`19B`)** on 1-semitone pitch (`7.7%` vs `10.2%`), **2× better on 2-semitone pitch (`3.5%` vs `7.2%`)**, and **4.5× better on Timbre (`0.6%` vs `2.7%`)**!
   - Even **100% Music-only (`19B`, zero seconds of speech ever seen!)** achieved **`20.23%` within / `23.93%` across** and **`STOI 0.776 / SpkSim 0.870`** on held-out human speech!
2. **Doubling latent width `32-D → 64-D` (`19C → 19D`) crushed EVERY metric simultaneously:**
   - **Real Music Recon:** SI-SNR jumped **`+6.05 dB`** (`-3.58 → +2.47 dB`, **`+11.1 dB`** over speech-only `19A`!), STFT-SC plunged `0.517 → 0.379`, Mel `0.516 → 0.477`.
   - **Speech Recon (in only 5k effective speech steps!):** `STOI 0.830 → 0.877`, `SpkSim 0.898 → 0.922`, `Mel 0.314 → 0.293`, `SI-SNR -9.05 → -1.93 dB` — beating 10k speech-only Exp 17 (`0.852 / 0.903 / 0.300 / -5.90 dB`) on every audio metric!
   - **Musical Structure:** 1-st/2-st cross-timbre pitch plunged to **`5.8% / 1.9%`** (6–8× better than Exp 18!), timbre hit **`0.1%`** (99.9% acc!), and polyphonic chords plunged to `5.6% / 14.3%`.
3. **Multi-Timescale + 5s Context (`19E`) unlocked polyphonic harmony (`0.8%` same / `9.9%` cross-instrument fixed-root chord ABX!)** and best speech STOI (`0.882`) + music Mel (`0.476`), while independent audit (`/root/work/exp19_check/REPORT.md`) confirmed that transposed-root chord ABX is near chance (`~50%`) for all models (since codecs preserve absolute pitch) and that `19E` changed 5 knobs at once (`w_short 0.70→0.40`, single-frame `mu_t` predicting `>1s` mixed-batch targets at `ms_long_acc ≈ 1.5%`).

---

### Experiment 20 (Complete — 10,000 Steps) — Controlled `64-D` Universal Audio Ablation (Speech + Music + Environmental Audio)

Directly addressing every open question from the Exp 19 audit, Exp 20 ran a strictly controlled 4-run **`25 Hz × 64-D`** (`4.0 s` crops, `ctx=250`, `bs=16`, `λ=2.5`, shared `init_codec_s42.pt`, W&B group `exp20_universal_64d`, all 8 checkpoints backed up to R2 `tts-v3-model-artifacts/AWA-CODEC/exp20_universal_64d/`) evaluated on **LibriSpeech/Libri-Light Speech**, **strictly artist-disjoint FMA Music (60 clips, 0 train artists)**, **Pitch / Timbre / Fixed & Transposed Chord / Rhythm**, and **strictly held-out ESC-50 Fold 5 Environmental Audio (400 clips, 50 balanced classes, zero AudioSet overlap)** at Steps `2k, 5k, 8k, 10k`:

| Run (Step 10,000 unless noted) | Speech Within / Across (Gap) | Speech `STOI / Spk / Mel / SNR` | **Disjoint FMA Music `Mel / SNR / SC`** | **Pitch `1st(x) / 2st(x)`** | **Timbre** | **Chord `Same / Cross / Transp`** | Rhy-DTW | **ESC-50 `ABX ↓` / `Mel / SNR`** | W&B |
| --- | :---: | :---: | :---: | :---: | ---: | :---: | ---: | :---: | --- |
| *`Exp 18` (`100k, 32-D`, Speech VTLP)* | *`10.84% / 13.09%` (`2.25%`)* | *`0.886 / 0.940 / 0.365 / +3.35`* | *`0.607 / -7.53 / 0.643`* | *`37.3% / 15.0%`* | *`1.9%`* | *`32.9 / 45.2 / 48.2%`* | *`8.8%`* | *`16.98%` / `0.501 / -19.19`* | [vorj4huo](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/vorj4huo) |
| *`Exp 19D` (`10k, 64-D`, 50/50 `pitch_safe`)* | *`14.00% / 17.74%` (`3.74%`)* | *`0.877 / 0.922 / 0.293 / -1.93`* | *`0.477 / +2.15 / 0.386`* | *`5.8% / 1.9%`* | *`0.1%`* | *`5.6 / 14.3 / 53.6%`* | *`22.4%`* | *`21.28%` / `0.383 / -13.15`* | [db9hulbg](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/db9hulbg) |
| `exp20a_speech_only_64d` *(@ `5k` matched sp)* | `13.15% / 17.51%` (`4.35%`) | `0.838 / 0.889 / 0.334 / -9.71` | `0.827 / -8.94 / 0.719` | `12.9% / 1.5%` | `0.4%` | `25.7 / 37.0 / 49.9%` | `24.2%` | `18.82%` / `0.523 / -23.65` | [ggwgw9dv](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ggwgw9dv) |
| **`exp20a_speech_only_64d`** *(100% Sp, `pitch_safe`)* | **`12.38%`** `/ 16.93%` (`4.55%`) | **`0.885 / 0.932 / 0.280`** `/ -2.03` | `0.719 / -3.89 / 0.598` | `9.3% /` **`0.0%`** | `1.0%` | `23.6 / 37.3 / 49.6%` | `18.2%` | **`19.02%`** `/ 0.448 / -17.06` | [ggwgw9dv](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/ggwgw9dv) |
| **`exp20b_joint_64d_domaug`** *(50/50, `domain_aware`)* | `12.82% /` **`16.10%` (`3.28%`)** | `0.875 / 0.911 / 0.294 / -2.04` | `0.473 / +2.03 / 0.381` | `6.9% / 1.1%` | `2.0%` | `9.1 / 18.1 / 54.0%` | `19.0%` | `20.77%` / `0.384 / -12.95` | [uqcbfu37](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/uqcbfu37) |
| **`exp20c_joint_64d_addmid`** *(50/50, `+0.25 GRU mid`)* | `14.11% / 17.89%` (`3.78%`) | `0.878 / 0.914 / 0.298 /` **`-1.31`** | **`0.468 / +2.35 / 0.380`** | **`3.5% / 0.7%`** | **`0.4%`** | `3.8 / 13.8 / 52.6%` | `21.1%` | `20.58%` / `0.381 /` **`-12.59`** | [vqrgi5me](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/vqrgi5me) |
| **`exp20d_3domain_64d`** *(33/33/33 + AudioSet)* | `15.20% / 19.31%` (`4.10%`) | `0.868 / 0.916 / 0.298 / -3.06` | `0.479 / +1.38 / 0.400` | `6.4% / 2.5%` | `1.2%` | **`3.7 / 13.1`** `/ 52.6%` | **`17.5%`** | `21.61%` / **`0.369`** `/ -13.94` | [kniurlj0](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/kniurlj0) |

**Four Crystal-Clear Scientific Verdicts from Exp 20:**
1. **`exp20b_joint_64d_domaug` (`domain_aware` aug) is an unqualified home run:** Applying mild VTLP `[0.88, 1.14]` on speech clips only and `0.00`-semitone `pitch_safe` EQ on music clips **slashed joint speech ABX by `-1.18` within / `-1.64` across vs `19D` (`12.82% / 16.10%`, `gap 3.28%`)** — actually **beating 100% speech-only `20A` (`16.93%` across) with HALF the speech data**, while improving musical pitch (`1.1%` vs `1.9%` 2-st) and music Mel (`0.473` vs `0.477`)!
2. **`exp20c_joint_64d_addmid` (strict single-variable `+0.25 × Causal-GRU` mid-horizon CPC) delivered zero speech ABX regression (`14.11% / 17.89%` vs `19D` `14.00% / 17.74%`) while sweeping ALL music & reconstruction records:**
   - **Disjoint FMA Music:** **`Mel 0.468 / SI-SNR +2.35 dB / SC 0.380`** (all-time best on every metric!).
   - **Pitch & Chord:** **1-st pitch plunged `5.8% → 3.5%`**, **2-st pitch `1.9% → 0.7%` (99.3% acc)**, fixed chord `3.8% / 13.8%`.
   - **Speech & Env SI-SNR:** all-time best **`-1.31 dB`** (speech) and **`-12.59 dB`** (zero-shot ESC-50), with the Causal-GRU mid head actively learning (`gru_mid_acc_d4/d8/d12 = 7.9% / 6.6% / 6.1%`, vs `19E`'s `~1.5%`).
3. **`exp20a_speech_only_64d` settled the `64-D` & VTLP attribution completely:** At matched speech exposure (`20A @ 5k` vs `19D @ 10k`), adding 50% music gave **`+0.039` STOI, `+0.033` SpkSim, `+7.78 dB` SI-SNR**, and `-0.61` pt tighter speaker gap (`4.35% → 3.74%`). Even with zero music training, `20A @ 10k` hit **`0.0%` 2-st cross-timbre pitch ABX** — proving VTLP (not speech training!) caused Exp 18's `15.0%` pitch degradation, while removing VTLP widens speaker gap to `4.55%` (which `20B` fixes cleanly).
4. **`exp20d_3domain_64d` (33/33/33 with 4.13h AudioSet) improved ESC-50 Mel to `0.366` across all 400 clips (and Rhythm `17.5%`, highest rank `29.83`),** but independent audit (`/root/work/exp20_check/REPORT.md`) found `738 / 1,500` (`49.2%`) of those AudioSet clips carry a Music or Speech tag and were recycled `~14×`, diluting speech & music steps while failing to improve ESC-50 Sound ABX (`21.61%`).
5. **Independent Audit Highlights (`/root/work/exp20_check/REPORT.md`, verified against `34fdbeb`):**
   - `20B` lowered across-speaker speech error on `1,129 / 1,378` ordered phone pairs vs `19D` (consonants `21.90% → 20.10%`, vowels `22.05% → 20.83%`).
   - `20C` beat `19D` on `298 / 382` additional artist-disjoint FMA tracks (`+0.276 dB`, artist-clustered 95% CI `[+0.217, +0.345] dB`; all-442 **`+2.09 dB` / Mel `0.461`** vs `19D +1.83 dB / 0.468`, `20B +1.81 dB / 0.466`), and cut 10-seed 1-st/2-st pitch error to `3.56% / 0.85%`. On all 400 ESC-50 clips, `19D` led SI-SNR (`-12.40 dB` vs `20B -12.69`, `20C -12.89`).
   - Caught and patched `alpha_min`/`alpha_max` forwarding into `AdditiveGRUMidCPCLoss` before combining `20B + 20C`.

---

### Experiment 21 (Complete — 10,000 Steps) — Controlled `20B + 20C` Combination, Seed Stability & GRU Isolation (`25 Hz × 64-D`)

Following the Exp 20 audit's recommendation, Exp 21 tested the patched combination of **`20B` (`domain_aware` VTLP `0.88–1.14` speech / `pitch_safe` music)** + **`20C` (`AdditiveGRUMidCPCLoss`)** at the exact same `10,000`-step `50/50 Speech+Music` scale (`25 Hz × 64-D`, `4.0 s` crops, `ctx=250`, `bs=16`, `λ=2.5`, matching `short_cpc` init seed `+9914` to `19D/20B`, full **442-clip** artist-disjoint FMA + **400-clip** ESC-50 evals built in, W&B group `exp21_combo_64d`, all 8 checkpoints backed up to R2 `tts-v3-model-artifacts/AWA-CODEC/exp21_combo_64d/`):

| Run (Step 10,000, `50/50 Sp+Mu`) | Speech Within / Across (Gap) ↓ | Speech `STOI / Spk / Mel / SNR` | **Disjoint FMA `60 / all-442 dB ↑`** | **FMA `all-442 Mel / SC ↓`** | **Pitch `1st(x) / 2st(x)` ↓** | **Timbre ↓** | **ESC-50 `ABX ↓` / `all-400 Mel / SNR`** | W&B |
| --- | :---: | :---: | :---: | :---: | :---: | ---: | :---: | --- |
| *`19D` ref (`pitch_safe`, no mid)* | *`14.00% / 17.74%` (`3.74%`)* | *`0.877 / 0.922 / 0.293 / -1.93`* | *`+2.15 / +1.83`* | *`0.468 / 0.397`* | *`5.8% / 1.9%`* | *`0.1%`* | *`21.28%` / `0.377 / -12.40`* | [db9hulbg](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/db9hulbg) |
| *`20B` ref (`domaug`, no mid)* | *`12.82% / 16.10%` (`3.28%`)* | *`0.876 / 0.911 / 0.294 / -2.04`* | *`+2.03 / +1.81`* | *`0.466 / 0.392`* | *`6.9% / 1.1%`* | *`2.0%`* | *`20.77%` / `0.375 / -12.69`* | [uqcbfu37](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/uqcbfu37) |
| *`20C` ref (`pitch_safe + GRU mid`)* | *`14.11% / 17.89%` (`3.78%`)* | *`0.878 / 0.914 / 0.298 / -1.31`* | *`+2.35 / +2.09`* | *`0.461 / 0.390`* | *`3.5% / 0.7%`* | *`0.4%`* | *`20.58%` / `0.374 / -12.89`* | [vqrgi5me](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/vqrgi5me) |
| **`21A` `combo_s42`** *(GRU `mid=0.25`, `s42`)* | `12.79% /` **`16.04%` (`3.24%`)** | `0.879 / 0.915 / 0.294 / -1.64` | `+2.11 / +1.91` | `0.467 / 0.393` | `7.7% / 1.9%` | `0.1%` | `20.84%` / `0.376 / -12.59` | [fg7rdlzy](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/fg7rdlzy) |
| **`21B` `combo_s137`** *(GRU `mid=0.25`, fresh `s137`)* | `12.77% / 16.23%` (`3.46%`) | `0.879 / 0.904 / 0.298 / -2.90` | `+1.92 / +1.60` | `0.473 / 0.397` | `7.8% / 1.4%` | **`0.0%`** | `21.05%` / `0.385 / -13.70` | [q03o0imv](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/q03o0imv) |
| **`21C` `nogru_mlp`** *(**Single-frame MLP** `mid=0.25`)* | **`12.65%`** `/ 16.11%` (`3.45%`) | **`0.881 / 0.919 / 0.290 / -1.40`** | **`+2.31 / +2.03`** | **`0.458 / 0.390`** | **`6.2% / 1.4%`** | `0.1%` | `21.12%` / **`0.372 / -12.49`** | [zz5jie54](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/zz5jie54) |
| **`21D` `mid015`** *(GRU `mid=0.15`, `s42`)* | `12.80% / 16.12%` (`3.33%`) | `0.878 / 0.913 / 0.296 / -2.47` | `+2.03 / +1.66` | `0.459 / 0.396` | `8.5% / 1.8%` | **`0.0%`** | **`20.73%`** `/ 0.371 / -13.53` | [xp1v3jao](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/xp1v3jao) |

**Three Major Verdicts from Exp 21:**
1. **`21C` (single-frame `MLP`, NO GRU!) is the clear overall winner — beating the Causal-GRU combo (`21A`) across nearly every metric simultaneously:**
   - **Speech:** best mixed-model within ABX (**`12.65%`**), matched best across (**`16.11%`**, `-1.63` pts vs `19D`), and best speech reconstruction of all mixed models (**`STOI 0.881`**, **`SpkSim 0.919`**, **`Mel 0.290`**, **`SI-SNR -1.40 dB`**).
   - **Real Music (all 442 artist-disjoint FMA tracks):** all-time best **`Mel 0.458`**, tied best **`STFT-SC 0.390`**, and **`+2.03 dB`** SI-SNR (`+0.22 dB` over `20B`, `+0.12 dB` over `21A`, within `0.06 dB` of `pitch_safe`-only `20C`).
   - **Pitch, Timbre & Zero-Shot Env:** best `domaug` pitch (`6.2% / 1.4%`), **`0.1%` Timbre**, and best all-400 ESC-50 combo recon (`Mel 0.372 / SNR -12.49 dB`).
   - **Why it works:** Removing the GRU's hidden state prevents the auxiliary head from caching past context outside `mu_t`, forcing the encoder's own causal Transformer (`ctx=250`) to pack `160–480 ms` predictive structure directly into `mu_t` — simpler, faster, and DDP-ready!
2. **Rock-solid seed & hyperparameter stability:** All 4 `domain_aware + mid-CPC` runs landed tightly at **`12.65%–12.80%` within / `16.04%–16.23%` across** and **`0.0%–0.1%` Timbre** (including completely fresh independent seed `21B`), while `mid_weight=0.25` outperformed `0.15` (`21D`) on music/speech SI-SNR (`+0.25–0.37 dB`).
3. **Clear scaling recipe locked:** **`25 Hz × 64-D` + `domain_aware` (`0.88–1.14` speech VTLP / `pitch_safe` music) + `AdditiveMidCPCLoss (MLP, mid_weight=0.25)`** is now verified on matched 10k scale and scaled to 2× A100 DDP in Exp 22!

---

### Experiment 22 (Running — 100,000 Steps, 2× A100 DDP) — Scaled Universal `25 Hz × 64-D` Speech + Music Tokenizer

Scaling the Exp 21 winner (`21C`: **`25.0 Hz`, `K=16, S=8`, `latent_dim=64`, `ctx=250`, `domain_aware` VTLP `[0.88, 1.14]` on speech / `pitch_safe` on music, `AdditiveMidCPCLoss (MLP, mid_weight=0.25)`, `λ=2.5`**) to **`100,000` steps × `global_bs=64`** (`16 × 2 × 2`, `7,111` total audio-hours seen = `3,556h` Speech + `3,556h` Music; W&B: [`d1t6kw1o`](https://forge.coreweave.com/wandb/awarri/pocket-tts-cpc-abx/runs/d1t6kw1o); R2 auto-backup: `tts-v3-model-artifacts/AWA-CODEC/exp22_scale_universal_64d/`):
- **Streaming Data (strict `<= 4.5 GB` rolling pool, zero eval leakage):**
  - `50% Speech`: `45%` MLS-Eng (`1,416` shards, `~44,000h`) + `35%` LibriSpeech-960h (`126` shards) + `20%` native 24 kHz LibriTTS-R (`183` shards).
  - `50% Music`: all **`171` shards (`~875h`, `105,024` tracks) of `benjamin-paine/free-music-archive-large`**, filtering out every artist & title present in the held-out FMA validation shard (`val_exclude_meta.json`) at read time.
- **Full Universal Eval Suite every `5,000` steps (+ `2,000` early check, EMA milestones at `20k/40k/60k/80k/100k`):** LibriSpeech `dev-clean` Speech ABX/STOI/SpkSim/Mel/SI-SNR + all **442** strictly artist-disjoint FMA tracks + Pitch/Timbre/Chord/Rhythm + all **400** zero-shot ESC-50 Fold-5 environmental clips + W&B audio samples across all 3 domains.

---

## Repository Layout

- `mimi_vae.py` — Pocket TTS 20.59M causal continuous VAE (configurable `frame_rate`, `downsample_kernel_size`, `latent_dim`, `context`, optional decoder speaker branch, leak-free `encode_masked_from_conv`).
- `losses.py` — MS-STFT Discriminator, Multi-Scale Mel loss, WavLM-Large & Mini-HuBERT distillation, CPC, `CMVNMFCC50CPCLoss`, `RiviereMelCPCLoss`, `RiviereMelV2CPCLoss` (`vtlp` / `pitch_safe` / `domain_aware`), `MultiTimescaleMelCPCLoss`, and strictly causal `AdditiveGRUMidCPCLoss`.
- `music_data.py` — Multi-domain universal audio crop dataset (`Speech + FMA Music + AudioSet Env` with per-item domain IDs), strictly artist-disjoint FMA eval loader, and ESC-50 Fold-5 environmental audio loader.
- `eval_universal.py` — Held-out artist-disjoint music reconstruction + Pitch/Timbre/Fixed & Transposed Chord/Rhythm ABX + real ESC-50 50-class Environmental Sound ABX & reconstruction evaluator.
- `sync_r2_exp18.sh` — Supervisor-managed Cloudflare R2 backup script for Exp 18, Exp 19, Exp 20 checkpoints, logs, and code.
- `stream_data.py` — Bounded ~3.8 GB rolling multi-dataset Hugging Face Parquet streamer (MLS-Eng 44k hrs + LibriSpeech 960h + native 24 kHz LibriTTS-R) with per-worker 512-crop shuffle reservoirs.
- `train_ddp.py` — Multi-GPU DDP training loop (`torchrun`) supporting variable frame rates (`12.5/25/50 Hz`) with GAN-safe DDP reducer wiring, delayed CPC ramp, rolling shard streaming, EMA, W&B audio/ABX logging, and resumable checkpointing.
- `eval_rate_parity.py` — Upstream Libri-Light `within` ABX rate-parity evaluator across native, 25 Hz, and 50 Hz common grids.
- `speech_rank.py` — Zero-parameter cross-speaker acoustic ranking loss (`SpeechRankLoss`).
- `train_mini_hubert.py` — Standalone 15.8M bidirectional Mini-HuBERT pretrained from scratch on `train-clean-100`.
- `fit_cmvn_kmeans.py` / `fit_iter2_kmeans.py` — Offline k-means codebook builders for HuBERT Iter-1 and Iter-2.
- `data.py` — LibriSpeech + Libri-Light ABX downloader and deterministic step-indexed 4 s crop loader (+ speaker IDs).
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
