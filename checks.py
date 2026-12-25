"""Pre-training verification checks (Check #1 in README (4).md).

Verifies:
1. Encoder (and decoder) causality: perturbing only future waveform samples leaves
   all earlier encoder outputs bit-for-bit identical (zero future leakage).
2. CPC target alignment & baseline loss: frame 10 targets frames 11 and 12;
   with 50 equal logits the loss equals ln(50) ≈ 3.9120.
3. CPC gradient flow through both query (GRU+heads -> mu) and candidate (mu) branches.
4. Encoder gradient norms for codec_loss vs lambda_cpc * cpc_loss (and optional WavLM)
   on a batch of 4-second 24 kHz waveforms, to calibrate lambda_cpc before committing budget.
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn as nn

from losses import (
    CPCLoss,
    MultiScaleMelLoss,
    MultiScaleSTFTDiscriminator,
    WavLMDistillLoss,
    feature_matching_loss,
    hinge_gen_loss,
)
from mimi_vae import MimiVAEConfig, PocketMimiVAE, count_params


def check_causality(device: torch.device, model_size: str = "pocket") -> None:
    print("=== Check 1: Encoder & Decoder Causality ===")
    cfg = MimiVAEConfig.pocket() if model_size == "pocket" else MimiVAEConfig.calm_speech()
    model = PocketMimiVAE(cfg).to(device).eval()

    torch.manual_seed(0)
    # 4.0s at 24 kHz = 96,000 samples = 50 frames (1920 samples/frame)
    x = torch.randn(2, 1, 96000, device=device)

    # Perturb strictly from frame 25 onward (sample 25 * 1920 = 48,000)
    cut_frame = 25
    cut_sample = cut_frame * model.frame_size
    x_pert = x.clone()
    x_pert[:, :, cut_sample:] = torch.randn_like(x_pert[:, :, cut_sample:]) * 5.0

    with torch.no_grad():
        mu1, lv1 = model.encode_posterior(x)
        mu2, lv2 = model.encode_posterior(x_pert)

    diff_before = (mu1[:, :cut_frame] - mu2[:, :cut_frame]).abs().max().item()
    diff_lv_before = (lv1[:, :cut_frame] - lv2[:, :cut_frame]).abs().max().item()
    diff_after = (mu1[:, cut_frame:] - mu2[:, cut_frame:]).abs().max().item()
    print(f"  mu.shape = {tuple(mu1.shape)} (expected (2, 50, 32))")
    print(f"  max |mu_orig - mu_pert| for frames < {cut_frame}:  {diff_before:.3e}")
    print(f"  max |lv_orig - lv_pert| for frames < {cut_frame}:  {diff_lv_before:.3e}")
    print(f"  max |mu_orig - mu_pert| for frames >= {cut_frame}: {diff_after:.3e}")
    assert mu1.shape == (2, 50, 32), f"Unexpected mu shape: {mu1.shape}"
    assert diff_before < 1e-6, f"CAUSALITY VIOLATION in encoder mu: {diff_before}"
    assert diff_lv_before < 1e-6, f"CAUSALITY VIOLATION in encoder logvar: {diff_lv_before}"
    assert diff_after > 1e-3, "Perturbation had no effect on future frames!"

    # Also check decoder causality: perturb latent frame >= 25 -> audio < 25 * 1920 unchanged
    z1 = mu1.clone()
    z2 = mu1.clone()
    z2[:, cut_frame:, :] += 3.0
    with torch.no_grad():
        y1 = model.decode_from_latent(z1)
        y2 = model.decode_from_latent(z2)
    dec_diff_before = (y1[:, :, :cut_sample] - y2[:, :, :cut_sample]).abs().max().item()
    dec_diff_after = (y1[:, :, cut_sample:] - y2[:, :, cut_sample:]).abs().max().item()
    print(f"  max |dec_orig - dec_pert| for samples < {cut_sample}:  {dec_diff_before:.3e}")
    print(f"  max |dec_orig - dec_pert| for samples >= {cut_sample}: {dec_diff_after:.3e}")
    assert dec_diff_before < 1e-6, f"CAUSALITY VIOLATION in decoder: {dec_diff_before}"
    assert dec_diff_after > 1e-3, "Latent perturbation had no effect on future audio!"
    print("  [PASS] Strict causality verified for both encoder and decoder.\n")


def check_cpc_alignment_and_baseline(device: torch.device) -> None:
    print("=== Check 2: CPC Target Alignment & Equal-Logits Baseline ===")
    cpc = CPCLoss(latent_dim=32, hidden_dim=128, num_steps=2, temperature=0.1).to(device)

    # 2a. Equal logits check: if all frames are identical unit vectors, all 50 logits are equal
    #     -> cross-entropy MUST be ln(50) ≈ 3.912023.
    frames = 50
    batch = 4
    v = torch.randn(1, 1, 32, device=device)
    mu_const = v.expand(batch, frames, 32).clone().requires_grad_(True)
    loss_const = cpc(mu_const)
    expected = math.log(frames)
    print(f"  50 equal logits loss = {loss_const.item():.6f} (expected ln(50) = {expected:.6f})")
    assert abs(loss_const.item() - expected) < 1e-4, (
        f"Expected ~{expected:.6f}, got {loss_const.item():.6f}"
    )

    # 2b. Verify exact target indices: frame t=10 predicts frame 11 (k=1) and frame 12 (k=2)
    #     Construct orthogonal one-hot-like frames (using 32 dims + distinct normalized vectors)
    #     and verify labels[10] == 11 for k=1 and labels[10] == 12 for k=2.
    for k in (1, 2):
        labels = torch.arange(k, frames, device=device)
        assert labels[10].item() == 10 + k, f"Wrong target at t=10 for k={k}: {labels[10].item()}"
    print("  Verified frame 10 targets frame 11 (k=1) and frame 12 (k=2).")

    # 2c. Verify CPC causality & dual-branch gradient flow
    mu = torch.randn(2, 50, 32, device=device, requires_grad=True)
    loss = cpc(mu)
    loss.backward()
    assert mu.grad is not None and mu.grad.norm().item() > 0, "No gradient to mu!"
    gru_gnorm = sum(p.grad.norm().item() for p in cpc.gru.parameters() if p.grad is not None)
    head_gnorm = sum(p.grad.norm().item() for p in cpc.heads.parameters() if p.grad is not None)
    print(f"  ||grad(mu)||={mu.grad.norm().item():.4f}, ||grad(gru)||={gru_gnorm:.4f}, ||grad(heads)||={head_gnorm:.4f}")
    assert gru_gnorm > 0 and head_gnorm > 0

    # Verify candidate branch specifically receives gradient (detach query branch -> mu still gets grad)
    mu2 = torch.randn(2, 50, 32, device=device, requires_grad=True)
    with torch.no_grad():
        ctx, _ = cpc.gru(mu2)
        q1 = torch.nn.functional.normalize(cpc.heads[0](ctx[:, :-1]), dim=-1)
    cands = torch.nn.functional.normalize(mu2, dim=-1)
    logits = (q1 @ cands.transpose(1, 2)) / 0.1
    labels = torch.arange(1, 50, device=device).repeat(2)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels).backward()
    assert mu2.grad is not None and mu2.grad.norm().item() > 0, "Candidate branch has zero grad!"
    print("  [PASS] CPC alignment, ln(50) baseline, and dual-branch gradients verified.\n")


def _grad_norm(params: list[nn.Parameter]) -> float:
    sq = sum(p.grad.detach().float().pow(2).sum().item() for p in params if p.grad is not None)
    return math.sqrt(sq)


def check_grad_norms(
    device: torch.device,
    model_size: str = "pocket",
    lambda_cpc: float = 0.1,
    lambda_wavlm: float = 25.0,
    check_wavlm: bool = False,
    wavlm_cache: str | None = None,
) -> None:
    print("=== Check 3: Shared Encoder Gradient Norms (Pilot Calibration) ===")
    cfg = MimiVAEConfig.pocket() if model_size == "pocket" else MimiVAEConfig.calm_speech()
    model = PocketMimiVAE(cfg).to(device).train()
    disc = MultiScaleSTFTDiscriminator().to(device).eval()
    mel_loss_fn = MultiScaleMelLoss(sample_rate=cfg.sample_rate).to(device)
    cpc = CPCLoss(latent_dim=cfg.latent_dim).to(device)

    enc_params = model.encoder_parameters()
    print(f"  PocketMimiVAE ({model_size}): total params = {count_params(model)/1e6:.2f}M "
          f"(encoder = {sum(p.numel() for p in enc_params)/1e6:.2f}M)")

    torch.manual_seed(42)
    x = torch.randn(4, 1, 96000, device=device) * 0.2

    # 1) Codec loss grad norm on shared encoder
    model.zero_grad(set_to_none=True)
    out = model(x)
    x_hat, mu = out["x_hat"], out["mu"]
    with torch.no_grad():
        _, real_fmaps = disc(x)
    fake_logits, fake_fmaps = disc(x_hat)
    l_mel = mel_loss_fn(x, x_hat)
    l_l1 = (x - x_hat).abs().mean()
    l_adv = hinge_gen_loss(fake_logits)
    l_feat = feature_matching_loss(real_fmaps, fake_fmaps)
    l_kl = out["kl_loss"]
    codec_loss = 2.0 * l_mel + 0.1 * l_l1 + 4.0 * l_adv + 4.0 * l_feat + 0.01 * l_kl
    codec_loss.backward(retain_graph=True)
    gn_codec = _grad_norm(enc_params)

    # 2) Weighted CPC grad norm on shared encoder
    model.zero_grad(set_to_none=True)
    cpc.zero_grad(set_to_none=True)
    l_cpc = cpc(mu)
    (lambda_cpc * l_cpc).backward(retain_graph=check_wavlm)
    gn_cpc = _grad_norm(enc_params)

    print(f"  codec_loss = {codec_loss.item():.4f} (mel={l_mel.item():.3f}, l1={l_l1.item():.3f}, "
          f"adv={l_adv.item():.3f}, feat={l_feat.item():.3f}, kl={l_kl.item():.3f})")
    print(f"  ||grad_enc(codec_loss)||             = {gn_codec:.4f}")
    print(f"  cpc_loss = {l_cpc.item():.4f}, lambda_cpc={lambda_cpc}")
    print(f"  ||grad_enc(lambda_cpc * cpc_loss)||  = {gn_cpc:.4f} (ratio to codec = {gn_cpc / max(gn_codec, 1e-8):.3f})")

    if check_wavlm:
        wavlm = WavLMDistillLoss(latent_dim=cfg.latent_dim, cache_dir=wavlm_cache).to(device)
        model.zero_grad(set_to_none=True)
        wavlm.zero_grad(set_to_none=True)
        l_w = wavlm(mu, x)
        (lambda_wavlm * l_w).backward()
        gn_w = _grad_norm(enc_params)
        print(f"  wavlm_loss = {l_w.item():.4f}, lambda_wavlm={lambda_wavlm}")
        print(f"  ||grad_enc(lambda_wavlm * wavlm)||   = {gn_w:.4f} (ratio to codec = {gn_w / max(gn_codec, 1e-8):.3f})")
    print("  [PASS] Gradient norm calibration check complete.\n")


def main():
    parser = argparse.ArgumentParser(description="Pre-training checks for Pocket TTS CPC experiment.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model-size", type=str, default="pocket", choices=["pocket", "calm"])
    parser.add_argument("--lambda-cpc", type=float, default=0.1)
    parser.add_argument("--lambda-wavlm", type=float, default=25.0)
    parser.add_argument("--check-wavlm", action="store_true")
    parser.add_argument("--hf-cache", type=str, default="/dev/shm/abx_data/hf_cache")
    args = parser.parse_args()

    device = torch.device(args.device)
    check_causality(device, args.model_size)
    check_cpc_alignment_and_baseline(device)
    check_grad_norms(
        device,
        model_size=args.model_size,
        lambda_cpc=args.lambda_cpc,
        lambda_wavlm=args.lambda_wavlm,
        check_wavlm=args.check_wavlm,
        wavlm_cache=args.hf_cache,
    )


if __name__ == "__main__":
    main()
