"""One-pass auxiliary loss for PocketMimiVAE. Requires losses.py at 6cf4a8b.

Call loss_fn.to(device) once, outside the training loop. Pass clean mu,
24 kHz waveforms and a vector of integer speaker IDs on the same device.
No transcripts, phone labels, trained phonetic encoder, clustering, or projection head.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from losses import CMVNMFCCExtractor


class SpeechRankLoss(nn.Module):
    def __init__(self, threshold=0.30, margin=0.15, draws=32):
        super().__init__()
        self.mfcc = CMVNMFCCExtractor()
        self.threshold = threshold
        self.margin = margin
        self.draws = draws

    @torch.no_grad()
    def mine(self, wav, speakers, *, generator=None):
        # Compare X to two non-overlapping alternatives from one other clip.
        # Speaker IDs exclude the same speaker. Only acoustic features pick a winner.
        b, c, length = wav.shape
        assert c == 1 and length % 1920 == 0 and length >= 7*1920
        assert speakers.shape == (b,) and speakers.device == wav.device
        t = length // 1920
        sample = dict(device=wav.device, generator=generator)
        p = wav.float().reshape(b,t,1920).square().mean(-1)
        active = (p > p.amax(1,keepdim=True)*10**(-3.5)) & (p > 1e-10)
        active[:, :2] = False
        active[:, -2:] = False
        # Generate candidates independently of timestamps and features.
        x = torch.arange(b*t, device=wav.device).repeat_interleave(self.draws)
        ref = ((x // t) + torch.randint(1, max(b,2), x.shape, **sample)) % b
        a = ref*t + torch.randint(0,t,x.shape,**sample)
        other = ref*t + torch.randint(0,t,x.shape,**sample)
        active = active.flatten()
        valid = (speakers[x//t] != speakers[ref]) & ((a-other).abs() >= 3)
        valid &= active[x] & active[a] & active[other]
        with torch.autocast(device_type=wav.device.type, enabled=False):
            f = self.mfcc(wav.float()).reshape(b*t,39)
            def gap(features):
                u = F.normalize(features,dim=-1)
                return (u[x] * (u[a]-u[other])).sum(-1)
            shape = gap(f[:,:13])
            change = gap(f[:,13:])
        plus = (shape >= self.threshold) & (change >= self.threshold)
        minus = (shape <= -self.threshold) & (change <= -self.threshold)
        keep = valid & (plus | minus)
        near = torch.where(plus,a,other)
        far = torch.where(plus,other,a)
        return torch.stack((x,near,far),1)[keep]

    def rank(self, mu, triples):
        u = F.normalize(mu.float().flatten(0,1),dim=-1)
        x, near, far = triples.unbind(1)
        gap = (u[x]*(u[near]-u[far])).sum(-1)
        return F.relu(self.margin-gap).sum()/max(1,len(triples))

    def forward(self, mu, wav, speakers, *, generator=None):
        assert mu.shape[:2] == (wav.size(0),wav.size(-1)//1920)
        return self.rank(mu,self.mine(wav,speakers,generator=generator))


class SpeechRankXSpkLoss(SpeechRankLoss):
    """Exp 9: Speaker-stripping cross-speaker SpeechRankLoss (0 extra params, 0 clusters).

    Combines 50% original ABX triples (x in S1, near in S2, far in S2) with 50% hard
    speaker-stripping triples (x in S1, near in S2, far in S1). Because `far` shares
    speaker S1 with `x` while `near` is a different speaker S2, storing speaker identity
    in `mu` directly *increases* the loss by ||spk_1||^2 - spk_1.spk_2, forcing speaker
    identity out of `mu`.
    """

    def __init__(self, threshold=0.30, margin=0.15, draws=32, hard_draws=64, hard_weight=0.5):
        super().__init__(threshold=threshold, margin=margin, draws=draws)
        self.hard_draws = hard_draws
        self.hard_weight = hard_weight

    @torch.no_grad()
    def mine_hard(self, wav, speakers, *, generator=None):
        b, c, length = wav.shape
        assert c == 1 and length % 1920 == 0 and length >= 7 * 1920
        assert speakers.shape == (b,) and speakers.device == wav.device
        t = length // 1920
        sample = dict(device=wav.device, generator=generator)
        p = wav.float().reshape(b, t, 1920).square().mean(-1)
        active = (p > p.amax(1, keepdim=True) * 10 ** (-3.5)) & (p > 1e-10)
        active[:, :2] = False
        active[:, -2:] = False
        active_f = active.flatten()

        x = torch.arange(b * t, device=wav.device).repeat_interleave(self.hard_draws)
        bx = x // t
        ref = (bx + torch.randint(1, max(b, 2), x.shape, **sample)) % b
        cand_xspk = ref * t + torch.randint(0, t, x.shape, **sample)
        cand_same = bx * t + torch.randint(0, t, x.shape, **sample)

        valid = (
            (speakers[bx] != speakers[ref])
            & ((x - cand_same).abs() >= 3)
            & active_f[x]
            & active_f[cand_xspk]
            & active_f[cand_same]
        )
        with torch.autocast(device_type=wav.device.type, enabled=False):
            f = self.mfcc(wav.float()).reshape(b * t, 39)

            def gap(features):
                u = F.normalize(features, dim=-1)
                return (u[x] * (u[cand_xspk] - u[cand_same])).sum(-1)

            shape = gap(f[:, :13])
            change = gap(f[:, 13:])
        # Strictly cross-speaker positive (cand_xspk) beating same-speaker negative (cand_same)
        keep = valid & (shape >= self.threshold) & (change >= self.threshold)
        return torch.stack((x, cand_xspk, cand_same), 1)[keep]

    @torch.no_grad()
    def mine(self, wav, speakers, *, generator=None):
        t_abx = super().mine(wav, speakers, generator=generator)
        t_hard = self.mine_hard(wav, speakers, generator=generator)
        return (t_abx, t_hard)

    def rank(self, mu, triples):
        t_abx, t_hard = triples
        l_abx = super().rank(mu, t_abx)
        l_hard = super().rank(mu, t_hard)
        return (1.0 - self.hard_weight) * l_abx + self.hard_weight * l_hard


class SpeechRankEMASelfLoss(SpeechRankXSpkLoss):
    """Exp 11: Single-stage online self-bootstrapped hard cross-speaker SpeechRankLoss.

    Steps <= ema_start_step: mines strictly via 39-D CMVN-MFCC (identical to SpeechRankXSpkLoss).
    Steps >  ema_start_step: combines 39-D CMVN-MFCC with per-clip CMVN features from
    `ema_model.encode_posterior(wav)` (no grad) so noisy MFCC cross-speaker confusions are
    filtered out by the codec's own evolving phonetic space while MFCCs anchor against drift.
    """

    def __init__(
        self,
        threshold=0.30,
        margin=0.15,
        draws=32,
        hard_draws=64,
        hard_weight=0.75,
        ema_threshold=0.22,
        mfcc_anchor_thresh=0.15,
    ):
        super().__init__(
            threshold=threshold,
            margin=margin,
            draws=draws,
            hard_draws=hard_draws,
            hard_weight=hard_weight,
        )
        self.ema_threshold = ema_threshold
        self.mfcc_anchor_thresh = mfcc_anchor_thresh

    @torch.no_grad()
    def mine_with_ema(self, wav, speakers, ema_model=None, *, generator=None):
        if ema_model is None:
            return self.mine(wav, speakers, generator=generator)

        b, c, length = wav.shape
        assert c == 1 and length % 1920 == 0 and length >= 7 * 1920
        assert speakers.shape == (b,) and speakers.device == wav.device
        t = length // 1920
        sample = dict(device=wav.device, generator=generator)
        p = wav.float().reshape(b, t, 1920).square().mean(-1)
        active = (p > p.amax(1, keepdim=True) * 10 ** (-3.5)) & (p > 1e-10)
        active[:, :2] = False
        active[:, -2:] = False
        active_f = active.flatten()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=wav.is_cuda):
            mu_ema, _ = ema_model.encode_posterior(wav)
        mu_e = mu_ema.float()
        # Per-clip CMVN strips residual speaker offset from EMA features before mining
        mu_e = (mu_e - mu_e.mean(dim=1, keepdim=True)) / mu_e.std(dim=1, keepdim=True).clamp_min(1e-5)
        u_ema = F.normalize(mu_e.reshape(b * t, -1), dim=-1)

        with torch.autocast(device_type=wav.device.type, enabled=False):
            f = self.mfcc(wav.float()).reshape(b * t, 39)
            u_shape = F.normalize(f[:, :13], dim=-1)
            u_change = F.normalize(f[:, 13:], dim=-1)

        # 1. ABX triples (x in S1, near in S2, far in S2) requiring EMA + MFCC agreement
        x = torch.arange(b * t, device=wav.device).repeat_interleave(self.draws)
        ref = ((x // t) + torch.randint(1, max(b, 2), x.shape, **sample)) % b
        a = ref * t + torch.randint(0, t, x.shape, **sample)
        other = ref * t + torch.randint(0, t, x.shape, **sample)
        valid = (speakers[x // t] != speakers[ref]) & ((a - other).abs() >= 3)
        valid &= active_f[x] & active_f[a] & active_f[other]
        g_shape = (u_shape[x] * (u_shape[a] - u_shape[other])).sum(-1)
        g_chg = (u_change[x] * (u_change[a] - u_change[other])).sum(-1)
        g_ema = (u_ema[x] * (u_ema[a] - u_ema[other])).sum(-1)
        m_th, e_th = self.mfcc_anchor_thresh, self.ema_threshold
        plus = (g_shape >= m_th) & (g_chg >= m_th) & (g_ema >= e_th)
        minus = (g_shape <= -m_th) & (g_chg <= -m_th) & (g_ema <= -e_th)
        keep_abx = valid & (plus | minus)
        near = torch.where(plus, a, other)
        far = torch.where(plus, other, a)
        t_abx = torch.stack((x, near, far), 1)[keep_abx]

        # 2. Hard speaker-stripping triples (x in S1, near in S2, far in S1)
        xh = torch.arange(b * t, device=wav.device).repeat_interleave(self.hard_draws)
        bx = xh // t
        ref_h = (bx + torch.randint(1, max(b, 2), xh.shape, **sample)) % b
        cand_xspk = ref_h * t + torch.randint(0, t, xh.shape, **sample)
        cand_same = bx * t + torch.randint(0, t, xh.shape, **sample)
        valid_h = (
            (speakers[bx] != speakers[ref_h])
            & ((xh - cand_same).abs() >= 3)
            & active_f[xh]
            & active_f[cand_xspk]
            & active_f[cand_same]
        )
        gh_shape = (u_shape[xh] * (u_shape[cand_xspk] - u_shape[cand_same])).sum(-1)
        gh_chg = (u_change[xh] * (u_change[cand_xspk] - u_change[cand_same])).sum(-1)
        gh_ema = (u_ema[xh] * (u_ema[cand_xspk] - u_ema[cand_same])).sum(-1)
        keep_h = valid_h & (gh_shape >= m_th) & (gh_chg >= m_th) & (gh_ema >= e_th)
        t_hard = torch.stack((xh, cand_xspk, cand_same), 1)[keep_h]
        return (t_abx, t_hard)
