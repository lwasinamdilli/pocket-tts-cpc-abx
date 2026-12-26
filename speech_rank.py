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
