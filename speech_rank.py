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
