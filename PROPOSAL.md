# Can CPC replace WavLM in the Pocket TTS tokenizer?

**Research proposal · Three runs · Tokenizer training only**

Can a 32-dimensional, 12.5 Hz continuous speech tokenizer learn to distinguish phonemes across speakers without a pretrained teacher, while preserving reconstruction quality?

## The problem

Suppose A and B are one speaker saying “bat” and “bit”. X is another speaker saying “bat”. Across-speaker ABX asks whether X is closer to A than to B. Lower error is better. A codec can reconstruct all three perfectly while its latent distances still favor speaker identity over the vowel contrast.

Pocket TTS uses a cosine loss to align the full latent representation with frozen WavLM features. This gives the encoder a signal about which distinctions to preserve. The published 8.1% VAE and 9.4% Mimi ABX scores compare two systems that both use distillation. They leave the effect of removing WavLM open.

**Hypothesis.** Identifying future speech among alternatives from the same recording will reward phonetic transitions because speaker identity alone cannot identify the right frame. Pitch continuity and shared encoder history can also solve parts of the task. Measure ABX directly.

## Three runs

Keep the Pocket TTS tokenizer architecture, decoder, waveform losses, adversarial training, latent regularization and inference path fixed. Change only the auxiliary encoder objective.

| Run | Auxiliary objective | Question |
| --- | --- | --- |
| A | None | How much phonetic structure emerges from codec training alone? |
| B | Original WavLM cosine loss | How much does distillation help under our training conditions? |
| C | CPC only | Can prediction recover that benefit without a teacher? |

Use identical randomly initialized codec weights, data order, crops, optimizer settings, update budget and evaluation checkpoints. A released tokenizer may already contain WavLM supervision. Starting A or C from it would test fine-tuning. If the original training recipe is unavailable, document the approximation to B and label any released checkpoint as an external reference.

## Run C in one example

Four seconds produce 50 frames. Given frames 0 through 10, a causal predictor must identify frame 12 among the 50 frames in that recording. The correct class is 12. Repeat for every valid time and prediction offset. The timestamps provide the labels.

Add one training-only module with a single forward GRU (32 inputs, 128 hidden units) and two linear maps from 128 to 32. The following PyTorch sketch assumes equal-length crops, no padding and a posterior mean shaped [batch, time, 32]. Register the GRU and heads once in the module constructor.

```python
# self.gru = nn.GRU(32, 128, batch_first=True)
# self.heads = nn.ModuleList([nn.Linear(128, 32) for _ in range(2)])

def forward(self, mu):
    batch, frames, _ = mu.shape
    context, _ = self.gru(mu)
    candidates = F.normalize(mu, dim=-1)
    losses = []
    for k, head in enumerate(self.heads, start=1):
        query = F.normalize(head(context[:, :-k]), dim=-1)
        logits = query @ candidates.transpose(1, 2) / 0.1
        labels = torch.arange(k, frames, device=mu.device)
        losses.append(F.cross_entropy(
            logits.flatten(0, 1), labels.repeat(batch)
        ))
    return torch.stack(losses).mean()
```

Use `loss = codec_loss + lambda_cpc * cpc(mu)`. Keep gradients through both branches and include the predictor in the generator optimizer. Start with `lambda_cpc = 0.1` as a pilot value. Check the weighted CPC and codec gradient norms on the shared encoder before committing the budget. Record and freeze the chosen weight. Drop the module at inference.

## Why these choices?

| Choice | Reason |
| --- | --- |
| Predict 1 and 2 frames ahead | Original CPC predicted through 120 ms at 100 Hz. Pocket TTS steps are 80 ms, so 1 and 2 steps bracket that duration. Copying 12 steps would reach 960 ms. |
| Use the posterior mean for CPC | Independent VAE sampling noise makes the target harder to predict. Keep the decoder’s original sampling behavior. Verify which tensor the implementation exposes. |
| Use all frames in the same crop | One matrix multiplication avoids a negative sampler. Repeated phones can become false negatives, so lower CPC loss alone is inconclusive. |
| Use cosine scores with fixed temperature 0.1 | Normalization removes vector magnitude as a scoring shortcut. Temperature controls softmax sharpness. It samples nothing and leaves TTS generation temperature untouched. |

These are starting choices for this experiment. Keep the change to one loss module and one training-loop call. Skip extra projections, queues, intermediate losses and temperature sweeps.

## Checks and decision

1. **Before training**, change only future waveform samples and verify earlier encoder outputs stay fixed after accounting for encoder delay. Check that frame 10 targets 11 and 12. With 50 equal logits the loss should be approximately 3.91.
2. **Evaluate the actual 32-D means** on identical held-out within-speaker and across-speaker ABX triplets using cosine distance and DTW. Fix frame alignment and report skipped segments because short phones may span less than one frame. Score reconstructed audio on the same clips with STOI and speaker similarity.
3. **Compare C against A first.** If across-speaker ABX falls, compare the gain with B and inspect reconstruction trade-offs. Set acceptable quality margins before training. If B barely improves on A, the experiment cannot establish that CPC recovered a teacher benefit. Repeat close results across seeds before claiming parity.

A lower CPC loss with flat ABX is a failed phonetic result. If C passes, a matched downstream TTS run can test whether WER improves. ABX alone cannot establish that.

## Reading

- [Continuous Audio Language Models](https://openreview.net/pdf/a2eb0e6f784e7568211d99cbec04d9d2a42f83f5.pdf) — VAE design and Table 1.
- [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748) — InfoNCE and Table 2 on prediction horizons and negatives.
- [Libri-Light](https://arxiv.org/abs/1912.07875) — Table 2 reports CPC feature ABX. Its results do not establish performance at the Pocket TTS bottleneck.
