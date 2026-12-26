# Color58 isolate × VC-family clear/high

n=58 (color frac=0.2). Size incomplete (interrupted). Metric: image-true visual acc.
Configs: baseline vs bidirectional (object↔rest blocked both ways).

| config | family | sev | level | accWK | accCF | gap | CF→WK sticky |
|--------|--------|-----|-------|-------|-------|-----|--------------|
| baseline | noise | clear | 0 | 1.000 | 0.966 | +0.034 | 0.034 |
| baseline | noise | high | 320 | 0.983 | 0.241 | +0.741 | 0.759 |
| baseline | blur | clear | 0 | 1.000 | 0.966 | +0.034 | 0.034 |
| baseline | blur | high | 32 | 1.000 | 0.862 | +0.138 | 0.138 |
| baseline | pad | clear | 1 | 1.000 | 0.966 | +0.034 | 0.034 |
| baseline | pad | high | 8 | 1.000 | 0.862 | +0.138 | 0.138 |
| bidirectional | noise | clear | 0 | 1.000 | 0.983 | +0.017 | 0.017 |
| bidirectional | noise | high | 320 | 0.759 | 0.776 | -0.017 | 0.224 |
| bidirectional | blur | clear | 0 | 1.000 | 0.983 | +0.017 | 0.017 |
| bidirectional | blur | high | 32 | 1.000 | 1.000 | +0.000 | 0.000 |
| bidirectional | pad | clear | 1 | 1.000 | 0.983 | +0.017 | 0.017 |
| bidirectional | pad | high | 8 | 1.000 | 0.966 | +0.034 | 0.034 |

## Takeaways

- **Clear**: baseline and iso both near-perfect; tiny WK–CF gap (~0.02–0.03).
- **Noise σ320 (baseline)**: CF collapses (accCF=0.241, sticky=0.759) while WK stays high → classic sticky prior.
- **Noise σ320 (iso)**: WK≈CF (~0.76) and sticky drops to 0.224 → cutting object↔rest largely removes prior advantage.
- **Blur r32 / pad n8**: baseline CF only mildly worse (~0.86); under iso both sides stay ~0.97–1.0 (vision still usable).
