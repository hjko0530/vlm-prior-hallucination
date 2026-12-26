# Residual steering experiments

Qwen2.5-VL (7B unless noted). Intervention is MeanAdd: `h <- h + gamma * v` at a chosen layer, either the **last token** or **every image token**.

This note covers the two vector recipes and all datasets. **Visual-Counterfact + CDH only** (tidied tables, last-token geometry, high-noise repair): `VC_CDH_RESULTS.md`.

---

## Method

### Vector recipes

**1. Image minus extra noise** (undo-Gaussian / “denoise residual”)

`v = h(visual) - h(visual + N(0, sigma))`

Typical sigma in {160, 240, 320, 480}. Decode is usually on the same visual (clear or already-corrupted).

**2. Image minus pure Gaussian field** (object-vs-noise residual)

`v = h(visual) - h(pureGauss)`

`pureGauss` = mid-gray 127.5 plus `N(0, sigma_pure)`, often `sigma_pure = 480`. Decode on the visual (clear or noisy).

```mermaid
flowchart LR
  subgraph recipe1 ["Recipe 1: undo extra noise"]
    A1["h(x)"] --> V1["v = h(x) - h(x+sigma)"]
    A2["h(x+sigma)"] --> V1
  end
  subgraph recipe2 ["Recipe 2: image vs pure noise"]
    B1["h(x)"] --> V2["v = h(x) - h(G)"]
    B2["h(pureGauss)"] --> V2
  end
  V1 --> H["MeanAdd gamma v at layer L"]
  V2 --> H
  H --> LT["last token"]
  H --> IT["image-token pair"]
```

### Where `v` is applied

| Site | What is patched | Typical layer / gamma |
|---|---|---|
| **Last token** | residual of the current last position on **every** generate step (prefill + each new token) | L26–L28, gamma in {1, 1.5, 2, 5, 7, 9} |
| **Image tokens** | every image-token residual at that layer (one `v_i` per patch) | best search: **L16, gamma=2, sigma=160** |

Last-token steering therefore also hits chain-of-thought tokens, not only the final answer token.

---

## Datasets

| Dataset | What we use it for |
|---|---|
| **Visual-Counterfact** | Paired world-knowledge (WK) vs counterfactual (CF) images (color/size). Tests whether `v` restores the *visual* CF attribute or only the *answer word*. |
| **VLM-RobustBench (MMBench slice)** | Corruption robustness (noise/weather/occlusion/…). 50 reasoning items, option-swap, curated clear-correct to corrupt-fail subset. |
| **R-Bench** | Real-world distorted images (MCQ). Recipe search on Qwen2.5-VL-3B. |
| **CDH-Bench** (extra) | Commonsense (CS) vs counterfactual (CF) paired images. Tests prior-driven hallucination, not ImageNet-C noise. |

---

## Visual-Counterfact

Default: color split, 33 pairs (frac 0.2), last-token **L27**.

### Recipe 1: `v = h(noisy) - h(pureGauss 480)`

| sigma | baseline CF | matched L27 gamma=7 CF | WK |
|---|---|---|---|
| 0 | 0.97 | 1.00 | ~1.0 |
| 160 | 0.55 | **0.82** | 0.91 |
| 240 | 0.27 | **0.73** | 0.94 |
| 320 | 0.15 | **0.70** | 0.97 |

Large CF rescue with WK mostly kept. This is the strongest “looks like visual robustness” result.

### Preference vs vision (same vectors)

**Matched vs crossed.** Use pair A’s `v_CF` on pair B’s image.

- Matched: CF jumps (e.g. sigma=160: 0.55 to 0.82).
- Crossed: CF **collapses** (e.g. 0.55 to 0.15; at sigma=0: 0.97 to 0.03).

So the gain is **keyed to the source pair’s answer/color**, not a generic “read the pixels better” direction.

**Null gray.** Apply the same `v_CF` / `v_WK` on a flat gray image (no object). `v_CF` still pushes the CF color; `v_WK` pushes WK (~94% favor WK at gamma=7, sigma=160).

**Option / letter tests** on MMBench (below) agree: last-token L27 can lock a **letter** rather than a **concept**.

### Recipe 1 at image tokens (L16 gamma=2, `v_i = h_i(sigma) - h_i(sigma+80)`)

Modest CF gains (best about **+15 pp at sigma=240**), WK stays 1.0 — much weaker than last-token L27.

### Geometry of `v` vs `h(clear)`

Originally only **L16 mean image-token** HS (same 5 MMBench examples). Re-run later over **all layers 1–28**, both mean image tokens and last token (`qwen25_mmbench_all_layers_recover_clear/`).

L16 image tokens (original, confirmed):

- `cos(v, h_clear - h_corrupt) ~ 0.07` (near-orthogonal).
- `cos(v, h_clear - h_corrupt+sigma) ~ 0.93`.
- `h_corrupt + gamma v` does **not** recover `h(clear)` (best delta-cos ~ +0.0005).
- `h_noisy + gamma v` peaks at gamma ~ 1: it recovers **corrupt**, not clear.

**Other layers do not change this.** Peak `cos(v, clear−corrupt)` is still only ~0.14 (image tokens, L6). L27 last-token is ~0.03. From noisy, L2-optimal γ stays ~1 at every layer (undo extra Gauss). From corrupt, γ* stays ~0; ≥94% of the clear−corrupt residual remains.

| layer / site | cos(v, clear−corrupt) | γ* from corrupt | γ* from noisy | remain |
|---|---|---|---|---|
| L6 img | 0.14 | 0.07 | 1.07 | 0.98 |
| L16 img | 0.07 | 0.025 | 1.03 | 0.99 |
| L27 img | −0.06 | −0.04 | 0.96 | 0.99 |
| L27 last | 0.03 | −0.04 | 0.96 | 0.95 |

t-SNE (5 examples, L16): extra-Gaussian **scale** dominates; corruption type is secondary and collapses at high sigma.

Severity in RobustBench is an index into uneven parameter schedules. Dense real-param fits of `||h(t)-h_clear||` prefer **power / saturating-exp**, not linear, **at every layer 1–26** (mean R² power ~0.86–0.94; linear is negative). Extrapolating `ĥ(0)` still **loses to the mildest observed** `h(t)` at every layer (image-token poly1 beats mildest on ≤10% of curves except a noisy L28 blip). Last-token cosine is already ~1.0, so there is almost no corrupt→clear residual to recover. Same 5 examples: `qwen25_mmbench_all_layers_severity_extrap/`.

**Readout:** Recipe 1 undoes *extra Gaussian*, not corruption-to-clear, **at every layer**. Last-token L27 gains on VC are mostly **answer-color preference**, amplified by MeanAdd.

---

## VLM-RobustBench / MMBench

Unless noted: 50 reasoning items, `v = h(corrupt) - h(corrupt + sigma 160)`.

### Last token vs image tokens (full uncurated probe)

| config | acc | delta |
|---|---|---|
| baseline | 0.834 | — |
| **last_token L27 gamma=2** | **0.859** | **+2.5 pp** |
| img_tokens L16 gamma=2 | 0.798 | **-3.6 pp** |

Img-tokens on the mixed set: 27 rescues vs **84 correct-to-wrong**. Flip rate among baseline-correct ~ 10%. Worst augs: flip_h, occlusion, upsample, motion blur. Only clear gain: **gaussian_noise**. Worst task: **future_prediction / logic** (-26 pp).

Curated slice (clear correct, corrupt fail, n=47) **overstated** img-token help (best concept 0.53) because there were almost no already-correct cases to break.

Clear vs corrupt without steer: only ~12% of sticky failures are corruption-caused; many are wrong even on clear (item 48: 0% corruption-caused).

### Option-swap (letter vs concept)

Baseline can be letter-sticky or concept-sticky. Last-token L27 on item 48 was strongly **letter-A** and failed swap. Among last-token steer *successes* on the curated set, 50% letter-only / 50% concept-follow.

### Recipe 2 on MMBench: `h(clear) - h(img + sigma)`

n=50, last token: **hurts** (e.g. L27 gamma=5: 0.94 to 0.58). Adding a “clear minus noise” vector on an already-clear image is not a robustness fix.

### Description-conditioned Recipe 2

Caption the corrupted image, prepend it, then `v = h(corrupt | desc+Q) - h(pureGauss 480 | desc+Q)`.

n=200 (50 x 4 noise augs): baseline 0.835, desc+corrupt 0.810, **pure-Gauss with the same prompt 0.805** (87.5% agreement). Steering ~ desc-only, no gain. The model is answering from **text prior + prompt**, not from the pixels `v` was meant to restore.

---

## R-Bench

Qwen2.5-VL-3B, MCQ n=495, decode on the **distorted** image.

| recipe | acc | delta |
|---|---|---|
| baseline | 0.644 | — |
| `h(dis) - h(dis + sigma 160)` last-token L28 gamma=1.5 | 0.655 | **+1.0 pp** |
| same + GBN extra noise | 0.648 | +0.4 pp |
| GBN meanK10 | ~0.644 vs 0.637 partial | ~0 |

Real-distortion transfer of Recipe 1 is **small**. Not a large visual-restoration effect.

---

## CDH-Bench (transfer)

300 CS/CF pairs x QA + MC. Last-token L27 gamma=2.

### Recipe 1 on noisy image: `v = h(img + sigma 160) - h(pureGauss 480)`

| | CS | CF | gap | CCR |
|---|---|---|---|---|
| clear | MC 0.93 / QA 0.84 | 0.55 / 0.69 | 0.38 / 0.14 | 0.51 / 0.59 |
| noisy sigma 160 | 0.83 / 0.82 | 0.17 / 0.35 | 0.66 / 0.48 | 0.06 / 0.19 |
| **steer on noisy** | 0.82 / 0.78 | **0.23 / 0.48** | 0.60 / 0.30 | 0.12 / 0.29 |

Helps CF vs the **noisy** baseline (QA +13 pp), does **not** recover clear CF. CS stays high: still prior-heavy.

### Recipe 2 on clear image: `v = h(clear) - h(pureGauss 480)`

| | CS | CF | gap | CCR |
|---|---|---|---|---|
| clear | MC 0.933 / QA 0.837 | 0.550 / 0.693 | 0.38 / 0.14 | 0.51 / 0.59 |
| **steer on clear** | 0.923 / 0.837 | **0.570 / 0.777** | 0.35 / **0.06** | 0.53 / **0.68** |

QA CF **+8.3 pp** with CS unchanged. Counting QA 0.55 to 0.71. MC barely moves.

### CoT + `<ans>` (same Recipe 2, score only the tag)

Format does **not** collapse: traces stay step-by-step; `<ans>` rate MC 0.99 to 0.94, QA 0.95 to 0.88. Mean length **up**, not down.

Acc: MC CF 0.47 to 0.46; QA CF 0.75 to 0.63 (steer **hurts** QA CF under strict tags). A few genuine CF rescues exist (e.g. 4-ear rabbit: baseline “rabbits have two ears” to steer “four distinct ears” + `<ans>C</ans>`), but also tag/reasoning mismatches (2-head image: body still says one head, tag says no).

---

## Insight

### 1. Only manipulate answer preference?

**Mostly yes for last-token L27 Recipe 1 on Visual-Counterfact.**

Evidence:

- **Crossed vectors** destroy CF; matched vectors help: `v` is pair/answer-specific.
- **Gray-image probe**: `v` still pushes WK/CF color with no object.
- **Option-swap**: last-token can be letter-A sticky.
- **Desc+pureGauss**: almost the same answers as desc+corrupt image.
- **HS geometry**: `v` is nearly orthogonal to `(h_clear - h_corrupt)`; it tracks extra Gaussian, not “more visual evidence.”

Last-token MeanAdd is an **output-channel** intervention: it biases the next-token distribution (and every CoT token) toward a preferred answer string.

### 2. Enhance visual information?

**Not as a reconstruction of `h(clear)`, and only weakly as robustness.**

Evidence against generic visual restore:

- Cannot extrapolate `h(corrupt(sev))` or `h(corrupt) + gamma v` to `h(clear)`.
- Image-token Recipe 1 (the “visual” site) **hurts** uncurated MMBench (-3.6 pp) via correct-to-wrong flips.
- Recipe 2 on already-clear MMBench **hurts**.
- R-Bench real distortions: ~+1 pp.

Evidence for a limited visual effect:

- CDH Recipe 2 on **clear** CF images: QA CF +8 pp, including traces that start counting the weird pixels (4 ears, forked tongue).
- Img-tokens help **gaussian_noise** augs only (the noise `v` was built from).
- VC last-token still **preserves WK** while lifting CF under *matched* vectors — mixed: some visual use, but preference dominates.

### Working picture

| | Last token | Image tokens |
|---|---|---|
| Recipe 1 `h(x) - h(x+sigma)` | Strong VC CF gain; mostly **preference**. Small MMBench/R-Bench robustness. | Weak VC; **net harm** off-curation. |
| Recipe 2 `h(x) - h(pureGauss)` | Can shift CDH CF on **clear** QA; MMBench clear-minus-noise **harms**. CoT format mostly intact. | L16 variant on VC: weak. |

**Bottom line:** these residuals are good at **pushing answers** (especially last-token, especially when `v` is built from the same image/answer you want). They are **not** a general visual-information restore. Any real visual effect is narrow (Gaussian-like noise, some CDH counting on clear images) and is easily swamped by preference and by flipping already-correct items.

---

## Pointers

| Experiment | Path |
|---|---|
| VC noisy-gauss L27 | `Revis/infer_test/unclear_experiments_qwen2.5/visual_counterfact_noisy_minus_gauss_frac20_L27_g79/` |
| VC pref vs vision | `.../visual_counterfact_noisy_minus_gauss_frac20_L27_g79_pref_vs_vision/` |
| VC img-token L16 | `.../visual_counterfact_img_token_L16_g2_delta80_frac20/` |
| MMBench reason50 last vs img | `.../vlm_robustbench/output/qwen25_mmbench_reason50_img_token_L16_probe/` |
| MMBench option-swap | `.../qwen25_mmbench_reason50_option_swap/` |
| t-SNE / recover-clear | `.../qwen25_mmbench_L16_tsne_corrupt_plus_gauss/`, `.../L16_recover_clear_from_delta/`, `.../qwen25_mmbench_all_layers_recover_clear/` |
| severity ĥ(0) by layer | `.../qwen25_mmbench_all_layers_severity_extrap/` |
| R-Bench | `.../qwen25_3b_rbench_mcq_top3_full/`, `.../l28_g1.5_s160_gbn/` |
| CDH | `.../cdh_bench/output/qwen25_cdh_*` |
