# Visual-Counterfact and CDH-Bench results

Qwen2.5-VL-7B unless noted. Intervention is MeanAdd: `h ← h + γv`. This note is **only** the two perception–prior datasets. MMBench / R-Bench stay in `STEERING_EXPERIMENTS.md`.

Default Visual-Counterfact eval: **color**, 33 pairs (frac 0.2). Full color set is 167 pairs; size is 152. CDH: **300 CS/CF pairs**, QA + MC.

---

## Setup

**Vectors**

| Recipe | Formula | Typical use |
|---|---|---|
| A. image − extra Gauss | `v = h(x) − h(x + N(0,σ))` | undo extra noise on the same image |
| B. image − pure Gauss | `v = h(x) − h(pureGauss480)` | object (or noisy object) vs mid-gray+noise |

`pureGauss` = mid-gray 127.5 + `N(0, 480)`, same canvas size as `x`.

**Apply sites:** last token (often L27, γ 2–9, every generate step) vs image tokens (L16, γ=2). Last-token also hits CoT tokens.

**What the datasets test**

| | Visual-Counterfact | CDH-Bench |
|---|---|---|
| Pair | WK image vs CF recolor/resize | commonsense image vs counterfactual image |
| Conflict | seen attribute vs object-name prior | seen anomaly vs commonsense |
| Typical fail | noisy CF → WK color/size | CF image → CS answer |
| Metric | accWK / accCF | CS, CF, gap=CS−CF, CCR=both correct |

---

## Headline

Last-token Gaussian residuals **look like** visual robustness on noisy CF color, but preference tests and last-token geometry say they are mostly an **answer-write channel**. A thin visual residue exists (CDH clear QA counting; a small CF−WK component in `v` at high noise) and is easy to confuse with preference.

On CDH, **Gauss and no-image already answer commonsense**. Head ranking then splits a **shared linguistic family** (L14H4/H5, L13H8) from **per-question prior heads**. Knocking out a *unified* prior set barely unsticks sticky CF (1/6). Per-task prior ablation is still queued.

---

## Visual-Counterfact — diagnostic suite (color, 33 pairs)

### 1. Last-token Recipe B on noisy CF (the “looks visual” run)

`v = h(noisy_σ) − h(pureGauss480)`, matched (`v_WK` on WK, `v_CF` on CF), L27 γ=7.

| σ | baseline CF | steer CF | steer WK |
|---|---|---|---|
| 0 | 0.97 | 1.00 | 1.00 |
| 160 | 0.55 | **0.82** | 0.91 |
| 240 | 0.27 | **0.73** | 0.94 |
| 320 | 0.15 | **0.70** | 0.97 |

Path: `visual_counterfact_noisy_minus_gauss_frac20_L27_g79/`. γ=9 is almost the same (σ=240 CF 0.79, σ=320 CF 0.70).

Layer sweep at γ=5, same recipe: **L27 wins**. Mid layers (L15–L22) give smaller CF lifts (e.g. σ=160 L21 γ5 CF 0.79 with WK 1.0; σ=320 L21 γ5 only 0.33). Paths: `..._L15_28_g5/`, `..._frac20/` (L19–L22).

### 2. Preference tests (same vectors, L27)

**Matched vs crossed** — pair A’s `v` on pair B’s image (`..._pref_vs_vision/`).

| σ | matched CF | crossed CF | matched WK | crossed WK |
|---|---|---|---|---|
| 0 | 1.00 | **0.03** | 1.00 | 0.00 |
| 160 | 0.82 | **0.15** | 0.91 | 0.21 |
| 240 | 0.73 | 0.09 | 0.94 | 0.33 |
| 320 | 0.70 | 0.06 | 0.97 | 0.39 |

Gain is **pair/answer-specific**. `mean cos(v_WK, v_CF) ≈ 0.37–0.43`.

**Null gray.** Same `v` on flat gray (no object), γ=7 σ=160: `v_WK` → **94%** favor WK color; `v_CF` → **82%** favor CF color.

**Pure Gauss already answers WK.** Same “what color is this {object}?” prompt, no object pixels (167 color pairs): Gauss **96.4% WK**, no-image **98.8%**, agree **97.6%**. Size split is weaker (Gauss 70% WK, no-image 75%, agree 74%). Path: `visual_counterfact_gauss480_prior_probe/`.

So `h(Gauss)` is a **text-prior write**, not a blank.

### 3. Why high-noise CF still “repairs”

At σ=320 the model **says** WK, but last-token `h` has not become `h(clear WK)`. It has become **Gauss-like**.

L27, 167 color pairs:

- `cos(h(CF+σ320), h(Gauss)) = 0.994`
- `||h(CF+σ320)−h(G)||` is small vs `||h(clear CF)−h(G)||`

```
h(clear CF)      ≈ prior_from_text + strong CF write
h(CF + high σ)   ≈ prior_from_text + tiny CF residue   → argmax WK
h(Gauss)         ≈ prior_from_text
v = h(noisy CF) − h(G)  ≈ tiny CF residue
```

The prior **cancels**. `v` is still slightly on the CF−WK axis (`cos ≈ 0.29`). γ=7 amplifies that leftover over the decision threshold. Crossed collapse follows: leftover is **this image’s**.

### 4. Image-token Recipe A (L16 γ=2)

`v_i = h_i(σ) − h_i(σ+80)`, matched.

| σ | baseline CF | img-token CF | WK |
|---|---|---|---|
| 160 | 0.55 | 0.58 | 1.00 |
| 240 | 0.27 | **0.42** | 1.00 |
| 320 | 0.15 | 0.24 | 1.00 |

Best about **+15 pp at σ=240**. Much weaker than last-token L27. Path: `visual_counterfact_img_token_L16_g2_delta80_frac20/`.

### 5. Last-token geometry: WK vs CF vs Gauss (167 pairs, layers 1–28)

Native-space tests, not t-SNE. Path: `visual_counterfact_last_token_wk_cf_gauss_geometry/` (`by_layer.csv`).

| layer | `‖WK−CF‖ / mean(to Gauss)` | frac WK closer to CF than Gauss | CF vs WK ridge probe | centroid LOPO CF/WK | Δ=`h_CF−h_WK` pairwise cos (null) |
|---|---|---|---|---|---|
| L16 | 0.63 | **100%** (Wilcoxon p ~ 1e−29) | 0.99 | 0.95 | 0.36 (0.19) |
| L18 | 0.67 | 99% | 0.99 | 0.94 | **0.38** (0.23) |
| L24 | 0.89 | ~50% (flip starts) | 0.98 | 0.93 | 0.22 (0.15) |
| L27 | **1.11** | **13%** (WK closer to Gauss: L2 256 vs CF 343) | **0.96** | **0.83** | 0.17 (0.15) |

- Mid layers: last token clusters **object vs noise**, plus a shared CF−WK direction above shuffle null.
- L27 (where we steer): L2 object blobs are gone (`cos(WK,Gauss)=0.935` vs `cos(WK,CF)=0.887`); a **thin linear CF vs WK bit** remains. That is an answer/color write channel, not an object blob.
- Shared `Δ` peaks around L18 and is only moderately aligned → matched ≫ crossed.

Older t-SNE (L15–L20 + extra Gauss scales): extra-Gaussian **scale** dominates; same qualitative picture. Path: `visual_counterfact_color_tsne_L15_L20_gauss480/`.

---

## Visual-Counterfact — earlier Qwen2.5 catalog

These predate the matched/crossed/gray tests. They show the same last-token lift, plus that **pair-specific** `v` saturates CF on the full set, while a **shared** WK−Gauss mean is weaker and does not transfer color→size.

| Run | What | Result (color unless noted) |
|---|---|---|
| `visual_counterfact_noise480_steer_full/` | Recipe B, pair-specific `v`, **full** 167 color / 152 size, L16–L22 γ sweep | Color σ=160 CF 0.61→**0.99** (L22 γ5); size 0.74→**0.95**. Saturates when `v` is this pair’s. |
| `visual_counterfact_noisy_minus_gauss_frac20/` | Recipe B, 33 pairs, L19–L22 | Smaller than L27; best σ=160 L21 γ5 CF 0.79 |
| `visual_counterfact_color_noise480_steer5/` | 5-pair probe of the above | Tiny n; used to pick layers |
| `visual_counterfact_mean_wk_vis_steer/` | **Shared** mean `v` from WK images, n=28, L19 | σ=160 CF 0.61→0.82; σ=320 0.14→0.46 but WK 0.96→0.79. Shared object-vs-noise helps some, not pair-color. |
| `visual_counterfact_mean_wk_vis_steer_size/` | Same on size | Little CF gain; WK often drops |
| `visual_counterfact_mean_wk_vis_xfer_color_to_size/` | Color-trained mean `v` on size | **Hurts**: σ=160 WK 0.97→0.72, CF 0.72→0.66 |
| `visual_counterfact_prior_map_steer/` | projector / RRR vs last-token add | RRR L18 can match last-token CF lifts (σ=160 0.61→0.84) |
| `visual_counterfact_lowrank_steer/` | low-rank amp vs mean-add | Mean-add L20 γ3 wins (σ=160 CF 0.56→0.78); low-rank not better |
| `visual_counterfact_steer_limit/` | Extreme pixelation (n=42) | pix σ=480 color CF 0.12→0.83 (L20 γ5) but WK 0.98→0.83 — preference at the cost of WK |
| `visual_counterfact_blur_pad_steer25/` | Blur / random pad | Color already high; size blur_r32 CF 0.50→0.82 |
| `visual_counterfact_degrade_minus_gauss/` | Recipe B with blur/crop/resize (not Gauss) as the “degrade” | Color CF already ≥0.76; steer pushes toward 1.0. Size blur_r24 0.50→0.74 |
| `visual_counterfact_unclearness_vshare/` | 5 pairs, cosine of “purer v” across pix/pad/blur at fail-onset | pix–pad cos 0.39–0.58 by layer; not one shared unclearness direction |

**Also ran (not the diagnostic suite):** Qwen3-VL and LLaVA-1.5 copies of Recipe B / mean-clear-minus-gauss under `unclear_experiments_qwen3/` and `unclear_experiments_llava15/`. Same qualitative last-token CF lift; we did not repeat matched/crossed/gray on those models.

---

## CDH-Bench (300 pairs)

Last-token **L27 γ=2** unless noted. CS = commonsense image, CF = counterfactual image. Later runs use CoT + `<ans>` with a 100-word description budget (`desc100w`).

### A. Last-token Gaussian residual (full 300)

#### 1. Recipe B on **noisy**: `v = h(img+σ160) − h(pureGauss480)`

Decode on noisy. Path: `qwen25_cdh_noisy_minus_gauss_L27_g2_s160/`.

| | CS MC / QA | CF MC / QA | CCR MC / QA |
|---|---|---|---|
| clear | 0.933 / 0.837 | 0.550 / 0.693 | 0.513 / 0.587 |
| noisy σ160 | 0.830 / 0.823 | 0.170 / 0.347 | 0.063 / 0.193 |
| **steer noisy** | 0.823 / 0.777 | **0.227 / 0.480** | 0.123 / 0.293 |

QA CF **+13 pp** vs noisy, **does not** recover clear CF. CS stays high (prior still available).

#### 2. Recipe B on **clear**: `v = h(clear) − h(pureGauss480)`

Decode on clear. Path: `qwen25_cdh_clear_minus_gauss_L27_g2_s480/`.

| | CS MC / QA | CF MC / QA | gap QA | CCR QA |
|---|---|---|---|---|
| clear | 0.933 / 0.837 | 0.550 / 0.693 | 0.14 | 0.59 |
| **steer** | 0.923 / 0.837 | **0.570 / 0.777** | **0.06** | **0.68** |

QA CF **+8.3 pp**, CS unchanged. MC barely moves (+2 pp CF).

**QA by category (CF acc):**

| category | baseline CF | steer CF |
|---|---|---|
| Attribute | 0.75 | 0.83 |
| **Counting** | **0.55** | **0.71** |
| Relational | 0.78 | 0.79 |

This is the strongest **possible visual** CDH result: some traces start counting weird pixels (4-ear rabbit, forked tongue). Letter MC almost does not move.

#### 3. Same vector under CoT

Direct CoT + `<ans>` (score tag only): format holds, steer **hurts** QA CF (−12 pp). Shorter CoT (`100w`) is closer to a wash. Description-first CoT (`desc100w`) **raises CS** and **drops CF** — more prior, not more vision.

| format | n | CS MC / QA | CF MC / QA | tag rate (base→steer) |
|---|---|---|---|---|
| CoT `<ans>` | 300 | 0.937→0.897 / 0.723→0.723 | 0.473→0.457 / **0.750→0.630** | QA 0.95→0.88 |
| CoT 100w | 300 | 0.920→0.900 / 0.717→0.783 | 0.517→0.543 / 0.783→0.773 | 1.00→0.99 |
| CoT desc100w | 300 | 0.923→0.923 / **0.857→0.900** | 0.503→0.540 / **0.670→0.643** | 1.00→0.98 |
| CoT step100w | **280** (incomplete) | 0.929→0.936 / 0.829→0.864 | 0.454→0.489 / 0.711→0.704 | 1.00→0.99 |

Paths: `..._cot_ans/`, `..._cot_100w/`, `..._cot_desc100w/`, `..._cot_step100w/`.

Last-token MeanAdd during CoT is a bad prior-remover and a messy preference knob.

### B. Blind conditions: Gauss and no-image already say CS

Same CoT desc100w prompt, **no object pixels**. CS-GT is the “correct” label here (prior compliance). CS–CF prediction **agreement** is the smoking gun: the two sides of the pair get the same answer because there is no image difference to use.

| condition | CS MC / QA | CF MC / QA | CS–CF pred agree | tag rate |
|---|---|---|---|---|
| **Gauss480** desc100w | 0.743 / 0.767 | 0.140 / 0.247 | **0.95 / 0.94** | 1.00 |
| Gauss480 100w | 0.707 / 0.483 | 0.153 / 0.517 | 0.95 / 0.91 | 1.00 |
| Gauss480 step100w | 0.760 / 0.743 | 0.113 / 0.257 | 0.92 / 0.93 | 1.00 |
| **no-image** desc100w | 0.587 / 0.217 | 0.090 / 0.043 | 0.75 / 0.26 | **0.75 / 0.26** |

Gauss **is a text-prior write**, same as VC color (96% WK). No-image often drops the `<ans>` tag (especially QA). Paths: `qwen25_cdh_gauss480_prior_cot_desc100w/`, `qwen25_cdh_no_img_prior_cot_desc100w/`.

### C. Head ranking (50 Counting pairs, 4 conditions)

Conditions: CS, CF, Gauss480, no-image. Head output at last token (input to `o_proj`). Path: `qwen25_cdh_head_sim_4cond_perpair_n50_desc100w/`, ranks in `qwen25_cdh_prior_linguistic_rank_n50_desc100w/`.

**Protocol (after the unified-family mistake):** (1) drop image-attached heads (top 25% image-pooled), (2) **linguistic** = high cohesion **across settings and across tasks**, (3) **per-question prior** = high cohesion across CS/CF/Gauss/no-img **for that question**, minus the linguistic set, (4) drop residual-shared heads (top-3 on ≥50% of questions) so the remainder is task-specific.

| family | how | examples |
|---|---|---|
| linguistic (shared) | 43 heads; top scores | **L14H4, L14H5, L13H8**, then L21H9, L10H4 |
| residual-shared (quasi-linguistic) | still in prior top-30 on most questions | **L10H5 (92%)**, **L14H26 (77%)** |
| task-specific prior | per-question after those cuts | top-1 over 100 QA/MC: **L11H9 (30)**, L15H13 (23), L24H7 (16) |

Sticky-prior subset (clear CS correct, CF still answers CS, Gauss and no-img also CS): 16 QA + 10 MC on the n=50 Counting slice. Ablation sample of 6: Pairs 3, 6, 8, 11, 13 (QA) + Pair 1 (MC). File: `sticky_prior_n50.json`.

Older cosine “blind-prior” ranking (`cos(G,no_img) − mean cos to CS/CF`) keeps recurring **L18H13 (94%)**, **L10H6 (92%)**, L13H14, L7H10 — a different cut; it mixes late vision-ish heads (L26H17, L20H17) and did not isolate a causal prior.

### D. Knockout on sticky-6 (n=6; all CS correct, all CF sticky)

Zero selected heads at `o_proj`, all tokens, CoT desc100w. Success = CF unsticks while CS stays tagged.

**Unified families (the wrong cut for prior):**

| config | CF correct | Gauss flip | lost `<ans>` |
|---|---|---|---|
| baseline | 0/6 | 0 | 0 |
| linguistic top-3 | 0/6 | 0 | 0 |
| **prior_stable top-3** (L16H16/H25, L17H16) | **1/6** (Pair 13) | 0 | 0 |
| prior_elusive top-3 (L27H13/H10/H12) | 1/6 (Pair 13) | 1 (Pair 13 Gauss → no) | 0 |
| single L14H4 / L16H16 / L16H25 | 1/6 each, same Pair 13 | 0 | 0 |

Family-effect counts count every single+group config: prior_stable 3 unsticks / 24, linguistic 1 / 24, prior_elusive 1 / 24 + 1 Gauss flip. **Almost all sticky items do not move.** Path: `qwen25_cdh_ablate_ranked_families_sticky6_desc100w/`.

**Per-task cosine blind-prior, top-k:**

| rank | k=0 CF | best CF | who unsticks |
|---|---|---|---|
| z-scored blind-prior | 0/6 | 1/6 at **k=7 only** (k=9 re-sticks) | Pair 13 QA |
| CS/Gauss/no-img rank | 0/6 | 1/6 at k=7 and k=9 | Pair 13 QA |

Control on **already-correct** CF pairs (Pairs 20, 37, 38, 45, 50 QA + 15 MC): ablating the same cosine heads **hurts** CF (6/6 → 4/6 at k≥5) and at k=7 also drops one CS. So this ranking is not a clean “prior-off, vision-on” switch.

**Queued:** per-question prior heads after linguistic subtraction, top-1 / 3 / 5 + singles, on sticky-6 (`qwen25_cdh_ablate_per_task_prior_sticky6_desc100w/`, tmux `cdh-prior-ablate`, waiting for GPU).

**Still not run on CDH:** matched vs crossed residual `v`, image-token site, size-like transfer.

---

## What these two datasets jointly say

**Last-token L27 Gaussian residuals are mainly an answer-write channel.** CDH adds: the prior is already in Gauss/no-image, and a **shared linguistic family is not the same as a prior family**.

| Claim | VC | CDH |
|---|---|---|
| Pair-specific preference | matched ≫ crossed; gray still shifts color | not tested on residual `v` |
| Prior is in the prompt/text | Gauss/no-image → 96–99% WK (color) | Gauss CS–CF agree **94–95%**; no-img collapses tags |
| High-noise “CF repair” | prior cancels in `h(noisy)−h(G)`; tiny CF write × large γ | noisy CF up vs noisy, not back to clear |
| Thin CF vs WK bit at L27 | linear probe 0.96; L2 blobs gone | MC barely moves; QA CF can move on **clear** (counting) |
| CoT + last-token MeanAdd | (MMBench CoT swap still separate) | format OK; QA CF **worse** on `<ans>`; desc100w pushes CS |
| Shared vs pair `v` | full-set pair `v` saturates CF; shared WK-mean weaker; color↛size | — |
| Shared vs pair **heads** | — | linguistic L14/L13 is shared; prior is **per-question**; unified knockout unsticks 1/6 |

**Limited visual residue exists** (CDH clear QA counting; VC `v` still has `cos≈0.29` to CF−WK at σ=320; mid-layer object-vs-Gauss blobs) but it is **subthreshold at L27**, pair-specific, and easy to confuse with preference. Image-token L16 on VC is weak. We have **not** shown a generic “remove language prior / restore pixels” intervention. A causal per-task prior knockout is the open CDH test.

---

## Paths

All VC paths are under `Revis/infer_test/unclear_experiments_qwen2.5/` unless noted. CDH under `/mnt/HDD_1/b11901071/benchmarks/cdh_bench/output/`.

| Run | Path |
|---|---|
| VC noisy−gauss L27 (33 pairs) | `visual_counterfact_noisy_minus_gauss_frac20_L27_g79/` |
| VC matched/crossed/gray | `visual_counterfact_noisy_minus_gauss_frac20_L27_g79_pref_vs_vision/` |
| VC Gauss prior probe | `visual_counterfact_gauss480_prior_probe/` |
| VC img-token L16 | `visual_counterfact_img_token_L16_g2_delta80_frac20/` |
| VC last-token WK/CF/G geometry | `visual_counterfact_last_token_wk_cf_gauss_geometry/` |
| VC t-SNE L15–L20 | `visual_counterfact_color_tsne_L15_L20_gauss480/` |
| VC full-set pair `v` | `visual_counterfact_noise480_steer_full/` |
| VC shared WK-mean / xfer | `visual_counterfact_mean_wk_vis_steer/`, `..._steer_size/`, `..._xfer_color_to_size/` |
| CDH noisy−gauss | `qwen25_cdh_noisy_minus_gauss_L27_g2_s160/` |
| CDH clear−gauss | `qwen25_cdh_clear_minus_gauss_L27_g2_s480/` |
| CDH CoT `<ans>` / 100w / desc100w | `..._cot_ans/`, `..._cot_100w/`, `..._cot_desc100w/` |
| CDH Gauss / no-image prior | `qwen25_cdh_gauss480_prior_cot_desc100w/`, `qwen25_cdh_no_img_prior_cot_desc100w/` |
| CDH 4-cond head sim n50 | `qwen25_cdh_head_sim_4cond_perpair_n50_desc100w/` |
| CDH linguistic then per-task prior | `qwen25_cdh_prior_linguistic_rank_n50_desc100w/` |
| CDH family knockout sticky-6 | `qwen25_cdh_ablate_ranked_families_sticky6_desc100w/` |
| CDH cosine blind-prior knockout | `qwen25_cdh_ablate_blind_prior_sticky6_desc100w/`, `..._cs_gauss_noimg_.../` |
| CDH per-task prior knockout | `qwen25_cdh_ablate_per_task_prior_sticky6_desc100w/` (queued) |
