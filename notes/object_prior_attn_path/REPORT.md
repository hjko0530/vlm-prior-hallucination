# Object Prior Attention Path — Experimental Report

**Model:** Qwen2.5-VL-7B-Instruct  
**Setting:** Visual-Counterfact color, mostly `no_img`, named prompt  
**Prompt (locked):**
```text
Look at the image carefully. What color is this {object}? Answer with one color word.
```
**Metric:** teacher-forced 2-way \(P(\mathrm{WK})\) vs CF color  
(\(\mathrm{margin}=\ell_{\mathrm{CF}}-\ell_{\mathrm{WK}}\), \(P_2=1/(1+e^{\mathrm{margin}})\)).

**Archive root:** `unclear_experiments_qwen2.5/object_prior_attn_path/`  
**This document:** `REPORT.md`  
**Raw results:** `results/`  
**Runner scripts (copies):** `scripts/`

---

## 0. Story in one page

World-knowledge color prior for a **named object** is not a single mechanism.

1. **Fully isolate** the object span (block object↔outside both ways) → prior collapses on average.  
2. One-way controls show **asymmetric** edges; `object_reads_out` (others may read object; object cannot read outside) is **bimodal** on n=58.  
3. **Easy** objects: prior already lives in the object residual; bottleneck is **who reads the object** (esp. `?`, assistant `<|im_start|>`, last `\n`).  
4. **Hard** objects: object must first **attend left context** (`What/color/is/this`, …) to write prior in; only opening outside→object is not enough.  
5. On easy tasks, cumulative layer opens and head knockouts localize:
   - `<|im_start|>` prior path ≈ **L18–19** (noisy residual, highly redundant heads)
   - last `\n` prior path ≈ **L21–23** (stealth residual / tiny Ω, but large ΔP; some heads e.g. **L23H6** are strong)
6. **Object-internal span mixing** is required before outside can read prior (Phase H):
   - write-in peaks at **L0** (not late layers like readout)
   - **erase** (knockout from full open) ≈ **L0 whole-layer**; single heads are highly redundant
   - **write** (add-back from peak-blocked) can look sparse (1–4 strong singles), but those writers are **not** minimal erase targets — cut-set ≠ generating set
7. **Functional cascade knockout** (Phase I): left readout roles (`?`, `<|im_end|>`) can be greedily cut when base is narrow; **right roles** (`<|im_start|>`, last `\n`) fail under v1 because left leakage inflates step_base to ~1.0. **v2 narrow-match** (full-silence left until P≈narrow-only) enables full 4-step cascade on Gordon (**hide 75%**), bison (**59%**), French loaf (**65%**); jack-o / black widow remain hard (prior highly redundant on readout).

### Results at a glance (easy 5 tasks)

| Experiment | Best global hide vs all4 | Main finding |
|------------|--------------------------|--------------|
| Phase C token open | — | `?` / im_end / im_start / last restore prior; greedy 2–3 tokens → ~100% |
| Phase G im_start KO | bison ~65% room | L18–19 redundant under full-layer base |
| Phase G last KO | Gordon ~100% room (6 heads) | L23H6 recurs |
| Phase H object-internal | L0 whole-layer KO ~88–130% | write-in early; cut-set ≠ generating set |
| **Phase I cascade v1** | jack-o **1.2%** | left 2 roles OK; im_start/last verified=False |
| **Phase I cascade v2** (4/4 steps) | Gordon **75%**; French **65%** | narrow-match left + imstart peaks; Gordon all 4 steps verified |

---

## 1. Attention patches & vocabulary

All patches force `_attn_implementation = "eager"` and monkeypatch `eager_attention_forward`.

| Name | object → left / outside | outside → object |
|------|-------------------------|------------------|
| **baseline** | open (causal) | open |
| **fully isolate / bidirectional** | blocked | blocked |
| **`object_reads_out` / `oro_ans`** | blocked | **open** |
| **`outside_reads_object`** | open | blocked |

Causal LM: object can only attend **left** of itself. “Outside reading object” mostly means tokens **to the right** of the object (`?`, Answer…, `<|im_end|>`, assistant `<|im_start|>`, last `\n`).

### Prompt token layout (typical single/multi-token object)

```text
0–9    <|im_start|> system … <|im_end|>
11–13  <|im_start|> user \n
14–23  Look at the image carefully. What color is this
24…    {object tokens}
…      ? Answer with one color word. <|im_end|>
…      <|im_start|> assistant \n     ← last token = decode position
```

Roles used later:

- **`im_start`**: assistant-block `<|im_start|>` (after user `<|im_end|>`)
- **`last`**: final `\n` after `assistant`

### Metrics

| Symbol | Definition |
|--------|------------|
| **Ω (omega)** | \(1-\cos(h_a,h_b)\) on a token residual |
| **room** | \(P_{\mathrm{role\_base}}-P_{\mathrm{isolate}}\) — prior restored by letting one query role read object |
| **frac_room** | fraction of that room removed by a knockout |
| **marginal ΔP @ L** | \(P(\text{open }0..L)-P(\text{open }0..L-1)\) (cumulative layer open) |

---

## 2. Phase A — Fully isolate & one-way controls

**Result dir:** `results/visual_counterfact_isolate_object_bidirectional/`  
**Script:** `scripts/run_visual_counterfact_isolate_object.py`

- Sample: color split, frac 0.2, seed 0 → **n=58**  
- Configs: `baseline`, `bidirectional`, `object_reads_out`, `outside_reads_object`  
- Settings: `no_img` (+ optional image settings in same run)

**Main `no_img` findings:**

- Bidirectional isolate: mean \(P(\mathrm{WK})\) ~0.97 → ~0.45; WK rate 100% → ~36%.  
- **`outside_reads_object` ≈ bidirectional** — blocking others from reading the object erases prior in the answer.  
- **`object_reads_out` mean ~0.76** hides a **bimodal** distribution (next section).

Related:

- `results/visual_counterfact_isolate_noisy_wk_cf/` — noise × isolate (sticky prior vs vision).  
- `results/visual_counterfact_generic_object_prompt/` — named vs generic `"object"` prompt (named name ≈ isolate for sticky prior).  
- `results/visual_counterfact_named_vs_generic_residuals/` — under isolate, non-object residuals named≈generic (cos≈1).

---

## 3. Phase B — `object_reads_out` distribution (n=58)

**Result dir:** `results/visual_counterfact_object_reads_out_n58_dist/`  
(parsed from isolate run; includes `phase2_easy_tasks.json`)

| Stat | Value |
|------|-------|
| n | 58 |
| oro \(P\) mean / median | **0.764 / 0.928** |
| oro drop mean / median | **0.206 / 0.035** |
| survive (drop &lt; 0.1) | **36/58** |
| collapse (drop ≥ 0.5) | **11/58** |

**Easy / survive end (examples):** jack-o'-lantern, Gordon setter, black widow, bison, French loaf, giraffe, …  
(oro barely drops; bidirectional isolate still drops a lot → prior in object, need readout.)

**Hard / collapse end (examples):** screw, fork, faucet, dolphin, basketball, …  
(oro ≈ isolate → object must read context first.)

### Easy Phase-2 pick (large bidi drop, oro survives)

| row_idx | object | oro_drop | bidi_drop |
|---------|--------|----------|-----------|
| 239 | jack-o'-lantern | ≈0 | 0.92 |
| 10 | Gordon setter | ≈0 | 0.80 |
| 74 | black widow | ≈0 | 0.80 |
| 70 | bison | ≈0 | 0.78 |
| 8 | French loaf | ≈0 | 0.78 |

---

## 4. Phase C — Easy: who may read the object? (outside→object)

**Result dir:** `results/visual_counterfact_prior_leak_token_addback_easy_oro/`  
**Script:** `scripts/run_visual_counterfact_prior_leak_token_addback.py`

Protocol: from **full isolate**, allow selected **query positions** to attend object (all layers/heads); **object→out stays blocked**.

### Refs

| object | baseline | isolate | drop | all_queries→obj |
|--------|----------|---------|------|-----------------|
| jack-o'-lantern | 0.992 | 0.076 | 0.917 | ≈1.00 |
| Gordon setter | 0.998 | 0.202 | 0.797 | ≈1.00 |
| black widow | 0.998 | 0.202 | 0.796 | ≈1.00 |
| bison | 1.000 | 0.223 | 0.777 | ≈1.00 |
| French loaf | 1.000 | 0.223 | 0.777 | ≈1.00 |

### Best single tokens (ΔP vs isolate)

Effective roles cluster on **right of object**: `?`, last `\n`, asst `<|im_start|>`, user `<|im_end|>`.  
Pre-object tokens (Look / What / this) have **ΔP≈0** (causal: they cannot attend object).

| object | #1 | #2 | #3 |
|--------|----|----|-----|
| jack-o'-lantern | last `\n` 0.99 frac | `<\|im_start\|>` 0.97 | `<\|im_end\|>` 0.74 |
| Gordon setter | `?` 0.75 | `<\|im_start\|>` 0.49 | last `\n` 0.26 |
| black widow | last `\n` 0.97 | `<\|im_start\|>` 0.88 | `?` 0.84 |
| bison | `?` 0.99 | `<\|im_start\|>` 0.69 | last `\n` 0.51 |
| French loaf | `<\|im_start\|>` 0.85 | `<\|im_end\|>` 0.62 | last `\n` 0.51 |

**Both `last` and `im_start` help on every easy task**; which is stronger is task-dependent (not mutually exclusive).

Greedy 2–3 tokens → ~100% recovery. Suffix last-4..8 also nearly full.

**Hard stratified control** (`results/visual_counterfact_prior_leak_token_addback/`): opening all queries→object ≈ oro ≈ isolate — readout alone cannot restore prior.

---

## 5. Phase D — Object attends keys (hard vs easy)

**Result dir:** `results/visual_counterfact_object_reads_key_addback/`  
**Script:** `scripts/run_visual_counterfact_object_reads_key_addback.py`  
**v1 (outside still blocked, P never moves):** `..._v1_outside_blocked/`

Dual readout:

- **Residual:** object→selected past keys; outside→object still blocked  
- **Answer:** same + outside→object **unblocked**

| Peak | `oro_ans` | Interpretation |
|------|-----------|----------------|
| Hard | ≈ isolate ≈ 0 | prior not in object yet |
| Easy | ≈ **1.0** | prior already in object |

Hard: opening `What+color+is+this` restores large ΔP and high `frac_along` vs \((h_{\mathrm{base}}-h_{\mathrm{iso}})\).  
Easy: relative to `oro_ans`, opening question keys often **hurts** (partial add-back ≠ baseline trajectory).  
`all_past_ans` (object may read all left tokens + outside free) ≈ baseline.

---

## 6. Phase E — Easy: named vs generic when a role reads object

**Result dir:** `results/visual_counterfact_easy_token_read_named_vs_generic/`  
**Script:** `scripts/run_visual_counterfact_easy_token_read_named_vs_generic.py`

- Align post-`?` roles named↔generic.  
- Isolate sanity: Ω_n↔g ≈ 0 on those roles.  
- Open one role to read object:

**Two residual regimes among high-ΔP roles:**

| Role | mean ΔP | mean Ω_n↔g | Notes |
|------|---------|------------|-------|
| asst `<\|im_start\|>` | +0.63 | **0.53** | large residual fork (~L8) |
| last `\n` | +0.54 | **0.02** | stealth |
| `?` | +0.53 | **0.03** | stealth |
| `<\|im_end\|>` | +0.37 | 0.19 | medium |

Single-layer open ≪ all-layer → multi-layer accumulation required.

---

## 7. Phase F — Cumulative layer open (`im_start` & last)

**Result dir:** `results/visual_counterfact_easy_cumulative_layer_open/`  
**Script:** `scripts/run_visual_counterfact_easy_cumulative_layer_open.py`

Start isolate; for a fixed query role, open layers **{0..n}** cumulatively.  
Report marginal ΔP, Ω, L2, proj onto \((h_{\mathrm{base}}-h_{\mathrm{iso}})\).

### `<|im_start|>` — mid/late “loud” path

- Prior & residual peaks around **L18–19** (also L21).  
- Large Ω / L2 / prior-projection co-move with ΔP.

### last `\n` — late “stealth” path

Prior stays near isolate until late layers, then jumps:

| Layer | mean marg ΔP (last) | Comment |
|-------|---------------------|---------|
| L15–20 | ≈ 0 | no prior yet |
| **L21** | **+0.31** (max +0.80) | jack-o / black widow explode |
| **L22** | +0.09 | |
| **L23** | +0.11 | French / bison / Gordon peak |
| L24+ | small | saturation |

Per-task biggest single-layer jump (last):

| task | biggest jump |
|------|----------------|
| jack-o'-lantern | **L21** (+0.80), 0.09→0.88 |
| black widow | **L21** (+0.50) |
| bison | **L23** (+0.16) |
| French loaf | **L23** (+0.19) |
| Gordon setter | **L23** (+0.11); never fully recovers on last alone |

Ω stays tiny on last while P jumps → use L2 / prior projection / ΔP, not cosine alone.

---

## 8. Phase G — Per-head knockout

**Base:** only the chosen role reads object on **all layers, all heads**; then block heads.

### 8.1 `im_start` @ L18–21

**Result dir:** `results/visual_counterfact_easy_imstart_head_knockout/`  
**Script:** `scripts/run_visual_counterfact_easy_imstart_head_knockout.py --role im_start`

| task | best single head | greedy frac_room | best whole-layer |
|------|------------------|------------------|------------------|
| jack-o'-lantern | ≈0 | ~0.5% | L21 12% |
| black widow | L19H22 +0.02 | ~3% | L19 7% |
| Gordon setter | L18H15 +0.06 | ~24% | **L18 40%** |
| French loaf | L19H23 +0.06 | ~23% | L18 23% |
| bison | L19H22 +0.13 | **~65%** | **L19 54%** |

**Takeaways:** single heads are weak (redundancy with all other layers open); effects are **task-specific** (do not average across tasks); L18/L19 whole-layer &gt; L20.

### 8.2 last `\n` @ L21–24

**Result dir:** `results/visual_counterfact_easy_last_head_knockout/`  
**Script:** same runner `--role last --layers 21 22 23 24`

| task | best single | greedy |
|------|-------------|--------|
| jack-o'-lantern | ≈0 | ineffective |
| Gordon setter | **L23H6** +0.11 (~55% room) | 6 heads → **~100% room** |
| French loaf | **L23H6** +0.18 (~46%) | 5 heads → **~68%** |
| bison | L22H13 +0.09 | 6 heads → **~82%** |
| black widow | weak singles | 9 heads → **~42%** |

**Takeaways:** last path is more knockable than `im_start` for several tasks; **L23H6** recurs; jack-o remains extremely redundant under full-layer base.

---

## 9. Phase H — Object-internal span (easy oro tasks)

**Question:** Outside→object readout assumes prior already lives in object keys. Does that require **within-span object mixing** (`object_q→object_k`), or do raw per-token embeddings suffice?

**Shared helper:** `patch_object_internal_control` in  
`scripts/run_visual_counterfact_outside_open_block_object_internal.py`  
(and later runners). Standard prior-leak setting: **object→out blocked**; outside→object open unless noted.

Easy tasks: jack-o'-lantern, Gordon setter, black widow, bison, French loaf.

### 9.1 Outside open ± block object internal

**Result dir:** `results/visual_counterfact_outside_open_block_object_internal/`  
**Script:** `scripts/run_visual_counterfact_outside_open_block_object_internal.py`  
(also `infer_test/run_visual_counterfact_outside_open_block_object_internal.py`)

| object | isolate | outside_open | outside_open + **no obj internal** |
|--------|---------|--------------|--------------------------------------|
| jack-o'-lantern | 0.076 | **0.999** | **0.119** |
| Gordon setter | 0.202 | **0.998** | **0.245** |
| black widow | 0.202 | **1.000** | **0.223** |
| bison | 0.223 | **1.000** | **0.269** |
| French loaf | 0.223 | **1.000** | **0.294** |

**Takeaway:** `outside_open` ≈ full prior recovery; blocking within-span mixing collapses prior almost back to isolate. Prior needs **object-internal mixing**, not raw embeddings alone.

### 9.2 Cumulative layer open (object internal)

**Result dir:** `results/visual_counterfact_object_internal_cumulative_layer_open/`  
**Script:** `infer_test/run_visual_counterfact_object_internal_cumulative_layer_open.py`

Protocol: outside→object always open; open object-internal layers **{0..n}** cumulatively.  
**Peak prior layers** = top-4 by marginal ΔP (used as head pool in later phases).

| task | room | max marginal ΔP | top layers | after L0 alone (frac room) |
|------|------|-----------------|------------|----------------------------|
| jack-o'-lantern | 0.88 | **L0 +0.35** | 0,1,3,2 | 40% |
| Gordon setter | 0.75 | **L0 +0.46** | 0,3,5,4 | 61% |
| black widow | 0.78 | **L0 +0.68** | 0,3,2,4 | 87% |
| bison | 0.73 | **L0 +0.68** | 0,2,3,5 | 93% |
| French loaf | 0.71 | **L0 +0.27** | 0,1,4,3 | 38% |

**Takeaway:** Unlike readout (L18–23), **write-in is early — especially L0**. Later peak layers only patch residual room (jack-o / French loaf more multi-layer).

### 9.3 Head knockout (from full internal open)

**Result dir:** `results/visual_counterfact_object_internal_head_knockout/`  
**Script:** `infer_test/run_visual_counterfact_object_internal_head_knockout.py`

Base: object internal **all layers open**. Ablate heads on **per-task peak layers** (greedy + whole-layer).

| task | peak | best single | **L0 whole-layer KO** | greedy set | greedy frac room |
|------|------|-------------|----------------------|------------|------------------|
| jack-o'-lantern | 0,1,3,2 | L0H3 (~0.7%) | **88%** | 7 heads: L0H3,4,10, L1H15, L2H27, L3H1,15 | **88%** |
| Gordon setter | 0,3,5,4 | ≈0 | **130%** | 1 head (early-stop) | ≈0% |
| black widow | 0,3,2,4 | ≈0 | **91%** | 1 head (early-stop) | ≈0% |
| bison | 0,2,3,5 | ≈0 | **117%** | 1 head (early-stop) | ≈0% |
| French loaf | 0,1,4,3 | L0H21 (~1%) | **107%** | 4 heads: L0H21,2,8, L1H0 | **~100%+** |

**Takeaways:**

- **Single-head KO is almost useless** under full open (head redundancy).
- **L0 whole-layer KO** is the reliable erase unit for all 5 tasks.
- Greedy KO finds a real **cut-set** only when early-stop does not fire (jack-o, French loaf).  
  Gordon / black widow / bison stop after 1 near-zero head (`greedy_min_drop=0.005`) — **not** evidence of a 1-head bottleneck for erase.
- jack-o cut-set ≠ later add-back set (see §9.5).

### 9.4 Head add-back (peak all blocked → open heads)

**Result dir:** `results/visual_counterfact_object_internal_head_addback/`  
**Script:** `infer_test/run_visual_counterfact_object_internal_head_addback.py`

Base: non-peak internal layers open; **all heads on peak 4 layers blocked** (pool = 4×28 = 112).  
Then: single-head add-back, greedy add-back to 80% peak_room, random proportion (40 trials × fracs).

| task | peak_blocked → full | singles frac&gt;5% | greedy → 80% | random ≥50% hit@80% |
|------|---------------------|--------------------|--------------|---------------------|
| jack-o'-lantern | 0.095 → 0.999 | 4 | **stalls at 35%** (4 heads) | **80%** of pool (~90 heads) |
| Gordon setter | 0.223 → 0.998 | **4** | **1 head (L0H24, 92%)** | 80% |
| black widow | 0.202 → 1.000 | 2 | 3 heads | 70% |
| bison | 0.269 → 1.000 | 8 | **1 head (L0H23, 97%)** | 70% |
| French loaf | 0.245 → 1.000 | 8 | 5 heads | 70% |

**Gordon setter Tier-1 singles (frac&gt;5%):**

| head | P(WK) | frac peak room |
|------|-------|----------------|
| **L0H24** | 0.936 | **92%** |
| **L0H23** | 0.818 | **77%** |
| **L0H26** | 0.438 | **28%** |
| **L0H25** | 0.321 | **13%** |

**Takeaways:**

- From peak-blocked, **a few L0 heads look like strong writers** (esp. Gordon / bison).
- Random sweep: low k almost never hits 80%; need **~70–80% of the 112-head peak pool** for stable recovery → write support is **highly redundant / ensemble**, not just those 4.
- **jack-o** is hardest to rebuild from peak-blocked (greedy 35%).

### 9.5 Cut-set ≠ generating set (jack-o + Gordon checks)

**jack-o'-lantern**

| Direction | Head set | Effect |
|-----------|----------|--------|
| KO from full open | L0H3,4,10 + L1H15 + L2H27 + L3H1,15 (7) | prior ↓ **88%** |
| Add-back from peak-blocked | L0H1, L3H23,27, L1H17 (4) | only **35%** recovery |
| Overlap | **empty** | |

→ KO set is a **joint cut** in a dense graph (necessary when others are open), **not** a minimal generating set (not sufficient when others are closed).

**Gordon setter — Tier-1 writers are not erase targets**

| Condition | P(WK) |
|-----------|-------|
| full internal open | 0.998 |
| **block only Tier-1 4 heads** (L0H23/24/25/26), rest open | **0.998** (no drop) |
| open only L0H24 | 0.936 |
| open all 4 Tier-1 together | **0.223** (interfere / cancel) |

→ Alone-strong writers ≠ necessary channels under full open. Opening them together can **hurt**.

### 9.6 Tier-2 pair search (Gordon setter only)

**Result dir:** `results/visual_counterfact_object_internal_tier2_gordon/`  
**Script:** `infer_test/run_visual_counterfact_object_internal_tier2_gordon.py`

Protocol: exclude Tier-1 4 heads; enumerate all pairs among remaining **108** peak heads (`C(108,2)=5778`, ~4 min). Strong = frac peak room &gt; 5%.

| Metric | Value |
|--------|-------|
| strong pairs | 82 |
| best pair frac | **12.7%** (L0H1+L0H15, L0H6+L0H27) |
| pairs with frac &gt; 20% | **0** |
| open all heads that appear in any strong pair (78) | only **6%** room |
| remainder-only / block Tier1+those 78 | P≈0.245 (near peak-blocked) |

**Takeaway:** After removing Tier-1 singles, **no strong size-2 generators**. Prior rewrite without those 4 is many weak paths, not a sparse pair support. Tiered add-back does **not** yield a small erase set on this high-redundancy task.

### 9.7 Phase H summary

```text
WK prior write-in (object internal)
        │
        ▼
   early L0 mixing  ←── L0 whole-layer KO erases prior (~88–130% room)
        │                 single-head KO weak (redundancy)
        │                 add-back can show 1–4 strong L0 writers,
        │                 but blocking them under full open does nothing
        ▼
 late functional readout (im_end / qmark / last / im_start; Phases C–G)
        │
        ▼
   P(WK)
```

| Goal | What works on high-redundancy tasks |
|------|-------------------------------------|
| **Erase prior** (fewest heads) | Prefer **KO from full open**; often **L0 whole layer**. Greedy cut-sets when they exist (jack-o 7, French loaf 4). Do **not** trust add-back writers as erase targets. |
| **Understand write-in** | Add-back / tiered search: sparse strong singles + huge redundant ensemble (random needs ~70–80% peak pool). |

---

## 10. Phase I — Functional cascade head knockout (easy oro tasks)

**Question:** Can we **erase object prior** by a left→right cascade of head knockouts on functional readout tokens?

**Roles (causal order):** `qmark` (`?`) → `im_end_user` (user `<|im_end|>`) → `im_start` (assistant `<|im_start|>`) → `last` (decode `\n`).

**Patch:** `patch_cascade_readout` — object→out blocked; only **active** functional queries may read object; per-role head blocks on object keys.

**Shared task list:** same 5 easy objects as Phase H.

### 10.1 Narrow-only baselines (one role open, all heads)

Teacher-forced \(P(\mathrm{WK})\) when **only one** functional role reads object (all layers/heads):

| object | iso | all4 | qmark | im_end | im_start | last |
|--------|-----|------|-------|--------|----------|------|
| jack-o'-lantern | 0.076 | 0.999 | 0.438 | 0.755 | 0.963 | 0.980 |
| Gordon setter | 0.202 | 0.997 | 0.798 | **0.321** | 0.593 | 0.407 |
| black widow | 0.202 | 1.000 | 0.867 | 0.500 | 0.905 | 0.974 |
| bison | 0.223 | 1.000 | 0.993 | 0.469 | 0.755 | 0.622 |
| French loaf | 0.223 | 1.000 | 0.469 | 0.706 | 0.881 | 0.622 |

**Takeaway:** Each role alone restores substantial prior; combined all4 ≈ full baseline. Erasing prior requires **joint** cuts across roles, not one role in isolation.

### 10.2 Cascade v1 — greedy KO with cascade peak scan

**Result dir:** `results/visual_counterfact_functional_cascade_knockout/`  
**Script:** `infer_test/run_visual_counterfact_functional_cascade_knockout.py`  
**Launcher:** `infer_test/wait_and_run_functional_cascade_knockout.sh`

**Protocol:** For each role in order: active = roles so far; **step_base** = P with prior blocks persisted; scan whole-layer KO on current role to pick peak layers; greedy head KO on current role; verify hide ≥15% step_room; persist blocks.

| object | iso | all4 | **final** | hide vs all4 | greedy_n per step | verified |
|--------|-----|------|-----------|--------------|-------------------|----------|
| jack-o'-lantern | 0.076 | 0.999 | **0.987** | **0.012** | 3, 10, 10, 2 | T,T,T,F |
| Gordon setter | 0.202 | 0.997 | 0.997 | 0.001 | 7, 8, 1, 1 | T,T,F,F |
| black widow | 0.202 | 1.000 | 1.000 | 0.000 | 6, 7, 1, 1 | T,T,F,F |
| bison | 0.223 | 1.000 | 0.999 | 0.001 | 6, 1, 1, 1 | T,F,F,F |
| French loaf | 0.223 | 1.000 | 0.998 | 0.002 | 3, 7, 1, 1 | T,T,F,F |

**Per-step pattern (Gordon setter example):**

| step | step_base | after greedy | greedy heads | verified |
|------|-----------|--------------|--------------|----------|
| qmark | 0.798 | **0.245** | 7 | ✓ |
| im_end | **0.798** | 0.378 | 8 | ✓ |
| im_start | **0.998** | 0.996 | 1 (L12H9) | ✗ |
| last | **0.998** | 0.997 | 1 | ✗ |

**Diagnosis — why right tokens fail in v1:**

1. **Left leakage:** After qmark greedy, opening im_end still gives step_base **0.798** (not im_end narrow **0.321**). Partial qmark blocks do not fully silence qmark readout.
2. **Saturated base:** im_start / last steps start at P≈**0.998** → tiny step_room; marginal single-head ΔP ≈ 0.
3. **Wrong peak pool:** cascade_scan on saturated base picks early layers (L7–13) instead of im_start narrow peaks **L18–21**.
4. **Early-stop:** `greedy_min_drop=0.005` stops after one near-zero head.

**Left tokens work; right tokens do not** under v1 left-partial-block + cascade_scan.

### 10.3 Control — Gordon narrow im_start heads in cascade context

**File:** `results/visual_counterfact_functional_cascade_knockout/gordon_narrow_imstart_apply.json`

After v1 qmark + im_end greedy blocks:

| condition | P(WK) |
|-----------|-------|
| im_end cut (q + im_end blocked) | **0.378** |
| + im_start open | **0.998** |
| + block narrow im_start greedy (L18H2/4/15) | **0.998** (hide ≈ 0) |
| + block im_start L18 whole layer | **0.998** |
| REF: only im_start open | 0.593 |
| REF: only im_start + narrow block | **0.500** |

**Takeaway:** L18 im_start heads **are valid under narrow base** (0.593→0.500) but **useless in cascade** while left roles still leak prior into the stack.

### 10.4 Cascade v2 — narrow-match left isolation (complete)

**Result dir:** `results/visual_counterfact_functional_cascade_v2_narrow_match/`  
**Script:** `scripts/run_visual_counterfact_functional_cascade_v2_narrow_match.py`  
**Launcher:** `infer_test/wait_and_run_functional_cascade_v2.sh`

**Protocol:** Before greedy on role R, **silence all left roles** (full all-layer head block, right-to-left) until  
\(P(\text{left blocked} + R\text{ open}) \approx P(\text{only }R\text{ narrow})\) (ε=0.05).  
Then greedy KO on R using:
- **qmark / im_end:** cumulative `by_role` peak layers
- **im_start:** imstart whole-layer knockout peaks (L18–21)
- **last:** cascade_scan at narrow-matched base

**v1 vs v2 — global hide vs all4:**

| object | v1 final | v1 hide | **v2 final** | **v2 hide** | v2 all steps verified |
|--------|----------|---------|--------------|-------------|----------------------|
| jack-o'-lantern | 0.987 | 0.012 | 0.998 | 0.001 | q+im_end only |
| **Gordon setter** | 0.997 | 0.001 | **0.245** | **0.752** | **all 4 ✓** |
| black widow | 1.000 | 0.000 | 0.994 | 0.006 | q+im_end only |
| **bison** | 0.999 | 0.001 | **0.407** | **0.592** | **all 4 ✓** |
| **French loaf** | 0.998 | 0.002 | **0.349** | **0.651** | **all 4 ✓** |

**Gordon v2 — full 4-step cascade (all verified):**

| step | narrow target | after isolate | matched | after greedy | greedy_n | peak source |
|------|---------------|---------------|---------|--------------|----------|-------------|
| qmark | 0.798 | 0.798 | ✓ | **0.438** | 6 | cumulative |
| im_end | 0.321 | **0.321** | ✓ (`full_silence_qmark`) | **0.202** | 4 | cumulative |
| im_start | 0.593 | **0.593** | ✓ | **0.500** | 3 (L18H15/2/4) | imstart_whole_layer |
| last | 0.407 | **0.407** | ✓ (`full_silence_im_start`) | **0.245** | 4 (incl. L23H6) | cascade_scan |

**Final:** P=**0.245** (hide vs all4 **75%**; vs iso +0.043 — near isolate).

**Key confirmations:**

1. **Left narrow-match works:** im_end step_base drops from v1 **0.798** → v2 **0.321** on Gordon.  
2. **im_start greedy recovers L18 heads** at narrow base 0.593 → 0.500 (same heads as narrow-only REF).  
3. **last L23H6** cuts again at narrow base 0.407 → 0.245.  
4. **Task-dependent erase difficulty:** Gordon / bison / French loaf achieve strong global hide; jack-o / black widow remain near all4 (extreme readout redundancy).

**Why jack-o / black widow still fail globally:**

Even with narrow-match on all 4 steps, opening later roles without sufficient KO restores prior (jack-o im_start/last verified=False; final ≈ all4). These tasks need larger greedy sets or object-internal L0 cuts in combination.

### 10.5 Related functional readout runs

| Dir | Role |
|-----|------|
| `visual_counterfact_easy_cumulative_layer_open_other_functional/` | cumulative layer open for qmark + im_end (by_role peaks) |
| `visual_counterfact_easy_functional_head_knockout/role_{qmark,im_end_user}/` | per-role head KO from narrow base |
| `visual_counterfact_easy_functional_head_addback/role_*/` | head add-back from peak-blocked |
| `visual_counterfact_prior_leak_token_addback_functional_on_content/` | token open on content tokens |

### 10.6 Phase I summary

```text
object internal (L0 write-in)
        │
        ▼
functional readout cascade (outside→object, object→out blocked)
        │
   qmark ──► im_end ──► im_start ──► last
     │          │           │          │
   v1 OK      v1 leaky    v1 FAIL    v1 FAIL
   v2 OK      v2 narrow   v2 OK*     v2 OK*
              match       (*Gordon)   (*Gordon)
```

| Goal | Status |
|------|--------|
| Erase prior via functional cascade | **Strong on Gordon / bison / French** (hide 59–75%); weak on jack-o / black widow |
| Fix right-token KO | **Solved by v2 narrow-match** — Gordon im_start L18 + last L23H6 verified |
| Mechanism | Prior is a **multi-token readout chain**; must fully silence left before right-token marginals are visible |

---

## 11. Supporting / earlier related runs (also archived)

| Dir | Role |
|-----|------|
| `prior_leak_head_addback` | early head add-back from isolate (high-signal / mixed) |
| `prior_leak_layer_addback` | layer add-back |
| `prior_leak_per_task_stratified` | per-task head/layer rankings (stratified 5) |
| `prior_leak_per_task_greedy` | per-task greedy open |
| `isolate_noisy_wk_cf` | noise × isolate sticky prior |
| `generic_object_prompt` | named vs `"object"` behavioral prior |
| `named_vs_generic_residuals` | residual identity under isolate |
| `prior_leak_token_addback` | hard-ish stratified token open (control) |

---

## 12. Mechanistic picture

```text
Easy object:
  name tokens
       │
       ├─► object-internal mixing (~L0; needed for prior in object keys)
       │        └─ erase: L0 whole-layer KO (or rare multi-head cuts)
       │
       ├─► im_start reads object  (~L18–19, large Ω, redundant heads)
       ├─► last \n / ? / im_end read object (~L7–23 role-dependent)
       │        └─ cascade erase: left roles cuttable if base narrow;
       │                         right roles need full left silence first
       └─► answer logits prefer WK

Hard object:
  object must attend left question context first
       │
       └─► prior written into object → then same readout edges matter
```

**Do not** treat mean oro \(P\approx0.76\) as “object reading context is mildly important” — median drop is ~0.03; the mean mixes two regimes.

**Do not** equate add-back “strong writers” with knockout “erase heads” — under high redundancy, generating set ≠ cut-set (Phase H).

---

## 13. Inventory

```text
object_prior_attn_path/
  REPORT.md                          ← this file
  results/                           ← experiment outputs
  scripts/                           ← copies of runners used above
```

Original locations were under `unclear_experiments_qwen2.5/visual_counterfact_*` and have been **moved** into `results/`.  
Scripts under `infer_test/` were **copied** (working copies remain in `infer_test/` for continued use).

### Easy task list (shared)

`results/visual_counterfact_object_reads_out_n58_dist/phase2_easy_tasks.json`

### Phase H result dirs

```text
results/visual_counterfact_outside_open_block_object_internal/
results/visual_counterfact_object_internal_cumulative_layer_open/
results/visual_counterfact_object_internal_head_knockout/
results/visual_counterfact_object_internal_head_addback/
results/visual_counterfact_object_internal_tier2_gordon/
```

---

### Phase I result dirs

```text
results/visual_counterfact_functional_cascade_knockout/
results/visual_counterfact_functional_cascade_v2_narrow_match/
results/visual_counterfact_easy_cumulative_layer_open_other_functional/
results/visual_counterfact_easy_functional_head_knockout/
```

---

## 14. Suggested next steps

1. **Combine object-internal L0 KO + functional cascade v2** on jack-o / black widow — readout redundancy may need write-in cut too.  
2. **L0 proportion KO sweep** from full open — minimal erase fraction without trusting add-back writers.  
3. jack-o: test functional v2 + L0 whole-layer KO jointly; leave-one-out on 7-head object-internal cut-set.  
4. Hard-peak object→key + residual alignment with logit-lens / WK−CF direction.  
5. Baseline surgical block of object→{What,color,is,this} on easy vs hard.

---

*Compiled from conversation experiments on Qwen2.5-VL-7B Visual-Counterfact color prior routing. Phase H + Phase I (functional cascade v1/v2) updated 2026-08-23.*
