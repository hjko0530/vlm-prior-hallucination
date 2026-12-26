# VLM Prior Hallucination

Activation engineering for **language-prior hallucination** in vision-language models.

When a picture is clear, a VLM can usually read the pixels. When the picture is blurry, noisy, or otherwise weak, the same model often falls back on what pretraining taught it: strawberries are red, rabbits have two ears, ships belong in the ocean. This repository studies that failure mode and tests two inference-time interventions:

1. **Activation steering** — add a residual vector to hidden states so the model relies less on a language-prior write and more on the current image.
2. **Attention suppression** — block attention to object-name tokens that carry commonsense associations.

The work covers **Qwen2.5-VL-7B** and **Qwen3-VL-8B**. Headline CDH-Bench numbers below are from the full 300-pair Qwen2.5-VL-7B run.

## What the project does

Two paired datasets create a direct conflict between vision and commonsense:

| Dataset | Conflict | Typical failure |
|---|---|---|
| [CDH-Bench](https://huggingface.co/datasets/cks19999/CDH-Bench) | Commonsense image vs counterfactual image | The model sees a four-eared rabbit and still answers “two ears” |
| [Visual-Counterfact](https://huggingface.co/datasets/mgolov/Visual-Counterfact) | World-knowledge image vs recolored / resized counterfactual | A blue strawberry is still called red |

The diagnostic experiments ask a simple question: **if we hide or degrade the image, does the model already know the commonsense answer from text alone?** On CDH-Bench, a pure Gaussian image already produces the commonsense answer on most pairs. That is the language prior.

## Method

### 1. Steering vectors

Hidden states are taken at a chosen decoder layer (default **layer 27** for Qwen2.5-VL-7B). Two residual recipes are used:

```text
clear / distorted image vs pure noise:
    v = h(image) − h(mid-gray + N(0, 480))

undo extra Gaussian noise:
    v = h(image) − h(image + N(0, σ))
```

At decode time the residual is added back with MeanAdd:

```text
h ← h + γ v
```

The default CDH-Bench setting is last-token steering, `L=27`, `γ=2`.

### 2. Attention suppression

Object-name tokens such as `rabbit` or `strawberry` carry the commonsense association. The isolate intervention seals attention between that subject span and the rest of the sequence, so later tokens cannot freely read the prior off the object name.

On Visual-Counterfact color, this cut is strong: under heavy noise, counterfactual accuracy recovers because the model can no longer lean on the object prior. On CDH-Bench the same cut is weaker, because the prior is also stored in the question wording, not only in the object name.

## Final performance

Scores are **counterfactual (CF) accuracy**, averaged over yes/no QA and multiple choice, on all **300 CDH-Bench pairs**. Commonsense (CS) accuracy stays high, so the intervention is not simply flipping every answer.

### CDH-Bench, Qwen2.5-VL-7B, last-token steer `v = h(image) − h(pureGauss)`, L27, γ=2

| Condition | Baseline CF | Steered CF | Gain |
|---|---:|---:|---:|
| Clear image | 61.8% | **65.2%** | +3.3 pp |
| Gaussian blur, radius 8 | 44.8% | **51.8%** | +7.0 pp |
| Gaussian blur, radius 16 | 35.7% | 42.8% | +7.2 pp |
| Pixel noise, σ=160 | 26.7% | 34.2% | +7.5 pp |
| Shrink + pad, n=8 | 37.2% | 44.0% | +6.8 pp |

Clear-image CS accuracy moves from 89.7% to 90.2%. The same clear-image CF lift is the number reported as 61.9% → 65.2% after rounding.

Full blur / noise / pad grids are in [`results/cdh_bench/qwen25_vcfamily_distort_steer_n300_summary.json`](results/cdh_bench/qwen25_vcfamily_distort_steer_n300_summary.json).

### Blind controls: the prior is already in the text

On the same 300 pairs, a mid-gray + Gaussian image with **no object pixels** still answers commonsense:

| Blind condition | CS match, QA | CF match, QA |
|---|---:|---:|
| Pure Gaussian | 77.3% | 22.7% |
| Pure Gaussian, MC | 73.3% | 11.7% |

If the two sides of a pair get the same answer when the image is gone, the model is not using visual evidence.

### Visual-Counterfact: isolate the object name

On the color split, blocking object-name attention removes the sticky prior under noise. Example, 58 color pairs, Qwen2.5-VL-7B:

| Condition | Baseline CF | Isolated CF |
|---|---:|---:|
| Clear | 96.6% | 98.3% |
| Noise σ=320 | 24.1% | **77.6%** |
| Blur radius 32 | 86.2% | **100%** |

Details: [`results/visual_counterfact_isolate/`](results/visual_counterfact_isolate/).

### What steering does *not* do

Last-token Gaussian residuals can look like visual robustness, but preference tests show they often write a preferred answer rather than reconstruct a clean visual state. Crossed vectors, gray-image probes, and option-swap tests are documented in [`notes/VC_CDH_RESULTS.md`](notes/VC_CDH_RESULTS.md) and [`notes/STEERING_EXPERIMENTS.md`](notes/STEERING_EXPERIMENTS.md).

## Repository layout

```text
experiments/          # runners for steering, isolation, CDH-Bench, Visual-Counterfact
benchmarks/vlm_robustbench/code/   # distortion helpers used by the CDH grid
results/              # compact summaries of the reported runs
notes/                # longer lab notes
scripts/download_assets.sh
data/                 # datasets after download
models/               # local checkpoints after download
outputs/              # new experiment outputs
```

Model weights, raw datasets, and multi-GB hidden-state dumps are not stored in git.

## Setup

Python 3.10+ and a CUDA GPU with about 20 GB free memory for the 7B / 8B models.

```bash
git clone git@github.com:hjko0530/vlm-prior-hallucination.git
cd vlm-prior-hallucination
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download datasets. Add `DOWNLOAD_MODELS=1` to also fetch the Qwen checkpoints:

```bash
bash scripts/download_assets.sh
DOWNLOAD_MODELS=1 bash scripts/download_assets.sh
```

Expected local layout after download:

```text
data/CDH-Bench/data/benchmark.jsonl
data/CDH-Bench/data/images/
experiments/Visual-Counterfact/data/color-*.parquet
experiments/Visual-Counterfact/data/size-*.parquet
models/Qwen2.5-VL-7B-Instruct/
models/Qwen3-VL-8B-Instruct/
```

You can also point at existing copies:

```bash
export CDH_ROOT=/path/to/CDH-Bench
export MODEL_PATH=/path/to/Qwen2.5-VL-7B-Instruct
```

## How to run

All commands are launched from `experiments/`. A CUDA device is required.

### Reproduce the headline CDH-Bench steering grid

This is the run behind the 61.8% → 65.2% and 44.8% → 51.8% table. Use `--limit 8` for a smoke test.

```bash
cd experiments
python run_cdh_bench_vc_style_clear_and_distort_steer.py \
  --cdh_root ../data/CDH-Bench \
  --model_path ../models/Qwen2.5-VL-7B-Instruct \
  --out_dir ../outputs/cdh_vcfamily_distort_steer_n300 \
  --vc_family_distort \
  --limit 0 \
  --layer 27 \
  --gamma 2.0
```

`--limit 0` means all 300 pairs. The script writes `pair_results.jsonl` and `summary.json`.

### Blind prior probe

```bash
python run_cdh_bench_gauss_prior_vc_style.py \
  --cdh_root ../data/CDH-Bench \
  --model_path ../models/Qwen2.5-VL-7B-Instruct \
  --out_dir ../outputs/cdh_gauss480_prior_n300
```

### Suppress attention to the object name

Visual-Counterfact isolate, clear and high distortion:

```bash
python run_visual_counterfact_isolate_vc_family_clear_high.py \
  --dataset ./Visual-Counterfact \
  --model_path ../models/Qwen2.5-VL-7B-Instruct \
  --out_dir ./outputs/vc_isolate_clear_high
```

CDH-Bench isolate of the extracted subject span:

```bash
python run_cdh_isolate_subject_x_vc_family.py \
  --cdh_root ../data/CDH-Bench \
  --model_path ../models/Qwen2.5-VL-7B-Instruct \
  --out_dir ../outputs/cdh_isolate_subject_x
```

### Switch models

Qwen2.5-VL-7B is the default loader for the CDH-Bench scripts. For Qwen3-VL-8B Visual-Counterfact diagnostics:

```bash
export MODEL_PATH=../models/Qwen3-VL-8B-Instruct
python run_visual_counterfact_qwen3_unclearness_vshare.py
```

Qwen3 uses a different layer count, so do not reuse Qwen2.5 layer 27 without checking the Qwen3 scripts.

## Citation and data licenses

Please cite the datasets this project evaluates:

- CDH-Bench: [cks19999/CDH-Bench](https://huggingface.co/datasets/cks19999/CDH-Bench), paper [arXiv:2603.27982](https://arxiv.org/abs/2603.27982)
- Visual-Counterfact: [mgolov/Visual-Counterfact](https://huggingface.co/datasets/mgolov/Visual-Counterfact), *Pixels Versus Priors*, [arXiv:2505.17127](https://arxiv.org/abs/2505.17127)

The reported CDH-Bench scores were measured on the 300-pair release used in August 2026. If you re-download the dataset, check the Hugging Face changelog before comparing numbers.

Some steering utilities started from the public [REVIS](https://github.com/antgroup/Revis) codebase. This repository’s experiments, diagnostics, and CDH-Bench / Visual-Counterfact interventions are the project described above.

## License

Apache License 2.0. See [LICENSE](LICENSE).
