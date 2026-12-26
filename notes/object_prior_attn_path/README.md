# Object prior attention path (archive)

Detailed write-up: **[REPORT.md](./REPORT.md)**

| Path | Contents |
|------|----------|
| `REPORT.md` | Full experimental narrative (isolate → oro → easy/hard → last / im_start → object-internal → **functional cascade**) |
| `results/` | Experiment output directories (see below) |
| `scripts/` | Copies of the Python runners used for these runs |

## Results included

```
results/
  # Phases A–G (isolate, oro, readout)
  visual_counterfact_isolate_object_bidirectional/
  visual_counterfact_object_reads_out_n58_dist/
  visual_counterfact_prior_leak_token_addback_easy_oro/
  visual_counterfact_prior_leak_token_addback/
  visual_counterfact_object_reads_key_addback/
  visual_counterfact_object_reads_key_addback_v1_outside_blocked/
  visual_counterfact_named_vs_generic_residuals/
  visual_counterfact_generic_object_prompt/
  visual_counterfact_easy_token_read_named_vs_generic/
  visual_counterfact_easy_cumulative_layer_open/
  visual_counterfact_easy_imstart_head_knockout/
  visual_counterfact_easy_last_head_knockout/
  visual_counterfact_prior_leak_head_addback/
  visual_counterfact_prior_leak_layer_addback/
  visual_counterfact_prior_leak_per_task_stratified/
  visual_counterfact_prior_leak_per_task_greedy/
  visual_counterfact_isolate_noisy_wk_cf/

  # Phase H — object-internal span
  visual_counterfact_outside_open_block_object_internal/
  visual_counterfact_object_internal_cumulative_layer_open/
  visual_counterfact_object_internal_head_knockout/
  visual_counterfact_object_internal_head_addback/
  visual_counterfact_object_internal_tier2_gordon/
```

Related (functional readout + cascade; see `results/` if present):

```
  visual_counterfact_easy_cumulative_layer_open_other_functional/
  visual_counterfact_easy_functional_head_knockout/
  visual_counterfact_easy_functional_head_addback/
  visual_counterfact_functional_cascade_knockout/
  visual_counterfact_functional_cascade_v2_narrow_match/
  visual_counterfact_all_open_block_greedy_heads/
  visual_counterfact_prior_leak_token_addback_functional_on_content/
```

Scripts in `scripts/` are **copies**; originals remain under `Revis/infer_test/`.
