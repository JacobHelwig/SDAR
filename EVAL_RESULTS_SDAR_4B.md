# SDAR-4B-Chat — HumanEval / LCB v6 / Math500 / GSM8K

Results from running the in-repo opencompass HF inference path
(`evaluation/opencompass/configs/eval_sdar_hf.py`) against
`JetLM/SDAR-4B-Chat`. Decoding: greedy (`top_k=1`, `temperature=1.0`,
`top_p=1.0`), dynamic threshold = 0.95, block_length = 4, denoising_steps = 4,
gen_length = 4096.

Setup: see `EVAL_SETUP.md`.

## Summary

| Benchmark | Metric | SDAR-4B-Chat |
|---|---|---|
| HumanEval | pass@1 | **72.56** |
| LiveCodeBench v6 (code-gen, n=1) | pass@1 | **14.29** |
| MATH-500 | accuracy | **71.00** |
| GSM8K | accuracy | **90.07** |

## Run layout

| node | jobid | benchmarks | config | log | output dir |
|---|---|---|---|---|---|
| dgx013 | 122780 | HumanEval + LCB v6 | `eval_sdar_hf_code.py` | `/tmp/sdar_4b_code.log` | `evaluation/opencompass/outputs/eval-sdar-4b-code/` |
| dgx059 | 125674 | MATH-500 + GSM8K | `eval_sdar_hf_math.py` | `/tmp/sdar_4b_math.log` | `evaluation/opencompass/outputs/eval-sdar-4b-math/` |

Each node runs `NumWorkerPartitioner(num_worker=8) + LocalRunner`, so
8 inference workers per node, one per H200 GPU.

## Status

- [x] env + datasets staged on /scratch
- [x] both runs launched
- [x] HumanEval scored — pass@1 = 72.56
- [x] LCB v6 scored — pass@1 = 14.29
- [x] MATH-500 scored — accuracy = 71.00
- [x] GSM8K scored — accuracy = 90.07
- [x] **all four benchmarks complete**

## Per-benchmark detail

### HumanEval

- 164 problems, single sample per problem under greedy.
- **pass@1 = 72.56** (`results/.../openai_humaneval.json`)

### LiveCodeBench v6 (code generation)

- Released-version `v6` of `code_generation_lite`. Forced `n=1` (greedy → all
  samples identical, so n=6 is wasted compute).
- **pass@1 = 14.29** (`results/.../lcb_code_generation_repeat_6.json`)
- Note: opencompass's summarizer in the maintainer-shipped `eval_sdar_hf.py`
  doesn't list `lcb_code_generation_repeat_6` in `dataset_abbrs`, so the
  CSV/markdown summary leaves the LCB row blank. The number above is read
  directly from the per-dataset results JSON.

### MATH-500

- `math_prm800k_500` 0-shot CoT, `MATHVerifyEvaluator` for grading.
- **accuracy = 71.00** (`results/.../math_prm800k_500.json`)

### GSM8K

- `gsm8k_0shot_v2` per the maintainer config.
- **accuracy = 90.07** (`results/.../gsm8k.json`)

## Open issues / caveats

- `huggingface_bd3.py:sample_with_temperature_topk_topp` already uses the
  pre-filter softmax for `x0_p` (the "fix" described in
  `CLAUDE_HANDOFF_DECODE_ORDER_BUG.md`). The standalone `generate.py` CLI
  in this repo still uses post-filter softmax, but it is not exercised by
  these eval runs.
- Under `top_k=1` greedy, `temperature` and `top_p` are no-ops.
- Threshold = 0.95 (dynamic). This is the maintainer's `*-thr0_95` example
  config; their other example is `*-thr1_00` (static decoding).
