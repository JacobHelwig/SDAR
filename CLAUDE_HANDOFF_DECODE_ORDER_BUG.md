# Handoff: verify SDAR's `low_confidence_*` decode-order bug

You are a fresh Claude Code session in the SDAR repo. Your job:

1. On a `setup` branch: add decoding-order instrumentation to `generate.py`,
   write a small HumanEval driver, and run **baseline** measurements under
   greedy decoding for both `low_confidence_static` and
   `low_confidence_dynamic`.
2. On a `fix/raw-confidence` branch (off `setup`): apply a one-function fix
   to `sample_with_temperature_topk_topp` so that the per-token confidence
   `x0_p` comes from the **raw** softmax (pre-filter) instead of the
   post-filter softmax. Re-run the same baseline.
3. Compare pass@1 + decode-order dumps between the two branches.

This was diagnosed by a prior Claude session against a sister repo (traceRL).
The same `_compute_probs`-style bug lives in three repos (traceRL,
dLLM-RL, SDAR); this exercise reproduces it in SDAR. The fix is also
load-bearing: applying it to *both* code paths makes the dynamic path work
correctly under greedy but regresses the static path on code benchmarks
(because the static path's pre-existing accidental left-to-right commit
order — via PyTorch's `topk` tiebreak on tied 1.0 confidences — was
load-bearing for the AR-prior-rich Qwen3 backbone). Reproducing both
effects on SDAR-1.7B is the deliverable.

---

## The bug, in one paragraph

`sample_with_temperature_topk_topp` (`generate.py:29`) computes `x0_p` from
the **post-filter** softmax — i.e., softmax applied *after* `top_k_logits`
and `top_p_logits` have clipped non-surviving logits to `-inf`. Under
greedy decoding (`top_k=1` or `temperature=0`), the filtered softmax
collapses to a one-hot distribution and `x0_p ≡ 1.0` at every position.
Then:

* **`low_confidence_dynamic`** (line 168) does
  `confidence > confidence_threshold`. With `confidence = 1.0` everywhere,
  this is True for every masked position whenever the threshold is
  `< 1.0`, so the **whole block unmasks in a single denoising step** —
  block diffusion's conditional-independence assumption breaks and output
  degenerates into garbled text.
* **`low_confidence_static`** (line 160) does `topk(confidence, k)` on
  tied 1.0 confidences. PyTorch's `topk` tiebreak picks **lowest-index**
  entries first, so commits go in **left-to-right** order within each
  block — autoregressive-equivalent. This works *accidentally* on
  Qwen3-derived backbones but is hiding the fact that the diffusion-aware
  confidence signal isn't actually being used.

After the fix (gather `x0_p` from raw, pre-filter probs):

* **`low_confidence_dynamic`** under greedy: actual model confidences vary
  per position; only positions clearing the threshold commit; the whole
  block does NOT unmask in one step. Output becomes coherent. Pass@1
  jumps from near-0 to near-static-baseline.
* **`low_confidence_static`** under greedy: commits go in
  highest-confidence order, **not** left-to-right. The model gets
  out-of-distribution commit orders (vs. the AR prior it was finetuned
  from). Pass@1 on code benchmarks drops sharply (we measured ~24 pp on
  HumanEval with traceRL's 4B BD3LM).

So the test should produce **four numbers**:

| branch | strategy | expected qualitative outcome |
|---|---|---|
| `setup` (baseline) | static | reasonable HumanEval pass@1 (left-to-right works) |
| `setup` (baseline) | dynamic, thres=0.9 | catastrophically low (whole-block-at-once garbage) |
| `fix/raw-confidence` | static | regression vs. baseline (commit order changes) |
| `fix/raw-confidence` | dynamic, thres=0.9 | jumps up — should land near static baseline |

---

## Setup

### 0. Conda env

```bash
source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
conda env list
# Reuse `tracerl-vision` if present — it has torch + transformers + accelerate
# + flash-attn + evalplus already installed. Verify:
conda activate tracerl-vision
python -c "import torch, transformers, evalplus; print(torch.__version__, transformers.__version__, evalplus.__version__)"
# Expected: torch>=2.1, transformers>=4.52, evalplus 0.3.1
```

If `tracerl-vision` doesn't exist on this machine:

```bash
conda create -n sdar-debug python=3.10 -y
conda activate sdar-debug
pip install "torch>=2.1" "transformers>=4.52.4" accelerate evalplus
pip install flash-attn --no-build-isolation || echo "skipped flash-attn"
```

### 1. Scratch HF cache (CRITICAL — home dir is tiny, will OOM)

```bash
export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
mkdir -p $HF_HOME
ls $HF_HOME/JetLM/   # SDAR-4B-Chat / SDAR-8B-Chat may already be cached; SDAR-1.7B is not
```

**Always export `HF_HOME` before any python invocation that might touch
HuggingFace** (model load, tokenizer load, dataset load). Otherwise you'll
fill up the home dir and get vague OOM errors.

### 2. Download SDAR-1.7B (small enough for fast iteration)

```bash
HF_HOME=$HF_HOME huggingface-cli download JetLM/SDAR-1.7B-Chat --local-dir $HF_HOME/JetLM/SDAR-1.7B-Chat
# Or just rely on the snapshot cache:
HF_HOME=$HF_HOME python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
AutoTokenizer.from_pretrained('JetLM/SDAR-1.7B-Chat', trust_remote_code=True)
AutoModelForCausalLM.from_pretrained('JetLM/SDAR-1.7B-Chat', trust_remote_code=True)
print('ok')
"
```

You'll use the path
`/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data/JetLM/SDAR-1.7B-Chat` (or
`JetLM/SDAR-1.7B-Chat` once HF_HOME points at the right cache).

### 3. SLURM allocations (already up)

Two persistent interactive allocations:

| node | jobid | GPUs |
|---|---|---|
| dgx013 | 122780 | 0-7 |
| dgx059 | 125674 | 0-7 |

Per-step caps: `--cpus-per-task<=8`, `--mem` up to ~256G. Going over
`cpus-per-task=8` makes srun hang silently. Pattern:

```bash
srun --jobid=122780 -N1 -n1 --overlap --mem=64G --cpus-per-task=4 \
  bash -lc "
    source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
    conda activate tracerl-vision
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
    export CUDA_VISIBLE_DEVICES=0
    cd /scratch/user/jacob.a.helwig_tamu.edu/SDAR
    python <your_command_here>
  " > /tmp/sdar_run.log 2>&1
```

SDAR-1.7B fits comfortably on one H200 GPU; you don't need multi-GPU for
this verification.

---

## Step 1: `setup` branch — instrumentation + baseline

### 1.1. Branch off main

```bash
cd /scratch/user/jacob.a.helwig_tamu.edu/SDAR
git status   # should be clean; if not, ask before continuing
git checkout -b setup
```

### 1.2. Add decode-order instrumentation to `generate.py`

Insert the print right after `transfer_index` is assembled and before
`cur_x[transfer_index] = x0[transfer_index]` (line ~196 in unmodified
file). The dump captures `(num_block, step, picked_positions, x0_p_at_picked)`:

```python
# Inside block_diffusion_generate's per-step loop, immediately before
# `cur_x[transfer_index] = x0[transfer_index]`:
import sys
_picked = transfer_index[0].nonzero(as_tuple=True)[0].tolist()  # batch=1 assumed
print(
    f"[DECODE-DUMP] block={num_block} step={step} "
    f"strategy={remasking_strategy} "
    f"picked_positions_in_block={_picked} "
    f"x0_p_at_picked={[round(float(x0_p[0, p].item()), 4) for p in _picked]}",
    flush=True,
)
```

The `x0_p` dump is the smoking gun: under greedy you'll see all `1.0`s,
which proves `x0_p` is coming from the post-filter (one-hot) softmax.

For the dynamic branch, also add this *inside* the
`elif remasking_strategy == 'low_confidence_dynamic':` block, right before
its `for j in range(...)` loop:

```python
print(
    f"[DYN-DUMP] block={num_block} step={step} "
    f"num_high_conf={(confidence > confidence_threshold).sum().item()} "
    f"num_to_transfer={int(num_transfer_tokens[step])} "
    f"threshold={confidence_threshold}",
    flush=True,
)
```

These prints stay on the `setup` branch — they're scratch instrumentation
to confirm the bug, not committed scratch state. Commit them on `setup`
anyway (they're not on `main` and will be carried into `fix/raw-confidence`).

### 1.3. Write a small HumanEval driver

`generate.py` is single-prompt CLI; you need a wrapper that loops over the
164 HumanEval problems, runs `block_diffusion_generate` on each, extracts
the python code, and writes a `samples.jsonl` for evalplus to score.

Create `scripts/eval_humaneval_sdar.py`:

```python
#!/usr/bin/env python
"""HumanEval driver for SDAR debug runs.

Usage:
  python scripts/eval_humaneval_sdar.py \
      --model_dir /scratch/.../traceRL_data/JetLM/SDAR-1.7B-Chat \
      --remasking_strategy low_confidence_static \
      --temperature 0.0 --top_k 1 \
      --confidence_threshold 0.9 \
      --out_jsonl /tmp/sdar_humaneval_static.jsonl \
      --decode_dump_log /tmp/sdar_humaneval_static.dump
"""
import argparse, json, os, re, sys, contextlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from generate import block_diffusion_generate
from evalplus.data import get_human_eval_plus

def extract_code(text: str) -> str:
    # SDAR's SDAR-1.7B-Chat is chat-tuned; expect ```python ... ``` blocks.
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--remasking_strategy", required=True,
                    choices=["low_confidence_static", "low_confidence_dynamic"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_k", type=int, default=1)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--confidence_threshold", type=float, default=0.9)
    ap.add_argument("--block_length", type=int, default=4)
    ap.add_argument("--denoising_steps", type=int, default=4)
    ap.add_argument("--gen_length", type=int, default=1024)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--decode_dump_log", default=None,
                    help="if set, redirect [DECODE-DUMP]/[DYN-DUMP] prints here")
    ap.add_argument("--limit", type=int, default=None,
                    help="number of HumanEval problems (None = all 164)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).cuda().eval()
    mask_id = getattr(tok, "mask_token_id", None) or 151669  # SDAR mask id

    problems = get_human_eval_plus()
    items = list(problems.items())
    if args.limit:
        items = items[:args.limit]

    with open(args.out_jsonl, "w") as fout:
        # Optionally tee decode dumps to a separate file. SDAR's prints go to
        # stdout; the simplest approach is to dup stdout to that file.
        dump_ctx = open(args.decode_dump_log, "w") if args.decode_dump_log else contextlib.nullcontext()
        with dump_ctx as dump_fh:
            orig_stdout = sys.stdout
            for tid, prob in items:
                if dump_fh:
                    sys.stdout = dump_fh
                # Build chat prompt
                msg = [{"role": "user", "content": prob["prompt"]}]
                prompt_str = tok.apply_chat_template(
                    msg, add_generation_prompt=True, tokenize=False,
                )
                inputs = tok(prompt_str, return_tensors="pt").to("cuda")
                out = block_diffusion_generate(
                    model, prompt={"input_ids": inputs["input_ids"]},
                    mask_id=mask_id,
                    gen_length=args.gen_length,
                    block_length=args.block_length,
                    denoising_steps=args.denoising_steps,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    remasking_strategy=args.remasking_strategy,
                    confidence_threshold=args.confidence_threshold,
                )
                gen = tok.decode(
                    out[0, inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True,
                )
                code = extract_code(gen)
                if dump_fh:
                    sys.stdout = orig_stdout
                fout.write(json.dumps({"task_id": tid, "completion": code,
                                       "_raw": gen}) + "\n")
                print(f"[{tid}] done ({len(gen)} chars)", flush=True)

    print(f"Wrote {args.out_jsonl}")

if __name__ == "__main__":
    main()
```

Score with evalplus:

```bash
evalplus.evaluate --dataset humaneval --samples /tmp/sdar_humaneval_static.jsonl
```

(prints `pass@1` for HumanEval and HumanEval+).

### 1.4. Run baseline on `setup` branch

Two runs (single GPU each, ~5-10 min each on SDAR-1.7B):

```bash
# Static baseline
srun --jobid=122780 -N1 -n1 --overlap --mem=64G --cpus-per-task=4 \
  bash -lc "
    source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
    conda activate tracerl-vision
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
    export CUDA_VISIBLE_DEVICES=0
    cd /scratch/user/jacob.a.helwig_tamu.edu/SDAR
    python scripts/eval_humaneval_sdar.py \
      --model_dir \$HF_HOME/JetLM/SDAR-1.7B-Chat \
      --remasking_strategy low_confidence_static \
      --temperature 0.0 --top_k 1 \
      --out_jsonl /tmp/sdar_he_setup_static.jsonl \
      --decode_dump_log /tmp/sdar_he_setup_static.dump
  " > /tmp/sdar_he_setup_static.runlog 2>&1

# Dynamic + threshold=0.9 baseline (will be catastrophic)
srun --jobid=122780 -N1 -n1 --overlap --mem=64G --cpus-per-task=4 \
  bash -lc "
    source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
    conda activate tracerl-vision
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
    export CUDA_VISIBLE_DEVICES=1
    cd /scratch/user/jacob.a.helwig_tamu.edu/SDAR
    python scripts/eval_humaneval_sdar.py \
      --model_dir \$HF_HOME/JetLM/SDAR-1.7B-Chat \
      --remasking_strategy low_confidence_dynamic \
      --temperature 0.0 --top_k 1 \
      --confidence_threshold 0.9 \
      --out_jsonl /tmp/sdar_he_setup_dyn.jsonl \
      --decode_dump_log /tmp/sdar_he_setup_dyn.dump
  " > /tmp/sdar_he_setup_dyn.runlog 2>&1
```

Then score:

```bash
evalplus.evaluate --dataset humaneval --samples /tmp/sdar_he_setup_static.jsonl
evalplus.evaluate --dataset humaneval --samples /tmp/sdar_he_setup_dyn.jsonl
```

**Sanity check the decode dumps before scoring:**

```bash
head -20 /tmp/sdar_he_setup_static.dump
# Expect: [DECODE-DUMP] ... picked_positions_in_block=[0] x0_p_at_picked=[1.0]
#         [DECODE-DUMP] ... picked_positions_in_block=[1] x0_p_at_picked=[1.0]
# All x0_p values should be exactly 1.0 — proof of the post-filter-softmax bug.

head -20 /tmp/sdar_he_setup_dyn.dump
# Expect: [DYN-DUMP] ... num_high_conf=4 num_to_transfer=1 threshold=0.9
#         [DECODE-DUMP] ... picked_positions_in_block=[0, 1, 2, 3]
#         (one entire block decoded in step 0; subsequent steps are no-ops)
```

Commit the instrumentation + driver on `setup`:

```bash
git add generate.py scripts/eval_humaneval_sdar.py
git commit -m "setup: add decode-order dump + HumanEval driver for bug verification"
```

---

## Step 2: `fix/raw-confidence` branch — apply the fix, re-run

### 2.1. Branch off setup

```bash
git checkout -b fix/raw-confidence setup
```

### 2.2. Patch `sample_with_temperature_topk_topp`

Edit `generate.py:29` to compute the raw (pre-filter) softmax once and gather
`x0_p` from it, while still sampling from the post-filter distribution:

```python
def sample_with_temperature_topk_topp(logits, temperature=1.0, top_k=0, top_p=1.0):
    orig_shape = logits.shape[:-1]
    vocab_size = logits.shape[-1]
    logits = logits.reshape(-1, vocab_size)

    # FIX: gather x0_p from the RAW (pre-filter) softmax. The original code
    # gathered from the post-filter softmax, which collapses to one-hot under
    # greedy (top_k=1 or temperature=0), making low_confidence_dynamic's
    # threshold check vacuous and forcing low_confidence_static into a
    # left-to-right tiebreak via topk on tied 1.0 confidences.
    raw_probs = torch.softmax(logits, dim=-1)

    if temperature != 1.0:
        logits = logits / temperature
    if top_k > 0:
        logits = top_k_logits(logits, top_k)
    if top_p < 1.0:
        logits = top_p_logits(logits, top_p)
    probs = torch.softmax(logits, dim=-1)
    assert probs.dim() == 2
    token = torch.multinomial(probs, num_samples=1)
    token_prob = torch.gather(raw_probs, -1, token)  # CHANGED: was `probs`

    return token.view(*orig_shape), token_prob.view(*orig_shape)
```

(The only line-level change is `torch.gather(raw_probs, -1, token)` instead
of `torch.gather(probs, -1, token)`, plus computing `raw_probs = softmax`
before any logit filtering. Imports already include `torch.nn.functional as F`
or `torch.softmax`.)

### 2.3. Re-run the same baseline

Same two srun commands as Step 1.4, but with output paths suffixed `_fixed`:

```bash
# Static (will REGRESS — commits no longer in left-to-right order)
... --out_jsonl /tmp/sdar_he_fixed_static.jsonl \
    --decode_dump_log /tmp/sdar_he_fixed_static.dump
...

# Dynamic + thres=0.9 (will RECOVER — actual confidence drives commits)
... --out_jsonl /tmp/sdar_he_fixed_dyn.jsonl \
    --decode_dump_log /tmp/sdar_he_fixed_dyn.dump
...
```

Score with evalplus.

**Sanity check the fixed-branch decode dumps:**

```bash
head -20 /tmp/sdar_he_fixed_static.dump
# Expect: x0_p_at_picked values now SPREAD across (0, 1) — e.g. [0.83], [0.62], etc.
#         picked_positions_in_block values are NO LONGER monotonically [0],[1],[2],[3] —
#         they're whatever position the model is most confident about each step.

head -20 /tmp/sdar_he_fixed_dyn.dump
# Expect: [DYN-DUMP] num_high_conf is now small (often 0-2) instead of always == block_length.
#         [DECODE-DUMP] picked_positions_in_block is now 1 or a few positions per step,
#         not the entire block at once.
```

Commit on `fix/raw-confidence`:

```bash
git add generate.py
git commit -m "fix: gather x0_p from raw (pre-filter) softmax in sample_with_temperature_topk_topp"
```

---

## Step 3: Compare + write findings

Run both `setup` and `fix/raw-confidence` evalplus scores side by side:

| | setup (raw bug) | fix/raw-confidence | Δ |
|---|---|---|---|
| static @ greedy | (record) | (record — expect drop) | (signed pp) |
| dynamic @ greedy thres=0.9 | (record — expect near-0) | (record — expect ≈ static baseline) | (signed pp) |

Write findings to
`/scratch/user/jacob.a.helwig_tamu.edu/SDAR/DECODE_ORDER_BUG_FINDINGS.md`:

1. Pass@1 numbers in the table above.
2. The first 1-2 blocks of `[DECODE-DUMP]` lines from each of the four
   runs (4 total snippets), showing the qualitative shift in decode order
   and `x0_p` values.
3. A 3-4 line conclusion: confirm the bug exists in SDAR's `generate.py`,
   confirm the raw-confidence fix recovers `low_confidence_dynamic` under
   greedy, and confirm the fix regresses `low_confidence_static` (because
   the accidental left-to-right commit order via `topk` tiebreak was
   load-bearing for the AR-prior-rich Qwen3 backbone).

Commit the findings doc on `fix/raw-confidence`:

```bash
git add DECODE_ORDER_BUG_FINDINGS.md
git commit -m "docs: bug verification findings on SDAR-1.7B HumanEval"
```

---

## Out of scope

- **Don't push.** All commits stay local on `setup` and `fix/raw-confidence`.
- **Don't merge into main.** The user wants this as evidence for upstream
  reporting, not as a code change.
- **Don't run the full evaluation/opencompass pipeline.** It has the same
  bug pattern but reproducing it via opencompass is overkill for verification.
- **Don't run on benchmarks other than HumanEval.** A second one would just
  duplicate the signal at extra GPU cost.
