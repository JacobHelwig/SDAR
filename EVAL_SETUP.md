# SDAR-4B-Chat HumanEval / LCB v6 / Math500 / GSM8K — environment & data setup

End-to-end reproduction of the eval environment and dataset setup used to
benchmark `JetLM/SDAR-4B-Chat` via the in-repo opencompass HF inference path
(`evaluation/opencompass/configs/eval_sdar_hf.py`).

All persistent artifacts (HF cache, opencompass dataset cache, tempfiles)
live under `/scratch/.../traceRL_data/` because the user's `$HOME` has a
strict NFS quota — anything in `~/.cache` will quickly trip
`OSError: [Errno 122] Disk quota exceeded`.

## 1. Conda env

We extend the existing `tracerl-vision` env (which already has the right
torch + flash-attn) with opencompass's pip deps. The repo ships
`evaluation/environment.yml` but its hard pin to `torch==2.7.1+cu128` and
`flash-attn==2.8.3` does not resolve cleanly here (no `+cu128` wheel; flash-attn
needs torch installed first). We sidestep both by stripping torch and flash-attn
out of the requirements list and relying on what `tracerl-vision` already has.

```bash
source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
conda activate tracerl-vision
python -c "import torch, transformers, flash_attn; print(torch.__version__, transformers.__version__, flash_attn.__version__)"
# expect: 2.7.x  4.52.4  2.7.x

# Build a trimmed requirements list (drop torch / flash-attn / vllm / lmdeploy / nvidia-* / cupy)
awk '/^      - /' evaluation/environment.yml | sed -E 's/^      - //' \
  | grep -vE '^(flash-attn|torch==|torchaudio==|torchvision==|nvidia-|vllm|lmdeploy|cupy-cuda|gguf|outlines)' \
  > /tmp/oc_pip_reqs.txt
pip install --upgrade-strategy only-if-needed -r /tmp/oc_pip_reqs.txt

# opencompass itself (editable)
pip install -e evaluation/opencompass --no-deps

# setuptools 82+ removed pkg_resources, mmengine still imports it — pin <81
pip install 'setuptools<81'
```

Then symlink opencompass into site-packages — the editable install uses
PEP 660 import hooks but mmengine's `read_base()` resolves base configs by
calling `get_installed_path('opencompass')` which goes through `pkg_resources`
and returns the legacy site-packages path. The dir doesn't physically exist
under PEP 660, so without the symlink mmengine fails with
`ConfigParsingError: ... not found`.

```bash
ln -s /scratch/user/jacob.a.helwig_tamu.edu/SDAR/evaluation/opencompass/opencompass \
      $CONDA_PREFIX/lib/python3.10/site-packages/opencompass
```

## 2. Required env vars

Every srun invocation must export these. Missing any of them and the run
will either OOM the home dir or fail trying to copy temp files:

```bash
export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
export COMPASS_DATA_CACHE=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data/compass_data_cache
export TMPDIR=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data/tmp
mkdir -p $TMPDIR
```

`COMPASS_DATA_CACHE` is the load-bearing one. Without it, opencompass
downloads benchmark zips to `~/.cache/opencompass/data/` — the LCB v6 zip
alone is 3.1 GB, so this **will** trip the home quota and the eval will die
mid-download with a confusing `tempfile.close()` traceback rather than a
clean "out of space" error.

## 3. Model setup — SDAR-4B-Chat

Two files distributed by HuggingFace at `JetLM/SDAR-4B-Chat` are wrong for
the env's pinned `transformers==4.52.4`:

- `modeling_sdar.py` imports `from transformers.utils import TransformersKwargs`,
  which only exists in transformers ≥ 4.55. With 4.52.4 it raises
  `ImportError: cannot import name 'TransformersKwargs'`.
- `fused_linear_diffusion_cross_entropy.py` is referenced by the modeling
  code but is not part of the HF distribution — `transformers` then errors
  with `FileNotFoundError: ...fused_linear_diffusion_cross_entropy.py`.

Both files exist correctly under `training/model/SDAR-4B-Chat/` in this
repo. Replace the broken HF-cached copies with those:

```bash
cp training/model/SDAR-4B-Chat/modeling_sdar.py \
   $HF_HOME/JetLM/SDAR-4B-Chat/modeling_sdar.py
cp training/model/SDAR-4B-Chat/fused_linear_diffusion_cross_entropy.py \
   $HF_HOME/JetLM/SDAR-4B-Chat/
```

The training-version `modeling_sdar.py` uses `LossKwargs` (the pre-4.55 name)
and pulls in `FusedLinearDiffusionCrossEntropyLoss`, both of which are
compatible with `transformers==4.52.4`.

## 4. Dataset setup

GSM8K and Math500 download from opencompass's Aliyun OSS bucket without
incident (~3–5 MB each). LCB v6 is a 3.1 GB zip and the MD5 baked into
`opencompass/utils/datasets.py` (`ebcf8db5...`) does **not** match the file
the bucket currently serves (`d301829c...`). opencompass aborts with
`RuntimeError: File not found or corrupted.` after a successful download.

The zip itself is fine (`unzip -t` reports no errors); only the integrity
check is stale. Workaround: extract the zip into `$COMPASS_DATA_CACHE/data/`
once by hand, then on every subsequent run opencompass's existence check
short-circuits before the MD5 check fires.

```bash
cd $COMPASS_DATA_CACHE/data
unzip -q code_generation_lite.zip       # produces ./code_generation_lite/
```

After this, `get_data_path('opencompass/code_generation_lite')` returns the
local path immediately and skips the download path entirely.

## 5. Verification

Quick sanity that the env can both parse the configs and load the model:

```bash
# Configs parse
python -c "
from mmengine.config import Config
for f in ['configs/eval_sdar_hf.py', 'configs/eval_sdar_hf_code.py', 'configs/eval_sdar_hf_math.py']:
    cfg = Config.fromfile(f, format_python_code=False)
    print(f, [d['abbr'] for d in cfg['datasets']])
"
# expect:
#   eval_sdar_hf.py            ['openai_humaneval', 'lcb_code_generation_repeat_6', 'math_prm800k_500', 'gsm8k']
#   eval_sdar_hf_code.py       ['openai_humaneval', 'lcb_code_generation_repeat_6']
#   eval_sdar_hf_math.py       ['math_prm800k_500', 'gsm8k']

# Model loads on a single H200
srun --jobid=<JOBID> -N1 -n1 --overlap --gres=gpu:1 --mem=64G --cpus-per-task=4 \
  bash -lc "
    source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
    conda activate tracerl-vision
    export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
    python -c \"
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
mp = '\$HF_HOME/JetLM/SDAR-4B-Chat'
tok = AutoTokenizer.from_pretrained(mp, trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained(mp, trust_remote_code=True, torch_dtype=torch.bfloat16).cuda().eval()
print('ok', sum(p.numel() for p in m.parameters())/1e9, 'B')
\"
  "
```

## 6. Running the eval (2-node split)

```bash
# Code split (HumanEval + LCB v6) on dgx013
srun --jobid=122780 -N1 -n1 --overlap --gres=gpu:8 --mem=200G --cpus-per-task=8 \
  bash -lc "
    source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
    conda activate tracerl-vision
    export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
    export COMPASS_DATA_CACHE=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data/compass_data_cache
    export TMPDIR=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data/tmp
    mkdir -p \$TMPDIR
    cd /scratch/user/jacob.a.helwig_tamu.edu/SDAR/evaluation/opencompass
    python run.py configs/eval_sdar_hf_code.py
  " > /tmp/sdar_4b_code.log 2>&1

# Math split (Math500 + GSM8K) on dgx059
srun --jobid=125674 -N1 -n1 --overlap --gres=gpu:8 --mem=200G --cpus-per-task=8 \
  bash -lc "
    source /sw/eb/sw/Anaconda3/2025.06-1/etc/profile.d/conda.sh
    conda activate tracerl-vision
    export HF_HOME=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data
    export COMPASS_DATA_CACHE=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data/compass_data_cache
    export TMPDIR=/scratch/user/jacob.a.helwig_tamu.edu/traceRL_data/tmp
    mkdir -p \$TMPDIR
    cd /scratch/user/jacob.a.helwig_tamu.edu/SDAR/evaluation/opencompass
    python run.py configs/eval_sdar_hf_math.py
  " > /tmp/sdar_4b_math.log 2>&1
```

`cpus-per-task=8` is the upper bound on this cluster — go higher and `srun`
hangs silently. Per-node opencompass internally fans out to 8 workers, one
per GPU, via `NumWorkerPartitioner(num_worker=8) + LocalRunner`.

## 7. Decoding settings

Set in `eval_sdar_hf.py` (the maintainer-shipped file, only path/dataset
list edited):

| arg | value | source |
|---|---|---|
| block_length | 4 | maintainer default |
| denoising_steps | 4 | maintainer default |
| top_k | 1 | greedy (paper's "G" reporting protocol) |
| top_p | 1.0 | maintainer default |
| temperature | 1.0 | maintainer default (no-op under top_k=1) |
| threshold | 0.95 | dynamic decoding, maintainer's commented `*-thr0_95` example |
| gen_length | 4096 | maintainer default |
| `LCB n` | **overridden to 1** | LCB v6 academic ships `n=6`; under greedy all 6 samples are identical, so we save 6× on LCB compute |
