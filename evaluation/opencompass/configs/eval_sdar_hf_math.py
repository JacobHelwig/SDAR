from mmengine.config import read_base

with read_base():
    from .eval_sdar_hf import *  # noqa: F401, F403

datasets = [*math_datasets, *gsm8k_datasets]
work_dir = './outputs/eval-sdar-4b-math'
