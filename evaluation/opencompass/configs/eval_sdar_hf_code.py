from mmengine.config import read_base

with read_base():
    from .eval_sdar_hf import *  # noqa: F401, F403

datasets = [*humaneval_datasets, LCBCodeGeneration_dataset]
work_dir = './outputs/eval-sdar-4b-code'
