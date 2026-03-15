#!/usr/bin/env python3

import argparse
import os
import random

import numpy as np
import torch
from habitat import logger
from habitat_baselines.common.baseline_registry import baseline_registry

import habitat_extensions  # noqa: F401
import vlnce_baselines  # noqa: F401
from vlnce_baselines.config.default import get_config
from vlnce_baselines.nonlearning_agents import (
    evaluate_agent,
    nonlearning_inference,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-type",
        choices=["train", "eval", "inference"],
        required=True,
        help="run type of the experiment (train, eval, inference)",
    )
    parser.add_argument(
        "--exp-config",
        type=str,
        required=True,
        help="path to config yaml containing info about experiment",
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="Modify config options from command line",
    )

    args = parser.parse_args()
    run_exp(**vars(args))


def run_exp(exp_config: str, run_type: str, opts=None) -> None:
    """Runs experiment given mode and config

    Args:
        exp_config: path to config file.
        run_type: "train" or "eval.
        opts: list of strings of additional config options.
    """
    config = get_config(exp_config, opts)

    # ========== 新增：强制降低进程数解决 BrokenPipeError ==========
    # 1. 核心：数据加载子进程数设为 1（0 则完全无额外子进程）
    # ... 前面的代码 ...
    # config.defrost()
    # config.TASK_CONFIG.defrost()  # 👈 新增：把里面的 TASK_CONFIG 也单独解冻！
    
    # config.TASK_CONFIG.DATASET.NUM_WORKERS = 1
    
    # config.TASK_CONFIG.freeze()   # 👈 新增：修改完后重新冻结内部
    # config.freeze()
    # ... 后面的代码 ...
    # if "TASK_CONFIG" in config and "DATASET" in config.TASK_CONFIG:
    #     config.TASK_CONFIG.DATASET.NUM_WORKERS = 1

    # 2. 训练/评估多进程数强制设为 1
    if hasattr(config, "TRAINER") and hasattr(config.TRAINER, "NUM_PROCESSES"):
        config.TRAINER.NUM_PROCESSES = 1
    if hasattr(config, "EVAL") and hasattr(config.EVAL, "NUM_PROCESSES"):
        config.EVAL.NUM_PROCESSES = 1

    # 3. 强化：限制 torch 线程数（辅助解决管道错误）
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # ========== 新增结束 ==========

    logger.info(f"config: {config}")
    logdir = "/".join(config.LOG_FILE.split("/")[:-1])
    if logdir:
        os.makedirs(logdir, exist_ok=True)
    logger.add_filehandler(config.LOG_FILE)

    random.seed(config.TASK_CONFIG.SEED)
    np.random.seed(config.TASK_CONFIG.SEED)
    torch.manual_seed(config.TASK_CONFIG.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.set_num_threads(1)

    if run_type == "eval":
        torch.backends.cudnn.deterministic = True
        if config.EVAL.EVAL_NONLEARNING:
            evaluate_agent(config)
            return

    if run_type == "inference" and config.INFERENCE.INFERENCE_NONLEARNING:
        nonlearning_inference(config)
        return

    trainer_init = baseline_registry.get_trainer(config.TRAINER_NAME)
    assert trainer_init is not None, f"{config.TRAINER_NAME} is not supported"
    trainer = trainer_init(config)

    if run_type == "train":
        trainer.train()
    elif run_type == "eval":
        trainer.eval()
    elif run_type == "inference":
        trainer.inference()


if __name__ == "__main__":
    main()
