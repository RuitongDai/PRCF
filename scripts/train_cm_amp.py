"""Train the CM-AMP single-box task."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from prcf.tasks.parkour.config.baseline.env import BaselineEnv
from prcf.tasks.parkour.config.cm_amp import TASK_ID, register_task
from prcf.tasks.parkour.config.cm_amp.env_cfgs import cm_amp_env_cfg
from prcf.tasks.parkour.config.cm_amp.motion_loader import ExpertDataset
from prcf.tasks.parkour.config.cm_amp.rl_cfg import cm_amp_rl_cfg

if __package__:
    from .train import build_runner, dry_run, new_run_dir, write_json
else:
    from train import build_runner, dry_run, new_run_dir, write_json


def add_course_arguments(parser):
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--box-height", type=float)
    parser.add_argument("--box-length", type=float, default=2.40)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="compile the scene without stepping the policy")


def prepare_cm_amp(args, *, play=False, expert_data=None, alignment="future"):
    register_task()
    cfg = cm_amp_env_cfg(
        play=play, seed=args.seed, box_height=args.box_height, box_length=args.box_length,
    )
    if args.num_envs is not None:
        cfg.scene.num_envs = args.num_envs
    agent = cm_amp_rl_cfg(play=play, expert_data=expert_data, seed=args.seed, alignment=alignment)
    return cfg, agent


def validate_course_arguments(parser, args):
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    if not args.dry_run and args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for a small run.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_course_arguments(parser)
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--expert-dir", type=Path, help="directory of paired expert NPZs named by skill")
    data_group.add_argument("--manifest", type=Path, help="existing JSON manifest for frame-labeled episodes")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--alignment", choices=("future", "history"), default="future")
    parser.add_argument("--log-root", type=Path, default=Path("logs"))
    args = parser.parse_args(argv)
    validate_course_arguments(parser, args)
    if args.max_iterations is not None and args.max_iterations < 1:
        parser.error("--max-iterations must be positive")
    expert_path = args.expert_dir or args.manifest
    if expert_path is None and not args.dry_run:
        expert_path = Path("src/prcf/asset/motion/e1/cm_amp")
    if args.expert_dir is not None and not args.expert_dir.is_dir():
        parser.error(f"expert directory does not exist: {args.expert_dir}")
    expert_data = str(expert_path.resolve()) if expert_path is not None else None
    cfg, agent = prepare_cm_amp(args, expert_data=expert_data, alignment=args.alignment)
    if args.max_iterations is not None:
        agent.max_iterations = args.max_iterations

    if args.dry_run:
        result = {"task_id": TASK_ID, **dry_run(cfg)}
        if expert_data:
            dataset = ExpertDataset(expert_data, alignment=args.alignment, seed=args.seed)
            result["amp_windows"] = {skill: len(pool) for skill, pool in dataset.amp_indices.items()}
            result["router_windows"] = {skill: len(pool) for skill, pool in dataset.context_indices.items()}
        print(json.dumps(result, indent=2))
        return 0

    log_dir = new_run_dir(args.log_root, TASK_ID)
    write_json(log_dir / "run_config.json", {
        "task_id": TASK_ID,
        "box_height": args.box_height,
        "box_length": args.box_length,
        "num_envs": cfg.scene.num_envs,
        "checkpoint": None if args.checkpoint is None else str(args.checkpoint.resolve()),
        "runner": asdict(agent),
    })
    print(f"Run directory: {log_dir}", flush=True)
    env, runner = build_runner(
        TASK_ID, cfg, agent, args.device, checkpoint=args.checkpoint, log_dir=str(log_dir), env_cls=BaselineEnv,
    )
    try:
        runner.learn(num_learning_iterations=agent.max_iterations)
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
