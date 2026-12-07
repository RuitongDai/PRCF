"""Replay the trained CM-AMP visual actor."""

import argparse
import json

from prcf.tasks.parkour.config.baseline.env import BaselineEnv
from prcf.tasks.parkour.config.cm_amp import TASK_ID

if __package__:
    from .train import build_runner, dry_run
    from .train_cm_amp import add_course_arguments, prepare_cm_amp, validate_course_arguments
else:
    from train import build_runner, dry_run
    from train_cm_amp import add_course_arguments, prepare_cm_amp, validate_course_arguments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_course_arguments(parser)
    parser.add_argument("--viewer", choices=("native", "viser"), default="viser")
    args = parser.parse_args(argv)
    validate_course_arguments(parser, args)
    if not args.dry_run and args.checkpoint is None:
        parser.error("playback requires --checkpoint")

    cfg, agent = prepare_cm_amp(args, play=True)
    if args.dry_run:
        print(json.dumps({"task_id": TASK_ID, **dry_run(cfg)}, indent=2))
        return 0

    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    env, runner = build_runner(TASK_ID, cfg, agent, args.device, checkpoint=args.checkpoint, env_cls=BaselineEnv)
    try:
        viewer = NativeMujocoViewer if args.viewer == "native" else ViserPlayViewer
        viewer(env, runner.get_inference_policy(device=args.device)).run()
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
