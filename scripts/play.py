"""View a trained E1 Mimic policy."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .train import build_runner, dry_run, prepare_env
else:
    from train import build_runner, dry_run, prepare_env


def add_depth_preview(cfg, fps):
    from prcf.tasks.parkour.config.baseline.env_cfgs import add_robot_depth_camera, baseline_env_cfg

    source = baseline_env_cfg(play=True)
    robot = cfg.scene.entities['robot']
    original_spec = robot.spec_fn

    def spec_with_depth_camera():
        spec = original_spec()
        add_robot_depth_camera(spec)
        return spec

    robot.spec_fn = spec_with_depth_camera
    camera = next(sensor for sensor in source.scene.sensors if sensor.name == 'depth_camera')
    # Mimic's control frequency follows the motion file. Use the closest whole step to 100 ms.
    camera.update_period_steps = max(1, int(fps / 10 + 0.5))
    cfg.scene.sensors = (*cfg.scene.sensors, camera)
    depth = source.observations['depth']
    depth.terms['frames'].params['history_stride'] = camera.update_period_steps
    cfg.observations['depth'] = depth
    return fps / camera.update_period_steps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', nargs='?', default='PRCF-Mimic-E1-25DoF')
    parser.add_argument('--motion-file', '--clip', dest='motion_file', required=True,
                        help='E1 NPZ for flat ground, or motion/scene JSON')
    parser.add_argument('--checkpoint', help='local .pt checkpoint')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=42, help='simulation reset seed')
    parser.add_argument('--log-root', '--output-root', help='compatibility option; play does not create log directories')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--viewer', choices=('native', 'viser'),
                        help='defaults to viser with --depth-camera and native otherwise')
    parser.add_argument('--depth-camera', action='store_true',
                        help='enable the Baseline depth camera at approximately 10 Hz')
    args = parser.parse_args(argv)
    if not (args.dry_run or args.checkpoint):
        parser.error('--checkpoint is required')
    # Aligned reference/config files are needed only while the viewer runs.
    # Keep them out of persistent training logs, including in --dry-run mode.
    with TemporaryDirectory(prefix='prcf-play-') as directory:
        cfg, agent, _, _, fps = prepare_env(
            args.task, args.motion_file, Path(directory) / 'reference.npz', play=True, seed=args.seed,
        )
        env_options = {}
        if args.depth_camera:
            from prcf.tasks.parkour.config.baseline.env import BaselineEnv

            camera_hz = add_depth_preview(cfg, fps)
            env_options['env_cls'] = BaselineEnv
        if args.dry_run:
            result = dry_run(cfg)
            if args.depth_camera:
                result['depth_camera_hz'] = camera_hz
            print(json.dumps(result, indent=2))
            return 0
        from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
        env, runner = build_runner(
            args.task, cfg, agent, args.device, checkpoint=args.checkpoint, **env_options,
        )
        try:
            policy = runner.get_inference_policy(device=args.device)
            viewer = args.viewer or ('viser' if args.depth_camera else 'native')
            viewer_cls = NativeMujocoViewer if viewer == 'native' else ViserPlayViewer
            viewer_cls(env, policy).run()
        finally:
            env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
