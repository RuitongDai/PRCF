"""Play the independent E1 25-DoF VDWL baseline without creating training logs."""
import argparse
import json
import time

if __package__:
    from .train import dry_run
    from .train_baseline import build_baseline_runner, prepare_baseline, TERRAINS
else:
    from train import dry_run
    from train_baseline import build_baseline_runner, prepare_baseline, TERRAINS


def preview_terrain(cfg, viewer):
    import mujoco
    from mjlab.scene import Scene

    scene = Scene(cfg.scene, device='cpu')
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    origins = scene.terrain.terrain_origins.numpy()
    sx, sy = cfg.scene.terrain.terrain_generator.size
    radius = max(sx * origins.shape[0], sy * origins.shape[1])
    print('Terrain columns from low to high Y:', ', '.join(cfg.scene.terrain.terrain_generator.sub_terrains), flush=True)

    if viewer == 'native':
        from mujoco import viewer as native_viewer

        with native_viewer.launch_passive(model, data) as handle:
            handle.cam.lookat[:] = (0, 0, 0)
            handle.cam.distance = radius * 1.4
            handle.cam.azimuth = 140
            handle.cam.elevation = -65
            while handle.is_running():
                handle.sync()
                time.sleep(1 / 30)
        return

    import socket
    import viser
    from mjviser import ViserMujocoScene

    # Fail promptly if the port is unavailable.
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 8080))
    server = viser.ViserServer(host='127.0.0.1', port=8080, label='PRCF Terrain')
    try:
        server.scene.set_up_direction('+z')
        view = ViserMujocoScene(server, model, num_envs=1)
        view.update_from_mjdata(data)
        names = cfg.scene.terrain.terrain_generator.sub_terrains
        for index, name in enumerate(names):
            x, y, _ = origins[0, index]
            server.scene.add_label(f'/terrain/{name}', text=name, position=(x, y, 1.3))

        @server.on_client_connect
        def focus(client):
            client.camera.position = (-0.6 * radius, -0.6 * radius, 1.3 * radius)
            client.camera.look_at = (0, 0, 0)

        print('Terrain preview: http://127.0.0.1:8080', flush=True)
        while True:
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--num-envs', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--terrains', nargs='+', choices=TERRAINS)
    parser.add_argument('--viewer', choices=('native', 'viser'), default='native')
    parser.add_argument('--preview-terrain', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if not (args.checkpoint or args.dry_run or args.preview_terrain):
        parser.error('--checkpoint is required for policy playback')
    if args.num_envs is not None and args.num_envs < 1:
        parser.error('--num-envs must be positive')
    cfg, agent = prepare_baseline(play=True, terrains=args.terrains, num_envs=args.num_envs, seed=args.seed)
    if args.preview_terrain:
        cfg.scene.entities = {}
        cfg.scene.sensors = ()
    if args.dry_run:
        print(json.dumps(dry_run(cfg), indent=2))
        return 0
    if args.preview_terrain:
        preview_terrain(cfg, args.viewer)
        return 0
    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer
    env, runner = build_baseline_runner(cfg, agent, args.device, checkpoint=args.checkpoint)
    try:
        policy = runner.get_inference_policy(device=args.device)
        viewer = NativeMujocoViewer if args.viewer == 'native' else ViserPlayViewer
        viewer(env, policy).run()
    finally:
        env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
