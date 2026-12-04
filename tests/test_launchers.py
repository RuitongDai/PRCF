"""Viewing must not create persistent runs or alter a training checkpoint."""
from contextlib import chdir,redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

import numpy as np
from test_mimic import fixture_motion


class PlayTests(unittest.TestCase):
    def test_depth_preview_keeps_checkpoint_inputs_and_matches_clip_frequency(self):
        from prcf.tasks.parkour.config.baseline.env import BaselineEnv
        from scripts.play import main

        _, motion = fixture_motion()
        motion['fps'] = np.asarray([30.0])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.npz'
            np.savez_compressed(source, **motion)
            env, runner = Mock(), Mock()
            with (
                patch('scripts.play.build_runner', return_value=(env, runner)) as build,
                patch('mjlab.viewer.ViserPlayViewer') as viewer,
            ):
                self.assertEqual(main([
                    '--motion-file', str(source), '--checkpoint', 'model.pt', '--depth-camera',
                ]), 0)

            _, cfg, agent, _ = build.call_args.args
            camera = next(sensor for sensor in cfg.scene.sensors if sensor.name == 'depth_camera')
            self.assertEqual(camera.update_period_steps, 3)
            self.assertEqual(cfg.observations['depth'].terms['frames'].params['history_stride'], 3)
            self.assertEqual(agent.obs_groups, {'actor': ('actor',), 'critic': ('critic',)})
            self.assertIs(build.call_args.kwargs['env_cls'], BaselineEnv)
            viewer.return_value.run.assert_called_once_with()
            env.close.assert_called_once_with()

    def test_play_uses_temporary_reference_and_cleans_up(self):
        from scripts.play import main
        _,motion=fixture_motion()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            source=root/'input.npz';np.savez_compressed(source,**motion)
            env=Mock();runner=Mock();used=[]
            def check_during_viewer():
                cfg=build.call_args.args[1]
                reference=Path(cfg.commands['motion'].motion_file)
                self.assertTrue(reference.exists())
                used.append(reference)
                self.assertIsNone(build.call_args.kwargs.get('log_dir'))
            with chdir(root),patch('scripts.play.build_runner',return_value=(env,runner)) as build,patch('mjlab.viewer.NativeMujocoViewer') as viewer:
                viewer.return_value.run.side_effect=check_during_viewer
                self.assertEqual(main(['--motion-file',str(source),'--checkpoint','model.pt','--device','cpu']),0)
            env.close.assert_called_once()
            self.assertEqual(len(used),1)
            self.assertFalse(used[0].exists())
            self.assertFalse((root/'logs').exists())
            self.assertFalse((root/'outputs').exists())

    def test_play_dry_run_leaves_no_run_directory(self):
        from scripts.play import main
        _,motion=fixture_motion()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'input.npz';np.savez_compressed(source,**motion)
            with chdir(root),redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--motion-file',str(source),'--dry-run']),0)
            self.assertEqual([p.name for p in root.iterdir()],['input.npz'])


if __name__=='__main__':unittest.main()
