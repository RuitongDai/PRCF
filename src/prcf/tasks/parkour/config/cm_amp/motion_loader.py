"""Collect and load synchronized Mimic episodes for CM-AMP."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from mjlab.envs.mdp.observations import builtin_sensor
from mjlab.utils.lab_api.math import quat_apply_inverse

from prcf.asset.robot.e1.e1_constants import E1_JOINT_NAMES
from ..baseline.mdp.amp import AMP_DIM, AMP_FIELDS, TRACKING_BODIES
from ..baseline.rl.motion_loader import WINDOW as AMP_WINDOW


SKILL_IDS = {"locomotion": 0, "step_up": 1, "step_down": 2}
FILE_SKILLS = {
    "locomotion": "locomotion", "017": "locomotion",
    "step_up": "step_up", "i11": "step_up",
    "step_down": "step_down", "i12": "step_down",
}
UNLABELED = -1
CONTEXT_SCHEMA_VERSION = 1


def _skill_from_filename(path):
    stem = path.stem.lower().replace("-", "_")
    for prefix, skill in FILE_SKILLS.items():
        if stem == prefix or stem.startswith(f"{prefix}_"):
            return skill
    raise ValueError(f"{path.name}: use a locomotion, I11/step_up, or I12/step_down filename prefix.")


def load_skill_segments(path):
    """Load nonoverlapping, half-open ranges of original reference frame IDs."""
    if path is None:
        return []
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list):
        raise ValueError("Skill segments must be a JSON list of frame ranges.")
    segments = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each skill segment must be a JSON object.")
        start, end, skill = (entry.get(key) for key in ("start_frame", "end_frame", "skill"))
        if (type(start) is not int or type(end) is not int or not 0 <= start < end
                or not isinstance(skill, str) or skill not in SKILL_IDS):
            raise ValueError(f"Invalid skill segment: {entry!r}")
        segments.append((start, end, SKILL_IDS[skill]))
    segments.sort()
    if any(previous[1] > current[0] for previous, current in zip(segments, segments[1:])):
        raise ValueError("Skill segments must not overlap.")
    return segments


def _label_frames(reference_frames, segments):
    skills = np.full(len(reference_frames), UNLABELED, dtype=np.int8)
    for start, end, skill in segments:
        skills[(reference_frames >= start) & (reference_frames < end)] = skill
    return skills


class ExpertRolloutRecorder:
    """Append raw depth only on a new camera capture; record proprioception at every step."""

    def __init__(self, env, fps):
        self.env = env
        self.fps = fps
        self.robot = env.scene["robot"]
        self.imu_site = self.robot.site_names.index("imu_in_torso")
        self.camera = env.scene["depth_camera"]
        self.last_sample_id = self.camera.sample_id
        self.depth = []
        self.depth_time = []
        self.depth_index = []
        self.torso_ang_vel = []
        self.projected_gravity = []

    def capture_depth(self, time):
        sample_id = self.camera.sample_id
        if sample_id == self.last_sample_id:
            return
        self.depth.append(self.camera.data.depth[0, ..., 0].clone())
        self.depth_time.append(time)
        self.last_sample_id = sample_id

    def record_step(self):
        self.capture_depth((len(self.depth_index) + 1) / self.fps)
        self.depth_index.append(len(self.depth) - 1)
        gyro = builtin_sensor(self.env, "robot/imu_ang_vel")
        data = self.robot.data
        gravity = quat_apply_inverse(data.site_quat_w[:, self.imu_site], data.gravity_vec_w)
        self.torso_ang_vel.append(gyro[0].clone())
        self.projected_gravity.append(gravity[0].clone())

    def arrays(self, reference_frames, motion_id, segments):
        depth_cfg = self.env.cfg.observations["depth"].terms["frames"].params
        camera_cfg = self.camera.cfg
        model, camera_id = self.env.sim.mj_model, self.camera.camera_idx
        camera_metadata = {
            "name": self.camera.camera_name,
            "pos": model.cam_pos[camera_id].tolist(),
            "quat_wxyz": model.cam_quat[camera_id].tolist(),
            "fovy_deg": float(model.cam_fovy[camera_id]),
            "height": camera_cfg.height,
            "width": camera_cfg.width,
            "fps": self.fps / self.camera.update_period_steps,
            "depth_type": "optical_axis",
            "depth_unit": "meter",
        }
        for key in ("crop_top", "crop_bottom", "crop_left", "crop_right", "min_distance", "max_distance"):
            camera_metadata[key] = depth_cfg[key]
        raw_depth = (
            torch.stack(self.depth).cpu().numpy() if self.depth else
            np.empty((0, camera_cfg.height, camera_cfg.width), dtype=np.float32)
        )
        data = self.robot.data
        return {
            "context_schema_version": np.int32(CONTEXT_SCHEMA_VERSION),
            "episode_id": np.str_(uuid4().hex),
            "motion_id": np.str_(motion_id),
            "camera_json": np.str_(json.dumps(camera_metadata)),
            "depth_raw_m": raw_depth,
            "depth_time": np.asarray(self.depth_time, dtype=np.float64),
            "depth_index": np.asarray(self.depth_index, dtype=np.int64),
            "torso_ang_vel": torch.stack(self.torso_ang_vel).cpu().numpy(),
            "projected_gravity": torch.stack(self.projected_gravity).cpu().numpy(),
            "default_dof_pos": data.default_joint_pos[0].cpu().numpy(),
            "default_dof_vel": data.default_joint_vel[0].cpu().numpy(),
            "skill_id": _label_frames(reference_frames, segments),
        }


def router_proprio(dof_pos, dof_vel, torso_ang_vel, gravity, default_pos, default_vel):
    """Build the 56 features in the same order and scale for demonstrations and PPO."""
    return np.concatenate((
        dof_pos - default_pos, (dof_vel - default_vel) * 0.05, torso_ang_vel * 0.2, gravity,
    ), axis=-1)


@dataclass(frozen=True)
class ContextMotionSample:
    depth: np.ndarray
    proprio: np.ndarray
    motion_window: np.ndarray
    skill_id: int
    motion_skill_ids: np.ndarray
    time: float


@dataclass(frozen=True)
class ExpertEpisode:
    """One rollout with indexed access to both training inputs."""

    episode_id: str
    motion_id: str
    termination: str
    fps: float
    time: np.ndarray
    depth_raw_m: np.ndarray
    depth_time: np.ndarray
    depth_index: np.ndarray
    camera: dict
    proprio: np.ndarray
    motion: np.ndarray
    amp_obs: np.ndarray
    skill_ids: np.ndarray

    def context_motion_at(self, frame, *, motion_frames=8, motion_hz=20.0, alignment="future"):
        """Pair the two available depth frames and current proprioception with a motion window."""
        if not 0 <= frame < len(self.time):
            raise IndexError(f"Control frame out of range: {frame}")
        if motion_frames < 1 or not np.isfinite(motion_hz) or motion_hz <= 0:
            raise ValueError("Motion window requires a positive frame count and frequency.")
        latest = self.depth_index[frame]
        if latest < 0:
            raise ValueError(f"No camera capture is available at control frame {frame}.")
        offsets = np.arange(motion_frames) / motion_hz
        if alignment == "history":
            offsets -= offsets[-1]
        elif alignment != "future":
            raise ValueError("alignment must be 'future' or 'history'.")
        target = self.time[frame] + offsets
        if target[0] < self.time[0] - 1e-9 or target[-1] > self.time[-1] + 1e-9:
            raise ValueError("The motion window extends outside this episode.")
        target = np.clip(target, self.time[0], self.time[-1])
        previous = np.searchsorted(self.time, target + 1e-9, side="right") - 1
        following = np.minimum(previous + 1, len(self.time) - 1)
        duration = self.time[following] - self.time[previous]
        fraction = np.divide(
            target - self.time[previous], duration, out=np.zeros_like(target), where=duration > 0,
        ).clip(0, 1).astype(np.float32)
        motion = self.motion[previous] + fraction[:, None] * (self.motion[following] - self.motion[previous])
        labels = self.skill_ids[previous]
        covered_labels = self.skill_ids[previous[0]:previous[-1] + 1]
        skill_id = int(labels[0]) if np.all(covered_labels == labels[0]) else UNLABELED
        depth = self.depth_raw_m[[max(0, latest - 1), latest]]
        camera = self.camera
        depth = depth[
            :, camera["crop_top"]:camera["height"] - camera["crop_bottom"],
            camera["crop_left"]:camera["width"] - camera["crop_right"],
        ]
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        depth = np.clip(depth, camera["min_distance"], camera["max_distance"]) / camera["max_distance"]
        return ContextMotionSample(depth, self.proprio[frame], motion, skill_id, labels, float(self.time[frame]))

    def amp_window_at(self, start, *, skill=None):
        """Return four consecutive 50 Hz AMP frames, optionally requiring one skill."""
        if self.fps != 50:
            raise ValueError("AMP windows require a 50 Hz control trajectory.")
        stop = start + AMP_WINDOW
        if start < 0 or stop > len(self.time):
            raise IndexError(f"AMP window [{start}, {stop}) is outside this episode.")
        if skill is not None and not np.all(self.skill_ids[start:stop] == SKILL_IDS[skill]):
            raise ValueError(f"AMP window [{start}, {stop}) is not fully labeled {skill!r}.")
        return self.amp_obs[start:stop]


def load_episode(path, *, skill=None, skill_segments=None):
    """Read a paired NPZ and optionally assign a whole-episode skill or labeled ranges."""
    with np.load(path, allow_pickle=False) as data:
        if "context_schema_version" not in data or data["context_schema_version"].item() != CONTEXT_SCHEMA_VERSION:
            raise ValueError(f"{path} is not a supported CM-AMP paired export.")
        if (tuple(data["joint_names"]) != E1_JOINT_NAMES or tuple(data["feature_names"]) != AMP_FIELDS
                or tuple(data["body_names"]) != TRACKING_BODIES[1:]
                or data["schema_version"].item() != 1):
            raise ValueError(f"{path} does not match the PRCF E1 AMP layout.")
        time = data["time"]
        reference_frames = data["reference_frame"]
        fps = float(data["fps"].item())
        if (time.ndim != 1 or not len(time) or not np.isfinite(fps) or fps <= 0
                or not np.allclose(time, np.arange(1, len(time) + 1) / fps, rtol=0, atol=1e-9)
                or reference_frames.shape != time.shape
                or not np.all(np.diff(reference_frames) == 1)):
            raise ValueError(f"{path} has a nonconsecutive control or reference timeline.")

        def frames(key, shape):
            array = data[key]
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f"{path} has invalid shape or values for {key}. Expected {shape}.")
            return array

        count, joints = len(time), len(E1_JOINT_NAMES)
        q = frames("dof_pos", (count, joints))
        dq = frames("dof_vel", (count, joints))
        proprio = router_proprio(
            q, dq, frames("torso_ang_vel", (count, 3)), frames("projected_gravity", (count, 3)),
            frames("default_dof_pos", (joints,)), frames("default_dof_vel", (joints,)),
        ).astype(np.float32, copy=False)
        motion = np.concatenate((
            q, dq, frames("root_lin_vel", (count, 3)), frames("root_ang_vel", (count, 3)),
            frames("body_pos_local", (count, len(TRACKING_BODIES) - 1, 3)).reshape(count, -1),
        ), axis=-1).astype(np.float32, copy=False)
        amp_obs = frames("amp_obs", (count, AMP_DIM))
        if skill is not None:
            skills = np.full(count, SKILL_IDS[skill], dtype=np.int8)
        elif skill_segments is not None:
            skills = _label_frames(reference_frames, load_skill_segments(skill_segments))
        else:
            skills = data["skill_id"]
        if (skills.shape != time.shape or skills.dtype.kind != "i"
                or not np.isin(skills, [UNLABELED, *SKILL_IDS.values()]).all()):
            raise ValueError(f"{path} has invalid skill labels.")
        camera = json.loads(data["camera_json"].item())
        depth, depth_time, depth_index = data["depth_raw_m"], data["depth_time"], data["depth_index"]
        if (depth_time.ndim != 1 or not np.isfinite(depth_time).all()
                or np.any(depth_time < 0) or np.any(depth_time > time[-1])
                or np.any(np.diff(depth_time) <= 0)
                or depth.shape != (len(depth_time), camera["height"], camera["width"])
                or depth_index.shape != time.shape or depth_index.dtype.kind != "i"
                or not np.array_equal(depth_index, np.searchsorted(depth_time, time, side="right") - 1)):
            raise ValueError(f"{path} has an invalid depth timeline or an incorrect depth index.")
        return ExpertEpisode(
            data["episode_id"].item(), data["motion_id"].item(), data["termination"].item(),
            fps, time, depth, depth_time, depth_index, camera, proprio, motion, amp_obs, skills,
        )


class ExpertDataset:
    """Load skill-named expert NPZs or a manifest and sample within episodes."""

    def __init__(self, expert_data, *, motion_frames=8, motion_hz=20.0, alignment="future", seed=42):
        if motion_frames < 1 or not math.isfinite(motion_hz) or motion_hz <= 0:
            raise ValueError("The motion sample count and frequency must be positive.")
        if alignment not in ("future", "history"):
            raise ValueError("alignment must be 'future' or 'history'.")
        source = Path(expert_data).resolve()
        if source.is_dir():
            entries = [
                (path, _skill_from_filename(path), None)
                for path in sorted(source.glob("*.npz")) if path.is_file()
            ]
            if not entries:
                raise ValueError(f"{source} contains no expert NPZ files.")
        elif source.is_file() and source.suffix.lower() == ".json":
            entries = []
            for entry in json.loads(source.read_text())["episodes"]:
                segments = entry.get("skill_segments")
                entries.append((source.parent / entry["file"], None, source.parent / segments if segments else None))
        else:
            raise ValueError(f"Expected an expert NPZ directory or a manifest file, got {source}.")
        self.episodes = []
        self.amp_indices = {name: [] for name in SKILL_IDS}
        self.context_indices = {name: [] for name in SKILL_IDS}
        self.transitions = []
        self.window_options = dict(motion_frames=motion_frames, motion_hz=motion_hz, alignment=alignment)
        self.rng = np.random.default_rng(seed)

        for path, skill, segments in entries:
            episode = load_episode(path, skill=skill, skill_segments=segments)
            if episode.termination != "motion_finished" or episode.fps != 50:
                raise ValueError(f"{path} must be a completed 50 Hz expert episode.")
            index = len(self.episodes)
            self.episodes.append(episode)
            self._index_episode(index, episode)

        for name in SKILL_IDS:
            if not self.amp_indices[name] or not self.context_indices[name]:
                raise ValueError(
                    f"{source} needs labeled '{name}' windows for both AMP and the Router. "
                    "Check the episode skill, duration, and depth coverage."
                )

    def _index_episode(self, index, episode):
        skills = episode.skill_ids
        duration = (self.window_options["motion_frames"] - 1) / self.window_options["motion_hz"]
        span = math.ceil(duration * episode.fps - 1e-9)
        if len(skills) >= AMP_WINDOW:
            amp = np.lib.stride_tricks.sliding_window_view(skills, AMP_WINDOW)
            for name, skill_id in SKILL_IDS.items():
                starts = np.flatnonzero(np.all(amp == skill_id, axis=1))
                self.amp_indices[name].extend((index, int(start)) for start in starts)
        if len(skills) <= span:
            return
        motion = np.lib.stride_tricks.sliding_window_view(skills, span + 1)
        anchors = np.arange(len(motion))
        if self.window_options["alignment"] == "history":
            anchors += span
        available = episode.depth_index[anchors] >= 0
        for name, skill_id in SKILL_IDS.items():
            pure = anchors[available & np.all(motion == skill_id, axis=1)]
            self.context_indices[name].extend((index, int(frame)) for frame in pure)
        mixed = np.any(motion != motion[:, :1], axis=1)
        transition = anchors[available & mixed & np.all(motion >= 0, axis=1)]
        self.transitions.extend((index, int(frame)) for frame in transition)

    def _sample_context(self, pool, count, rng):
        return [
            self.episodes[episode].context_motion_at(frame, **self.window_options)
            for episode, frame in (pool[i] for i in rng.integers(len(pool), size=count))
        ]

    def sample_amp(self, skill, count, device):
        pool = self.amp_indices[skill]
        windows = [
            self.episodes[episode].amp_window_at(start, skill=skill)
            for episode, start in (pool[i] for i in self.rng.integers(len(pool), size=count))
        ]
        return torch.as_tensor(np.stack(windows), device=device)

    def sample_context_motion(self, count, device):
        if count < len(SKILL_IDS):
            raise ValueError("Router batches must have room for all three skills.")
        mixed = min(count // 4, count - len(SKILL_IDS)) if self.transitions else 0
        per_skill, extras = divmod(count - mixed, len(SKILL_IDS))
        samples = []
        for index, pool in enumerate(self.context_indices.values()):
            samples.extend(self._sample_context(pool, per_skill + (index < extras), self.rng))
        if mixed:
            samples.extend(self._sample_context(self.transitions, mixed, self.rng))
        permutation = self.rng.permutation(len(samples))
        samples = [samples[i] for i in permutation]
        labels = np.stack([sample.motion_skill_ids for sample in samples])
        membership = (labels[..., None] == np.arange(len(SKILL_IDS))).mean(axis=1, dtype=np.float32)
        return tuple(torch.as_tensor(np.stack(values), device=device) for values in (
            [sample.depth for sample in samples],
            [sample.proprio for sample in samples],
            [sample.motion_window for sample in samples],
            membership,
        ))

    def prototype_windows(self, count, device):
        # The same labeled windows define the prototypes across optimizer updates and resume.
        rng = np.random.default_rng(0)
        return torch.as_tensor(np.stack([
            [sample.motion_window for sample in self._sample_context(pool, count, rng)]
            for pool in self.context_indices.values()
        ]), device=device)
