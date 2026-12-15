#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#
"""CaP-X's R1Pro BEHAVIOR low-level env on BEHAVIOR-1K v3.9.x, for the 2026 challenge.

CaP-X's R1ProBehaviourLowLevel (capx/envs/simulators/r1pro_b1k.py) targets OmniGibson 3.7: its
__init__ reads the 2025 human stats, its instance loader the 2025 instance layout, and its metric
calls the 3.7 metric API. v3.9 also made og.Environment vectorized (env.robots is per scene,
task.object_scope became task.object_scopes[env_idx]). This subclass keeps CaP-X's control code
and replaces those parts with what OmniGibson v3.9.4's challenge evaluator
(omnigibson/eval/evaluator.py) does for one environment:

- the scene of the activity in 2026-challenge-task-instances/metadata/available_tasks.yaml, with
  only the task's rooms loaded (TASK_NAMES_TO_ROOMS, partial_scene_load);
- ToggleableMachineRule, MixingToolRule and CookingSystemRule disabled;
- the robot's base link mass 250 and head camera horizontal aperture 40 (_apply_robot_eval_settings);
- a public test instance's TRO state from scene_test/public, the robot at its presampled pose;
- human stats from the 2026 task.jsonl; the Q score from TaskMetric (1 on success, else the best
  fraction of goal predicates newly made true), read without stepping physics.

The robot keeps CaP-X's controller config (r1pro_primitives.yaml), which AMP's embodiment drives.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any


def _alias_moved_modules() -> None:
    """omnigibson.learning.utils.eval_utils moved to omnigibson.eval.utils.eval_utils in v3.9."""
    name = "omnigibson.learning.utils.eval_utils"
    if name in sys.modules:
        return
    try:
        __import__(name)
    except ModuleNotFoundError:
        from omnigibson.eval.utils import eval_utils

        sys.modules[name] = eval_utils


def _root_frame_base_command(robot, joint_pos):
    """v3.9's q_to_action takes the base in the root frame (robot.py q_to_action converts it for
    the HolonomicBaseJointController itself), so 3.7's root-to-world conversion is the identity."""
    return joint_pos


def _shim_removed_helpers() -> None:
    """CaP-X's r1pro_b1k imports curobo.holonomic_base_command_in_world_frame, removed in v3.9."""
    from omnigibson.action_primitives import curobo

    if not hasattr(curobo, "holonomic_base_command_in_world_frame"):
        curobo.holonomic_base_command_in_world_frame = _root_frame_base_command


NGX_OFF_ARG = "--/ngx/enabled=false"


def _disable_ngx_at_launch() -> None:
    """Launch Kit with NGX (DLSS, DLAA, DLSS Ray Reconstruction, frame generation) off.

    On Isaac Sim 5.1 with driver 580.196.07 on an RTX 4080 SUPER, Kit's real-time renderer
    asks NGX for Ray Reconstruction (NGX feature 13) every frame. NGX fails with 0xbad00002
    (platform error), whatever the anti-aliasing op or render mode. Each failed attempt keeps
    GPU memory, so the 16 GB card is full within seconds and the LdrColor (RGB) buffer can't be
    allocated: every camera's RGB comes back all zeros while depth still renders. With NGX off,
    Kit uses its non-AI denoisers and renders.

    OmniGibson's launcher replaces sys.argv and passes no extra Kit arguments, so the flag goes
    in through SimulationApp's extra_args.
    """
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    import isaacsim

    app_cls = isaacsim.SimulationApp
    if getattr(app_cls, "_amp_ngx_off", False):
        return
    original_init = app_cls.__init__

    def __init__(self, launch_config=None, experience=""):
        config = dict(launch_config or {})
        extra = list(config.get("extra_args") or [])
        if NGX_OFF_ARG not in extra:
            extra.append(NGX_OFF_ARG)
        config["extra_args"] = extra
        original_init(self, config, experience)

    app_cls.__init__ = __init__
    app_cls._amp_ngx_off = True


_alias_moved_modules()
_shim_removed_helpers()
_disable_ngx_at_launch()

import omnigibson as og  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from capx.envs.base import BaseEnv  # noqa: E402
from capx.envs.simulators import r1pro_b1k as capx_b1k  # noqa: E402
from omnigibson.eval.utils.eval_utils import TASK_NAMES_TO_ROOMS  # noqa: E402
from omnigibson.eval.utils.score_utils import load_human_stats  # noqa: E402
from omnigibson.macros import gm  # noqa: E402
from omnigibson.metrics import AgentMetric, TaskMetric  # noqa: E402
from omnigibson.tasks.behavior_task import get_presampled_robot_poses  # noqa: E402
from omnigibson.utils.asset_utils import get_task_instance_path  # noqa: E402
from omnigibson.utils.python_utils import recursively_convert_to_torch  # noqa: E402

INSTANCES = "2026-challenge-task-instances"
MODE = "public_test"
DISABLED_RULES = ("ToggleableMachineRule", "MixingToolRule", "CookingSystemRule")
EVAL_BASE_LINK_MASS = 250.0
EVAL_HEAD_HORIZONTAL_APERTURE = 40.0
DROPPED_MODALITIES = ("seg_instance",)
EVAL_DEFAULT_FOCAL_LENGTH = 17.0  # VisionSensor's default, which the evaluator's head camera keeps
HEAD_CAMERA = "zed_link:Camera:0"
SETTLE_STEPS = 25

# The names this module resolves the StarterSemanticActionPrimitives through, so AMP's
# skip_curobo (which patches the class's module) reaches the class CaP-X's __init__ would build.
class StarterSemanticActionPrimitives(capx_b1k.StarterSemanticActionPrimitives):
    """v3.9's primitives with CaP-X's fork's overwrite_arm: in v3.9 `arm` is a read-only property
    (the robot's default arm); CaP-X's fork lets its control code and AMP pick the arm."""

    _amp_arm: str | None = None

    @property
    def arm(self):
        return self._amp_arm if self._amp_arm is not None else super().arm

    def overwrite_arm(self, arm: int) -> None:
        self._amp_arm = self.robot.arm_names[arm]


def capx_config_path() -> str:
    """CaP-X's controller configs (its pinned OmniGibson fork's configs dir). On 3.7,
    og.example_config_path is that dir; v3.9's own r1pro_primitives.yaml is a different robot
    setup with a DummyTask, so the 2026 env reads CaP-X's file, as the 2025 env does."""
    from pathlib import Path

    return str(Path(capx_b1k.__file__).resolve().parents[2] / "third_party" / "b1k" / "OmniGibson"
               / "omnigibson" / "configs")


def head_aperture(focal_length: float) -> float:
    """The horizontal aperture giving the evaluator's head field of view at this focal length.
    The evaluator sets aperture 40 on a head camera at VisionSensor's default focal length 17
    (eval/r1pro.yaml sets no focal length): FOV 2*atan(40/34), about 99.3 degrees. CaP-X's
    head camera has focal length 10, where aperture 40 would give about 127 degrees (and crashes
    Kit 107's synthetic-data post-process at the first render under a BehaviorTask)."""
    return EVAL_HEAD_HORIZONTAL_APERTURE * focal_length / EVAL_DEFAULT_FOCAL_LENGTH


def head_camera_config(robot_cfg: dict) -> float:
    """Give the head camera, under the per-link key robot.py prefers to the class key, CaP-X's
    VisionSensor kwargs with the evaluator's field of view; returns the aperture set."""
    import copy

    sensors = robot_cfg.setdefault("sensor_config", {})
    head = copy.deepcopy(sensors.get("VisionSensor", {}))
    kwargs = head.setdefault("sensor_kwargs", {})
    aperture = head_aperture(float(kwargs.get("focal_length", EVAL_DEFAULT_FOCAL_LENGTH)))
    kwargs["horizontal_aperture"] = aperture
    sensors[HEAD_CAMERA] = head
    return aperture


def available_task(activity: str) -> dict:
    """The activity's entry 0 in the 2026 available_tasks.yaml (scene, robot start pose)."""
    path = os.path.join(gm.DATA_PATH, INSTANCES, "metadata", "available_tasks.yaml")
    with open(path) as f:
        tasks = yaml.safe_load(f)
    if activity not in tasks:
        raise ValueError(f"{path} has no task {activity!r}")
    return tasks[activity][0]


class R1ProBehaviour2026LowLevel(capx_b1k.R1ProBehaviourLowLevel):
    """CaP-X's R1Pro low-level env, built and scored as the v3.9.4 challenge evaluator does."""

    def __init__(self, controller_cfg: str = "r1pro_primitives.yaml", privileged: bool = False,
                 save_video: bool = False, activity_name: str | None = None, *args, **kwargs):
        BaseEnv.__init__(self)
        from omnigibson import transition_rules as rules

        for name in DISABLED_RULES:
            getattr(rules, name).ENABLED = False
        config_filename = os.path.join(capx_config_path(), controller_cfg)
        with open(config_filename, encoding="utf-8") as f:
            self.controller_cfg = yaml.load(f, Loader=yaml.FullLoader)
        if activity_name is None:
            raise ValueError("activity_name is required")
        task_cfg = available_task(activity_name)
        cfg = self.controller_cfg
        cfg["task"]["activity_name"] = activity_name
        cfg["scene"]["scene_model"] = task_cfg["scene_model"]
        cfg["scene"]["load_room_types"] = None
        cfg["scene"]["load_room_instances"] = TASK_NAMES_TO_ROOMS[activity_name]
        self.amp_head_aperture = head_camera_config(cfg["robots"][0])
        # The evaluator's robot renders proprio, rgb and depth_linear (rgbd wrapper); CaP-X's adds
        # seg_instance, which only its demo code reads, and whose synthetic-data post-process
        # segfaults Kit 107 at the reset after a task instance's state is loaded.
        cfg["robots"][0]["obs_modalities"] = [
            m for m in cfg["robots"][0]["obs_modalities"] if m not in DROPPED_MODALITIES]
        self.task_name = activity_name
        self.amp_eval_scene = task_cfg["scene_model"]

        self._step_count = 0
        self._sim_step_count = 0
        self.cur_observation = None
        self.observation_buffer = capx_b1k.deque(maxlen=10)
        self.human_stats = load_human_stats(activity_name)

        self.env = og.Environment(configs=cfg)
        self.robot = self.env.scene.robots[0]
        self._apply_robot_eval_settings()
        self.task_relevant_obj = self.env.task.object_scopes[0]
        self.object_state_key = self.env.task.low_dim_obs_keys
        self.metrics = self.load_metrics()
        self.controller = sys.modules[__name__].StarterSemanticActionPrimitives(
            self.env, self.robot, enable_head_tracking=False)
        self.torso_idx_map = {"torso_joint1": 6, "torso_joint2": 7, "torso_joint3": 8,
                              "torso_joint4": 9}
        self.obs_buffer = {"robot": {"ego": [], "left_wrist": [], "right_wrist": []},
                           "external": []}
        self.save_video = save_video
        self._frame_buffer = []
        self._record_frames = False
        self.step_num = 0

    def _apply_robot_eval_settings(self) -> None:
        og.sim.stop()
        self.robot.base_footprint_link.mass = EVAL_BASE_LINK_MASS
        og.sim.play()
        # The head field of view is set in the config (head_camera_config), not here as the
        # evaluator does: with CaP-X's camera a runtime aperture change under a BehaviorTask
        # segfaults Kit 107's SyntheticData._post_process_graph_tick at the next render.
        head = [s for name, s in self.robot.sensors.items() if name.endswith(HEAD_CAMERA)]
        if len(head) != 1:
            raise ValueError(f"expected one head camera *{HEAD_CAMERA}, got {sorted(self.robot.sensors)}")
        if abs(float(head[0].horizontal_aperture) - self.amp_head_aperture) > 1e-4:
            raise ValueError(f"head camera aperture {head[0].horizontal_aperture}, expected "
                             f"{self.amp_head_aperture}")

    def load_metrics(self) -> list:
        return [AgentMetric(self.human_stats), TaskMetric(self.human_stats)]

    def load_task_instance(self, instance_id: int, test_hidden: bool = False) -> None:
        """evaluator._load_instance_state + _settle_and_finalize for one env."""
        if test_hidden:
            raise ValueError("hidden test instances are not public")
        self.env.reset()
        self.robot.reset()
        task = self.env.task
        scene_model = task.scene_name
        tro = task.get_cached_activity_scene_filename(
            scene_model=scene_model, activity_name=task.activity_name,
            activity_definition_id=task.activity_definition_id, activity_instance_id=instance_id)
        path = get_task_instance_path(
            scene_model, f"{scene_model}_task_{task.activity_name}_instances/{tro}-tro_state",
            mode=MODE)
        if path is None:
            raise FileNotFoundError(f"no 2026 {MODE} instance {instance_id} of "
                                    f"{task.activity_name} in {scene_model}")
        with open(path) as f:
            state = recursively_convert_to_torch(json.load(f))
        scope = task.object_scopes[0]
        for key, value in state.items():
            if key == "robot_poses":
                poses = get_presampled_robot_poses(value, robot_model=self.robot.model)
                self.robot.set_position_orientation(poses[0]["position"], poses[0]["orientation"],
                                                    frame="scene")
                self.env.scene.write_task_metadata(key=key, data=value)
            else:
                scope[key].load_state(value, serialized=False)
        og.sim.update_handles()
        from omnigibson.utils.bddl_utils import is_system_bddl_inst

        for _ in range(SETTLE_STEPS):
            og.sim.step_physics()
            for inst, entity in scope.items():
                if not is_system_bddl_inst(inst) and entity is not None:
                    entity.keep_still()
        self.env.scene.update_initial_file()
        self.env.reset()
        self.amp_instance_file = path

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None,
              *args, **kwargs):
        self._step_count = 0
        self._sim_step_count = 0
        self.obs_buffer = {"robot": {"ego": [], "left_wrist": [], "right_wrist": []},
                           "external": []}
        if options is not None and "trial" in options:
            self.load_task_instance(int(options["trial"]))
        elif seed is not None:
            self.load_task_instance(int(seed))
        else:
            raise ValueError("a 2026 challenge reset needs the public test instance id")
        obs = self.get_observation()
        for metric in self.metrics:
            metric.reset(self.env)
        self.step_num = 0
        return obs, {"task_prompt": f"Complete the task: {self.task_name}"}

    def step(self, action: Any):
        self._step_count += 1
        # v3.9 returns per-env lists and (num_envs,) tensors; this env has one
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs, info = obs[0], info[0]
        reward, terminated, truncated = (float(reward[0]), bool(terminated[0]),
                                         bool(truncated[0]))
        self.cur_observation = obs
        self._record_frame()
        for metric in self.metrics:
            metric.step(self.env)
        return obs, reward, terminated, truncated, info

    def get_observation(self) -> dict[str, Any]:
        obs, _ = self.env.get_obs()  # one dict per env (v3.9 is vectorized)
        return obs[0]

    def task_completed(self) -> bool:
        """The task's success as of the last step (task.success[0]); steps no physics."""
        return bool(self.env.task.success[0])

    def compute_reward(self) -> float:
        """1 on success, else TaskMetric's Q (aggregate), as the evaluator scores an episode."""
        if self.task_completed():
            return 1.0
        task_metric = [m for m in self.metrics if isinstance(m, TaskMetric)][0]
        result = task_metric.aggregate(self.env)
        if "q_score" not in result:
            task_metric.step(self.env)
            result = task_metric.aggregate(self.env)
        return float(result["q_score"]["final"])


def world_frame_action(robot, q):
    """v3.9's q_to_action takes the base in the root frame itself (robot.py q_to_action), which
    3.7 needed holonomic_base_command_in_world_frame for."""
    return robot.q_to_action(torch.as_tensor(q, dtype=torch.float32))
