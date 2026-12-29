"""Peg insertion in HydroShear (Isaac Gym), stepped as synchronous batches of episodes.

* The policy runs at 20 Hz; each action is held for 3 steps of HydroShear's 60 Hz impedance controller.
* All environments are reset together. An environment that has finished is held still until the others are done.
* Success = peg/hole keypoint error below HydroShear's threshold (4.5 mm) for 6 consecutive simulator steps (0.1 s).
"""
import isaacgym  # noqa: F401  (must be imported before torch)
import atexit
import glob
import os
import random
import shutil
import tempfile

import numpy as np
import torch
from hydra import initialize_config_dir
from isaacgym import gymapi
from omegaconf import OmegaConf

import rl
from rl.tasks import isaacgym_task_map
from rl.utils.reformat import omegaconf_to_dict

from .geometry import quat_rotate

HYDROSHEAR_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(rl.__file__)))
CKPT_DIR = os.path.abspath(os.environ.get('HYDROSHEAR_CKPT', 'checkpoints/quickstart_ckpt'))
CACHE_DIR = os.path.expanduser(os.environ.get('OMNITACTUNE_CACHE', '~/.cache/omnitactune_sim'))
CAMERAS = ('wrist', 'front')
CONTROL_STEPS = 3             # simulator steps per policy step
HOLD_STEPS = 6                # simulator steps below the threshold that count as success
MAX_STEPS = 200               # policy steps per episode (10 s)


def enter_private_workdir():
    """HydroShear writes its mesh caches into the working directory, which breaks parallel runs. Give every process its
    own directory and keep the (slow to compute) signed distance fields in CACHE_DIR."""
    work = tempfile.mkdtemp(prefix='omnitactune_')
    atexit.register(shutil.rmtree, work, ignore_errors=True)
    for f in glob.glob(f'{CACHE_DIR}/*_cached_sdf.pkl'):
        shutil.copy(f, work)
    os.chdir(work)
    return work


def save_sdf_cache(work):
    os.makedirs(CACHE_DIR, exist_ok=True)
    for f in glob.glob(f'{work}/*_cached_sdf.pkl'):
        dst = os.path.join(CACHE_DIR, os.path.basename(f))
        if not os.path.exists(dst):
            tmp = f'{dst}.{os.getpid()}'
            shutil.copy(f, tmp)
            os.replace(tmp, dst)


def wrist_pose(px, pz, tz):
    """Camera at (px, 0, pz) in the hand frame, looking at (0, 0, tz)."""
    d = np.array([-px, 0, tz - pz]) / np.hypot(px, tz - pz)
    w = float(np.sqrt((1 + d[0]) / 2))
    return [[float(px), 0., float(pz)], [w, 0., float(d[2] / (2 * w)), 0.]]


def look_at(eye, target):
    d = np.array(target) - np.array(eye)
    q = gymapi.Quat.from_euler_zyx(0, float(np.arctan2(-d[2], np.hypot(d[0], d[1]))), float(np.arctan2(d[1], d[0])))
    return [[float(v) for v in eye], [q.x, q.y, q.z, q.w]]


def build_config(num_envs, cameras, tactile, image_size):
    """HydroShear's released teacher config, with the student's tactile sensor and our two cameras."""
    cfg = OmegaConf.load(f'{CKPT_DIR}/peg_insertion_teacher/config.yaml')
    student = OmegaConf.load(f'{CKPT_DIR}/peg_insertion_student_hydroshear/config.yaml')
    OmegaConf.set_struct(cfg, False)
    cfg.task.env.numEnvs = cfg.train.ppo.num_actors = num_envs
    cfg.headless, cfg.force_render = True, False
    cfg.task.sim.physx.max_gpu_contact_pairs = 1048576 if num_envs > 64 else 262144
    cfg.task.sim.physx.default_buffer_size_multiplier = 32.0 if num_envs > 64 else 8.0
    cfg.task.rl.max_episode_length = 10 ** 9                          # episodes are ended by InsertionEnv
    cfg.task.sensor = student.task.sensor
    e = cfg.task.env
    e.num_shear_rows, e.num_shear_cols = 7, 9
    e.use_gelsight = True
    e.use_shear_force = e.use_tactile_field_obs = e.use_hydrosoft_model = tactile
    if tactile:
        e.obsDims.tactile_force_field_left = e.obsDims.tactile_force_field_right = [9, 7, 2]
    e.use_camera = e.enableCameraSensors = cameras
    e.use_camera_obs = False                                          # images are rendered on request only
    if cameras:
        cams = [c for c in e.camera_configs if c.name in CAMERAS]
        for c in cams:
            c.image_size, c.image_type, c.near_plane = [image_size, image_size], 'rgb', 0.01
            if c.name == 'wrist':
                c.camera_pose, c.horizontal_fov = wrist_pose(.16, .08, .17), 50.0
            else:
                c.camera_pose, c.horizontal_fov = look_at((.9, .3, .35), (.5, 0, .06)), 42.0
        e.camera_configs = cams
    return cfg


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class InsertionEnv:
    """`seed` fixes what HydroShear randomises per robot when the simulator is created (joint damping and friction)."""
    CAMERAS = CAMERAS

    def __init__(self, num_envs, cameras=True, tactile=True, max_steps=MAX_STEPS, image_size=256, seed=0):
        self.n, self.max_steps, self.tactile = num_envs, max_steps, tactile
        self.device = torch.device('cuda:0')
        self.cfg = self.make_config(num_envs, cameras, tactile, image_size)
        set_seed(seed)
        work = enter_private_workdir()
        with initialize_config_dir(config_dir=f'{HYDROSHEAR_ROOT}/configs', version_base='1.1'):
            self.env = isaacgym_task_map[self.cfg.task_name](
                cfg=omegaconf_to_dict(self.cfg.task), rl_device='cuda:0', sim_device='cuda:0', graphics_device_id=0,
                headless=True, virtual_screen_capture=False, force_render=False)
        save_sdf_cache(work)
        if cameras:                                                   # the default lights saturate the table and the hole
            V, light = gymapi.Vec3, self.env.gym.set_light_parameters
            light(self.env.sim, 0, V(.5, .5, .5), V(.35, .35, .35), V(1, .6, 2))
            for i in (1, 2, 3):
                light(self.env.sim, i, V(0, 0, 0), V(0, 0, 0), V(0, 0, 1))
        self.success_threshold = float(self.cfg.task.rl.close_error_thresh)
        self.peg_length = self.env.plug_lengths.view(-1)[0].item()
        self.hole_depth = self.env.socket_heights.view(-1)[0].item()
        self.projection = None

    def make_config(self, num_envs, cameras, tactile, image_size):
        """Other tasks change the scene here."""
        return build_config(num_envs, cameras, tactile, image_size)

    # ---- episodes --------------------------------------------------------
    def reset(self, seed=None):
        """Start new episodes. With a seed the start poses are reproducible and the global random state is untouched."""
        if seed is not None:
            state = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()
            set_seed(seed)
        e = self.env
        e.reset_idx(torch.arange(self.n, device=self.device))
        e.refresh_all_tensors()
        e.compute_observations()
        e.reset_buf[:] = 0
        if seed is not None:
            random.setstate(state[0])
            np.random.set_state(state[1])
            torch.set_rng_state(state[2])
            torch.cuda.set_rng_state(state[3])
        self.t = 0
        self.near_count = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.done = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.success = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.length = torch.full((self.n,), self.max_steps, dtype=torch.long, device=self.device)      # steps until success or time-out
        self.max_force = torch.zeros(self.n, device=self.device)
        if self.tactile:
            self.markers0 = self._markers().clone()

    def _sim_step(self, action):
        self.env.step(torch.where(self.done[:, None], torch.zeros_like(action), action))
        self.env.reset_buf[:] = 0
        near = self.keypoint_error() < self.success_threshold
        self.near_count = torch.where(near, self.near_count + 1, torch.zeros_like(self.near_count))
        force = self.env.obs_dict['plug_socket_force'].norm(dim=-1)
        self.max_force = torch.where(self.done, self.max_force, torch.maximum(self.max_force, force))
        self._reached |= (self.near_count >= HOLD_STEPS) & ~self.done

    def _end_step(self):
        self.t += 1
        self.success |= self._reached
        self.length[self._reached] = self.t
        self.done |= self._reached
        if self.t >= self.max_steps:
            self.done[:] = True

    def step(self, action):
        """action: (n, 6) in [-1, 1]; +-1 moves the hand target by 1 cm / 0.05 rad from the current hand pose."""
        self._reached = torch.zeros_like(self.done)
        for _ in range(CONTROL_STEPS):
            self._sim_step(action.clamp(-1, 1))
        self._end_step()

    def step_teacher(self, teacher, noise):
        """The teacher closes the loop at 60 Hz (its training rate). Returns its mean action without the noise."""
        self._reached = torch.zeros_like(self.done)
        total = 0
        for _ in range(CONTROL_STEPS):
            a = teacher.act()
            total = total + a
            self._sim_step((a + noise).clamp(-1, 1))
        self._end_step()
        return total / CONTROL_STEPS

    # ---- state -----------------------------------------------------------
    @property
    def peg_pos(self): return self.env.plug_pos                       # peg tip
    @property
    def peg_quat(self): return self.env.plug_quat
    @property
    def hole_pos(self): return self.env.socket_pos                    # bottom of the hole

    def keypoint_error(self):
        return (self.env.keypoints_socket - self.env.keypoints_plug).norm(dim=-1).mean(-1)

    def proprio(self):
        """Hand position (3), hand rotation as two matrix columns (6), finger joints (2)."""
        q = self.env.fingertip_midpoint_quat
        x, y = torch.zeros(2, self.n, 3, device=self.device)
        x[:, 0], y[:, 1] = 1, 1
        return torch.cat([self.env.fingertip_midpoint_pos, quat_rotate(q, x), quat_rotate(q, y), self.env.gripper_dof_pos], -1).clone()

    def _markers(self):
        o = self.env.obs_dict
        return torch.stack([o['tactile_force_field_left'], o['tactile_force_field_right']], 1)

    def markers(self):
        """Marker displacement since the start of the episode, (n, 2 fingers, 9, 7, 2) in pixels."""
        return self._markers() - self.markers0

    def images(self):
        """{'wrist', 'front'}: uint8 (n, 3, H, W)."""
        im = self.env.get_camera_image_tensors_dict()
        self.env.gym.end_access_image_tensors(self.env.sim)
        return {c: im[c].permute(0, 3, 1, 2) for c in self.CAMERAS}

    def project(self, points):
        """World points (n, P, 3) -> (u, v, depth) in the front camera; u, v in [-1, 1], depth in metres."""
        if self.projection is None:
            handles = [{'front': h['front']} for h in self.env.camera_handles_list]
            P, V = self.env.get_camera_parameters(handles, self.device)
            origins = [self.env.gym.get_env_origin(ptr) for ptr in self.env.env_ptrs]
            self.projection = P['front'], V['front'], torch.tensor([[o.x, o.y, o.z] for o in origins], device=self.device)
        P, V, origin = self.projection
        world = points + origin[:, None]
        cam = torch.cat([world, torch.ones_like(world[..., :1])], -1) @ V              # Isaac Gym uses row vectors
        clip = cam @ P
        uv = clip[..., :2] / clip[..., 3:].abs().clamp(min=1e-6)
        return torch.stack([uv[..., 0], -uv[..., 1], -cam[..., 2]], -1)


class Teacher:
    """HydroShear's released state-based teacher (recurrent PPO), used to collect the demonstrations."""
    CKPT = f'{CKPT_DIR}/peg_insertion_teacher/nn/best_sr_0.97.pth'

    def __init__(self, env):
        from rl.algo.ppo.ppo import PPO
        self.env = env
        self.agent = PPO(env=env.env, cfg=env.cfg, output_dir=os.path.abspath('ppo_out'))
        self.agent.load_model(self.CKPT, load_optimizer=False)
        self.agent.set_eval()
        self.actor_keys = list(self.agent.actor_network_config.input_shape)
        self.critic_keys = list(self.agent.critic_network_config.input_shape)

    def reset(self):
        for group in self.agent.rnn_states:
            for s in group:
                s.zero_()

    @torch.no_grad()
    def act(self):
        a, o = self.agent, self.env.env.obs_dict
        mu, _, _, a.rnn_states = a.model.act_inference({
            'obs': a.running_mean_std_obs({k: o[k].clone() for k in self.actor_keys}),
            'states': a.running_mean_std_states({k: o[k].clone() for k in self.critic_keys}),
            'rnn_states': a.rnn_states})
        return mu.clamp(-1, 1)
