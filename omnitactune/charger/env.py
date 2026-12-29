"""Charger insertion: a two-prong wall charger, held by the gripper, goes into the middle outlet of a fixed power strip.

* Actions are (x, y, z, yaw); roll and pitch of the hand are held upright.
* The front camera sees the charger during the whole episode. The wrist camera is only rendered for the pi0.5 base.
* Success = prong tip within 3 mm of its seated position (the prongs are 16 mm long).
* Safety stop: an episode fails when the mean marker displacement exceeds 4 px.
"""
import omnitactune.env as peg  # noqa: F401  (imports isaacgym before torch)
import torch

from ..geometry import quat_mul, quat_rotate

from .geometry import BODY, PRONG_GAP, PRONG_LENGTH  # noqa: F401

FRONT_CAMERA = dict(eye=(.90, .16, .30), target=(.50, 0., .075), fov=32.)
START, START_NOISE, START_YAW = (.5, 0., .135), (.05, .05, .05), .1745       # hand pose: +-5 cm, +-10 degrees
IN_HAND_NOISE = (.002, .0005)                                                # charger in the gripper [m]
SUCCESS_DISTANCE = .003                                                      # [m]
MAX_MARKER_MOTION = 4.                                                       # [px]
FACE_POINTS = 32                                                             # 32 x 32 tracked points


class ChargerEnv(peg.InsertionEnv):
    def __init__(self, num_envs, wrist_camera=False, depth=False, **kwargs):
        """depth: the front camera also returns a depth image (to check that the tracked points are visible)."""
        self.CAMERAS, self.depth = ('front', 'wrist') if wrist_camera else ('front',), depth
        super().__init__(num_envs, **kwargs)
        e = self.env
        for ptr in e.env_ptrs:                                               # HydroShear only sets the friction of the first shape
            for handle, rest in ((e.actor_handles['plug'], .3), (e.actor_handles['socket'], .3)):
                shapes = e.gym.get_actor_rigid_shape_properties(ptr, handle)
                for i, shape in enumerate(shapes):
                    shape.friction = 1. if handle == e.actor_handles['plug'] and i == 0 else rest       # body in the gripper : prongs, strip
                e.gym.set_actor_rigid_shape_properties(ptr, handle, shapes)

    def make_config(self, num_envs, cameras, tactile, image_size):
        cfg = super().make_config(num_envs, cameras, tactile, image_size)
        e, r = cfg.task.env, cfg.task.randomize
        e.asset_info_filename, e.desired_subassemblies = 'charger_asset_info.yaml', ['charger_strip']
        e.peg_in_hand_buffer = .0256 / (1.1 * PRONG_LENGTH)                  # prong tip 30 mm below the fingers = grasped at the middle of the body
        r.plug_pos_z_in_gripper_noise_multiplier = .2
        r.plug_pos_in_gripper_noise_xy, r.plug_noise_rot_in_gripper = list(IN_HAND_NOISE), [0., 0., 0.]
        r.fingertip_midpoint_pos_initial, r.fingertip_midpoint_pos_noise = list(START), list(START_NOISE)
        r.fingertip_midpoint_rot_noise = [0., 0., START_YAW]
        r.socket_pos_xyz_initial, r.socket_pos_xyz_noise = [.5, 0., .014], [0., 0., 0.]
        cfg.task.rl.close_error_thresh = SUCCESS_DISTANCE
        if cameras:
            cams = {c.name: c for c in e.camera_configs}
            cams['front'].camera_pose = peg.look_at(FRONT_CAMERA['eye'], FRONT_CAMERA['target'])
            cams['front'].horizontal_fov = FRONT_CAMERA['fov']
            if self.depth:
                cams['front'].image_type = 'all'
            e.camera_configs = [cams[c] for c in self.CAMERAS]
        return cfg

    # ---- episodes --------------------------------------------------------
    def reset(self, seed=None):
        super().reset(seed)
        self.unsafe = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.camera_side = torch.sign(self._x_axis(self.peg_quat)[:, 0])     # which face of the charger looks at the camera

    def _sim_step(self, action):
        super()._sim_step(self._upright(action))

    def _upright(self, action):
        """(x, y, z, yaw) -> HydroShear's 6D action, with a correction of roll and pitch towards upright."""
        q = self.env.fingertip_midpoint_quat
        x = self._x_axis(q)
        half = torch.atan2(x[:, 1], x[:, 0]) / 2
        zero = torch.zeros_like(half)
        upright = torch.stack([half.cos(), half.sin(), zero, zero], -1)      # Rz(yaw) * Rx(pi)
        d = quat_mul(upright, q * q.new_tensor([-1, -1, -1, 1]))
        d = d * torch.where(d[:, 3:] < 0, -1., 1.)
        rot = 2 * d[:, :3] / .05
        return torch.cat([action[:, :3], rot[:, :2], action[:, 3:4]], -1).clamp(-1, 1)

    def _end_step(self):
        super()._end_step()
        if self.tactile:
            stop = (self.markers().norm(dim=-1).mean((1, 2, 3)) > MAX_MARKER_MOTION) & ~self.done
            self.unsafe |= stop
            self.length[stop] = self.t
            self.done |= stop

    # ---- simulator state: success, demonstrations and analysis; never an input of the policies -------------------------
    def keypoint_error(self):
        return self.tip_error().norm(dim=-1)

    def tip_error(self):
        return self.peg_pos - self.hole_pos

    def charger_yaw(self):
        """Charger relative to the strip, in +-90 degrees (it is symmetric)."""
        x = self._x_axis(self.peg_quat)
        return torch.atan(x[:, 1] / x[:, 0])

    def _x_axis(self, q):
        x = torch.zeros(self.n, 3, device=self.device)
        x[:, 0] = 1
        return quat_rotate(q, x)

    # ---- point tracks ----------------------------------------------------
    def track(self, margin=.002):
        """32 x 32 points on the charger face that looks at the camera, always the same material points, rows from top to
        bottom: (n, 1024, 3) with u, v in [0, 1] from the top left corner of the image, depth in metres. This stands in
        for a point tracker; CoTracker3 on our videos agrees with it to 0.35 px, which `tracking_error` puts back in."""
        m = FACE_POINTS
        g = torch.linspace(-1, 1, m, device=self.device)
        z, y = torch.meshgrid(-g, g, indexing='ij')
        p = torch.stack([torch.full_like(y, BODY[0] / 2), y * (BODY[1] / 2 - margin),
                         PRONG_LENGTH + BODY[2] / 2 + z * (BODY[2] / 2 - margin)], -1).view(1, -1, 3).repeat(self.n, 1, 1)
        p[..., :2] = p[..., :2] * self.camera_side[:, None, None]
        world = quat_rotate(self.peg_quat[:, None].expand(-1, m * m, -1), p) + self.peg_pos[:, None]
        uvd = self.project(world)
        return torch.cat([(uvd[..., :2] + 1) / 2, uvd[..., 2:]], -1)

    def visible(self, uvd, depth, tolerance=.004):
        """Is a point inside the image and the first surface along its ray? depth: (n, H, H)."""
        size = depth.shape[-1]
        ij = (uvd[..., :2] * size).long()
        inside = ((ij >= 0) & (ij < size)).all(-1)
        ij = ij.clamp(0, size - 1)
        seen = depth[torch.arange(self.n, device=self.device)[:, None], ij[..., 1], ij[..., 0]]
        return inside & ((seen - uvd[..., 2]).abs() < tolerance)
