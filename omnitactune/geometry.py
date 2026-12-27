"""Rotation helpers. Quaternions are (x, y, z, w), as in Isaac Gym."""
import torch


def quat_rotate(q, v):
    xyz, w = q[..., :3], q[..., 3:]
    return v * (2 * w ** 2 - 1) + 2 * w * torch.cross(xyz, v, dim=-1) + 2 * xyz * (xyz * v).sum(-1, keepdim=True)


def quat_mul(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return torch.cat([aw * bv + bw * av + torch.cross(av, bv, dim=-1), aw * bw - (av * bv).sum(-1, keepdim=True)], -1)


def quat_from_angle_axis(angle, axis):
    half = angle[..., None] / 2
    return torch.cat([axis * half.sin(), half.cos()], -1)


def transform_points(quat, pos, points):
    """Points (P, 3) in the body frame -> (B, P, 3) in the world, for poses quat (B, 4), pos (B, 3)."""
    q = quat[:, None].expand(-1, len(points), -1)
    return quat_rotate(q, points[None].expand(len(quat), -1, -1)) + pos[:, None]


def rot6d_to_matrix(r):
    """First two columns of a rotation matrix (..., 6) -> (..., 3, 3)."""
    return torch.stack([r[..., :3], r[..., 3:], torch.cross(r[..., :3], r[..., 3:], dim=-1)], -1)


def matrix_to_rotvec(R):
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    s = v.norm(dim=-1, keepdim=True)
    trace = R.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.atan2(s[..., 0], (trace - 1) / 2)[..., None]
    return v * torch.where(s > 1e-6, angle / s.clamp(min=1e-6), torch.ones_like(s))


def rotvec_to_matrix(v):
    angle = v.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    x, y, z = (v / angle).unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).unflatten(-1, (3, 3))
    angle = angle[..., None]
    return torch.eye(3, device=v.device) + angle.sin() * K + (1 - angle.cos()) * (K @ K)
