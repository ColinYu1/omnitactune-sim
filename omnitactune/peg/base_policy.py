"""Frozen base policy: a two-camera diffusion policy.

ResNet-18 features of both views + proprioception condition a 1D U-Net that denoises a chunk of 16 hand targets.
The network works with targets relative to the hand pose at the start of the chunk. Outside the network a target is
absolute (position / 1 cm, rotation vector from a reference rotation / 0.05 rad); `to_action` turns it into the
environment's delta action from wherever the hand is now, so tracking errors do not accumulate within a chunk.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from ..geometry import matrix_to_rotvec, rot6d_to_matrix, rotvec_to_matrix

PROPRIO_DIM, ACTION_DIM, HORIZON = 11, 6, 16
CAMERAS = ('wrist', 'front')
ACTION_SCALE = (.01, .01, .01, .05, .05, .05)                         # metres, radians
IMAGE_SIZE, CROP_SIZE = 224, 184


class SpatialSoftmax(nn.Module):
    def __init__(self, channels, points=32):
        super().__init__()
        self.conv = nn.Conv2d(channels, points, 1)

    def forward(self, x):
        x = self.conv(x)
        h, w = x.shape[-2:]
        p = x.flatten(2).softmax(-1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing='ij')
        return torch.cat([(p * xs.flatten()).sum(-1), (p * ys.flatten()).sum(-1)], -1)


class ImageEncoder(nn.Module):
    """ImageNet ResNet-18 up to layer3 (batch-norm statistics stay frozen) + spatial softmax -> 64 numbers."""

    def __init__(self, pretrained):
        super().__init__()
        r = torchvision.models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.net = nn.Sequential(*list(r.children())[:-3])
        self.pool = SpatialSoftmax(256)
        self.register_buffer('mean', torch.tensor([.485, .456, .406])[:, None, None])
        self.register_buffer('std', torch.tensor([.229, .224, .225])[:, None, None])

    def train(self, mode=True):
        super().train(mode)
        for m in self.net.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):                                             # (B, 3, H, W) in 0..255
        return self.pool(self.net((x.float() / 255 - self.mean) / self.std))


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        f = torch.exp(torch.arange(self.dim // 2, device=t.device) * -(math.log(10000) / (self.dim // 2 - 1)))
        x = t[:, None].float() * f
        return torch.cat([x.sin(), x.cos()], -1)


def conv_block(i, o):
    return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.GroupNorm(8, o), nn.Mish())


class ResBlock(nn.Module):
    def __init__(self, i, o, cond):
        super().__init__()
        self.conv1, self.conv2 = conv_block(i, o), conv_block(o, o)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond, o * 2))
        self.skip = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x, c):
        scale, bias = self.film(c)[..., None].chunk(2, 1)
        return self.conv2(self.conv1(x) * (1 + scale) + bias) + self.skip(x)


class UNet(nn.Module):
    def __init__(self, cond, dims=(128, 256, 512), time_dim=128):
        super().__init__()
        self.time = nn.Sequential(TimeEmbedding(time_dim), nn.Linear(time_dim, time_dim * 4), nn.Mish(), nn.Linear(time_dim * 4, time_dim))
        c, sizes = cond + time_dim, (ACTION_DIM, *dims)
        pairs = list(zip(sizes[:-1], sizes[1:]))
        self.down = nn.ModuleList([
            nn.ModuleList([ResBlock(i, o, c), ResBlock(o, o, c), nn.Conv1d(o, o, 3, 2, 1) if k < len(pairs) - 1 else nn.Identity()])
            for k, (i, o) in enumerate(pairs)])
        self.mid = nn.ModuleList([ResBlock(dims[-1], dims[-1], c), ResBlock(dims[-1], dims[-1], c)])
        self.up = nn.ModuleList([
            nn.ModuleList([ResBlock(o * 2, i, c), ResBlock(i, i, c), nn.ConvTranspose1d(i, i, 4, 2, 1)]) for i, o in reversed(pairs[1:])])
        self.out = nn.Sequential(conv_block(dims[0], dims[0]), nn.Conv1d(dims[0], ACTION_DIM, 1))

    def forward(self, x, t, cond):                                    # x (B, HORIZON, ACTION_DIM)
        x, c, skips = x.transpose(1, 2), torch.cat([self.time(t), cond], -1), []
        for a, b, down in self.down:
            x = b(a(x, c), c)
            skips.append(x)
            x = down(x)
        for m in self.mid:
            x = m(x, c)
        for a, b, up in self.up:
            x = up(b(a(torch.cat([x, skips.pop()], 1), c), c))
        return self.out(x).transpose(1, 2)


class DiffusionPolicy(nn.Module):
    def __init__(self, pretrained=True, inference_steps=10, proprio_noise=.1):
        super().__init__()
        self.inference_steps, self.proprio_noise = inference_steps, proprio_noise
        self.encoders = nn.ModuleDict({k: ImageEncoder(pretrained) for k in CAMERAS})
        self.unet = UNet(len(CAMERAS) * 64 + PROPRIO_DIM)
        self.scheduler = DDIMScheduler(100, beta_schedule='squaredcos_cap_v2', clip_sample=True, prediction_type='epsilon')
        self.register_buffer('proprio_mean', torch.zeros(PROPRIO_DIM))
        self.register_buffer('proprio_std', torch.ones(PROPRIO_DIM))
        self.register_buffer('target_range', torch.ones(ACTION_DIM))  # largest relative target in the demos
        self.register_buffer('ref_rot', torch.eye(3))                 # reference rotation of the absolute targets
        self.register_buffer('action_scale', torch.tensor(ACTION_SCALE))

    # ---- targets ---------------------------------------------------------
    def relative_targets(self, proprio_seq, action, proprio0):
        """Demonstrated delta actions (B, H, 6), taken at proprio_seq, as targets relative to the hand pose proprio0 (B, 11)."""
        pos = proprio_seq[..., :3] + action[..., :3] * self.action_scale[:3]
        rot = rotvec_to_matrix(action[..., 3:] * self.action_scale[3:]) @ rot6d_to_matrix(proprio_seq[..., 3:9])
        rot0 = rot6d_to_matrix(proprio0[:, None, 3:9])
        return torch.cat([pos - proprio0[:, None, :3], matrix_to_rotvec(rot @ rot0.transpose(-1, -2))], -1) / self.action_scale

    def _absolute(self, rel, proprio0):
        rot = rotvec_to_matrix(rel[..., 3:] * self.action_scale[3:]) @ rot6d_to_matrix(proprio0[..., 3:9])
        return torch.cat([rel[..., :3] * self.action_scale[:3] + proprio0[..., :3], matrix_to_rotvec(rot @ self.ref_rot.T)], -1) / self.action_scale

    def to_action(self, target, proprio):
        """Absolute target -> delta action from the current hand pose (not clipped)."""
        rot = rotvec_to_matrix(target[..., 3:] * self.action_scale[3:]) @ self.ref_rot
        rot_err = matrix_to_rotvec(rot @ rot6d_to_matrix(proprio[..., 3:9]).transpose(-1, -2))
        return torch.cat([target[..., :3] * self.action_scale[:3] - proprio[..., :3], rot_err], -1) / self.action_scale

    # ---- network ---------------------------------------------------------
    def _prepare(self, x, augment):                                   # uint8 (B, 3, h, w) -> cropped
        b, margin = len(x), IMAGE_SIZE - CROP_SIZE
        if x.shape[-1] != IMAGE_SIZE:
            x = F.interpolate(x.float(), size=IMAGE_SIZE, mode='area')
        if not augment:
            m = margin // 2
            return x[..., m:m + CROP_SIZE, m:m + CROP_SIZE]
        top, left = torch.randint(0, margin + 1, (2, b), device=x.device)
        r = torch.arange(CROP_SIZE, device=x.device)
        rows, cols = top[:, None] + r, left[:, None] + r
        x = x[torch.arange(b, device=x.device)[:, None, None], :, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2).float()
        rand = lambda c, s: (torch.rand(b, c, 1, 1, device=x.device) - .5) * s
        x = x * (1 + rand(1, .4)) + rand(1, 30)                       # brightness
        x = x * (1 + rand(3, .3)) + torch.randn_like(x) * 4           # colour, noise
        return x.clamp(0, 255)

    def _condition(self, images, proprio, augment=False):
        p = (proprio - self.proprio_mean) / self.proprio_std
        if augment:
            p = p + torch.randn_like(p) * self.proprio_noise
        return torch.cat([self.encoders[k](self._prepare(images[k], augment)) for k in CAMERAS] + [p], -1)

    def loss(self, images, proprio, targets):
        """targets: relative targets divided by target_range, (B, HORIZON, 6)."""
        cond, noise = self._condition(images, proprio, True), torch.randn_like(targets)
        t = torch.randint(0, self.scheduler.config.num_train_timesteps, (len(targets),), device=targets.device)
        return F.mse_loss(self.unet(self.scheduler.add_noise(targets, noise, t), t, cond), noise)

    @torch.no_grad()
    def sample(self, images, proprio, k=1, generator=None):
        """-> k candidate chunks of absolute targets, (B, k, HORIZON, 6). The images are encoded once."""
        b = len(proprio)
        cond = self._condition(images, proprio).repeat_interleave(k, 0)
        x = torch.randn(b * k, HORIZON, ACTION_DIM, device=cond.device, generator=generator)
        self.scheduler.set_timesteps(self.inference_steps)
        for t in self.scheduler.timesteps:
            x = self.scheduler.step(self.unet(x, t.expand(b * k).to(cond.device), cond), t, x).prev_sample
        x = x.clamp(-1, 1).view(b, k, HORIZON, ACTION_DIM) * self.target_range
        return self._absolute(x, proprio[:, None, None].expand(-1, k, HORIZON, -1))


def load_base(path, device='cuda'):
    m = DiffusionPolicy(pretrained=False).to(device)
    m.load_state_dict(torch.load(path, map_location=device)['model'])
    return m.eval().requires_grad_(False)
