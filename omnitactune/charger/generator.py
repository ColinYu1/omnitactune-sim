"""Im2Flow2Act's released flow generator with LoRA layers for our task. Runs in the Im2Flow2Act environment.

IM2FLOW2ACT_ROOT  checkout of https://github.com/real-stanford/im2Flow2Act with its pretrained weights
IM2FLOW2ACT_CKPT  released generator, default <root>/im2flow2act/checkpoints/flow_generation
"""
import os
import sys

ROOT = os.path.abspath(os.environ.get('IM2FLOW2ACT_ROOT', 'im2Flow2Act'))
WEIGHTS = f'{ROOT}/im2flow2act'
CKPT = os.environ.get('IM2FLOW2ACT_CKPT', f'{WEIGHTS}/checkpoints/flow_generation')
os.environ['DEV_PATH'] = ROOT
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionConfig, CLIPVisionModel  # noqa: E402

# the weights of the image encoder are inside the released checkpoint, so it does not have to be downloaded first
CLIPVisionModel.from_pretrained = classmethod(lambda c, *a, **k: c(CLIPVisionConfig(
    hidden_size=1024, intermediate_size=4096, num_hidden_layers=24, num_attention_heads=16, patch_size=14, image_size=224,
    projection_dim=768, hidden_act='quick_gelu')))

from diffusers import AutoencoderKL, DDIMScheduler  # noqa: E402
from im2flow2act.flow_generation.AnimateFlow import AnimateFlow  # noqa: E402
from im2flow2act.flow_generation.animatediff.models.unet import UNet3DConditionModel  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

from .demos import TEXT, T  # noqa: E402

LATENT_SCALE = .18215


def share_context(unet):
    """The conditioning is the same for all T frames: attend once with the queries of all frames instead of T times. Same result, faster."""
    for name, m in unet.named_modules():
        if name.endswith('attn2') and 'motion_modules' not in name:
            def forward(h, encoder_hidden_states=None, attention_mask=None, original=m.forward, **k):
                b, q, c = h.shape
                return original(h.reshape(b // T, T * q, c), encoder_hidden_states=encoder_hidden_states[::T], attention_mask=attention_mask, **k).reshape(b, q, -1)
            m.forward = forward


class FlowGenerator:
    def __init__(self, lora=None, rank=16, device='cuda'):
        self.device, sd = device, f'{WEIGHTS}/pretrain_weights/StableDiffusion1.5'
        cfg = OmegaConf.load(f'{CKPT}/.hydra/config.yaml')
        self.scheduler = DDIMScheduler(**cfg.noise_scheduler_kwargs)
        self.vae = AutoencoderKL.from_pretrained(f'{WEIGHTS}/checkpoints/decoder/checkpoints/epoch_900').to(device).eval().requires_grad_(False)
        tokens = CLIPTokenizer.from_pretrained(sd, subfolder='tokenizer')([TEXT, ''], padding='max_length', max_length=77, truncation=True, return_tensors='pt')
        with torch.no_grad():
            self.text = CLIPTextModel.from_pretrained(sd, subfolder='text_encoder').to(device)(tokens.input_ids.to(device))[0]        # task, empty
        unet = UNet3DConditionModel.from_pretrained_2d(sd, subfolder='unet', unet_additional_kwargs=cfg.unet_additional_kwargs)
        self.model = AnimateFlow(unet=unet, **cfg.animateflow_kwargs)
        self.model.load_state_dict(torch.load(f'{CKPT}/checkpoints/epoch_1800/epoch_1800.ckpt', map_location='cpu'))
        self.model.requires_grad_(False)
        unet.enable_xformers_memory_efficient_attention()
        share_context(unet)
        self.model.unet = get_peft_model(self.model.unet, LoraConfig(
            r=rank, lora_alpha=2 * rank, init_lora_weights='gaussian', target_modules=r'.*?(to_k|to_q|to_v|to_out\.0)'))
        self.model.global_projection_head.requires_grad_(True)
        self.model.local_projection_head.requires_grad_(True)
        self.model.to(device)
        if lora:
            self.model.load_state_dict(torch.load(lora, map_location=device), strict=False)

    def trained_state(self):
        return {k: v for k, v in self.model.state_dict().items() if 'lora_' in k or 'projection_head' in k}

    def condition(self, images, points):
        """uint8 images (B, H, W, 3), first points (B, 1024, 2) in [0, 1] -> normalised images, pixel coordinates."""
        x = torch.tensor(np.stack([cv2.resize(i, (224, 224)) for i in images]), device=self.device).permute(0, 3, 1, 2).float() / 255
        mean, std = x.new_tensor([.48145466, .4578275, .40821073]), x.new_tensor([.26862954, .26130258, .27577711])
        return (x - mean[:, None, None]) / std[:, None, None], (torch.as_tensor(points, device=self.device) * 224).long().clamp(0, 223)

    @torch.no_grad()
    def encode(self, tracks):
        """Tracks (B, 32, 1024, 2) -> mean and std of the latents."""
        x = torch.as_tensor(tracks, device=self.device).float()
        b = len(x)
        x = torch.cat([x, torch.ones_like(x[..., :1])], -1).permute(0, 1, 3, 2).reshape(b * T, 3, 32, 32) * 2 - 1
        d = self.vae.encode(x).latent_dist
        return tuple(v.view(b, T, 4, 4, 4).permute(0, 2, 1, 3, 4) * LATENT_SCALE for v in (d.mean, d.std))

    @torch.no_grad()
    def decode(self, z):
        b = len(z)
        x = self.vae.decode((z / LATENT_SCALE).permute(0, 2, 1, 3, 4).reshape(b * T, 4, 4, 4)).sample
        return (x / 2 + .5).clamp(0, 1)[:, :2].reshape(b, T, 2, 1024).permute(0, 1, 3, 2)

    @torch.no_grad()
    def sample(self, images, points, steps=25, guidance=1.5, seed=0):
        """-> tracks (B, 32, 1024, 2) in [0, 1]"""
        self.model.eval()
        x, p = self.condition(images, points)
        b = len(x)
        z = torch.randn(b, 4, T, 4, 4, device=self.device, generator=torch.Generator(self.device).manual_seed(seed))
        text = torch.cat([self.text[1:].expand(b, -1, -1), self.text[:1].expand(b, -1, -1)])
        self.scheduler.set_timesteps(steps, device=self.device)
        for t in self.scheduler.timesteps:
            with torch.autocast('cuda'):
                empty, task = self.model(torch.cat([z, z]), t, text, torch.cat([x, x]), torch.cat([p, p])).float().chunk(2)
            z = self.scheduler.step(empty + guidance * (task - empty), t, z).prev_sample
        self.scheduler.set_timesteps(1000)
        return self.decode(z).cpu().numpy()
