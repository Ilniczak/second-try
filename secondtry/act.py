"""Runs the public ACT checkpoints without installing LeRobot. Inference only.

The layer names match LeRobot's, so the published weights load as they are.
"""

import math
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

CACHE = Path(os.environ.get("SECONDTRY_CACHE", "cache"))
HUB = "https://huggingface.co/lerobot/act_aloha_sim_{}_human/resolve/main/{}"
STATS = "policy_preprocessor_step_3_normalizer_processor.safetensors"


class FrozenNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        for name in ("weight", "bias", "running_mean", "running_var"):
            self.register_buffer(name, torch.zeros(width))

    def forward(self, x):
        scale = self.weight * (self.running_var + 1e-5).rsqrt()
        return x * scale[:, None, None] + (self.bias - self.running_mean * scale)[:, None, None]


class Block(nn.Module):
    def __init__(self, before, width, stride):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(before, width, 3, stride, 1, bias=False), FrozenNorm(width)
        self.conv2, self.bn2 = nn.Conv2d(width, width, 3, 1, 1, bias=False), FrozenNorm(width)
        if stride > 1:
            self.downsample = nn.Sequential(nn.Conv2d(before, width, 1, stride, bias=False), FrozenNorm(width))

    def forward(self, x):
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + (self.downsample(x) if hasattr(self, "downsample") else x))


class Eye(nn.Module):
    """ResNet-18 up to its last feature map."""

    def __init__(self):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False), FrozenNorm(64)
        for i, (before, width) in enumerate([(64, 64), (64, 128), (128, 256), (256, 512)], 1):
            setattr(self, f"layer{i}", nn.Sequential(Block(before, width, 1 + (i > 1)), Block(width, width, 1)))

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 3, 2, 1)
        return self.layer4(self.layer3(self.layer2(self.layer1(x))))


class EncoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(512, 8)
        self.linear1, self.linear2 = nn.Linear(512, 3200), nn.Linear(3200, 512)
        self.norm1, self.norm2 = nn.LayerNorm(512), nn.LayerNorm(512)

    def forward(self, x, where):
        x = self.norm1(x + self.self_attn(x + where, x + where, x, need_weights=False)[0])
        return self.norm2(x + self.linear2(F.relu(self.linear1(x))))


class DecoderLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn, self.multihead_attn = nn.MultiheadAttention(512, 8), nn.MultiheadAttention(512, 8)
        self.linear1, self.linear2 = nn.Linear(512, 3200), nn.Linear(3200, 512)
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(512), nn.LayerNorm(512), nn.LayerNorm(512)

    def forward(self, x, memory, when, where):
        x = self.norm1(x + self.self_attn(x + when, x + when, x, need_weights=False)[0])
        x = self.norm2(x + self.multihead_attn(x + when, memory + where, memory, need_weights=False)[0])
        return self.norm3(x + self.linear2(F.relu(self.linear1(x))))


def grid(height, width):
    """Sine position code of every cell in the feature map, (cells, 1, 512)."""
    y = (torch.arange(1, height + 1) / (height + 1e-6) * 2 * math.pi)[:, None].expand(height, width)
    x = (torch.arange(1, width + 1) / (width + 1e-6) * 2 * math.pi)[None].expand(height, width)
    rate = 10000 ** (2 * (torch.arange(256) // 2) / 256)
    code = [torch.stack(((v[..., None] / rate)[..., 0::2].sin(), (v[..., None] / rate)[..., 1::2].cos()), -1).flatten(2) for v in (y, x)]
    return torch.cat(code, 2).reshape(height * width, 1, 512).float()


class ACT(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Eye()
        self.encoder, self.decoder = nn.Module(), nn.Module()
        self.encoder.layers = nn.ModuleList(EncoderLayer() for _ in range(4))
        self.decoder.layers, self.decoder.norm = nn.ModuleList([DecoderLayer()]), nn.LayerNorm(512)
        self.encoder_robot_state_input_proj, self.encoder_latent_input_proj = nn.Linear(14, 512), nn.Linear(32, 512)
        self.encoder_img_feat_input_proj = nn.Conv2d(512, 512, 1)
        self.encoder_1d_feature_pos_embed, self.decoder_pos_embed = nn.Embedding(2, 512), nn.Embedding(100, 512)
        self.action_head = nn.Linear(512, 14)

    def forward(self, picture, joints):
        seen = self.encoder_img_feat_input_proj(self.backbone(picture))
        latent = self.encoder_latent_input_proj(joints.new_zeros(len(joints), 32))
        tokens = torch.cat([latent[None], self.encoder_robot_state_input_proj(joints)[None], seen.flatten(2).permute(2, 0, 1)])
        where = torch.cat([self.encoder_1d_feature_pos_embed.weight[:, None], grid(*seen.shape[2:]).to(seen)])
        for layer in self.encoder.layers:
            tokens = layer(tokens, where)
        when = self.decoder_pos_embed.weight[:, None]
        plan = torch.zeros_like(when).expand(-1, len(joints), -1)
        for layer in self.decoder.layers:
            plan = layer(plan, tokens, when, where)
        return self.action_head(self.decoder.norm(plan)).transpose(0, 1)


def fetch(task, name):
    path = CACHE / f"{task}.{name}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(HUB.format(task, name), part)
        part.rename(path)
    return path


class Policy:
    """Picture and joint positions in, the next 100 actions (two seconds) out."""

    def __init__(self, task, device="cpu"):
        weights = load_file(fetch(task, "model.safetensors"))
        self.net = ACT()
        self.net.load_state_dict({k.removeprefix("model."): v for k, v in weights.items() if k.startswith("model.") and "vae_encoder" not in k})
        self.net.to(device).eval()
        self.stats = {k: v.to(device) for k, v in load_file(fetch(task, STATS)).items()}
        self.device = device

    @torch.inference_mode()
    def many(self, pictures, joints):
        s = self.stats
        x = torch.from_numpy(np.stack(pictures)).to(self.device).permute(0, 3, 1, 2).float() / 255
        q = torch.from_numpy(np.stack(joints).astype(np.float32)).to(self.device)
        x = (x - s["observation.images.top.mean"]) / s["observation.images.top.std"]
        q = (q - s["observation.state.mean"]) / s["observation.state.std"]
        return (self.net(x, q) * s["action.std"] + s["action.mean"]).cpu().numpy().astype(np.float64)

    def __call__(self, picture, joints):
        return self.many([picture], [joints])[0]
