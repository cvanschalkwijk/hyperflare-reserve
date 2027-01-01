# SPDX-License-Identifier: Apache-2.0
"""Activation fake quantization for NVFP4-weighted Gemma 4 projections, on CPU.

One forward evaluates every activation mode: rows of the batch are split evenly between modes, so all
modes see the same weights and tokens.
"""
import json

import torch
import torch.nn.functional as F
from safetensors import safe_open

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def fp8(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def nvfp4_qdq(x, g):
    """b12x's activation quantizer: E4M3 block scale of amax/6 under multiplier g, ties to even."""
    b = x.reshape(*x.shape[:-1], -1, 16)
    s = fp8(b.abs().amax(-1, keepdim=True) * (g / 6)) / g
    inv = torch.where(s == 0, 0., 1 / s)
    z = (b * inv).abs().clamp(max=6)
    step = torch.where(z < 2, .5, torch.where(z < 4, 1., 2.))
    return (torch.round(z / step) * step * s * b.sign()).reshape(x.shape)


def residue_qdq(x, g, index=None):
    base = nvfp4_qdq(x, g)
    if index is None:
        return base + nvfp4_qdq(x - base, g)
    r = (x - base)[..., index]
    n = r.shape[-1]
    base[..., index] += nvfp4_qdq(F.pad(r, (0, -n % 16)), g)[..., :n]
    return base


def fp8_tensor_qdq(x, g):
    s = 6 / g  # calibration amax = 448 * 6 / g; the scale maps amax to 448
    return fp8(x / s) * s


def mxfp8_qdq(x):
    b = x.reshape(*x.shape[:-1], -1, 32)
    a = b.abs().amax(-1, keepdim=True)
    s = torch.where(a > 0, torch.exp2(torch.ceil(torch.log2(a.clamp_min(1e-38) / 448))), 1.)
    return (fp8(b / s) * s).reshape(x.shape)


def activation(x, mode, g, masks):
    if mode == "a16":
        return x
    v = x.float()
    if mode == "a4":
        v = nvfp4_qdq(v, g)
    elif mode == "res1.0":
        v = residue_qdq(v, g)
    elif mode.startswith("res"):
        v = residue_qdq(v, g, masks[mode[3:]])
    elif mode == "a8":
        v = fp8_tensor_qdq(v, g)
    elif mode == "a8mx":
        v = mxfp8_qdq(v)
    else:
        raise ValueError(mode)
    return v.to(x.dtype)


class Projection(torch.nn.Module):
    """NVFP4-weighted projection. keep=True caches the expanded BF16 weight."""

    def __init__(self, packed, scale, weight_mult, g, keep):
        super().__init__()
        self.packed, self.scale, self.weight_mult, self.g = packed, scale, weight_mult, g
        self.modes, self.masks, self.stats, self.nmse = ["a16"], {}, None, {}
        self.cached = self.expand() if keep else None
        if keep:
            self.packed = self.scale = None

    def expand(self):
        p = self.packed.int()
        v = torch.stack((E2M1[p & 15], E2M1[p >> 4]), -1).reshape(p.shape[0], -1, 16)
        return (v * (self.scale.float() * self.weight_mult)[..., None]).reshape(p.shape[0], -1).bfloat16()

    def forward(self, x):
        w = self.expand() if self.cached is None else self.cached
        if self.stats is not None:
            self.stats += x.float().abs().reshape(-1, x.shape[-1]).mean(0)
            self.amax = max(getattr(self, "amax", 0.), float(x.abs().max()))
        if self.modes != ["a16"]:
            x = torch.cat([activation(c, m, self.g, self.masks)
                           for c, m in zip(x.chunk(len(self.modes)), self.modes, strict=True)])
        return F.linear(x, w)

    def calibrate(self, batches):
        score = (self.stats / batches).reshape(-1, 8)
        for ratio in (.125, .25, .5):
            top = score.topk(int(8 * ratio), 1).indices + torch.arange(len(score))[:, None] * 8
            self.masks[f"{ratio:g}"] = top.flatten().sort().values
        self.stats = None


class FP8Projection(torch.nn.Module):
    """Channel-scaled FP8 weight with a dynamic per-token FP8 activation, identical in every mode."""

    def __init__(self, weight, scale):
        super().__init__()
        self.weight, self.scale = weight, scale

    def forward(self, x):
        v = x.float()
        s = (v.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-30)
        return F.linear((fp8(v / s) * s).to(x.dtype), (self.weight.float() * self.scale.float()).bfloat16())


def load(path, *, keep=True):
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.gemma4 import modeling_gemma4 as g4
    from transformers.models.gemma4_unified import modeling_gemma4_unified as g4u

    raw = json.load(open(f"{path}/config.json"))
    config = AutoConfig.from_pretrained(path)
    text = config.text_config
    text._attn_implementation = "sdpa"
    cls = g4u.Gemma4UnifiedForCausalLM if raw["model_type"] == "gemma4_unified" else g4.Gemma4ForCausalLM
    with init_empty_weights(include_buffers=False):
        model = cls(text)
    source = safe_open(f"{path}/model.safetensors", "pt")
    keys = set(source.keys())
    prefix = "model.language_model."
    projections, seen = {}, set()
    for name, module in list(model.model.named_modules()):
        if not isinstance(module, torch.nn.Linear):
            continue
        p = prefix + name
        get = lambda s: source.get_tensor(f"{p}.{s}")
        if f"{p}.weight_packed" in keys:
            new = Projection(get("weight_packed"), get("weight_scale"), 1 / get("weight_global_scale").item(),
                             get("input_global_scale").item(), keep)
        elif f"{p}.weight_scale_2" in keys:
            g = 1 / get("input_scale").item() if f"{p}.input_scale" in keys else None
            new = Projection(get("weight"), get("weight_scale"), get("weight_scale_2").item(), g, keep)
        elif f"{p}.weight_scale" in keys:
            new = FP8Projection(get("weight"), get("weight_scale"))
        else:
            raise KeyError(p)
        if isinstance(new, Projection):
            projections[name] = new
        parent, _, leaf = name.rpartition(".")
        setattr(model.model.get_submodule(parent) if parent else model.model, leaf, new)
        seen.add(p)
    for name, param in list(model.model.named_parameters()):
        parent, _, leaf = name.rpartition(".")
        owner = model.model.get_submodule(parent) if parent else model.model
        owner._parameters[leaf] = torch.nn.Parameter(source.get_tensor(prefix + name), requires_grad=False)
    for name, buffer in list(model.model.named_buffers()):
        if prefix + name in keys:
            parent, _, leaf = name.rpartition(".")
            (model.model.get_submodule(parent) if parent else model.model)._buffers[leaf] = source.get_tensor(prefix + name)
    model.lm_head.weight = model.model.embed_tokens.weight
    meta = [n for n, t in (*model.named_parameters(), *model.named_buffers()) if t.is_meta]
    assert not meta, meta
    return model.eval(), AutoTokenizer.from_pretrained(path), projections


def set_modes(projections, modes):
    """Apply modes everywhere. `leaf:mode` applies mode to projections named leaf and a16 to the others."""
    for name, p in projections.items():
        pick = lambda m: m if ":" not in m else m.split(":")[1] if name.endswith(m.split(":")[0]) else "a16"
        p.modes = ["a16"] * len(modes) if p.g is None else [pick(m) for m in modes]
