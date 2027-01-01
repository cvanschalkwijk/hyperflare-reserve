# SPDX-License-Identifier: Apache-2.0
"""Check the recipe's residue op on real layers: eager, graph replay and BF16 reference. usage: smoke_op.py layer.safetensors"""
import sys

import torch
from b12x.gemm import blockscaled
from hyperflare_recipes.components import reserve_projection as rp
rp._authors()
from nvfp4.scale_layout import swizzle_scales
from safetensors.torch import load_file

data = load_file(sys.argv[1])
grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
for leaf in ("gate_proj", "down_proj"):
    get = lambda s: data[f"{leaf}.{s}"].cuda()
    values, rows, mult, g = get("values"), get("scales"), get("weight_mult").view(1), get("g").view(1)
    n, k = values.shape[0], values.shape[1] * 2
    weight = blockscaled.pack_weight(values, swizzle_scales(rows).view(torch.float8_e4m3fn).view(-1), recipe="nvfp4",
                                     global_scale=mult, activation_global_scale=g)
    v, s, gain, _ = blockscaled.weight_parts(weight)
    print(leaf, v.shape, v.dtype, s.shape, s.dtype, float(gain), float(mult))
    p = values.int()
    dense = (torch.stack((grid[p & 15], grid[p >> 4]), -1).view(n, -1, 16)
             * (rows.view(torch.float8_e4m3fn).float() * mult)[..., None]).view(n, k)
    for m in (1, 6, 12, 16, 24, 32, 64):
        x = get("x")[-m:].contiguous()
        ref = x.float() @ dense.T
        _, _, a, b = rp._geometry(m, k)
        out, work = torch.zeros(m, n, dtype=torch.bfloat16, device="cuda"), torch.empty(a + b, dtype=torch.uint8, device="cuda")
        error = lambda: float((out.float() - ref).square().sum() / ref.square().sum())
        alpha = (gain / g).float().view(1)
        call = lambda: torch.ops.flare.reserve_fold_out(x, v, s.view(torch.uint8), alpha, g, out, work)
        call(); torch.cuda.synchronize(); eager = error()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            call()
        out.zero_(); work.fill_(255); graph.replay(); torch.cuda.synchronize()
        print(f"  M={m} eager nmse {eager:.2e} graph nmse {error():.2e}", flush=True)
        assert error() < 2e-4
