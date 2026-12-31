# SPDX-License-Identifier: Apache-2.0
"""Time one NVFP4 projection on SM120: engine W4A4, engine A16, and the ResServe authors' residue kernel.

Weights and activations are real layer tensors from capture.py. Engine arms are tuned by b12x's own
preparation session. The residue arm times quantization plus folded GEMM, over every tile the authors ship.
All arms run in balanced rounds with the L2 cache flushed. usage: op_bench.py layer.safetensors out.jsonl [rows,... [leaves,... [arms,...]]]
"""
import json
import statistics as st
import sys
from dataclasses import replace

import torch
from b12x.gemm import blockscaled
from b12x.preparation import PreparationSession, PreparedCall
from b12x.preparation.types import require_prepared
from b12x.testing.benchmark import measure_calls
from safetensors.torch import load_file

sys.path.insert(0, "/bench/resserve-lib")
import nvfp4
from nvfp4.cute_fold_sm120.host import compile_fold_gemm_sm120, mext_fold_gemm_sm120
from nvfp4.scale_layout import swizzle_scales

TILES = ((64, 64, 128), (64, 64, 256), (64, 128, 128), (128, 64, 128), (128, 64, 256), (128, 128, 128), (128, 128, 256))
ROWS = tuple(map(int, sys.argv[3].split(","))) if len(sys.argv) > 3 else (1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 128, 256, 2048)
LEAVES = sys.argv[4].split(",") if len(sys.argv) > 4 else ("gate_proj", "down_proj")
ARMS = sys.argv[5].split(",") if len(sys.argv) > 5 else ("a4", "a16", "auto")  # wide prefill needs more memory than 16 GB for a16
MODES = {"a4": "quantized", "a16": "a16", "auto": "auto"}
D = torch.device("cuda:0")


def split_flags(state):
    n = int(getattr(state, "persistent_flags_bytes", 0) or 0)
    return torch.zeros(n // 4, dtype=torch.uint32, device=D) if n else None


def main():
    data, out = load_file(sys.argv[1]), open(sys.argv[2], "a")
    grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device=D)
    session = PreparationSession(device=D, compile_workers=6)
    for leaf in LEAVES:
        values = data[f"{leaf}.values"].to(D)
        rows = data[f"{leaf}.scales"].to(D)
        mult, g = data[f"{leaf}.weight_mult"].to(D).view(1), data[f"{leaf}.g"].to(D).view(1)
        scales = swizzle_scales(rows)
        n, k = values.shape[0], values.shape[1] * 2
        p = values.int()
        dense = (torch.stack((grid[p & 15], grid[p >> 4]), -1).view(n, -1, 16)
                 * (rows.view(torch.float8_e4m3fn).float() * mult)[..., None]).view(n, k)
        del p
        weight = blockscaled.pack_weight(values, scales.view(torch.float8_e4m3fn).view(-1), recipe="nvfp4", global_scale=mult,
                                         activation_global_scale=g)
        v, s, gain, _ = blockscaled.weight_parts(weight)
        for m in ROWS:
            seed = data[f"{leaf}.x"][-m:].to(D).contiguous()
            x = seed.clone()
            ref = (x.float() @ dense.T)
            nmse = lambda y: float((y.float() - ref).square().sum() / ref.square().sum())
            calls, info = {}, {}
            for arm in ARMS:
                mode = MODES[arm]
                y = torch.empty(m, n, dtype=torch.bfloat16, device=D)
                q = blockscaled.query_from_call(x, weight, out=y, activation_mode=mode, expected_m=m,
                                                activation_global_scale=g)
                plan = blockscaled.plan(replace(q, workspace_form="provided", workspace_nbytes=None))

                def bind(state, y=y):
                    w = torch.empty(max(1, state.required_workspace), dtype=torch.uint8, device=D)
                    f = split_flags(state)
                    extra = {} if f is None else {"flags": f}
                    return PreparedCall(run=lambda: state.run(x, v, s, gain, out=y, workspace=w, activation_scale=g, **extra),
                                        produce=lambda: x.copy_(seed), output=y, owners=(x, seed, y, w, f, weight))
                session.prepare([plan.request(name=f"{leaf}.{m}.{arm}", prepare_call=bind, benchmark_call=bind)])
                state = require_prepared(plan, "gemm.blockscaled_precision", D)
                call = bind(state)
                call.run(); torch.cuda.synchronize()
                calls[arm], info[arm] = call, {"nmse": nmse(y), "mode": state.config.mode}
            alpha = mult / g
            for tile in TILES:
                if k % tile[2]:
                    continue
                pad = tile[1] // 2
                xp = torch.zeros((m + pad - 1) // pad * pad, k, dtype=x.dtype, device=D)
                xp[:m] = x
                name = "res" + "x".join(map(str, tile))

                def run(xp=xp, tile=tile):
                    a, sf = nvfp4.scaled_fp4_quant_mext_r1(xp, g, layout_mode=1)
                    return mext_fold_gemm_sm120(v.view(n, k // 2), a, scales.view(torch.float8_e4m3fn), sf.view(torch.float8_e4m3fn),
                                                alpha, torch.bfloat16, tile_shape_mnk=tile, m_tok_real=m)
                try:
                    y = run(); torch.cuda.synchronize()
                except Exception as e:
                    print(name, "failed", repr(e)[:200], flush=True)
                    continue
                info[name] = {"nmse": nmse(y)}
                calls[name] = PreparedCall(run=run, produce=lambda xp=xp: xp[:m].copy_(seed), owners=(xp, seed))
            r = measure_calls(calls, device=0, samples=4 if m >= 256 else 8, rounds=9)
            for a in calls:
                raw = sorted(r.raw_samples(a))
                info[a] |= {"us": st.median(raw), "p90": raw[int(.9 * (len(raw) - 1))], "best": r.latencies_us[a]}
            res = min((a for a in calls if a.startswith("res")), key=lambda a: info[a]["us"])
            out.write(json.dumps({"leaf": leaf, "m": m, "k": k, "n": n, "arms": info, "res": res}) + "\n"); out.flush()
            print(f"{leaf} K={k} N={n} M={m:5d} " + "  ".join(
                f"{a} {info[a]['us']:.1f}us (p90 {info[a]['p90']:.1f}, nmse {info[a]['nmse']:.1e})" for a in (*ARMS, res))
                  + "".join(f"  res/{a} {info[res]['us']/info[a]['us']:.3f}" for a in ARMS)
                  + (f"  auto={info['auto']['mode']}" if "auto" in ARMS else ""), flush=True)


if __name__ == "__main__":  # compile workers re-import this module
    main()
