# Residue-compensated NVFP4 activations on SM120: preregistration

Written before any quality or latency measurement of the residue path. Base commit:
`87112af5058fff929171071d3d732151eda344d5`. Paper: arXiv:2611.08713 (ResServe).

## Configurations

All configurations use the same checkpoint weights, bit for bit. Only the activation entering each
NVFP4-weighted projection changes.

| Name | Activation |
|---|---|
| `a16` | BF16, no activation quantization. The engine already ships this as its A16 path |
| `a4` | NVFP4: E2M1 values, block 16, E4M3 block scale, checkpoint tensor scale |
| `res1.0` | `a4` plus the NVFP4-quantized remainder for every channel (M-Ext in the paper) |
| `res0.5`, `res0.25`, `res0.125` | remainder for the top 4, 2 or 1 of every 8 channels by mean absolute calibration activation |
| `a8` | FP8 E4M3 with one static tensor scale from the checkpoint calibration range |
| `a8mx` | FP8 E4M3 with a dynamic power-of-two scale per 32 elements |

## Quality gate (before any kernel work)

- Perplexity: WikiText-2 raw test, 512-token windows including BOS, 64 evenly spaced windows.
- Divergence: mean per-token KL from `a16` on the same windows.
- Code: HumanEval pass@1, greedy, all 164 problems.
- Recovery = (`a4` - `res1.0`) / (`a4` - `a8`), on mean NLL. The gate passes if recovery is above 0.5.
  Intervals are 95% paired bootstraps over windows.
- If the `a4` to `a8` gap is not distinguishable from zero on a metric, that metric cannot pass or
  fail the gate, and is reported as uninformative.
- `a16` is a required comparator: the unmodified engine selects it where it wins the tuning race, so
  a residue has value only at shapes where the engine executes `a4`.

## Pass bar (A/B on the RTX 5070 Ti)

1. Quality gain over the unmodified engine is at least half of the W4A8 gap.
2. Decode latency overhead is at most 5%.
3. Prefill regression is at most 1% at 2,048 tokens.

All three are required. The bar may be adjusted once, before the A/B runs, with the change recorded here.

## Amendment 1 (31 December 2026, after the quality gate and operator timings, before this measurement)

The bar is unchanged. The operator timings show full compensation at 2,048 rows costs 1.93x to 1.97x
W4A4 per projection, so only prefill without compensation can meet bar 3. The gate scored full compensation
of every token. This measurement scores what that system would run: 256 context tokens under one mode, then
255 scored tokens under another, on the same 64 windows. `p>d` names context mode p and decode mode d.

- Baseline `a4>a4`, target `a8>a8`, candidate `a4>res1.0`. Recovery is defined as in the quality gate.
- If candidate recovery on mean NLL is below 0.5, no residue configuration can meet bars 1 and 3 together,
  and the served A/B is not run.
- `a4>a16` is the unmodified engine where its tuner selects A16 for narrow decode rows. The candidate
  has value over the unmodified engine there only if it beats `a4>a16`.
- E4B decides, because its intervals are the narrower ones. 12B, the served model, is reported beside it.
