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

## Amendment 2 (31 December 2026, before any served A/B measurement)

Result of amendment 1 on E4B: `a4>res1.0` recovers 0.82 [0.66, 1.01] of the NLL gap, so the served A/B runs.
It equals `a4>a16` (0.82), so the residue has no quality value where the engine already selects A16.

- Arms: the served 12B core, and a core exported from the same checkpoint, settings and software whose only
  change is the residue path on projections with at most 64 rows for which the tuner selected NVFP4 activations.
  A16 selections and wide prefill are unchanged in both arms.
- Order: base, residue, residue, base, base, residue. New server process each time, SM clock locked at
  2,500 MHz, same prompts per repeat, greedy, no other traffic.
- Bar 2 is judged on median aggregate tok/s at each of batch 1, 2 and 4. GPU time per speculative round at equal
  batch and width is reported beside it, because text differences change draft acceptance.
- Bar 3 is judged on median time to first token for prompts of about 2,048 tokens.
- Bar 1 is judged on amendment 1's perplexity recovery. HumanEval with four concurrent requests on both cores is
  reported, but 164 problems cannot resolve the expected difference.
- The bar itself is unchanged.

## Exploratory addition (31 December 2026, after the served A/B)

The export log shows what the unmodified engine selects on the 12B core: A16 for `gate_proj` and `up_proj` at up to
8 rows, NVFP4 activations for `down_proj` at every width, and NVFP4 everywhere from 12 rows. Amendment 1's
`a4>a4` baseline therefore describes only rounds of 12 or more rows. `a4>down_proj:a4` and
`a4>down_proj:res1.0` measure the narrower rounds, which include all single-request decoding. This was not preregistered.

## LiveCodeBench comparison (written 31 December 2026, before either full run)

Question: does the residue improve coding quality on the served 12B? LiveCodeBench code generation, release_v6, all 1,055
problems, its generic chat prompt, checker and default sampling (temperature 0.2, top_p 0.95, 2,000 tokens), thinking off.
Four samples per problem per arm instead of its default ten, same seeds. Six concurrent requests, so decode rounds are
mostly 12 or more rows. The base arm runs on the live server at lowest priority; the residue arm runs alone.

- Metric: pass@1, averaged over the four samples. Difference with a 95% paired bootstrap over problems.
- The residue helps if the interval is above zero. If it includes zero and its upper end is below 2 points, any gain is
  too small to matter here. Otherwise the result is inconclusive.
- A 60-problem pilot on the base arm chose the settings (thinking averaged about 12,000 tokens per answer). It is not scored
  as a result. Google's published 72.0% for this model is not comparable: it does not state thinking or sampling.

### Thinking run (written 31 December 2026, before it starts)

The unmodified live server answers all 1,055 problems once with thinking on, Google's recommended sampling (temperature 1.0,
top_p 0.95, top_k 64) and a 32,768-token cap. The pass rate is reported with a 95% bootstrap interval beside Google's 72.0%.
Answers cut off by the cap count as failures and are reported. Google does not state its settings, so a difference of a few
points is not evidence of quantization loss. In the 30-problem pilot, 22 passed and 4 were cut off.

### Residue with thinking on (written 1 January 2027, before it starts)

The residue core answers the same 1,055 prompts once, with the same seeds, sampling and cap as the base thinking run (79.6%).
Difference in pass@1 with a 95% paired bootstrap over problems. Expected gain is about 1 point, from fewer answers hitting the cap.
One pass can reliably detect only about 3 to 4 points. The residue is worth deploying for thinking-mode coding if the gain is at
least 3 points and the interval excludes zero; otherwise it is dropped. The base run shared the live server with other traffic; this arm runs alone.
