<p align="center">
  <img src="docs/images/hyperflare.png" alt="Flare — ASCII wordmark above a supermassive solar flare" width="912">
</p>

> **Coding agents:** skip this README and read [AGENTS.md](AGENTS.md) directly.

## Experiment: residue-compensated NVFP4 activations

> This is a personal fork, not an NVIDIA release. Branch `exp/reserve-nvfp4`, from upstream commit
> `87112af5058fff929171071d3d732151eda344d5`. Nothing here has been submitted upstream.

ResServe ([arXiv:2611.08713](https://arxiv.org/abs/2611.08713)) quantizes the remainder that NVFP4 activation quantization
leaves behind and adds its product in FP32. We tested that on one RTX 5070 Ti (SM120, 16 GB) with Gemma 4 12B
NVFP4. **Overall: the bar is not passed, because all three parts were required. This is a negative result for the residue as a
general improvement over the unmodified engine, and it is not proposed upstream.** A later LiveCodeBench run, below, did
find a coding gain for concurrent requests.

**With the residue on decode only, both speed bars pass. The quality bar passes for decode rounds of 12 to 64 rows,
but is not shown for rounds of up to 8 rows, which include all single-request decoding. There the engine's existing A16
path gives the same quality with no new kernel.**

| Bar | Result | Verdict |
|---|---|---|
| Recover at least half of the quality gap between the unmodified engine and W4A8, 12 to 64 rows | 82% [66%, 101%] of the NLL gap on Gemma 4 E4B | Pass |
| The same, up to 8 rows | 48% [21%, 95%] | Not shown |
| Decode at most 5% slower | Aggregate tok/s -0.9%, +0.8%, +3.1% at batch 1, 2, 4 | Pass |
| Prefill at most 1% slower at 2k tokens | Time to first token -1.5% at 2,546 tokens | Pass, with no compensation in prefill |

The speedups are noise: GPU time per decode round changed by -0.3% to +0.8%.

### LiveCodeBench, served 12B

**The residue improved coding here: +3.4 points, 95% interval [2.2, 4.5].** This test was designed after the verdict above and
registered before it ran. LiveCodeBench release_v6, all 1,055 problems, four samples each, its default prompt and sampling
(temperature 0.2, 2,000-token cap), thinking off, six concurrent requests. 99.7% of the residue arm's decode rounds had four or six
requests and 16 to 24 rows, where the engine otherwise uses NVFP4 activations.

| | Base | Residue | Difference |
|---|---|---|---|
| pass@1 | 57.7% | 61.0% | +3.4 [+2.2, +4.5] |
| Easy / medium / hard | 95.1 / 59.6 / 21.1% | 95.8 / 65.1 / 24.6% | +0.7 / +5.5 / +3.5 |
| Answers cut off at 2,000 tokens | 36.8% | 32.9% | -3.9 |
| pass@1 among answers that finished | 90.9% | 90.8% | -0.1 |

- **All of the gain comes from more answers finishing within the cap.** With a larger cap it may shrink. That is untested.
- The base arm ran on a live server with other traffic, through a proxy; the residue arm ran alone. The proxy left prompts
  and greedy answers unchanged in a spot check. A base run in isolation has not been done.
- A16 on every projection was not tested, so this does not show that the residue beats it on quality.

**Thinking on, unmodified engine: 79.6% [77.2, 82.0], 840 of 1,055.** One sample per problem, temperature 1.0, top_p 0.95, top_k 64,
32,768-token cap, mean 16,497 tokens. 115 answers (10.9%) hit the cap and count as failures. Easy 98.4%, medium 85.6%,
hard 55.7%. By problem date: 2023 89.0%, first half of 2024 87.9%, second half 72.4%, 2025 64.8%. Google publishes 72.0% for
Gemma 4 12B in thinking mode, without its sampling settings or problem window, so this shows no sign of a large quantization loss, not that the quantized
model is better.

**Thinking on, residue: 79.6%, also 840 of 1,055. Difference 0.0 points [-2.0, +2.0].** Each arm solved 57 problems the other did not.
118 answers hit the cap against 115 for the base. One sample per problem cannot rule out an effect of up to 2 points either way. By the
rule registered before the run (a gain of at least 3 points), the residue is dropped for thinking-mode coding.

### Quality

CPU fake quantization, 64 WikiText-2 windows of 512 tokens. The first 256 tokens run under the prefill mode, and the
last 255 are scored under the decode mode. Recovery is the share of the W4A4-to-W4A8 NLL gap closed, with 95%
paired bootstrap intervals. The W4A4 baseline was registered before this run, but after the first quality gate and the operator
timings. It matches the unmodified engine only from 12 rows.

| Prefill, decode activations | E4B perplexity | E4B recovery | 12B perplexity | 12B recovery |
|---|---|---|---|---|
| W4A4, W4A4 (baseline) | 74.13 | 0 | 829.33 | 0 |
| **W4A4, residue (tested in the engine)** | 70.15 | 0.82 [0.66, 1.01] | 779.70 | 0.87 [0.43, 3.03] |
| W4A4, A16 | 70.12 | 0.82 [0.67, 1.02] | 774.09 | 0.98 [0.45, 4.06] |
| residue, residue | 70.12 | 0.82 [0.68, 0.94] | 793.17 | 0.63 [-0.34, 1.33] |
| W4A8, W4A8 (target) | 69.28 | 1 | 772.83 | 1 |

- **The unmodified engine is not plain W4A4.** On this core it picks A16 for `gate_proj` and `up_proj` at up to 8 rows,
  and NVFP4 activations for `down_proj` at every width. Against that mix, a check added after the A/B puts recovery
  at 0.48 [0.21, 0.95] on NLL and 0.78 [0.70, 0.85] on KL divergence. Using A16 for `down_proj` too gives 0.52 and 0.78.
  All single-request decoding falls in this range.
- **From 12 to 64 rows the residue has a real niche.** The engine uses NVFP4 activations there. From the operator
  times below, A16 would add about 6% to a 24-row decode round and 10% to a 32-row one. The residue added 0.4% at 24 rows.
- HumanEval cannot separate the arms. E4B fake quantization: A16 120, W4A4 112, residue 119, W4A8 119 of 164.
  12B served with four concurrent requests: base 148, residue 151 (6 tasks gained, 3 lost).
- 12B perplexity is high because an instruction-tuned model is reading raw text. E4B decides, as registered.

### Served A/B, Gemma 4 12B

Medians of three runs per arm, interleaved, each in a new server process. SM clock locked at 2,500 MHz, greedy, speculation
on, the same prompts in both arms, 384 output tokens.

| Metric | Base | Residue | Change |
|---|---|---|---|
| Decode, batch 1, tok/s | 108.6 | 107.6 | -0.9% |
| Decode, batch 2, tok/s | 181.6 | 183.1 | +0.8% |
| Decode, batch 4, tok/s | 269.9 | 278.3 | +3.1% |
| Per-stream tok/s p50, batch 1 / 2 / 4 | 118.1 / 106.6 / 80.0 | 117.8 / 105.3 / 84.4 | -0.2% / -1.2% / +5.4% |
| Per-stream tok/s, slowest 10%, batch 1 / 2 / 4 | 115.2 / 95.3 / 77.1 | 114.3 / 97.3 / 77.3 | -0.7% / +2.1% / +0.2% |
| First token p50, batch 1 / 2 / 4, ms | 305 / 549 / 741 | 303 / 455 / 830 | -0.6% / -17.1% / +12.0% |
| First token, 2,546-token prompt, p50 / p90, ms | 371.4 / 398.4 | 365.7 / 396.7 | -1.5% / -0.4% |
| First token, 8,704-token prompt, p50 / p90, ms | 1285.3 / 1400.3 | 1302.0 / 1401.8 | +1.3% / +0.1% |
| Peak VRAM, MiB (the server fills the card) | 15,729 | 15,729 | 0 |

First-token times at batch 2 and 4 depend on how requests queue, and single runs of one arm differ by up to 38%.

### One projection, 12B, real activations

Median microseconds including activation quantization, L2 flushed. Timings cluster in steps of about 2 us.

| Rows | gate W4A4 | gate A16 | gate residue | down W4A4 | down A16 | down residue |
|---|---|---|---|---|---|---|
| 1 | 47.4 | 44.6 | 47.4 | 45.4 | 43.4 | 47.5 |
| 4 | 45.4 | 43.3 | 47.4 | 47.4 | 45.4 | 47.6 |
| 8 | 45.4 | 45.3 | 47.4 | 47.4 | 45.4 | 47.4 |
| 12 | 45.5 | 47.4 | 47.1 | 45.6 | 49.5 | 47.4 |
| 24 | 47.4 | 59.7 | 45.9 | 47.5 | 63.8 | 47.5 |
| 32 | 47.6 | 69.9 | 45.8 | 47.5 | 72.0 | 47.5 |
| 64 | 47.4 | 108.9 | 49.5 | 47.4 | 115.0 | 49.5 |
| 128 | 49.5 | 203.1 | 76.5 | 49.5 | 213.3 | 63.8 |
| 2,048 | 401.8 | not run | 775.0 | 449.5 | not run | 885.9 |

Above 64 rows the residue approaches twice the cost of W4A4, so prefill stays uncompensated.

### Limits

- The engine has no kernel for NVFP4 weights with FP8 activations on SM120, so W4A8 has quality numbers but no latency.
- Perplexity comes from fake quantization, not from the served engine.
- One card, one model family, one export per arm.
- Selective compensation in prefill (the paper's K-Ext) was not run. The paper's reported cost implies roughly 2 to 3% at 2k tokens.

### Implementation and reproduction

The kernels are the [ResServe authors' code](https://github.com/ShawRong/resserve) at `3e52614` (Apache-2.0), unmodified and
not copied here. Only the build flag changed, to C++20. `recipe.patch` adds the wrapper to
[the recipes](https://github.com/local-inference-lab/hyperflare-blackwell-recipes) at `4e9beaa9`. It takes the residue path for
projections of at most 64 rows where the tuner chose NVFP4 activations. Checkpoint weights are not changed.
Claude, an AI model, wrote the wrapper and the experiment code.

Bars, amendments and their order are in [PREREGISTRATION.md](experiments/reserve/PREREGISTRATION.md); raw data is in
[results](experiments/reserve/results).

```sh
cd experiments/reserve
M='a16>a16,a4>a4,a4>a16,a4>res1.0,a4>a8,res1.0>res1.0,a8>a8'
python ppl.py MODEL_DIR phased.json --data DATA_DIR --context 256 --modes "$M"
python analyze.py phased.json 'a16>a16' 'a4>a4' 'a8>a8'
python op_bench.py layer.safetensors op.jsonl          # layer file from capture.py
HYPERFLARE_RESERVE_LIB=LIB_DIR ignition export gemma-4-12b-nvfp4 --gpus 0 --max-concurrency 8 \
  --prefill-chunk-size 2048 --speculative-token-capacity 32
python serve_ab.py http://127.0.0.1:8000 MODEL residue 1 CORPUS_DIR humaneval.json ab.jsonl humaneval
python ab_report.py results/ab.jsonl
```

Both exports also carried small local memory-limit edits to fit 16 GB: a 1 GiB graph budget, 131,072-token context, fewer
backed state slots and a smaller tuning reserve.

---

NVIDIA Hyperflare is a local inference server for NVIDIA SM103/SM120/SM121 GPUs,
built for long conversations, coding agents, and repeated tool use. Its goal is to make
the memory, bandwidth, and compute in workstations and compact systems such
as DGX Spark go further, while keeping generation responsive.

**Run a prepared model:** follow the [serving quickstart](QUICKSTART.md) for a
single machine or a cluster managed through Orbit. Serving requires no Python
or Ignition.

The design rests on a few principles:

- **Embrace the standard PyTorch ecosystem at build time; serve from Rust.**
  Ignition uses PyTorch, Transformers, and FlashInfer/b12x to load models,
  tune kernels, compile forwards, and capture CUDA graphs into a runtime core.
  Helios, the Rust runtime, serves that core without Python. Compilation and
  graph capture finish before serving.

- **Build on the model ecosystem.** Reuse canonical model implementations
  wherever their dataflow fits, and specialize the parts that need different
  layouts or execution. Model development keeps the tools and libraries that
  make the Python ecosystem productive.

- **Make memory and state explicit.** Plan buffers and execution capacities
  ahead of time. Treat conversation state—including recurrent state alongside
  KV caches—as a whole, so reuse, branching, and resuming preserve it correctly.

- **Keep the runtime small and shared.** Model recipes own model computation;
  the runtime owns scheduling, cache storage, and request handling. Core
  Ignition in this repository provides the recipe-free preparation library and
  CLI runner; official model recipes and reusable b12x model components live in
  [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
  A focused hardware and kernel stack keeps those boundaries manageable.

[vLLM](https://docs.vllm.ai/en/latest/) covers a much broader range of models,
hardware, and deployment patterns. Hyperflare trades that breadth for a focused
serving contract around selected models and local workloads. Hyperflare is not, and
will never be, a replacement for production inference engines like vLLM.

Think of Hyperflare as a specialized option when its hardware and model coverage
fit your machine.

To prepare a core from a checkpoint, follow [model preparation](docs/model-preparation.md)
and the official model recipes in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes).
For native Windows development and serving prebuilt model cores, follow
[Windows serving](docs/windows.md#build-and-test-on-windows).
See the [CLI guide](docs/cli-design.md) for configuration, the
[core principles](docs/core-principles.md) for the architectural boundary, and
[runtime core design](docs/runtime-core-design.md) and
[GPU prefix cache](docs/gpu-prefix-cache.md) for runtime architecture.

## Licensing and contributions

Hyperflare's project code is licensed under [Apache 2.0](LICENSE). Contributions
require the sign-off described in [CONTRIBUTING.md](CONTRIBUTING.md).
Third-party attributions are listed in [NOTICE](NOTICE); upstream terms remain
applicable to third-party code and assets.

The PyTorch-derived image resizing implementation in `helios/` retains the
[PyTorch BSD-style license](helios/licenses/PyTorch.txt), also distributed with
[Heliopause](heliopause/licenses/PyTorch.txt). The DeepSeek recipe assets in
[local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)
retain their MIT license. The
`heliopause/LICENSE` and `heliopause/NOTICE` symlinks refer to the root files for
Python package distribution.

Upstream chat templates are fetched with the model checkpoints and annotated
locally using bundled insertion patches. Gemma uses pinned Google sources.
The custom Kimi segmented renderer is included as project code. Downloaded
model assets and exported model cores retain their upstream terms; see
[frontend preparation](docs/model-development.md#sampling-and-frontend-metadata).
