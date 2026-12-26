# Inkling 2 Mini text memory

The pinned source stores 18,889,358,496 bytes (17.59 GiB) of text weights
including packed experts. The resident CUDA profile needs that storage plus
the CUDA context, BF16 decode workspace, attention cache and training tensors.
The historical training launcher's 26 GiB allocator default and the
released renderer's 24 GiB allocator default are caps. Allow free memory
for other processes on a shared GPU.

The `mmap` profile retains packed expert layers 6, 7, 9, 11, 12, 14, 17 and 23
on CUDA. `mmap-loop` retains loops and downstream layers 6 through 23. The
other layers' original packed codes are mapped from the local checkpoint and
only the routed experts are transferred for CUDA decoding. Dense text weights
and all floating-point training and inference remain on GPU. The shared-host `mmap-loop` attempt uses a 17 GiB allocator cap and checks
physical GPU and host floors.
The original weights occupy about 19.53 GB on disk.

This integration bounds prompt length to 256 tokens and generation to 128 new
tokens. The LR panel uses at most 16 new tokens. The fully resident A6000 search measured 17.80 GiB peak CUDA allocations,
17.89 GiB peak reserved by CUDA, and 18.24 GiB sampled peak process usage.

The routed bullet-margin screen used the fully resident profile and peaked at
17.78 GiB of CUDA allocations across seven arms. [Working slider and measurements](docs/RESULTS.md).

## Short Modal training and generation trials

On 14 December 2026 each packed model completed a 16-update Joint2 fit
and saved particle replay on a private **A10 with one physical CPU core
and 3072 MiB of host memory**. The requests and limits were equal. Both
2560 MiB attempts timed out. These trials used fully resident packed
experts. The regular Vibe loader defaults to memory-mapped experts and
has a different identity.

| Model | App preparation | Submit to update 1 | Optimizer steps | Control and active generation | Peak device use | App USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mini | 2.46 s | 205.17 s | 421.89 s | 40.13 s | 18777 MiB | 0.16215 |
| Mini Base | 2.38 s | 149.44 s | 354.97 s | 15.48 s | 18727 MiB | 0.13521 |

The 3, 3.5, 4 and 6 GiB fits returned the same RAW and generated tokens
for each model. Dispatch accounted for 113.80 seconds on Mini and 59.22 on
Mini Base at 3 GiB. For a lower measured charge and faster start, Mini
took 92.40 seconds to the first update at 4 GiB ($0.15702) and Mini Base
took 86.07 seconds at 3.5 GiB ($0.12563). Queueing can change these rankings.

The full app charge includes preparing weights, teachers, probes, backprop,
export, reloading the saved particle adapter, one unloaded check and three
matched pairs. Each greedy completion allowed 20 new tokens. Startup and
optimizer times overlap at the first update. The device figures are sampled
peaks with resident weights. The process mapped checkpoint pages and reached
about 23 GiB RSS during loading, so the Modal setting cannot be used as a
portable host-memory limit.

[The catalog](docs/modal-boxes.json) binds each box to its exact model,
runtime, optimizer and [prompt panel](docs/modal-prompts.json). The Mini
download reproduces the original
seven files. The loader still reports the release identity. Both trials used
96 attention projections, a 1024-update schedule and ParticleGAN 0.18.0.

With RAW strength 2, dash probability rose on all six prompts across
the two Joint2 jobs. Neither model changed any emitted tokens.

### Separate 32-update Cycle28 check

The [additional fits and replies](docs/modal-dash-checks.json) used eight
teacher prompts, chose strength 8 by training-set dash probability and
allowed 28 new tokens. A second worker loaded each saved slider for six
more unseen prompts. No zero-strength reply started with a dash.

| Model | First panel starting with a dash | Fresh replay starting with a dash | Exactly three formatted lines on fresh replay | Fit app + fresh replay app |
| --- | ---: | ---: | ---: | ---: |
| Mini | 6/6 | 5/6 | 1/6 | $0.33536 + $0.05011 |
| Mini Base | 6/6 | 6/6 | 0/6 | $0.36476 + $0.03364 |

On the fresh panel a lower dose chosen on training prompts gave Mini
three exact lists at strength 4. Mini Base started all six replies with
a dash at strength 2, but its native [PassageEnd](vibe/inkling_base.py)
stops at the first newline. The evidence supports steering the first token.
It does not establish reliable list formatting. These experiments are
independent of the released rank-eight dash-logit checkpoint.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `inkling-2-mini` | A10, 3 | 207.629 s | 0.12438 | 0.01183 | 0.16215 |
| `inkling-2-mini-base` | A10, 3 | 151.816 s | 0.10465 | 0.00456 | 0.13521 |

Fit covers the timed optimizer updates.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.

## Measured Sliders provider jobs

The [provider catalog](docs/modal-provider.json) covers the following fixed
GPU jobs measured on December 14, 2026. Each job trained a particle, saved
it, reloaded it and sampled against matched controls. Check the exact
`workload` and checkpoint before using these observations for planning.
Fresh training defaults can differ from the measured formulation.

| App model | Trial | GPU / cores / host MiB | Train MiB | Sample MiB | Attached MiB | Job max MiB | First s | App USD | Screen |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `inkling-2-mini` | `im-a10-06` | A10 / 1 / 3072 | 18,777 | 18,755 | 18,755 | 18,777 | 205.17 | 0.16215 | `text_fail` |
| `inkling-2-mini` | `im-a10-02` | A10 / 1 / 4096 | 18,775 | 18,753 | 18,753 | 18,775 | 92.40 | 0.15702 | `text_fail` |
| `inkling-2-mini-base` | `ib-a10-06` | A10 / 1 / 3072 | 18,727 | 18,717 | 18,717 | 18,727 | 149.44 | 0.13521 | `text_fail` |
| `inkling-2-mini-base` | `ib-a10-04` | A10 / 1 / 3584 | 18,725 | 18,715 | 18,715 | 18,725 | 86.07 | 0.12563 | `text_fail` |

* `inkling-2-mini` used `particle-joint2-r16-v1`, `packed-bf16`, 16 updates and 3 matched pairs.
* `inkling-2-mini-base` used `particle-joint2-r16-v1`, `packed-bf16`, 16 updates and 3 matched pairs.

For each model the first row is the reference. The second is a lower-cost
alternative observed on a separate worker with matching playback settings.

`inkling-2-mini-base` remains local-only in Studio.

**Train** covers teacher preparation and fit. **Sample** covers both arms and
**Attached** isolates active generation where available. The job maximum
includes setup, export and reload. Readings can miss spikes. **First** runs
from submission through update one. App USD includes training and all replay
before credits. These observations leave general memory budgets unchanged.

See the [field guide](https://github.com/HyperGAN/particle-slider-runner/blob/develop/docs/provider-metrics.md)
for startup clocks, wall time, itemized charges, evidence and measurement limits.
