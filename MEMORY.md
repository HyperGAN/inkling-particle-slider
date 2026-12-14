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

On 14 December 2026 each packed text model completed one 16-update Joint2
fit on a private A10 worker with one physical CPU core and 6144 MiB of host
memory. The requests and limits were equal. These are the smallest settings
tested for this panel. No smaller GPU or longer fit was tested. Both runs
used fully resident packed experts. The regular Vibe loader defaults to
memory-mapped experts and has a different identity.

| Model | App preparation | Submit to update 1 | Optimizer steps | Control and active generation | Peak device use | App USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mini | 144.9 s | 89.7 s | 427.3 s | 42.0 s | 18778 MiB | 0.17294 |
| Mini Base | 146.7 s | 86.8 s | 357.6 s | 16.0 s | 18725 MiB | 0.13944 |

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

**Behavioral result.** With RAW strength 2 the probability of starting with a
dash increased on all six prompts. No emitted tokens changed. A separate
replay used two of those prompts to choose a stronger setting for four new
topics per model. Neither run switched to dash bullets. Mini Base sometimes
returned just a list number. The stronger settings are excluded from the
catalog and its prices. This test is independent of the released rank-eight
dash-logit checkpoint.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `inkling-2-mini` | A10, 6 | 234.601 s | 0.12883 | 0.01267 | 0.17294 |
| `inkling-2-mini-base` | A10, 6 | 233.451 s | 0.10781 | 0.00482 | 0.13944 |

Fit covers the timed optimizer updates.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.
