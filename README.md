# Inkling 2 Mini Particle Slider

A strength-controlled Markdown bullet slider for the fixed three-pass
[Inkling 2 Mini text model](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/6e7c8248f75265bdd4fbab5273304243b5d8c2cb).
The adapter adds a learned rank-eight, particle-routed increment to the native
dash logit. The pretrained text tower runs on CUDA with the released packed
NVFP4 and MXFP8 expert weights. Strength zero bypasses the adapter.

**Prompt** · Name three kinds of fabric. Use one word per example.

**OFF** · Cotton, silk, wool.

**ON**

- Cotton
- Silk
- Wool

The released checkpoint produced three bullets on all three new prompts
from a fresh wheel install. [More examples and measurements](docs/RESULTS.md)

## Run the verified checkpoint

Use Python 3.12 on Linux with a CUDA GPU. The fully resident A6000
qualification peaked at 17.78 GiB of CUDA allocations. The render command
defaults to a 24 GiB allocator cap. [Memory profiles](MEMORY.md)

The [v0.2.0 release](https://github.com/HyperGAN/inkling-particle-slider/releases/tag/v0.2.0)
includes the package, a Particle Sliders Core 0.14.4 companion wheel, and
`RAW064.pt`. The companion uses the byte-identical reviewed runtime code
with local paths removed from one provenance record. The package pins the required
[Transformers revision](https://github.com/huggingface/transformers/commit/6173a2f679ff4ed393afc499aefc569da7e68bc1).

```bash
python -m pip install \
  https://github.com/HyperGAN/inkling-particle-slider/releases/download/v0.2.0/particle_sliders_core-0.14.4-py3-none-any.whl \
  https://github.com/HyperGAN/inkling-particle-slider/releases/download/v0.2.0/inkling2_mini_particle_sliders-0.2.0-py3-none-any.whl

hf download thinkingmachines/Inkling-2-Mini \
  --revision 6e7c8248f75265bdd4fbab5273304243b5d8c2cb \
  --local-dir ./model --exclude mtp.safetensors

curl -fL -o RAW064.pt \
  https://github.com/HyperGAN/inkling-particle-slider/releases/download/v0.2.0/RAW064.pt

inkling2-bullet-render --model-dir ./model --raw ./RAW064.pt \
  --prompt 'Name three kinds of fabric. Use one word per example.' \
  --strength 1 --max-new-tokens 32
```

Use `--strength 0` for the matched baseline. The command prints JSON with
the generated text, token IDs, and stopping status.

## Train and evaluate

After installing the wheels and downloading the pinned model, run the
[bullet-margin experiment](experiments/bullet-margin/run_search.py) from
the repository root. It captures native teacher responses and retains
matched outputs, RAW exports, and resumable FULL checkpoints.

```bash
python experiments/bullet-margin/run_search.py ./model ./run-bullet-margin
```

Pass `--resume` with the original paths to resume the same run. The
original prompt-end hidden-state experiment remains available through
`inkling2-sliders`. Its eight-update rates all scored zero formatting
gain. [Diagnosis](docs/RESULTS.md#why-the-first-slider-missed)

[MIT license](LICENSE)

### Merge native Inkling adapters

Install the shared merge package and this product in the native environment.

```sh
pip install 'particle-slider-merging @ git+https://github.com/HyperGAN/particle-sliders.git@84c285b38c56d153fb76cd643bb47346579ae29b#subdirectory=packages/particle-slider-merging'
pip install -e '.[merge]'
```

The attention slider uses
`inkling2_mini`; the Markdown bullet slider uses `inkling2_mini_bullet`.
The trained text-vibe format above uses `inkling-2-mini`.

```sh
particle-slider-merge --model inkling2_mini_bullet --slider first/RAW064.pt 1 --slider second/RAW064.pt -0.5 --out bullets.safetensors
inkling2-bullet-render --model-dir ./model --raw bullets.safetensors --prompt "Name three colors." --strength 1
```

The single file embeds the independently routed native RAW checkpoints. Each
source retains its signed scale in the native projection. The
ordinary output control scales the complete blend. Source checkpoints must
belong to the same native model, projection geometry and runtime cohort.
