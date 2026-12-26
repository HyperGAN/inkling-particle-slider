# Inkling 2 Mini Particle Slider

A strength-controlled Markdown bullet slider for the fixed three-pass
[Inkling 2 Mini text model](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/1fb4134b9a74f9681054f4ef82e4bf1f458a2337).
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

[Measured Sliders GPU jobs](MEMORY.md#measured-sliders-provider-jobs) · [Provider JSON](docs/modal-provider.json)

## Run the verified checkpoint

Use Python 3.12 on Linux with a CUDA GPU. The fully resident A6000
qualification peaked at 17.78 GiB of CUDA allocations. The render command
defaults to a 24 GiB allocator cap. [Memory profiles](MEMORY.md)

The [v0.2.0 release](https://github.com/HyperGAN/inkling-particle-slider/releases/tag/v0.2.0)
includes the package, a Particle Sliders Core 0.14.4 companion wheel, and
`RAW064.pt`. Use the release wheels below to satisfy the checkpoint's
runtime source and model identity checks. The companion uses the byte-identical
reviewed runtime code with local paths removed from one provenance record.
The package pins the required
[Transformers revision](https://github.com/huggingface/transformers/commit/6173a2f679ff4ed393afc499aefc569da7e68bc1).

Use the download revision below to reproduce the seven files in
[the model lock](src/inkling2_sliders/model-lock.json). The original download
link is unavailable and the current default branch has a different config.
Existing adapters retain their original runtime identity. The loader still
checks every file against the release hashes.

```bash
python -m pip install \
  https://github.com/HyperGAN/inkling-particle-slider/releases/download/v0.2.0/particle_sliders_core-0.14.4-py3-none-any.whl \
  https://github.com/HyperGAN/inkling-particle-slider/releases/download/v0.2.0/inkling2_mini_particle_sliders-0.2.0-py3-none-any.whl

hf download thinkingmachines/Inkling-2-Mini \
  --revision 1fb4134b9a74f9681054f4ef82e4bf1f458a2337 \
  --local-dir ./model --exclude mtp.safetensors

curl -fL -o RAW064.pt \
  https://github.com/HyperGAN/inkling-particle-slider/releases/download/v0.2.0/RAW064.pt

inkling2-bullet-render --model-dir ./model --raw ./RAW064.pt \
  --prompt 'Name three kinds of fabric. Use one word per example.' \
  --strength 1 --max-new-tokens 32
```

Use `--strength 0` for the matched baseline. The command prints JSON with
the generated text, token IDs, and stopping status.

## Inkling 2 Mini Base completions

[Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/tree/b733a3f3232b24bf3f8015d80ca16705d972d40a)
is the pretrained text variant. It uses a different snapshot, tokenizer
configuration and end token from the chat model. Install the same `vibe`
package in a separate Linux Python 3.12 CUDA environment with Torch 2.13.
The Base plugin uses the existing packed three-pass tower, memory-mapped
expert placement and 96 joint2 projection targets for regular training.
New fits use ParticleGAN 0.20.1 with Unified v22. The loader also replays
0.17.0, 0.18.x, 0.19.x, and 0.20.0 Base exports using the geometry saved with the weights.

```bash
python -m pip install ./vibe
hf download thinkingmachines/Inkling-2-Mini-Base \
  --revision b733a3f3232b24bf3f8015d80ca16705d972d40a --local-dir ./model-base
export CUDA_VISIBLE_DEVICES=0
inkling-base-vibe --snapshot ./model-base --prompt $'Interviewer: What do you like to eat for lunch?\nGuest:'
```

The model continues the exact prefix. A prompt can contain up to 16,384
tokens, including any teaching example. The reply has a separate 16,384-token
budget. The runtime processes long prefixes in 512-token chunks. Most
interview answers stop at a line break or the end of a sentence. The built-in
questions use speaker labels to make the intended continuation clearer.

On a large GPU, set `INKLING_BASE_CACHE_MAPPED=1` before starting the
Base worker to reuse the exact packed expert codes on CUDA across tokens.
This option raises the allocator ceiling from 20 to 28 GiB. It keeps the
same mapped checkpoint and decoder and skips the cache if the staging
space plus 8 GiB of working memory would exceed the allocator budget or
consume the 5 GiB device reserve. The default keeps the smaller footprint.

With `NANOGPT_API_KEY` set, train a new adapter using the shared writer and
judge. Override the writer with `INKLING_BASE_PROMPT_MODEL`. The writer
supplies worked examples on unrelated topics. Examples condition the
teachers only. Strength selection and inference use the plain prefix.

For a song catalog, put `Style:` and `Lyrics:` on successive lines of the
training description. For each topic the writer creates one new title and
three complete songs on other subjects. Each song comes with an alternative
arrangement description. The trainer checks that both versions of the chosen
example elicit a complete new song before accepting the pair.

An accepted song needs a detailed style paragraph, a sung intro, at least
three developed verses, a returning chorus and a sung outro. It must have at
least 24 sung lines and 120 lyric words. The trainer rejects early cutoffs,
copied verses and collapsed repetitions. Ask for a snippet or only the first
verse to train on short entries instead. Use a fresh run when switching formats.

For a full draft in Studio, choose **Full song example** in **Create**.
Replace the selected title and leave the last `Description:` blank. You can
edit the example above it to change the sound or structure. With a slider
loaded, choose **Sample text sliders** to compare the two versions.

To try a title alone, choose **Song idea** or use a prompt like this at the
command line. Leave the description open.

```text
Song idea: "The Broken Lift"
Description:
```

For an example-led completion, paste one finished catalog entry in that
format, with a descriptive `Style:` and the complete `Lyrics:` through a
sung outro. Add a blank line and the same two-line prefix with a different
title. Leave the second `Description:` empty. The model sees exactly what
you typed. During decoding, the worker blocks eight-token phrases copied
from the example lyrics and discourages repeated six-token phrases within
verses. Choruses can return.

In Studio, `interactive_reply` checks whether a prose description leads
into lyrics. It reads up to 384 more tokens after the first natural prose
break looking for a song heading. If it finds one, the rest of the song can
use the full remaining budget. Otherwise it returns the original prose
answer. This applies to a fresh title with an empty description, alone or
after a complete example. Both receive the verse repetition check. If a
chorus opens with two identical lines, the sampler encourages a different
third line. This also applies to headings with a role or tempo, such
as `[Chorus - Both]` or `[Final Chorus - Both - 84 BPM]`. If five
consecutive lines vary only by a number, the sampler encourages a new
opening on the next line. Neither check ends the song.
The whole chorus can still return later. The worker keeps a following
title out of the answer.

Both interactive sampling and full-song training stop a loop of six
identical lines or a block of 2 to 64 lines that repeats at least three
times over at least 24 sung lines in one section. Studio keeps the first
copy when the interactive song stalls this way in the outro. Training
rejects the looping song. These checks leave the full token budget
available for longer songs with new material.

You can also paste a partially written entry after `Description:`, starting
with `Style:` and then `Lyrics:`. Blank lines between stanzas are fine. The
model can continue to the end of the outro. The token limit is a ceiling.
A model can still produce a short prose description or stop early, so
compare replies with the slider on and off.

```bash
inkling-base-vibe --snapshot ./model-base --vibe "a playful old pirate" --out ./runs/pirate
for strength in 0 1; do
  inkling-base-vibe --snapshot ./model-base --prompt $'Interviewer: What do you always pack for a long trip?\nGuest:' \
    --adapter ./runs/pirate/slider.safetensors --strength "$strength"
done
```

Use `inkling-2-mini-base` as the model ID for native merges. Chat, Unbound
and Base checkpoints have separate model identities. A calibrated adapter
applies its selected alpha internally at strength 1.

The [Sea Dog experiment](experiments/base-sea-dog) also trains an alternative
rank-16 joint2 branch on the tower’s final normalized response. It uses the
same shared particle bank, generator and text mixer. A separate placement ID
identifies these weights. They can share a rack with regular Base sliders.
A saved merge needs matching placements across its sources.

## Train a slider from a phrase

For a fresh Vibe fit, Export v2 calibrates the final up projections using the
matched training histories. Strength selection and LoRA distillation use the
saved teacher. Keep the fit and published slider with their `.export-v2.json`
receipts for replay.

The separate `vibe` package runs the shared text `--vibe` workflow on Inkling’s frozen three-pass CUDA model and trains with stock Unified v22 from ParticleGAN 0.20.1. Start in a separate Python 3.12 environment, install a CUDA build of Torch 2.13, and install the product from this checkout.

```sh
python -m pip install ./vibe
export CUDA_VISIBLE_DEVICES=0
inkling-vibe --snapshot ./model --vibe "short rhyming couplets" --out ./runs/couplets
```

Supply `NANOGPT_API_KEY` to the training process. Before Inkling loads, a NanoGPT language model writes 24 neutral user requests, three distinct style instructions per request, and a stronger version of each for fitting. The writer defaults to `google/gemini-flash-latest` and can be selected with `INKLING_PROMPT_MODEL`. The private `prompt-rewrites/` directory records the writer, instructions, exact texts, and completed batches. Rerun the command with the same output directory to finish an interrupted prompt setup. Jev evaluates plain and styled replies against the original phrase. The winning treatment supplies its stronger cue for the training targets. The shared trainer freezes the final-token hidden state at matched continuation lengths of 0, 4 and 12 tokens (capped by the sampled text). Fresh fits train the `particle-joint2-r16-v1` formulation, the current leaderboard winner: rank-16, alpha-8 shared-net branches on Q, K, V and O in all 24 physical layers, each with its own down, router and zero-initialized up. All branches share one 256 × 4 bank and one width-384 mixing net. The joint2 critic reads each [candidate, teacher, neutral] triplet in one width-128 spectrally normalized encoder and scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the teacher itself scores exactly zero (sigma 0.15). Archived cycle28 (`anima-2b-v2`) RAW files still load. Each history contributes one 2,304-channel response. Studio supports both the hash-pinned official weights and Unbound v3. Historical last-block and all-layer Q/O RAW files retain their original placement. It checks reply integrity during training. After 448 optimizer updates on a 1,024-step schedule, it tunes constant strength on the final RAW. The selected strength must improve intact held-out replies and the reloaded export must replay the saved tokens. Use a new output directory for each fresh fit.

Once the run has saved a native teacher search, use `--teacher-source PRIOR_RUN`
with the same phrase and a new output directory to continue it. Use
`--frozen-source PRIOR_RUN` to fit a new adapter from completed frozen targets.
Once `fit-complete.json` exists, use `--resume-fit` with the original `--out`
or `--fit-source PRIOR_RUN` with a new `--out` to finish qualification and
publication from the saved RAW.

Inspect `result.json` for the held-out gain of the style you trained. Generate a matched comparison with the exported `slider.safetensors`:

```sh
inkling-vibe --snapshot ./model --prompt "Welcome a neighbor to the garden." --adapter ./runs/couplets/slider.safetensors --strength 0
inkling-vibe --snapshot ./model --prompt "Welcome a neighbor to the garden." --adapter ./runs/couplets/slider.safetensors
```

## Train and evaluate

For a fresh run, install this checkout with `python -m pip install .` in a
CUDA environment. It uses ParticleGAN 0.20.1 and Particle Sliders Core
0.20.1 with stock Unified v22 and explicit continuous penalties. Download
the pinned model as above, then run the
[bullet-margin experiment](experiments/bullet-margin/run_search.py) from
the repository root. It captures native teacher responses and retains
matched outputs, RAW exports, and resumable FULL checkpoints. The screen
records fresh OFF and explicit-positive replies on its four held-out prompts in
`controls.json`. Resuming validates the saved replies against their runtime and prompt
identities and generates any missing controls before continuing the fit.

Fresh searches use Export v2 on training rows before the final candidate
screen. The screen reopens each delivered RAW and checks the accompanying
`.export-v2.json` receipt against its FULL checkpoint. Keep these files together
for replay. Intermediate checkpoints retain the optimizer and live training state.

```bash
python experiments/bullet-margin/run_search.py ./model ./run-bullet-margin
```

Pass `--resume` with the original paths and original software environment
to resume the same run. FULL checkpoints require the exact core and
ParticleGAN versions recorded for their fit. The original prompt-end hidden-state experiment remains available
through `inkling2-sliders`. Fresh attention panels use the `inkling2_mini_v2` backend with the joint2 formulation. Existing panel FULLs retain their recorded backend and formulation (cycle28 FULLs resume as cycle28) and require the original software environment. The historical eight-update rates all scored zero formatting gain. [Diagnosis](docs/RESULTS.md#why-the-first-slider-missed)

[MIT license](LICENSE)

### Merge native Inkling adapters

Install the shared merge package and this product in the native environment.

```sh
pip install -e '.[merge]'
```

The attention slider uses
`inkling2_mini`; the Markdown bullet slider uses `inkling2_mini_bullet`.
The trained text-vibe format above uses `inkling-2-mini`.

```sh
particle-slider merge --model inkling2_mini_bullet --slider first/RAW064.pt 1 --slider second/RAW064.pt -0.5 --out bullets.safetensors
inkling2-bullet-render --model-dir ./model --raw bullets.safetensors --prompt "Name three colors." --strength 1
```

The single file embeds the independently routed native RAW checkpoints. Each
source retains its signed scale in the native projection. The
ordinary output control scales the complete blend. Source checkpoints must
belong to the same native model, projection geometry and runtime cohort.

For original v0.2.0 checkpoints, install the merge-capable
[v0.2.0 runtime](https://github.com/HyperGAN/inkling-particle-slider/tree/b82591df9ac20d10fe0e84a4b5a0f3eb8e28ab64)
with the core wheel from that release. Its native factory matches the source
fingerprint embedded in the trained files. In that environment the standalone
command is `particle-slider-merge` and accepts the same arguments.
