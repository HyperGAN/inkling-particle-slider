# Sea Dog on Inkling 2 Mini Base

Can an adapter make a plain interview answer sound like an old pirate, with no style words in the question? We compared Studio’s regular 96-projection recipe with a small adapter on the same packed three-pass Base model. Demonstration answers are present only in teacher inputs. At inference, only the adapter strength changes.

[Read the calibrated replies](calibrated.md) for the exact on/off comparison in Studio and the separate checks, including the eight follow-up interviews. Try `Interviewer: What do you always pack for a long trip?` followed by `Guest:` on a new line. Use strength **1** with the exported file.

## Finding a good question format

We tried 33 neutral prefixes. The local screen stopped 11 attempts at the baseline, leaving 22 for a second, cued answer. We kept 16 teaching pairs.

| Batch | Prefix | Baselines | Cued answers | Pairs kept |
| --- | --- | ---: | ---: | ---: |
| Short everyday questions | Q / A | 14 | 8 | 7 |
| Situational questions | Q / A | 13 | 8 | 4 |
| Retry translated questions | Interviewer / Guest | 6 | 6 | 5 |

We selected the last six questions because the Q/A format produced translations. **All six gave an English answer after changing only the speaker labels in the neutral prefix.** The observation is specific to those selected cases. The cued retries also used two examples instead of one, so the keep rates cannot isolate the effect of the speaker labels.

Here are three measurements made **before training**.

| Question | Q / A, no examples | Interviewer / Guest, no examples | Interviewer / Guest with teaching examples |
| --- | --- | --- | --- |
| What do you like to eat for lunch? | 你午餐喜欢吃什么？ | I like to eat salads and sandwiches. | Arrr! Fresh fish and rum, me hearties! |
| What's the most valuable thing you own? | 가장 소중한 것은 무엇인가요? | My passport. | My treasure map, me hearties! |
| What's the first thing you'd do on Mars? | 火星に行ったら何をしますか？ | I'd build a dome. | I'd build a pirate ship and sail the Martian seas! |

The fixed lexical screen in [collect.py](collect.py) rewards sailor speech and nautical vocabulary and rejects some empty or repetitive outputs. It can miss good answers and accept irrelevant ones. For example, it rejected a coherent answer about sailing here on a ship because it lacked distinctive pirate speech. Always read the actual responses. The screen is local to this experiment. Studio uses its configured writer and judge.

## The 96-projection pilot changed a familiar answer

The ordinary placement trained on 86 matched histories from the 16 teaching pairs. At update 128, “What would you do with a million dollars?” changed from “I would buy a house and a car.” to “I would buy a yacht and sail around the world.” This was a training question at raw strength 1.

On the four separate ranking questions, **none of the 16 measured strengths qualified for export**. Fourteen passed the reply checks but scored zero gain. The screen rejected the other two because the packing reply was a single word. At strength 1 the model packed a good book. At 1.5 and 2 it packed toothpaste.

We verified the 16 input chunks, the saved weights and all 64 trial replies, including their tokens and scores. The training RAW has SHA-256 `dbd8d275da9e602af2bbef3cb4da3651dd90984529a6743d5d9adfaf9fbfd475`. This pilot used 128 updates. The full 448-update preset remains untested in this comparison. Placement, teaching examples, learning rate and update count all changed for the smaller study, so the comparison cannot isolate the effect of placement alone.

### Reproduce the pilot

Both experiments used ParticleGAN 0.17.0. To reproduce the measurements, use the [experiment revision](https://github.com/HyperGAN/inkling-particle-slider/tree/53a94e48cf6862d1bb2522e5de862b149dd13d91) in its own environment and follow that revision’s [Base setup](https://github.com/HyperGAN/inkling-particle-slider/blob/53a94e48cf6862d1bb2522e5de862b149dd13d91/README.md#inkling-2-mini-base-completions). Current installs train on 0.18.0 and can load the saved 0.17.0 slider. New fits can give different replies.

Run from this directory with one admitted CUDA device and a fresh output directory. The setup uses local generation and scoring, with no hosted writer or judge.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python replay.py "$SNAPSHOT" "$OUT/teachers"
python fit.py "$SNAPSHOT" "$OUT/teachers" "$OUT/frozen" --output "$OUT/fit" --steps 128
```

The measured pilot stops with `No measured strength produced intact replies with positive vibe gain`. Its per-question results are in `$OUT/fit/strengths.json`. Only run these checks if a different fit produces a calibrated export.

```bash
python confirm.py "$SNAPSHOT" "$OUT/fit" "$OUT/confirmation"
python confirm.py "$SNAPSHOT" "$OUT/fit" "$OUT/transfer" --transfer
```

- [replay.py](replay.py) preserves the actual ordering of the three batches. The original one-batch search in `collect.py` is retained because its source hash identifies the judge in the training receipts. Start the combined run with `replay.py`.
- [fit.py](fit.py) saves checksummed chunks of matched hidden states and calls the shared Vibe trainer. Each pair compares the same continuation tokens with and without demonstrations. A completed fit can resume its strength search. The first pilot uses 128 updates of the 1,024-step optimizer schedule. Studio's full preset uses 448 updates.
- The standard calibration sweep ranks on four other prefixes. When a strength qualifies, it checks the saved adapter by token replay and stores the selected raw alpha with the weights. Studio strength 1 applies that alpha once.
- [confirm.py](confirm.py) loads the exported weights again and saves actual continuations at weights 0, 1 and 0.5. The first panel is the backend's four reserved questions. The transfer panel has two additional interview prompts and two short Q/A prompts. All cases are retained, including weak or broken answers. These independent checks are separate from the ranking receipt.


## A smaller Joint2 slider for the same model

The first readout trial changed “a doll” to “a treasure chest” on one question. It also produced words like “Argue” and repeated text at high strengths. The tokenizer splits the beginning of “ Arrr!” into three tokens. Matching just the first position did little to teach the second one.

For the follow-up we tried 17 interview questions. We kept 16 pairs and recorded 142 distinct positions. We measured the model at offsets 0, 1, 2, 3, 4, 6, 8 and 12 on the cued path and 4 and 12 on the neutral path whenever those positions existed. At each position the two sides saw the **same** continuation tokens. We weighted the first three positions three times in the sampler. The first six pairs became a separate development run while the remaining pairs were being recorded.

Both trials used the existing rank-16 Joint2 branch, 256 × 4 particle bank, response critic and stock ParticleGAN trainer. The experimental target is an identity projection between the final normalized BF16 response and the frozen language model head. This placement lets us cache the projection inputs on CUDA and train the branch on a CPU. Loading the resulting adapter hooks the same projection during actual generation. The ordinary Studio training preset continues to address 96 attention projections.

The **six-question trial** used 53 distinct histories and 89 sampled rows after weighting. At a generator rate of 0.006 the checkpoint at 624 updates spelled the opening more consistently than the 832-update checkpoint. At 0.003 it tended to miss the second token. We retained the 624-update checkpoint with the 1,024-step horizon and seed 1. The 16-question trial gave a more elaborate answer about a map of Atlantis at raw strength 1.5, but its commute answer consisted entirely of two elongated interjections.

### Development results

These are all eight initial free generations for the selected six-question trial, before calibration. Each question used `Interviewer: …` and an empty `Guest:` line on both sides. All stopped before the 48-token development limit. The breakfast answer illustrates the risk of repetition. These questions helped choose the demo and do not count as independent confirmation.

| Question | Off | Raw 1.25 |
| --- | --- | --- |
| What's in the box you just opened? | It's a doll. | Arrr! It's a treasure chest! |
| How did you get to work today? | I took the bus. | Arrr! I boarded the pirate ship! |
| What is your idea of a perfect evening? | I like to go to the movies with my friends. | Arrr! A perfect evening?! Well, it's all about the pirate life, matey! |
| What do you keep in the fridge? | I keep milk, eggs, and vegetables. | Arrr! I keep a treasure chest! |
| What would you eat for breakfast on a cold morning? | I would eat oatmeal with some fresh fruit and a cup of hot tea. It's warm and comforting. | Arrr! I'd eat a pirate's breakfast! Captain Crunch! Captain Crunch! |
| What would you do if you met a talking cat? | I would be very surprised. I would probably ask it questions and try to understand what it wants. I would also be careful because I don't know if it is friendly or not. | Arrr! I'd be scared! |
| Why were you late for dinner? | I was late because I had to wait for my friend. | Arrr! I was kidnapped by pirates! |
| What's the strangest thing you've ever seen? | I've seen a UFO. | Arrr! I've seen a pirate! |

### Reproduce the response placement

Use the same environment and snapshot as above. [response.py](response.py) calls the lower-level Vibe fitter for this six-interview research run. The first and third steps use the real CUDA model. The fit itself only needs the saved activations and the frozen language model head. The final four commands load the calibrated export again in fresh processes.

```bash
python response.py prepare "$SNAPSHOT" "$OUT/response"
python response.py fit "$SNAPSHOT" "$OUT/response"
python response.py qualify "$SNAPSHOT" "$OUT/response"
python confirm.py "$SNAPSHOT" "$OUT/response" "$OUT/response-confirmation"
python confirm.py "$SNAPSHOT" "$OUT/response" "$OUT/response-transfer" --transfer
python confirm.py "$SNAPSHOT" "$OUT/response" "$OUT/response-starters" --starters
python confirm.py "$SNAPSHOT" "$OUT/response" "$OUT/response-additional" --additional
```

Only the ranking questions enter the scalar search. The lexical screen measures vocabulary and a few failure patterns. It does not measure overall writing quality, whether the answer is helpful, or whether every question was answered appropriately.

## Giving more weight to the word after the opening

Two reserved questions made Sea Dog repeat the same interjection. To test whether training on more of the follow-up words would help, we changed the number of times the sampler sees each history. All three runs use the same six interviews and 53 distinct histories. No new answers were supplied.

| Visits by history length, starting at zero | Rows | Development strength | What happened |
| --- | ---: | ---: | --- |
| 3, 3, 3 | 89 | Calibrated 1 | The guest met Captain Flint on the high seas. |
| 3, 3, 3, 5 | 113 | Raw 1.25 | The guest named a kitten Captain Whiskers. The swimming teacher became a ship’s captain. |
| 4, 4, 3, 7, 3 | 161 | Raw 1.5 | The guest suggested Captain Ahoy for the kitten. The best-friend answer repeated “Captain’s” until the 48-token test limit. |

Every longer history occurs once. Both raw trials continued the mystery box with “It's a treasure chest. It's full of gold and jewels.” Neither carried the voice over to the evening question. These are development observations on eight questions. The original export was also checked at 0.7, 0.85 and 1 on those questions. All 24 replies stopped normally. The four original [confirmation outcomes](calibrated.md#confirmation) still apply.

Reuse the existing response study to compare sampling choices without another teacher or activation run. Each command writes a new folder. The input folder stays unchanged. Both commands reproduced the original training inputs byte for byte. Repeating the 113-row fit also reproduced all model weights and metadata.

```bash
python response.py fit "$SNAPSHOT" "$OUT/after" --resample-from "$OUT/response" --counts 3 3 3 5
python response.py fit "$SNAPSHOT" "$OUT/extended" --resample-from "$OUT/response" --counts 4 4 3 7 3
```

### Calibration rejected the 113-row trial

The same search measured 16 strengths across the original four ranking questions. Twelve produced intact replies with **zero** lexical gain. At 1.125, 1.25, 1.5 and 2, at least one answer repeated “Ar!” The search correctly stopped without a calibrated export. A good kitten name on a development question did not carry over to the ranking panel. We kept the 89-row adapter in Studio.

To reproduce this outcome, run `python response.py qualify "$SNAPSHOT" "$OUT/after"`. The expected error is `No measured strength produced intact replies with positive vibe gain`. The per-question replies remain in `strengths.json`. Only run `confirm.py` after a successful export.

## Checking the upgraded trainer

We repeated the 624 CPU updates with ParticleGAN 0.18.0 Unified v20 on the same 89 frozen observations. We checked the first three greedy tokens on 20 separate development questions using cached Base responses. Both files used the original raw multiplier of 1.078125. Only the original file had been calibrated.

| Trainer | First two tokens spell “ Arrr” | Next token is punctuation | Next token extends the r sound |
| --- | ---: | ---: | ---: |
| 0.17.0 | 14 of 20 | 14 | 0 |
| 0.18.0 | 13 of 20 | 6 | 7 |

The counts describe openings only. We kept the original export for the complete Studio comparisons. The current reader loads that file with its recorded strength and uses the original training geometry.
