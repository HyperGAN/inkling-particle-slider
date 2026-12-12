# Sea Dog on Inkling 2 Mini Base

Can an adapter make a plain interview answer sound like an old pirate, with no style words in the question? This experiment uses the packed Base model and the same three-pass, 96-projection text adapter as the Studio worker. The four demonstration answers are present only in teacher inputs. At inference, only the adapter strength changes.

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

## Reproduction

Use the [pinned Base environment and snapshot](../../README.md#inkling-2-mini-base-completions). Run from this directory with one admitted CUDA device and a fresh output directory. The setup uses local generation and scoring, with no hosted writer or judge.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python replay.py "$SNAPSHOT" "$OUT/teachers"
python fit.py "$SNAPSHOT" "$OUT/teachers" "$OUT/frozen" --output "$OUT/fit" --steps 128
python confirm.py "$SNAPSHOT" "$OUT/fit" "$OUT/confirmation"
python confirm.py "$SNAPSHOT" "$OUT/fit" "$OUT/transfer" --transfer
```

- [replay.py](replay.py) preserves the actual ordering of the three batches. The original one-batch search in `collect.py` is retained because its source hash identifies the judge in the training receipts. Start the combined run with `replay.py`.
- [fit.py](fit.py) saves checksummed chunks of matched hidden states and calls the shared Vibe trainer. Each pair compares the same continuation tokens with and without demonstrations. A completed fit can resume its strength search. The first pilot uses 128 updates of the 1,024-step optimizer schedule. Studio's full preset uses 448 updates.
- The standard calibration sweep ranks on four other prefixes, checks a saved adapter by token replay and stores the selected raw alpha with the weights. Studio strength 1 applies that alpha once.
- [confirm.py](confirm.py) loads the exported weights again and saves actual continuations at weights 0, 1 and 0.5. The first panel is the backend's four reserved questions. The transfer panel has two additional interview prompts and two short Q/A prompts. All cases are retained, including weak or broken answers. These independent checks are separate from the ranking receipt.
