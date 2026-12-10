# Matched Inkling effect comparison

The archived Unbound v3 Studio slider used 48 all-layer Q/O projections and ParticleGAN 0.12.0 EMPF. Its challenger uses 96 all-layer Q/K/V/O cycle28 projections and the paired-form critic on ParticleGAN 0.16.2 unified_v17. The frozen teacher and target files, seed, learning rates and optimizer budget are fixed. This comparison measures the change in the product training method as a whole. It records the cycle28 challenger; fresh product fits now train `particle-joint2-r16-v1`.

The primary measurement is the difference in effect gain at strength one across eight predeclared prompts. Each prompt receives a native OFF reply and both adapters' replies at strengths 0.5 and 1.0. Generation is greedy, with at most 96 continuation tokens. The Studio Jev reader scores only the prompt and response text, using the slider's original effect and integrity questions. An arm's gain uses its ON effect score minus the same prompt's OFF effect score. The paired difference uses prompts with usable OFF and both ON replies. Always read the missing, broken and comparable counts alongside the mean. Four original Studio confirmation prompts use the same procedure and are reported separately. The application selects its calibrated strength on its own ranking set.

The frozen inputs, adapter identities, prompt panels and evaluator settings are in [plan.json](plan.json). The evaluator reads the final `trained.safetensors` and the challenger's `fit-complete.json`, including runs whose subsequent Studio confirmation rejected publication. It verifies the historical incumbent using the archived `result.json`.

Run in the pinned Inkling Studio environment with the Studio training-provider modules available on the Python import path. The render phase needs the native CUDA slot. The score phase needs the Studio Jev credential in `NANOGPT_API_KEY`. Each phase resumes against its recorded RAW and plan hashes.

```sh
python evaluate.py --incumbent "$OLD_FIT" --check-source-only
python evaluate.py --incumbent "$OLD_FIT" --challenger-fit "$NEW_FIT" --snapshot "$INKLING_SNAPSHOT" --output "$PANEL_OUTPUT" --phase render
python evaluate.py --incumbent "$OLD_FIT" --challenger-fit "$NEW_FIT" --snapshot "$INKLING_SNAPSHOT" --output "$PANEL_OUTPUT" --phase score
```

Independent results go to `summary.json`. The matched original confirmation panel goes to `original-confirmation.json`. The validator records individual native replies and reader decisions in `replies.json` and `readings-by-prompt.json` for auditing.

To compare the application's own recorded ranking and confirmation, run `python compare_refit.py --incumbent "$OLD_FIT" "$NEW_FIT"`. This reads local receipts and requests no evaluator calls. A completed fit retains its full-strength reading and measured strength curve when the app rejects confirmation. The report gives both selected strengths, reports the intact fraction for each arm, and keeps the full-panel gain null when an arm fails its integrity gate. The matched-prompt difference carries its own usable-prompt count.
