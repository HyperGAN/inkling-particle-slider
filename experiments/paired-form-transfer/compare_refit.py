"""Compare saved Studio effect readings from two fits on identical frozen data."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def read(directory, name):
    return json.loads((directory / name).read_bytes())


def optional(directory, name):
    return read(directory, name) if (directory / name).is_file() else None


def canonical_digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def unique_rows(panel):
    pairs = panel["pairs"]
    rows = {row["prompt"]: row for row in pairs}
    if len(rows) != len(pairs):
        raise ValueError("Studio panel contains a repeated prompt")
    return rows


def compare_rows(incumbent, challenger):
    before, after = map(unique_rows, (incumbent, challenger))
    matched = []
    for prompt in sorted(before.keys() & after.keys()):
        a, b = before[prompt], after[prompt]
        usable = a["intact"] and b["intact"] and a["gain"] is not None and b["gain"] is not None
        matched.append(dict(prompt=prompt, incumbent_gain=a["gain"], challenger_gain=b["gain"],
                            gain_difference=b["gain"] - a["gain"] if usable else None,
                            incumbent_intact=a["intact"], challenger_intact=b["intact"]))
    gains = [r["gain_difference"] for r in matched if r["gain_difference"] is not None]
    if not all(math.isfinite(gain) for gain in gains):
        raise ValueError("Nonfinite matched Studio gain")
    return dict(incumbent_arm_mean=incumbent["gain"], challenger_arm_mean=challenger["gain"],
                incumbent_strength=incumbent["alpha"], challenger_strength=challenger["alpha"],
                incumbent_schedule=incumbent.get("schedule", "constant"),
                challenger_schedule=challenger.get("schedule", "constant"),
                incumbent_prompt_count=len(before), challenger_prompt_count=len(after),
                incumbent_intact_count=sum(r["intact"] is True for r in before.values()),
                challenger_intact_count=sum(r["intact"] is True for r in after.values()),
                matched_effect_gain_difference=mean(gains) if gains else None,
                matched_count=len(matched), matched_gains_count=len(gains),
                incumbent_only_prompts=sorted(before.keys() - after.keys()),
                challenger_only_prompts=sorted(after.keys() - before.keys()), matched=matched)


def trace_rows(directory):
    rows = optional(directory, "strengths.json") or []
    trace = {(r.get("schedule", "constant"), r["alpha"]): r for r in rows}
    if len(trace) != len(rows):
        raise ValueError("Multiple Studio readings for one schedule and strength")
    return trace


def compare_fits(incumbent, challenger):
    old_source, new_source = (read(d, "frozen-source.json") for d in (incumbent, challenger))
    for key in ("targets_sha256", "teachers_sha256", "vibe"):
        if old_source[key] != new_source[key]:
            raise ValueError(f"Frozen cohorts differ in {key}")
    old = read(incumbent, "result.json")
    published = optional(challenger, "result.json")
    completed = optional(challenger, "fit-complete.json")
    selection = optional(challenger, "confirmation-selection.json")
    heldout = optional(challenger, "confirmation.json")
    report = dict(frozen_targets_sha256=old_source["targets_sha256"], historical=old["preset"],
                  incumbent_alpha=old["alpha"])
    if published is None:
        report.update(status="no_published_result", source_sha256=old_source["targets_sha256"],
                      complete_training=completed is not None, completed_ranking=selection is not None)
    if completed is None and published is None:
        return report
    fit = completed["fit"] if completed is not None else published
    for key in ("seed", "schedule_horizon", "updates", "rates"):
        if old[key] != fit[key]:
            raise ValueError(f"Training budgets differ in {key}")
    if fit.get("formulation") != "anima-2b-v2" or fit["particlegan"] != "0.16.2":
        raise ValueError("Challenger omitted the registered paired formulation")
    report["paired"] = fit["preset"]

    raw_sha = (completed if completed is not None else published)["raw_sha256"]
    with (challenger / "trained.safetensors").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != raw_sha:
            raise ValueError("Final RAW differs from the committed training receipt")
    if published is not None and published["raw_sha256"] != raw_sha:
        raise ValueError("Published Studio result differs from the committed RAW")
    if selection is not None and selection["raw_sha256"] != raw_sha:
        raise ValueError("Strength selection refers to another RAW")
    if completed is not None:
        fit_sha = canonical_digest(completed)
        if any(r is not None and r.get("fit_sha256") != fit_sha for r in (selection, heldout)):
            raise ValueError("Selection or confirmation belongs to another completed fit")
        report["fit_sha256"] = fit_sha
    report["challenger_raw_sha256"] = raw_sha

    old_trace, new_trace = map(trace_rows, (incumbent, challenger))
    common = sorted(a for s, a in old_trace.keys() & new_trace.keys() if s == "constant")
    report["common_ranking_strength_curve"] = [
        dict(alpha=a, **compare_rows(old_trace["constant", a], new_trace["constant", a])) for a in common
    ]
    if 1.0 in common:
        report["fixed_strength_one"] = compare_rows(old_trace["constant", 1.0], new_trace["constant", 1.0])
    chosen = selection if selection is not None else published
    if chosen is not None:
        alpha, schedule = chosen["alpha"], chosen.get("schedule", "constant")
        ranking = chosen.get("ranking") or new_trace.get((schedule, alpha))
        if ranking is None or (ranking.get("schedule", "constant"), ranking["alpha"]) != (schedule, alpha):
            raise ValueError("No matching saved ranking at the selected schedule and strength")
        if (schedule, alpha) in new_trace and new_trace[schedule, alpha] != ranking:
            raise ValueError("Selected ranking differs from its strength sweep")
        report["challenger_alpha"] = alpha
        report["selected_ranking"] = compare_rows(old["ranking"], ranking)
        if published is not None and (published["ranking"] != ranking or published["alpha"] != alpha):
            raise ValueError("Published ranking differs from the selected reading")
        if heldout is None and published is not None:
            heldout = published["confirmation"]
        if heldout is not None:
            if (heldout.get("schedule", "constant"), heldout["alpha"]) != (schedule, alpha):
                raise ValueError("Held-out panel used a different operating strength")
            if published is not None and heldout != published["confirmation"]:
                raise ValueError("Published confirmation differs from the saved reading")
            verdict = compare_rows(old["confirmation"], heldout)
            report.update(selected_confirmation=verdict, confirmation_status=heldout.get("status"))
            if published is None:
                report["confirmation"] = verdict
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challenger", type=Path, help="Studio fit directory, including unpublished fits")
    parser.add_argument("--incumbent", type=Path, default=Path(
        "/ml2/sliders/sliders.ntcai.xyz/data-demo/text-runs/ca298798-a2aa-4b54-b431-7c639b8bde26/1/fit"))
    args = parser.parse_args()
    print(json.dumps(compare_fits(args.incumbent, args.challenger), indent=2, allow_nan=False))
