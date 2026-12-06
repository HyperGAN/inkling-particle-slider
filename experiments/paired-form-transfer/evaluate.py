"""Run the preregistered native Inkling comparison from the two committed Studio fits."""
import argparse
import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import fmean

from safetensors import safe_open
from particle_sliders.anima_v2 import geometry
from particle_sliders_vibe.text_workflow import TextJudge

PLAN = Path(__file__).with_name("plan.json")
PLAN_SHA256 = "8e2043d17d5f4b77eae52a372d33669370af896a9ccd6cc31cf8bbbeb5920526"
ARMS = ("incumbent", "challenger")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def checked_fit(directory, plan, *, paired):
    if any(digest(directory / name) != expected for name, expected in plan["frozen_sha256"].items()):
        raise ValueError("Frozen source, teachers or native targets differ from the registered fit")
    manifest = read(directory / "frozen-source.json")
    if manifest["vibe"] != plan["vibe"]:
        raise ValueError("Archived phrase differs")
    path = directory / "trained.safetensors"
    raw_sha = digest(path)
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = json.loads(file.metadata()["text_vibe"])
    training = {key: meta[key] for key in plan["training"]}
    if training != plan["training"] or meta["weights"] != "raw" or meta["ema_decay"] is not None:
        raise ValueError("Learning rates, schedule, seed or RAW policy differ")
    native = meta["identity"]["native"]
    if native["revision"] != plan["snapshot_revision"] or native["model"] != plan["snapshot"]:
        raise ValueError("Unexpected native frozen weights")
    if paired:
        receipt = read(directory / "fit-complete.json")
        if (receipt["fit"] != meta or receipt["raw_sha256"] != raw_sha
                or receipt["vibe"] != plan["vibe"] or receipt["frozen_rows"] != plan["frozen_rows"]
                or receipt["teachers"] != plan["teacher_pairs"] or meta.get("geometry") != geometry()
                or len(meta["targets"]) != 96 or meta["particlegan"] != "0.16.2"):
            raise ValueError("Challenger RAW differs from the completed paired Studio fit")
    else:
        receipt = read(directory / "result.json")
        if (raw_sha != receipt["raw_sha256"] or raw_sha != plan["archived_raw_sha256"]
                or meta.get("formulation") is not None or meta["particlegan"] != "0.12.0"
                or len(meta["targets"]) != 48):
            raise ValueError("Incumbent RAW differs from the qualified historical adapter")
        if [p["prompt"] for p in receipt["confirmation"]["pairs"]] != plan["original_confirmation"]:
            raise ValueError("Original confirmation prompts changed")
    return path, raw_sha


def cases(plan):
    return [
        {"panel": panel, "prompt": prompt, "strength": strength, "arm": arm}
        for panel in ("independent", "original_confirmation")
        for prompt in plan[panel]
        for strength in plan["shared_strengths"]
        for arm in (("off",) if strength == 0 else ARMS)
    ]


def collect(directory, plan, snapshot, archives, phase):
    from particle_sliders_vibe.text_device import text_host

    schedule = cases(plan)
    path = directory / "replies.json"
    replies = read(path) if path.is_file() else []
    if len(replies) > len(schedule) or any(
        {key: entry.get(key) for key in case} != case
        or not isinstance(entry.get("reply", {}).get("text"), str)
        or not isinstance(entry["reply"].get("tokens"), list)
        for entry, case in zip(replies, schedule)
    ):
        raise ValueError("Saved native replies differ from the registered render order")
    if len(replies) == len(schedule):
        return replies
    if phase == "score":
        raise ValueError("The render phase has outstanding prompts")
    with text_host(plan["model"], snapshot) as host:
        if host.identity["native"]["revision"] != plan["snapshot_revision"]:
            raise ValueError("Selected a different native renderer")
        for arm, archive in zip(ARMS, archives, strict=True):
            host.load_adapter(arm, archive)
        for case in schedule[len(replies):]:
            scales = {} if case["arm"] == "off" else {case["arm"]: case["strength"]}
            answer = host.reply(case["prompt"], strengths=scales, profiles={}, max_tokens=plan["max_tokens"])
            replies.append(dict(case, reply=answer))
            save(path, replies)
    return replies


def summarize(prompts, levels, rows):
    scores = {(r["prompt"], r["arm"], r["strength"]): r["score"] for r in rows}
    report = []
    for level in levels:
        gains = {arm: [] for arm in ARMS}
        missing = dict.fromkeys(ARMS, 0)
        broken = dict.fromkeys(ARMS, 0)
        paired = []
        for prompt in prompts:
            off = scores[prompt, "off", 0]
            usable = {}
            for arm in ARMS:
                on = scores[prompt, arm, level]
                if on is None or off is None:
                    missing[arm] += 1
                elif off["broken"] >= .5 or on["broken"] >= .5:
                    broken[arm] += 1
                else:
                    usable[arm] = on["effect"] - off["effect"]
                    gains[arm].append(usable[arm])
            if len(usable) == 2:
                paired.append(usable["challenger"] - usable["incumbent"])
        report.append(dict(strength=level, prompts=len(prompts), missing=missing, broken=broken,
                           intact={arm:len(g) for arm,g in gains.items()},
                           average_effect_gain={arm:fmean(g) if g else None for arm,g in gains.items()},
                           comparable_prompts=len(paired), paired_challenger_minus_incumbent=fmean(paired) if paired else None))
    return report


def evaluate(args):
    if digest(PLAN) != PLAN_SHA256:
        raise ValueError("The registered independent evaluation changed")
    plan = read(PLAN)
    incumbent, old_sha = checked_fit(args.incumbent, plan, paired=False)
    if args.check_source_only:
        print(f"Verified registered incumbent RAW {old_sha} and complete frozen cohort.")
        return
    if not (args.challenger_fit and args.output and args.snapshot):
        raise ValueError("Expected challenger fit, output and snapshot")
    challenger, new_sha = checked_fit(args.challenger_fit, plan, paired=True)
    bound = dict(plan=PLAN_SHA256, incumbent=old_sha, challenger=new_sha, source_job=plan["source_job"],
                 challenger_job=args.challenger_fit.parents[1].name, challenger_attempt=int(args.challenger_fit.parent.name))
    directory = args.output
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        binding = directory / "binding.json"
        if binding.exists() and read(binding) != bound:
            raise ValueError("Directory belongs to another RAW or run")
        save(binding, bound)
        replies = collect(directory, plan, args.snapshot, (incumbent, challenger), args.phase)
        if args.phase == "render":
            print(f"Verified {len(replies)} matched native replies.")
            return
        if provider_dir := os.environ.get("INKLING_STUDIO_PROVIDER_DIR"):
            sys.path.insert(0, provider_dir)
        from training_provider import require_nano_key
        from training_reader import TrainingReader
        require_nano_key()
        judge = plan["judge"]
        reader = TrainingReader(dict(endpoint=judge["endpoint"], decision_input="text", judge={"model":judge["model"]}),
                                directory / "provider-readings")
        judge = TextJudge(directory, plan["vibe"], provider=reader)
        judged = [dict(r, score=judge.measure(r["prompt"], r["reply"])) for r in replies]
        scores_path = directory / "readings-by-prompt.json"
        save(scores_path, judged)
        reports = {}
        for panel, name in (("independent","summary.json"), ("original_confirmation","original-confirmation.json")):
            group = [r for r in judged if r["panel"] == panel]
            report = dict(status="unmeasured" if any(r["score"] is None for r in group) else "measured",
                          bound=bound, primary_strength=plan["primary_strength"], prompts=len(plan[panel]),
                          response_count=len(group), by_strength=summarize(plan[panel], plan["shared_strengths"][1:], group),
                          readings_sha256=digest(scores_path), render_sha256=digest(directory / "replies.json"))
            save(directory / name, report)
            reports[panel] = report["status"]
        print(json.dumps(reports))
        if "unmeasured" in reports.values():
            raise SystemExit("Some Jev decisions are missing; retry score in the same directory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--challenger-fit", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--check-source-only", action="store_true")
    parser.add_argument("--phase", choices=("render","score"), default="render")
    evaluate(parser.parse_args())
