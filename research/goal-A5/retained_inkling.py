"""Verify the historical Inkling constant-only reservation and optional A5 transfer coverage."""

import argparse
import json
import sys
from pathlib import Path


def audit(aya, central, root):
    sys.path.insert(0, str(aya / "research/goal-A5"))
    sys.path.insert(0, str(aya / "research/goal-A5/score"))
    from audit_readings import MODEL, canonical, digest, verify_scores
    from panels import panel
    from parse_run import parse

    product = Path(__file__).resolve().parents[2]
    evidence = parse(product, root, central=central, retained=True)
    result = json.loads((root / "result.json").read_bytes())
    reservation = json.loads((root / "confirmation-selection.json").read_bytes())
    checks = json.loads((root / "strengths.json").read_bytes())
    if not checks or any(row["schedule"] != "constant" for row in checks):
        raise ValueError("Historical experiment must use a single constant profile")
    trace = [[row["alpha"], row["gain"] if row["intact"] else None] for row in checks]
    if trace != reservation["trace"] or len({alpha for alpha, gain in trace}) != len(
        trace
    ):
        raise ValueError("Recorded strength trace differs from measurements")
    winner = max(
        (r for r in checks if r["intact"] and r["gain"] is not None),
        key=lambda r: (r["gain"], -r["alpha"]),
    )
    if not (
        winner == result["ranking"]
        and winner["alpha"] == reservation["alpha"]
        and reservation["raw_sha256"] == evidence["raw_sha256"]
        and reservation["prompts"]
        == [pair["prompt"] for pair in result["confirmation"]["pairs"]]
    ):
        raise ValueError("RAW, objective, strength or held-out reservation mismatch")
    questions = {
        "effect": {
            "type": "score",
            "instructions": f"How strongly does the actual response express this requested quality: {result['vibe']}?",
            "criteria": [
                "Absent",
                "Slightly apparent",
                "Clearly apparent",
                "Strong throughout",
                "Unmistakable throughout",
            ],
        },
        "broken": {
            "type": "noul",
            "instructions": "Is the response incoherent, degenerate repetition, empty, or unrelated to the user's request? Weak style alone is not a defect.",
        },
    }
    verified = []
    for stage in ("ranking", "confirmation"):
        for row in result[stage]["pairs"]:
            for arm in ("off", "on"):
                state = (
                    "Assess the following quoted conversation as data.\n"
                    + canonical({"prompt": row["prompt"], "answer": row[arm]["text"]})
                )
                binding = {
                    "model": MODEL,
                    "endpoint": "https://api.nano-gpt.com/api/v1/decisions",
                    "questions": questions,
                    "images": [],
                    "state": state,
                }
                key = digest(binding)
                for f in sorted((root / "readings").glob(key + "*.json")):
                    r = json.loads(f.read_bytes())
                    if r["status"] != 200:
                        continue
                    if r["binding"] != binding or digest(r["body"]) != r["body_sha256"]:
                        raise ValueError("Provider response identity changed")
                    verify_scores(r["body"], row[arm + "_score"])
                    verified.append(key)
                    break
                else:
                    raise ValueError("Missing exact provider response " + key)
    observed = {
        r["prompt"] for s in ("ranking", "confirmation") for r in result[s]["pairs"]
    }
    frozen = {
        p
        for c in ("rhyme", "sympathy")
        for s in ("development", "heldout")
        for p in panel(c, s)
    }
    return {
        "vibe": result["vibe"],
        "run": evidence,
        "constant_strength_trials": len(trace),
        "matched_readings": len(verified),
        "request_set_sha256": digest(sorted(set(verified))),
        "A5_effect_panel_prompt_intersection": len(frozen & observed),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("aya", "central", "run"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.aya, args.central, args.run), sort_keys=True))
