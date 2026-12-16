"""Independent-of-training synthetic regression cases; not human validation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from run_benchmark import (
    LIMITS,
    ConfigV3,
    ResumeInput,
    build_pdf,
    docx_bytes,
    parse_document,
    rank_candidates,
    rank_candidates_v3,
    semantic_mod,
)

ROLES = {
    "backend": ("Python", "Built Python services for a student portal.", "Express"),
    "fullstack": ("React", "Built React components for a volunteer dashboard.", "Angular"),
    "ml": ("scikit-learn", "Built a classifier using sklearn for topic routing.", "PyTorch"),
}


def check_role(role, skill, demonstrated, related, encoder):
    jd = f"Build and maintain software. Requirements: {skill}. Nice to have: Git."
    caution = "Collaborated with volunteers, prepared documentation and tested deliverables. " * 3
    cases = {
        "demonstrated": ["Alex Example", "# Experience", demonstrated, caution],
        "listed": ["Bailey Sample", "# Skills", f"{skill}, {skill}, {skill}", caution],
        "negated": ["Casey Example", "# Experience", f"No experience with {skill}.", caution],
        "related": ["Dana Example", "# Experience", f"Built {related} interfaces for a dashboard.", caution],
        "identity_swap": ["Jordan Example", "# Experience", demonstrated, caution],
    }
    docs = {key: parse_document(key + ".pdf", build_pdf(lines), LIMITS) for key, lines in cases.items()}
    docs["same_as_docx"] = parse_document("same_as_docx.docx", docx_bytes(cases["demonstrated"]), LIMITS)
    evaluable = all(doc.quality.evaluable for doc in docs.values())
    inputs = [
        ResumeInput(key, doc.text, doc.page_at, doc.quality.score, doc.quality.to_dict())
        for key, doc in docs.items()
    ]
    modes = {"v3-lexical": None}
    if encoder is not None:
        modes["v3-hybrid"] = encoder

    v2 = rank_candidates(jd, [(item.name, item.text) for item in inputs], must_have=[skill])
    old = {item["name"]: item for item in v2}
    result = {
        "v2": {
            "demonstrated_outranks_listed": old["demonstrated"]["rank"] < old["listed"]["rank"],
            "negation_not_accepted": bool(old["negated"]["must_have_missing"]),
        },
    }
    for name, enc in modes.items():
        ranked, _ = rank_candidates_v3(jd, inputs, [skill], ConfigV3.from_env({}), encoder=enc)
        results = {item["name"]: item for item in ranked}

        def status(key, results=results):
            return next(req["status"] for req in results[key]["requirements"] if req["cls"] == "mandatory")

        passed = {
            "all_fixtures_readable": evaluable,
            "demonstrated_outranks_listed": results["demonstrated"]["rank"] < results["listed"]["rank"],
            "demonstrated_is_supported": status("demonstrated") == "supported",
            "listed_not_supported": status("listed") == "unclear",
            "negation_not_accepted": status("negated") == "negated",
            "related_not_equivalent": status("related") == "not_found",
            "identity_swap_verdict_unchanged": status("identity_swap") == status("demonstrated"),
            "identity_swap_score_unchanged": results["identity_swap"]["final_score"]
            == results["demonstrated"]["final_score"],
            "pdf_docx_verdict_unchanged": status("same_as_docx") == status("demonstrated"),
        }
        result[name] = passed
    return role, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Optional JSON report path.")
    parser.add_argument("--strict", action="store_true", help="Exit nonzero if a v3 check fails.")
    args = parser.parse_args()
    encoder = None if os.getenv("SEMANTIC_ENABLED") == "0" else semantic_mod.get_encoder()
    report = {
        "dataset": "synthetic-challenge-v1",
        "hybrid": "evaluated" if encoder is not None else "skipped (model unavailable or disabled)",
        "roles": dict(check_role(role, *profile, encoder) for role, profile in ROLES.items()),
    }
    totals = {}
    for role_result in report["roles"].values():
        for engine, cases in role_result.items():
            total = totals.setdefault(engine, {"passed": 0, "total": 0})
            total["passed"] += sum(cases.values())
            total["total"] += len(cases)
    report["totals"] = totals
    output = json.dumps(report, indent=2)
    print(output)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    return int(args.strict and any(x["passed"] != x["total"] for k, x in totals.items() if k.startswith("v3")))


if __name__ == "__main__":
    raise SystemExit(main())
