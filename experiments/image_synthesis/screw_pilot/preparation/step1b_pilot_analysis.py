import csv
import json
import math
from pathlib import Path
import numpy as np


def eval_pool(recs: list[dict], t: float | None):
    by_site = {}
    for r in recs:
        by_site.setdefault(r["site_id"], []).append(r)
    for v in by_site.values():
        v.sort(key=lambda x: x["j"])

    def ok(r):
        return r["valid"] and (True if t is None else (r["c"] <= t))

    n_sites = len(by_site)
    first_pass = 0
    within3_pass = 0
    total_attempts_used = 0
    by_size = {w: {"sites": 0, "first": 0, "within3": 0, "valid_att": 0, "pass_att": 0} for w in (32, 48, 64)}

    for sid, attempts in by_site.items():
        w = attempts[0]["w"]
        by_size[w]["sites"] += 1
        for a in attempts:
            if a["valid"]:
                by_size[w]["valid_att"] += 1
            if ok(a):
                by_size[w]["pass_att"] += 1
        if ok(attempts[0]):
            first_pass += 1
            by_size[w]["first"] += 1
        passed = False
        for idx, a in enumerate(attempts):
            total_attempts_used += 1
            if ok(a):
                passed = True
                within3_pass += 1
                by_size[w]["within3"] += 1
                break

    size_summary = {}
    for w, d in by_size.items():
        size_summary[str(w)] = {
            "sites": d["sites"],
            "first_rate": round(d["first"] / d["sites"], 4) if d["sites"] else 0.0,
            "within3_num": d["within3"],
            "within3_rate": round(d["within3"] / d["sites"], 4) if d["sites"] else 0.0,
            "valid_att": d["valid_att"],
            "pass_att": d["pass_att"],
            "valid_att_cov": round(d["pass_att"] / d["valid_att"], 4) if d["valid_att"] else 0.0,
        }

    return {
        "threshold": "no_filter" if t is None else int(t),
        "n_sites": n_sites,
        "first_num": first_pass,
        "first_rate": round(first_pass / n_sites, 4) if n_sites else 0.0,
        "within3_num": within3_pass,
        "within3_rate": round(within3_pass / n_sites, 4) if n_sites else 0.0,
        "attempts_used": total_attempts_used,
        "expected_N_per_accepted_site": round(total_attempts_used / within3_pass, 3) if within3_pass else None,
        "by_size": size_summary,
    }


def main():
    base = Path("/Users/changmin/Desktop/projects/SimpleNet/research/discussion_20261209/SDRS/codex/neon_auto")
    pilot_dir = base / "pilot"
    recs = [json.loads(line) for line in (pilot_dir / "pilot_attempts.jsonl").read_text().splitlines() if line.strip()]
    sel = [r for r in recs if r["split"] == "select"]
    hold = [r for r in recs if r["split"] == "holdout"]
    assert len(sel) == 54 and len(hold) == 36

    # Raw distribution by split and size
    dist = {}
    for name, pool in [("select", sel), ("holdout", hold), ("all", recs)]:
        valid_c = [r["c"] for r in pool if r["valid"]]
        dist[name] = {
            "total_N": len(pool),
            "valid_N": len(valid_c),
            "invalid_N": len(pool) - len(valid_c),
            "valid_c_quantiles": {
                str(int(q * 100)): round(float(np.quantile(valid_c, q)), 3)
                for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
            } if valid_c else {},
            "by_size": {},
        }
        for w in (32, 48, 64):
            vc = [r["c"] for r in pool if r["w"] == w and r["valid"]]
            dist[name]["by_size"][str(w)] = {
                "total_N": sum(1 for r in pool if r["w"] == w),
                "valid_N": len(vc),
                "median": round(float(np.median(vc)), 3) if vc else None,
                "q90": round(float(np.quantile(vc, 0.90)), 3) if vc else None,
                "q95": round(float(np.quantile(vc, 0.95)), 3) if vc else None,
                "max": round(float(max(vc)), 3) if vc else None,
            }

    # Sweep on Pilot-Select ONLY
    select_curve = [eval_pool(sel, None)] + [eval_pool(sel, t) for t in range(0, 256)]
    with open(pilot_dir / "pilot_select_sweep.csv", "w", newline="") as f:
        cols = [
            "threshold", "first_num", "n_sites", "first_rate",
            "within3_num", "within3_rate", "attempts_used", "expected_N_per_accepted_site",
            "w32_within3", "w48_within3", "w64_within3",
            "w32_cov", "w48_cov", "w64_cov",
        ]
        wtr = csv.DictWriter(f, fieldnames=cols)
        wtr.writeheader()
        for row in select_curve:
            wtr.writerow({
                "threshold": row["threshold"],
                "first_num": row["first_num"],
                "n_sites": row["n_sites"],
                "first_rate": row["first_rate"],
                "within3_num": row["within3_num"],
                "within3_rate": row["within3_rate"],
                "attempts_used": row["attempts_used"],
                "expected_N_per_accepted_site": row["expected_N_per_accepted_site"],
                "w32_within3": row["by_size"]["32"]["within3_rate"],
                "w48_within3": row["by_size"]["48"]["within3_rate"],
                "w64_within3": row["by_size"]["64"]["within3_rate"],
                "w32_cov": row["by_size"]["32"]["valid_att_cov"],
                "w48_cov": row["by_size"]["48"]["valid_att_cov"],
                "w64_cov": row["by_size"]["64"]["valid_att_cov"],
            })

    # Apply pre-locked rule on Pilot-Select ONLY
    chosen_t = 255
    for row in select_curve[1:]:
        t = int(row["threshold"])
        if t < 46:
            continue
        if row["within3_rate"] < 0.90:
            continue
        if any(row["by_size"][str(w)]["within3_rate"] < 0.80 for w in (32, 48, 64)):
            continue
        if any(row["by_size"][str(w)]["valid_att_cov"] < 0.90 for w in (32, 48, 64)):
            continue
        chosen_t = t
        break

    # Evaluate locked chosen_t and reference thresholds on Pilot-Holdout (verification only)
    ref_ts = [None, 30, 40, 50, 60, 70, 80, 90, 100, chosen_t]
    ref_ts_dedup = []
    for x in ref_ts:
        if x not in ref_ts_dedup:
            ref_ts_dedup.append(x)

    holdout_eval = [eval_pool(hold, t) for t in ref_ts_dedup]
    select_eval_chosen = eval_pool(sel, chosen_t)
    holdout_eval_chosen = eval_pool(hold, chosen_t)

    out = {
        "locked_c_gen": chosen_t,
        "distributions": dist,
        "chosen_on_select": select_eval_chosen,
        "chosen_on_holdout": holdout_eval_chosen,
        "holdout_reference_table": holdout_eval,
        "note": "No ground-truth N_normal labels on new pilot; pilot evaluates retention, cost, and size balance only, NOT defect rate.",
    }
    (pilot_dir / "pilot_analysis.json").write_text(json.dumps(out, indent=2))
    (base / "locked_gen_cut.json").write_text(json.dumps({
        "c_gen": chosen_t,
        "metric": "block8_channel_max_abs_mean_diff",
        "locked_from": "step1a_bauto32 + step1b_pilot_select_18",
        "verified_on": "step1b_pilot_holdout_12",
    }, indent=2))
    print(json.dumps({
        "locked_c_gen": chosen_t,
        "dist_all_by_size": dist["all"]["by_size"],
        "chosen_on_select": select_eval_chosen,
        "chosen_on_holdout": holdout_eval_chosen,
    }, indent=2))


if __name__ == "__main__":
    main()
