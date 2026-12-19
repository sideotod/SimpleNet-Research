import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image


def compute_block8_color_diff(x_arr: np.ndarray, n_arr: np.ndarray, box: list[int]) -> tuple[float, float, int]:
    """Compute c = max_{8x8 block, channel} |mean(X) - mean(N)| inside 512 RGB box.
    Returns (c, pixel_mae_in_box, num_blocks).
    """
    l, t, u, v = box
    assert x_arr.shape == (512, 512, 3) and n_arr.shape == (512, 512, 3)
    w, h = u - l, v - t
    assert w > 0 and h > 0 and w % 8 == 0 and h % 8 == 0
    x_crop = x_arr[t:v, l:u, :].astype(np.float32)
    n_crop = n_arr[t:v, l:u, :].astype(np.float32)
    bh, bw = h // 8, w // 8
    x_blk = x_crop.reshape(bh, 8, bw, 8, 3).mean(axis=(1, 3))
    n_blk = n_crop.reshape(bh, 8, bw, 8, 3).mean(axis=(1, 3))
    diff = np.abs(x_blk - n_blk)
    c = float(diff.max())
    pix_mae = float(np.abs(x_crop - n_crop).mean())
    return c, pix_mae, bh * bw


def run_unit_tests():
    # 1. Identical images -> c == 0
    rng = np.random.default_rng(0)
    base = rng.integers(20, 230, size=(512, 512, 3), dtype=np.uint8)
    c0, mae0, nb0 = compute_block8_color_diff(base, base.copy(), [64, 64, 96, 96])
    assert c0 == 0.0 and mae0 == 0.0 and nb0 == 16

    # 2. One block, one channel +20 -> c == 20.0
    mod = base.copy()
    mod[64:72, 64:72, 1] = np.clip(mod[64:72, 64:72, 1].astype(np.int32) + 20, 0, 255).astype(np.uint8)
    # Use a deterministic constant base to avoid clipping ambiguity
    const = np.full((512, 512, 3), 100, dtype=np.uint8)
    const_p20 = const.copy()
    const_p20[64:72, 64:72, 1] = 120
    c1, mae1, nb1 = compute_block8_color_diff(const, const_p20, [64, 64, 96, 96])
    assert abs(c1 - 20.0) < 1e-5 and nb1 == 16
    assert mae1 < c1  # pixel MAE across 16 blocks x 3 channels = 20 / 48 != 20

    # 3. Change ONLY outside box -> c == 0.0
    out_mod = const.copy()
    out_mod[0:64, 0:64, :] = 250
    out_mod[96:512, 96:512, :] = 10
    c2, mae2, _ = compute_block8_color_diff(const, out_mod, [64, 64, 96, 96])
    assert c2 == 0.0 and mae2 == 0.0

    # 4. uint8 reverse direction (X < N, must NOT underflow to 236)
    x_low = np.full((512, 512, 3), 10, dtype=np.uint8)
    n_high = np.full((512, 512, 3), 30, dtype=np.uint8)
    c3, _, _ = compute_block8_color_diff(x_low, n_high, [64, 64, 96, 96])
    assert abs(c3 - 20.0) < 1e-5, f"uint8 underflow? got {c3}"

    # 5. 32 / 48 / 64 area & block count check
    for w, expected_blocks in [(32, 16), (48, 36), (64, 64)]:
        a = np.full((512, 512, 3), 50, dtype=np.uint8)
        b = a.copy()
        # put +12 in the bottom-right 8x8 block of channel 2
        b[128 + w - 8 : 128 + w, 128 + w - 8 : 128 + w, 2] = 62
        cw, maew, nbw = compute_block8_color_diff(a, b, [128, 128, 128 + w, 128 + w])
        assert nbw == expected_blocks
        assert abs(cw - 12.0) < 1e-5
        expected_mae = 12.0 / (expected_blocks * 3)
        assert abs(maew - expected_mae) < 1e-5

    return {
        "identical_zero": True,
        "single_block_single_channel_plus20": True,
        "outside_only_change_zero": True,
        "uint8_reverse_no_underflow": True,
        "areas_32_48_64_blocks_16_36_64": True,
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def eval_threshold(rows_200, rows_32, t: float | None):
    def keep(c):
        return True if t is None else (c <= t)

    p200 = [r for r in rows_200 if keep(r["c"])]
    p32 = [r for r in rows_32 if keep(r["c"])]

    n_tot = len(rows_32)
    n_good = sum(1 for r in rows_32 if r["N_normal"] == 1)
    n_bad = sum(1 for r in rows_32 if r["N_normal"] == 0)

    good_pass = sum(1 for r in p32 if r["N_normal"] == 1)
    bad_pass = sum(1 for r in p32 if r["N_normal"] == 0)
    good_drop = n_good - good_pass
    bad_drop = n_bad - bad_pass
    acc_32 = len(p32)

    size_200 = {str(w): sum(1 for r in p200 if r["w"] == w) for w in (32, 48, 64)}
    type_200 = {str(tp): sum(1 for r in p200 if r["typ"] == tp) for tp in range(4)}

    return {
        "threshold": "no_filter" if t is None else round(float(t), 6),
        "ret200_num": len(p200),
        "ret200_den": len(rows_200),
        "ret200_rate": round(len(p200) / len(rows_200), 4),
        "ret200_ci95": wilson_ci(len(p200), len(rows_200)),
        "ret32_num": acc_32,
        "ret32_den": n_tot,
        "ret32_rate": round(acc_32 / n_tot, 4),
        "ret32_ci95": wilson_ci(acc_32, n_tot),
        "bad_pass_num": bad_pass,
        "bad_total_den": n_bad,
        "bad_pass_rate": round(bad_pass / n_bad, 4) if n_bad else 0.0,
        "bad_pass_ci95": wilson_ci(bad_pass, n_bad),
        "bad_reject_rate": round(bad_drop / n_bad, 4) if n_bad else 0.0,
        "bad_in_accepted_num": bad_pass,
        "bad_in_accepted_den": acc_32,
        "bad_in_accepted_rate": round(bad_pass / acc_32, 4) if acc_32 else None,
        "bad_in_accepted_ci95": wilson_ci(bad_pass, acc_32) if acc_32 else None,
        "good_drop_num": good_drop,
        "good_total_den": n_good,
        "good_drop_rate": round(good_drop / n_good, 4) if n_good else 0.0,
        "good_drop_ci95": wilson_ci(good_drop, n_good),
        "good_recall": round(good_pass / n_good, 4) if n_good else 0.0,
        "size_200_counts": size_200,
        "type_200_counts": type_200,
    }


def select_cut_on_subset(subset, target_recall: float, candidate_ts: list[float]):
    """Select t maximizing bad_reject_rate subject to good_recall >= target_recall.
    Tie-breaker: larger t (more lenient).
    """
    n_good = sum(1 for r in subset if r["N_normal"] == 1)
    n_bad = sum(1 for r in subset if r["N_normal"] == 0)
    if n_good == 0 or n_bad == 0:
        return None
    best = None
    for t in candidate_ts:
        gp = sum(1 for r in subset if r["N_normal"] == 1 and r["c"] <= t)
        bp = sum(1 for r in subset if r["N_normal"] == 0 and r["c"] <= t)
        g_rec = gp / n_good
        b_rej = (n_bad - bp) / n_bad
        if g_rec + 1e-12 >= target_recall:
            # maximize b_rej, then maximize t (more lenient)
            key = (round(b_rej, 12), float(t))
            if best is None or key > best[0]:
                best = (key, t, g_rec, b_rej)
    return best


def compute_roc_auc_bad_high(rows_32):
    # Higher c should predict bad (N_normal == 0)
    bad = [r["c"] for r in rows_32 if r["N_normal"] == 0]
    good = [r["c"] for r in rows_32 if r["N_normal"] == 1]
    wins = 0.0
    for b in bad:
        for g in good:
            if b > g:
                wins += 1.0
            elif b == g:
                wins += 0.5
    return wins / (len(bad) * len(good))


def main():
    tests = run_unit_tests()
    print("UNIT_TESTS_PASSED", json.dumps(tests))

    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    out_dir = Path.home() / "Projects/SimpleNet_NeonAuto_1215/step1a"
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = json.loads((bauto / "sources.json").read_text())
    kept_raw = json.loads((bauto / "kept.json").read_text())
    audit_keys = json.loads((bauto / "audit_keys.json").read_text())

    # Read ratings.csv from neon_auto/ratings_bauto.csv (copied from local bauto/ratings.csv)
    # Extract ONLY key and N_normal (no D_type, no D_plausible, no SSIM)
    ratings_path = Path.home() / "Projects/SimpleNet_NeonAuto_1215/bauto_ratings_N_only.csv"
    ratings = {}
    with open(ratings_path, newline="") as f:
        for row in csv.DictReader(f):
            ratings[row["key"]] = int(row["N_normal"])

    assert set(ratings.keys()) == set(audit_keys), "Mismatch between ratings keys and audit_keys"
    assert len(kept_raw) == 200

    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"

    rows_200 = []
    sha_ok = 0
    for rec in kept_raw:
        # Extract ONLY needed fields, strictly excluding legacy 's' (SSIM)
        i = rec["i"]
        key = rec["key"]
        typ = rec["typ"]
        w = rec["w"]
        box = rec["box"]
        src_row = sources[i]
        x_path = dataset_root / src_row["file"]
        raw_bytes = x_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        assert sha == src_row["sha"], f"SHA mismatch for {src_row['file']}"
        sha_ok += 1

        x_img = Image.open(x_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        n_path = bauto / "main" / f"{key}N.png"
        assert n_path.exists(), f"Missing {n_path}"
        n_img = Image.open(n_path).convert("RGB")
        assert n_img.size == (512, 512)

        c, pix_mae, num_blocks = compute_block8_color_diff(np.asarray(x_img), np.asarray(n_img), box)
        rows_200.append({
            "key": key,
            "i": i,
            "file": src_row["file"],
            "sha": sha,
            "typ": typ,
            "w": w,
            "box": box,
            "num_blocks": num_blocks,
            "c": round(c, 6),
            "pix_mae_in_box": round(pix_mae, 6),
            "in_audit_32": key in ratings,
            "N_normal": ratings.get(key, None),
        })

    rows_32 = [r for r in rows_200 if r["in_audit_32"]]
    assert len(rows_32) == 32
    assert len(set(r["i"] for r in rows_200)) == 200
    assert len(set(r["i"] for r in rows_32)) == 32

    # Save per-sample CSV
    with open(out_dir / "bauto_200_color_diff.csv", "w", newline="") as f:
        wtr = csv.DictWriter(
            f,
            fieldnames=["key", "i", "file", "typ", "w", "num_blocks", "c", "pix_mae_in_box", "in_audit_32", "N_normal"],
        )
        wtr.writeheader()
        for r in rows_200:
            wtr.writerow({k: r[k] for k in wtr.fieldnames})

    # Candidate thresholds: no_filter, 0..255 integers, observed quantiles, unique observed values
    c200 = np.array([r["c"] for r in rows_200], dtype=np.float64)
    c32 = np.array([r["c"] for r in rows_32], dtype=np.float64)
    q_probs = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    q_vals = [float(np.quantile(c200, q)) for q in q_probs] + [float(np.quantile(c32, q)) for q in q_probs]
    int_vals = [float(t) for t in range(0, 256)]
    uniq_32 = sorted(set(float(r["c"]) for r in rows_32))
    all_ts = sorted(set(int_vals + [round(v, 6) for v in q_vals] + uniq_32))

    # Full integer sweep CSV (0..255 + no_filter)
    int_curve = [eval_threshold(rows_200, rows_32, None)] + [
        eval_threshold(rows_200, rows_32, float(t)) for t in range(0, 256)
    ]
    with open(out_dir / "bauto_int_sweep_0_255.csv", "w", newline="") as f:
        cols = [
            "threshold", "ret200_num", "ret200_den", "ret200_rate",
            "ret32_num", "ret32_den", "ret32_rate",
            "bad_pass_num", "bad_total_den", "bad_pass_rate", "bad_reject_rate",
            "bad_in_accepted_num", "bad_in_accepted_den", "bad_in_accepted_rate",
            "good_drop_num", "good_total_den", "good_drop_rate", "good_recall",
        ]
        wtr = csv.DictWriter(f, fieldnames=cols)
        wtr.writeheader()
        for row in int_curve:
            wtr.writerow({k: row[k] for k in cols})

    # Quantile & unique boundary table
    special_ts = [("no_filter", None)]
    for q in q_probs:
        special_ts.append((f"q200_{int(q*100)}", float(np.quantile(c200, q))))
    for q in q_probs:
        special_ts.append((f"q32_{int(q*100)}", float(np.quantile(c32, q))))
    for u in uniq_32:
        special_ts.append((f"uniq32_{u:.4f}", u))
    special_eval = [{"label": lbl, **eval_threshold(rows_200, rows_32, t)} for lbl, t in special_ts]

    # Selection rule on integer grid 0..255 and on full unique grid
    selections = {}
    for target in (0.90, 0.95, 1.00):
        best_int = select_cut_on_subset(rows_32, target, int_vals)
        best_all = select_cut_on_subset(rows_32, target, all_ts)
        t_int = best_int[1] if best_int else None
        t_all = best_all[1] if best_all else None

        # Source-level LOOCV (32 unique sources)
        loocv_ts = []
        loocv_good_pass = 0
        loocv_good_tot = 0
        loocv_bad_pass = 0
        loocv_bad_tot = 0
        for idx in range(len(rows_32)):
            train = [r for j, r in enumerate(rows_32) if j != idx]
            held = rows_32[idx]
            b = select_cut_on_subset(train, target, int_vals)
            t_cv = b[1] if b else 255.0
            loocv_ts.append(t_cv)
            passed = held["c"] <= t_cv
            if held["N_normal"] == 1:
                loocv_good_tot += 1
                loocv_good_pass += int(passed)
            else:
                loocv_bad_tot += 1
                loocv_bad_pass += int(passed)

        # Source-level bootstrap (B=2000, seed=0)
        rng = np.random.default_rng(0)
        boot_ts = []
        for _ in range(2000):
            idxs = rng.integers(0, len(rows_32), size=len(rows_32))
            sample = [rows_32[j] for j in idxs]
            b = select_cut_on_subset(sample, target, int_vals)
            if b is not None:
                boot_ts.append(b[1])

        selections[f"recall_{int(target*100)}"] = {
            "selected_int_t": t_int,
            "selected_int_eval": eval_threshold(rows_200, rows_32, t_int),
            "selected_exact_t": t_all,
            "selected_exact_eval": eval_threshold(rows_200, rows_32, t_all),
            "loocv": {
                "t_min": float(min(loocv_ts)),
                "t_median": float(np.median(loocv_ts)),
                "t_max": float(max(loocv_ts)),
                "t_counts": dict(Counter(int(x) for x in loocv_ts)),
                "heldout_good_recall": f"{loocv_good_pass}/{loocv_good_tot} ({loocv_good_pass/loocv_good_tot:.4f})",
                "heldout_bad_pass": f"{loocv_bad_pass}/{loocv_bad_tot} ({loocv_bad_pass/loocv_bad_tot:.4f})",
                "heldout_bad_reject": f"{loocv_bad_tot - loocv_bad_pass}/{loocv_bad_tot} ({(loocv_bad_tot - loocv_bad_pass)/loocv_bad_tot:.4f})",
            },
            "bootstrap_2000": {
                "valid_draws": len(boot_ts),
                "q05": float(np.quantile(boot_ts, 0.05)),
                "q25": float(np.quantile(boot_ts, 0.25)),
                "median": float(np.quantile(boot_ts, 0.50)),
                "q75": float(np.quantile(boot_ts, 0.75)),
                "q95": float(np.quantile(boot_ts, 0.95)),
            },
        }

    # Size-wise distribution & extreme value diagnosis (16 vs 36 vs 64 blocks)
    size_stats = {}
    for w in (32, 48, 64):
        vals200 = [r["c"] for r in rows_200 if r["w"] == w]
        vals32_g = [r["c"] for r in rows_32 if r["w"] == w and r["N_normal"] == 1]
        vals32_b = [r["c"] for r in rows_32 if r["w"] == w and r["N_normal"] == 0]
        size_stats[str(w)] = {
            "num_blocks": (w // 8) ** 2,
            "n200": len(vals200),
            "c200_mean": round(float(np.mean(vals200)), 3),
            "c200_std": round(float(np.std(vals200)), 3),
            "c200_quantiles": {str(int(q*100)): round(float(np.quantile(vals200, q)), 3) for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]},
            "n32_good": len(vals32_g),
            "c32_good_median": round(float(np.median(vals32_g)), 3) if vals32_g else None,
            "n32_bad": len(vals32_b),
            "c32_bad_median": round(float(np.median(vals32_b)), 3) if vals32_b else None,
        }

    # Distribution summary of N_normal=1 vs N_normal=0
    c_good = [r["c"] for r in rows_32 if r["N_normal"] == 1]
    c_bad = [r["c"] for r in rows_32 if r["N_normal"] == 0]
    auc = compute_roc_auc_bad_high(rows_32)

    summary = {
        "unit_tests": tests,
        "sha_verified_count": sha_ok,
        "bauto_200_count": len(rows_200),
        "bauto_32_count": len(rows_32),
        "n32_good": len(c_good),
        "n32_bad": len(c_bad),
        "roc_auc_c_predicts_bad": round(auc, 4),
        "c200_summary": {
            "min": round(float(c200.min()), 4),
            "q25": round(float(np.quantile(c200, 0.25)), 4),
            "median": round(float(np.median(c200)), 4),
            "q75": round(float(np.quantile(c200, 0.75)), 4),
            "q90": round(float(np.quantile(c200, 0.90)), 4),
            "q95": round(float(np.quantile(c200, 0.95)), 4),
            "max": round(float(c200.max()), 4),
        },
        "c32_good_summary": {
            "min": round(float(min(c_good)), 4),
            "median": round(float(np.median(c_good)), 4),
            "q90": round(float(np.quantile(c_good, 0.90)), 4),
            "max": round(float(max(c_good)), 4),
        },
        "c32_bad_summary": {
            "min": round(float(min(c_bad)), 4),
            "median": round(float(np.median(c_bad)), 4),
            "q90": round(float(np.quantile(c_bad, 0.90)), 4),
            "max": round(float(max(c_bad)), 4),
        },
        "size_diagnosis": size_stats,
        "selections": selections,
        "special_thresholds": special_eval,
    }
    (out_dir / "step1a_summary.json").write_text(json.dumps(summary, indent=2))
    print("STEP1A_DONE")
    print(json.dumps({
        "auc": summary["roc_auc_c_predicts_bad"],
        "c200": summary["c200_summary"],
        "c32_good": summary["c32_good_summary"],
        "c32_bad": summary["c32_bad_summary"],
        "size_diagnosis": size_stats,
        "sel_90": selections["recall_90"]["selected_int_t"],
        "sel_95": selections["recall_95"]["selected_int_t"],
        "sel_100": selections["recall_100"]["selected_int_t"],
    }, indent=2))


if __name__ == "__main__":
    main()
