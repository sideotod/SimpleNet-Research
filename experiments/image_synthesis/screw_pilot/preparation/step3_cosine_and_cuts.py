import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

# Add SimpleNet_B_1215 to sys.path (read-only) to reuse exact wideresnet50 backbone & SimpleNet._embed
sys.path.insert(0, str(Path.home() / "Projects/SimpleNet_B_1215"))
import backbones
import simplenet
import utils
from datasets.mvtec import IMAGENET_MEAN, IMAGENET_STD


def grid(a: np.ndarray) -> np.ndarray:
    p = np.array(Image.fromarray(a.astype("float32")).resize((329, 329), Image.Resampling.BILINEAR))[20:308, 20:308]
    return p.reshape(36, 8, 36, 8).mean((1, 3))


def valid_patch_indices(box: list[int], thresh: float = 0.25) -> np.ndarray:
    l, t, u, v = box
    ma = np.zeros((512, 512), dtype=bool)
    ma[t:v, l:u] = True
    cov = grid(ma).reshape(-1)
    return np.flatnonzero(cov >= thresh)


def min_patch_cosine(fx: torch.Tensor, fn: torch.Tensor, idx: np.ndarray) -> tuple[float | None, int, bool]:
    """Compute min cosine similarity over valid patches idx.
    fx, fn: [1296, 1536] float tensors.
    Returns (min_cos or None if 0 patches, n_valid, zero_vec_flag).
    """
    n_valid = int(len(idx))
    if n_valid == 0:
        return None, 0, False
    vx = fx[idx].float()
    vn = fn[idx].float()
    nx = vx.norm(dim=-1)
    nn = vn.norm(dim=-1)
    zero_flag = bool(((nx == 0) | (nn == 0)).any().item())
    if zero_flag:
        # Safe cosine: 0.0 for any zero-norm patch, exact cosine otherwise
        denom = (nx * nn).clamp(min=1e-12)
        cos = (vx * vn).sum(dim=-1) / denom
        cos = torch.where((nx == 0) | (nn == 0), torch.zeros_like(cos), cos)
    else:
        cos = F.cosine_similarity(vx, vn, dim=-1, eps=1e-12)
    return float(cos.min().item()), n_valid, zero_flag


def run_cosine_unit_tests(net, tf, dev):
    # 1. Coordinate transform test: center box maps to center of 36x36; corner box outside 20:308 maps to 0 patches
    idx_center = valid_patch_indices([224, 224, 288, 288])
    assert len(idx_center) > 0
    rows, cols = idx_center // 36, idx_center % 36
    assert 15 <= rows.mean() <= 20 and 15 <= cols.mean() <= 20
    idx_outside = valid_patch_indices([0, 0, 16, 16])
    assert len(idx_outside) == 0

    # 2. 0 valid patches test
    dummy = torch.ones((1296, 1536), dtype=torch.float32)
    s0, nv0, zf0 = min_patch_cosine(dummy, dummy, idx_outside)
    assert s0 is None and nv0 == 0 and not zf0

    # 3. Zero-vector test (no NaN)
    z_a = torch.ones((1296, 1536), dtype=torch.float32)
    z_b = torch.ones((1296, 1536), dtype=torch.float32)
    z_b[idx_center[0]] = 0.0
    sz, nvz, zfz = min_patch_cosine(z_a, z_b, idx_center)
    assert zfz and sz == 0.0 and math.isfinite(sz)

    # 4. Identical image through actual fixed backbone -> s == 1.0
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8))
    with torch.no_grad():
        emb = net._embed(torch.stack([tf(img), tf(img)]).to(dev), evaluation=False)[0].reshape(2, 1296, 1536)
    si, nvi, zfi = min_patch_cosine(emb[0], emb[1], idx_center)
    assert not zfi and abs(si - 1.0) < 1e-5

    return {
        "coord_transform_center_and_outside": True,
        "zero_valid_patches_safe": True,
        "zero_vector_no_nan": True,
        "identical_backbone_input_s_eq_1": True,
        "center_64px_valid_patches": int(len(idx_center)),
    }


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def roc_auc_higher_is_good(vals_good, vals_bad):
    wins = 0.0
    for g in vals_good:
        for b in vals_bad:
            if g > b:
                wins += 1.0
            elif g == b:
                wins += 0.5
    return wins / (len(vals_good) * len(vals_bad))


def eval_2d(rows_32, rows_200, c_cut: float, s_cut: float):
    def ok(r):
        return (r["c"] <= c_cut) and (r["s"] >= s_cut)

    p32 = [r for r in rows_32 if ok(r)]
    p200 = [r for r in rows_200 if ok(r)]
    n_good = sum(1 for r in rows_32 if r["N_normal"] == 1)
    n_bad = sum(1 for r in rows_32 if r["N_normal"] == 0)
    gp = sum(1 for r in p32 if r["N_normal"] == 1)
    bp = sum(1 for r in p32 if r["N_normal"] == 0)
    acc = len(p32)
    return {
        "c_cut": round(float(c_cut), 4),
        "s_cut": round(float(s_cut), 4),
        "ret200_num": len(p200),
        "ret200_rate": round(len(p200) / len(rows_200), 4),
        "ret32_num": acc,
        "ret32_rate": round(acc / len(rows_32), 4),
        "good_pass": gp,
        "good_total": n_good,
        "good_recall": round(gp / n_good, 4),
        "good_drop": n_good - gp,
        "bad_pass": bp,
        "bad_total": n_bad,
        "bad_pass_rate": round(bp / n_bad, 4),
        "bad_reject_rate": round((n_bad - bp) / n_bad, 4),
        "bad_in_acc_rate": round(bp / acc, 4) if acc else None,
        "bad_in_acc_ci95": wilson_ci(bp, acc) if acc else None,
        "size200": {str(w): sum(1 for r in p200 if r["w"] == w) for w in (32, 48, 64)},
    }


def select_scenario(rows_32, rows_200, c_grid, s_grid, min_high_rec, min_high_ret200, min_low_rec, c_gen):
    # High: minimize bad_in_acc_rate, tie-break: higher good_recall, higher ret200_rate, larger c, smaller s
    best_h = None
    for c_cut in c_grid:
        for s_cut in s_grid:
            e = eval_2d(rows_32, rows_200, c_cut, s_cut)
            if e["good_recall"] + 1e-12 >= min_high_rec and e["ret200_rate"] + 1e-12 >= min_high_ret200 and e["ret32_num"] > 0:
                score = (-e["bad_in_acc_rate"], e["good_recall"], e["ret200_rate"], c_cut, -s_cut)
                if best_h is None or score > best_h[0]:
                    best_h = (score, c_cut, s_cut, e)
    if best_h is None:
        # fallback to most lenient
        cH, sH = c_gen, -1.0
        eH = eval_2d(rows_32, rows_200, cH, sH)
    else:
        _, cH, sH, eH = best_h

    # Low (High+Low union): cH <= cL <= c_gen, sL <= sH, good_recall >= min_low_rec, maximize bad_reject_rate, tie-break more lenient
    best_l = None
    for c_cut in [c for c in c_grid if cH <= c <= c_gen]:
        for s_cut in [s for s in s_grid if s <= sH]:
            e = eval_2d(rows_32, rows_200, c_cut, s_cut)
            if e["good_recall"] + 1e-12 >= min_low_rec:
                score = (e["bad_reject_rate"], e["good_recall"], c_cut, -s_cut)
                if best_l is None or score > best_l[0]:
                    best_l = (score, c_cut, s_cut, e)
    if best_l is None:
        cL, sL = c_gen, -1.0
        eL = eval_2d(rows_32, rows_200, cL, sL)
    else:
        _, cL, sL, eL = best_l

    return {
        "cH": cH,
        "sH": sH,
        "cL": cL,
        "sL": sL,
        "High_eval": eH,
        "HighPlusLow_eval": eL,
    }


def classify_tier(c: float, s: float, cH: float, sH: float, cL: float, sL: float) -> str:
    if c <= cH and s >= sH:
        return "High"
    if c <= cL and s >= sL:
        return "Low"
    return "Fail"


def summarize_tiers(rows, cH, sH, cL, sL, has_labels=False, has_typ=False):
    counts = Counter()
    by_size = {str(w): Counter() for w in (32, 48, 64)}
    by_typ_size = {}
    label_stats = {t: {"good": 0, "bad": 0} for t in ("High", "Low", "Fail")}
    for r in rows:
        t = classify_tier(r["c"], r["s"], cH, sH, cL, sL)
        counts[t] += 1
        by_size[str(r["w"])][t] += 1
        if has_typ:
            ts = f"{r['typ']}_{r['w']}"
            by_typ_size.setdefault(ts, Counter())[t] += 1
        if has_labels and r.get("N_normal") is not None:
            if r["N_normal"] == 1:
                label_stats[t]["good"] += 1
            else:
                label_stats[t]["bad"] += 1
    out = {
        "High": counts["High"],
        "Low": counts["Low"],
        "Fail": counts["Fail"],
        "by_size": {w: dict(c) for w, c in by_size.items()},
    }
    if has_typ:
        out["by_typ_size"] = {k: dict(v) for k, v in sorted(by_typ_size.items())}
    if has_labels:
        out["label_stats"] = label_stats
    return out


def main():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    utils.fix_seeds(0)
    net = simplenet.SimpleNet(dev)
    net.load(
        backbones.load("wideresnet50"),
        ["layer2", "layer3"],
        dev,
        (3, 288, 288),
        1536,
        1536,
        embedding_size=256,
        dsc_hidden=1024,
        pre_proj=1,
        meta_epochs=40,
        gan_epochs=4,
        dsc_margin=0.5,
    )
    net.forward_modules.eval()
    tf = T.Compose([T.Resize(329), T.CenterCrop(288), T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    unit_tests = run_cosine_unit_tests(net, tf, dev)
    print("STEP3_UNIT_TESTS_PASSED", json.dumps(unit_tests), flush=True)

    root = Path.home() / "Projects/SimpleNet_NeonAuto_1215"
    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"
    out_dir = root / "step3"
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = json.loads((bauto / "sources.json").read_text())
    c_gen = float(json.loads((root / "locked_gen_cut.json").read_text())["c_gen"])

    # Helper to compute s for a list of (x_img, n_img, box) in batches
    @torch.no_grad()
    def compute_s_for_records(records, img_loader):
        results = []
        batch_imgs = []
        batch_meta = []

        def flush():
            if not batch_imgs:
                return
            tens = torch.stack(batch_imgs).to(dev)
            embs = net._embed(tens, evaluation=False)[0].reshape(len(batch_imgs), 1296, 1536).cpu()
            for k, meta in enumerate(batch_meta):
                fx = embs[2 * k]
                fn = embs[2 * k + 1]
                idx = valid_patch_indices(meta["box"])
                s_val, n_valid, zf = min_patch_cosine(fx, fn, idx)
                assert s_val is not None and not zf, f"Invalid patch cosine for {meta['key']}"
                meta["s"] = round(s_val, 6)
                meta["n_valid_patches"] = n_valid
                results.append(meta)
            batch_imgs.clear()
            batch_meta.clear()

        for rec in records:
            x_img, n_img, meta = img_loader(rec)
            batch_imgs.append(tf(x_img))
            batch_imgs.append(tf(n_img))
            batch_meta.append(meta)
            if len(batch_meta) >= 16:
                flush()
        flush()
        return results

    # 1. bauto 200 (with Step 1A c & 32 N_normal)
    bauto_csv = list(csv.DictReader(open(root / "step1a/bauto_200_color_diff.csv")))
    bauto_kept = {r["key"]: r for r in json.loads((bauto / "kept.json").read_text())}

    def load_bauto(row):
        key = row["key"]
        i = int(row["i"])
        src_row = sources[i]
        x_img = Image.open(dataset_root / src_row["file"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        n_img = Image.open(bauto / "main" / f"{key}N.png").convert("RGB")
        meta = {
            "pool": "bauto_200",
            "key": key,
            "i": i,
            "file": src_row["file"],
            "typ": int(row["typ"]),
            "w": int(row["w"]),
            "box": bauto_kept[key]["box"],
            "c": float(row["c"]),
            "in_audit_32": row["in_audit_32"] == "True",
            "N_normal": int(row["N_normal"]) if row["N_normal"] != "" else None,
        }
        return x_img, n_img, meta

    rows_bauto = compute_s_for_records(bauto_csv, load_bauto)
    rows_32 = [r for r in rows_bauto if r["in_audit_32"]]
    assert len(rows_bauto) == 200 and len(rows_32) == 32

    # 2. Pilot select (54) & holdout (36)
    pilot_recs = [json.loads(line) for line in (root / "pilot/pilot_attempts.jsonl").read_text().splitlines() if line.strip()]

    def load_pilot(rec):
        src_row = sources[rec["i"]]
        x_img = Image.open(dataset_root / src_row["file"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        n_img = Image.open(root / "pilot/images" / f"{rec['key']}N.png").convert("RGB")
        meta = {
            "pool": f"pilot_{rec['split']}",
            "key": rec["key"],
            "i": rec["i"],
            "file": rec["file"],
            "typ": -1,
            "w": rec["w"],
            "box": rec["box"],
            "c": float(rec["c"]),
            "in_audit_32": False,
            "N_normal": None,
        }
        return x_img, n_img, meta

    rows_pilot = compute_s_for_records(pilot_recs, load_pilot)
    rows_pilot_sel = [r for r in rows_pilot if r["pool"] == "pilot_select"]
    rows_pilot_hold = [r for r in rows_pilot if r["pool"] == "pilot_holdout"]

    # 3. Neon main generated pairs (kept.json)
    main_kept = json.loads((root / "kept.json").read_text())

    def load_main(rec):
        src_row = sources[rec["i"]]
        x_img = Image.open(dataset_root / src_row["file"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        n_img = Image.open(root / "main" / f"{rec['key']}N.png").convert("RGB")
        meta = {
            "pool": "neon_main",
            "key": rec["key"],
            "i": rec["i"],
            "file": rec["file"],
            "typ": rec["typ"],
            "w": rec["w"],
            "box": rec["box"],
            "c": float(rec["c"]),
            "in_audit_32": False,
            "N_normal": None,
        }
        return x_img, n_img, meta

    rows_main = compute_s_for_records(main_kept, load_main)

    # Save per-sample CSVs
    for name, data in [
        ("bauto_200_c_s.csv", rows_bauto),
        ("pilot_90_c_s.csv", rows_pilot),
        ("neon_main_c_s.csv", rows_main),
    ]:
        with open(out_dir / name, "w", newline="") as f:
            cols = ["pool", "key", "i", "file", "typ", "w", "n_valid_patches", "c", "s", "in_audit_32", "N_normal"]
            wtr = csv.DictWriter(f, fieldnames=cols)
            wtr.writeheader()
            for r in data:
                wtr.writerow({k: r[k] for k in cols})

    # Diagnostics: patch count & min cosine distribution by size, correlation c vs s, mismatches
    def pool_diag(rows):
        cs = np.array([r["c"] for r in rows], dtype=float)
        ss = np.array([r["s"] for r in rows], dtype=float)
        corr = float(np.corrcoef(cs, ss)[0, 1]) if len(rows) > 1 else 0.0
        by_w = {}
        for w in (32, 48, 64):
            sub = [r for r in rows if r["w"] == w]
            if not sub:
                continue
            sv = [r["s"] for r in sub]
            nv = [r["n_valid_patches"] for r in sub]
            by_w[str(w)] = {
                "n": len(sub),
                "patches_min_med_max": [int(min(nv)), float(np.median(nv)), int(max(nv))],
                "s_min_q10_q25_med_q75_max": [round(float(np.quantile(sv, q)), 4) for q in (0, 0.1, 0.25, 0.5, 0.75, 1.0)],
                "s_below_080_count": sum(1 for x in sv if x < 0.80),
            }
        return {
            "n": len(rows),
            "pearson_c_s": round(corr, 4),
            "s_min": round(float(ss.min()), 4),
            "s_q05": round(float(np.quantile(ss, 0.05)), 4),
            "s_q25": round(float(np.quantile(ss, 0.25)), 4),
            "s_median": round(float(np.median(ss)), 4),
            "s_q75": round(float(np.quantile(ss, 0.75)), 4),
            "s_max": round(float(ss.max()), 4),
            "s_below_080_count": int((ss < 0.80).sum()),
            "by_size": by_w,
        }

    s_good_32 = [r["s"] for r in rows_32 if r["N_normal"] == 1]
    s_bad_32 = [r["s"] for r in rows_32 if r["N_normal"] == 0]
    auc_s = roc_auc_higher_is_good(s_good_32, s_bad_32)

    # Disagreement cases in bauto 200 (low c but low s, or high c but high s)
    c_med = float(np.median([r["c"] for r in rows_bauto]))
    s_med = float(np.median([r["s"] for r in rows_bauto]))
    low_c_low_s = sorted([r for r in rows_bauto if r["c"] <= c_med and r["s"] < s_med], key=lambda x: x["s"])[:8]
    high_c_high_s = sorted([r for r in rows_bauto if r["c"] > c_med and r["s"] >= s_med], key=lambda x: -x["c"])[:8]

    # Build search grids
    s_grid_080_100 = [round(0.80 + 0.005 * k, 4) for k in range(41)]
    s_obs_q = sorted(set(round(float(np.quantile([r["s"] for r in rows_bauto], q)), 4) for q in [0.05, 0.1, 0.25, 0.5, 0.75, 0.9]))
    s_grid = sorted(set([-1.0] + s_obs_q + s_grid_080_100))

    c_obs_q = sorted(set(round(float(np.quantile([r["c"] for r in rows_bauto], q)), 2) for q in [0.1, 0.25, 0.5, 0.75, 0.9]))
    c_grid = sorted(set([float(t) for t in range(10, int(c_gen) + 1, 2)] + [c_gen] + [v for v in c_obs_q if v <= c_gen]))

    # 1D sweeps: s alone (c = c_gen), c alone (s = -1.0)
    s_alone_sweep = [eval_2d(rows_32, rows_bauto, c_gen, s_cut) for s_cut in s_grid]
    c_alone_sweep = [eval_2d(rows_32, rows_bauto, c_cut, -1.0) for c_cut in c_grid]

    # 2D table + Pareto frontier (maximize good_recall and bad_reject_rate on bauto 32)
    grid_2d = []
    c_2d_pts = sorted(set([20.0, 30.0, 40.0, 50.0, 60.0, 70.0, c_gen]))
    s_2d_pts = [-1.0, 0.80, 0.82, 0.84, 0.85, 0.86, 0.87, 0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95]
    for cc in c_2d_pts:
        for ss in s_2d_pts:
            grid_2d.append(eval_2d(rows_32, rows_bauto, cc, ss))

    with open(out_dir / "grid_2d_table.csv", "w", newline="") as f:
        cols = ["c_cut", "s_cut", "ret200_num", "ret200_rate", "ret32_num", "good_pass", "good_recall", "bad_pass", "bad_reject_rate", "bad_in_acc_rate"]
        wtr = csv.DictWriter(f, fieldnames=cols)
        wtr.writeheader()
        for row in grid_2d:
            wtr.writerow({k: row[k] for k in cols})

    # Pareto frontier on full (c_grid x s_grid): maximize (good_recall, bad_reject_rate)
    all_2d = [eval_2d(rows_32, rows_bauto, cc, ss) for cc in c_grid for ss in s_grid]
    pareto = []
    for e in all_2d:
        dominated = False
        for o in all_2d:
            if (o["good_recall"] >= e["good_recall"] and o["bad_reject_rate"] >= e["bad_reject_rate"]) and (
                o["good_recall"] > e["good_recall"] or o["bad_reject_rate"] > e["bad_reject_rate"]
            ):
                dominated = True
                break
        if not dominated:
            pareto.append(e)
    # Deduplicate Pareto by (good_recall, bad_reject_rate) keeping most lenient (largest c, smallest s)
    pareto_dedup = {}
    for e in pareto:
        k = (e["good_recall"], e["bad_reject_rate"])
        if k not in pareto_dedup or (e["c_cut"], -e["s_cut"]) > (pareto_dedup[k]["c_cut"], -pareto_dedup[k]["s_cut"]):
            pareto_dedup[k] = e
    pareto_list = sorted(pareto_dedup.values(), key=lambda x: (-x["good_recall"], -x["bad_reject_rate"]))

    # Strict / Medium / Lenient scenarios (per pre-locked step3_rule.json)
    scenarios = {
        "strict": select_scenario(rows_32, rows_bauto, c_grid, s_grid, 0.35, 0.25, 0.85, c_gen),
        "medium": select_scenario(rows_32, rows_bauto, c_grid, s_grid, 0.50, 0.40, 0.90, c_gen),
        "lenient": select_scenario(rows_32, rows_bauto, c_grid, s_grid, 0.70, 0.60, 0.95, c_gen),
    }

    for sc_name, sc in scenarios.items():
        cH, sH, cL, sL = sc["cH"], sc["sH"], sc["cL"], sc["sL"]
        sc["tiers_bauto32"] = summarize_tiers(rows_32, cH, sH, cL, sL, has_labels=True, has_typ=True)
        sc["tiers_bauto200"] = summarize_tiers(rows_bauto, cH, sH, cL, sL, has_labels=False, has_typ=True)
        sc["tiers_pilot_select"] = summarize_tiers(rows_pilot_sel, cH, sH, cL, sL, has_labels=False, has_typ=False)
        sc["tiers_pilot_holdout"] = summarize_tiers(rows_pilot_hold, cH, sH, cL, sL, has_labels=False, has_typ=False)
        sc["tiers_neon_main"] = summarize_tiers(rows_main, cH, sH, cL, sL, has_labels=False, has_typ=True)

    # Source-level stability (LOOCV + bootstrap B=2000, seed=0) for Medium scenario on coarse grid
    c_boot = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0, c_gen]
    s_boot = [-1.0] + [round(0.80 + 0.01 * k, 3) for k in range(21)]
    rng = np.random.default_rng(0)
    boot_cH, boot_sH, boot_cL, boot_sL = [], [], [], []
    for _ in range(2000):
        idxs = rng.integers(0, len(rows_32), size=len(rows_32))
        samp = [rows_32[j] for j in idxs]
        if sum(r["N_normal"] == 1 for r in samp) == 0 or sum(r["N_normal"] == 0 for r in samp) == 0:
            continue
        b = select_scenario(samp, rows_bauto, c_boot, s_boot, 0.50, 0.40, 0.90, c_gen)
        boot_cH.append(b["cH"])
        boot_sH.append(b["sH"])
        boot_cL.append(b["cL"])
        boot_sL.append(b["sL"])

    # Default selected scenario = medium
    med = scenarios["medium"]
    main_tiers_med = med["tiers_neon_main"]
    abort_flags = {
        "high_below_40": main_tiers_med["High"] < 40,
        "high_plus_low_below_100": (main_tiers_med["High"] + main_tiers_med["Low"]) < 100,
        "s_auc_below_055": auc_s < 0.55,
    }

    summary = {
        "unit_tests": unit_tests,
        "c_gen": c_gen,
        "auc_s_bauto32": round(auc_s, 4),
        "s_bauto32_good": {
            "min": round(min(s_good_32), 4),
            "median": round(float(np.median(s_good_32)), 4),
            "max": round(max(s_good_32), 4),
        },
        "s_bauto32_bad": {
            "min": round(min(s_bad_32), 4),
            "median": round(float(np.median(s_bad_32)), 4),
            "max": round(max(s_bad_32), 4),
        },
        "diagnostics": {
            "bauto_200": pool_diag(rows_bauto),
            "pilot_select": pool_diag(rows_pilot_sel),
            "pilot_holdout": pool_diag(rows_pilot_hold),
            "neon_main": pool_diag(rows_main),
        },
        "disagreement_examples": {
            "low_c_low_s": [{k: r[k] for k in ("key", "w", "c", "s", "N_normal")} for r in low_c_low_s],
            "high_c_high_s": [{k: r[k] for k in ("key", "w", "c", "s", "N_normal")} for r in high_c_high_s],
        },
        "s_alone_sweep": s_alone_sweep,
        "c_alone_sweep": c_alone_sweep,
        "pareto_frontier": pareto_list,
        "scenarios": scenarios,
        "medium_bootstrap_2000": {
            "valid_draws": len(boot_cH),
            "cH_q10_med_q90": [round(float(np.quantile(boot_cH, q)), 2) for q in (0.1, 0.5, 0.9)],
            "sH_q10_med_q90": [round(float(np.quantile(boot_sH, q)), 4) for q in (0.1, 0.5, 0.9)],
            "cL_q10_med_q90": [round(float(np.quantile(boot_cL, q)), 2) for q in (0.1, 0.5, 0.9)],
            "sL_q10_med_q90": [round(float(np.quantile(boot_sL, q)), 4) for q in (0.1, 0.5, 0.9)],
        },
        "selected_default": {
            "scenario": "medium",
            "cH": med["cH"],
            "sH": med["sH"],
            "cL": med["cL"],
            "sL": med["sL"],
            "abort_flags": abort_flags,
        },
    }
    (out_dir / "step3_summary.json").write_text(json.dumps(summary, indent=2))
    (root / "locked_train_cuts.json").write_text(json.dumps(summary["selected_default"], indent=2))
    print("STEP3_DONE")
    print(json.dumps({
        "auc_s_bauto32": summary["auc_s_bauto32"],
        "s_bauto32_good": summary["s_bauto32_good"],
        "s_bauto32_bad": summary["s_bauto32_bad"],
        "selected_default": summary["selected_default"],
        "scenarios_main_tiers": {k: {t: v["tiers_neon_main"][t] for t in ("High", "Low", "Fail")} for k, v in scenarios.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
