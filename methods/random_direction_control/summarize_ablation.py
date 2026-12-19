"""[HW2] Summarise the runs made by run_ablation.sh (standard library only).

    python3 summarize_ablation.py --root results/MVTecAD_Results/simplenet_mvtec_ablation

Writes <root>/summary.md and <root>/epochs.csv. All metrics are from the last checkpoint.
"""
import argparse
import csv
import glob
import json
import os

METRICS = [("I-AUROC", "last_instance_auroc"), ("P-AUROC", "last_full_pixel_auroc"),
           ("AUPRO", "last_anomaly_pixel_auroc"), ("Pixel-AP", "last_pixel_ap")]
STATS = ["active_true", "active_fake", "fake_norm", "grad_norm_dsc", "update_norm_dsc",
         "adam_sqrt_v_dsc", "gas_cos"]
BINS = [("<0.5%", 0, 0.005), ("0.5-2%", 0.005, 0.02), ("2-8%", 0.02, 0.08), (">8%", 0.08, 1.01)]
ORDER = ["base", "bce", "gas", "gas_bce", "noise005", "noise030", "wd0", "gas_strong"]


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(v, digits=2):
    return "-" if v is None else f"{v:.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def load_run(path):
    """{class: {metrics..., collapses, stats, stage}} for every finished class."""
    out = {}
    results = os.path.join(path, "results.csv")
    if not os.path.exists(results):
        return out
    with open(results) as f:
        for row in csv.DictReader(f):
            name = row["Row Names"]
            model_dir = os.path.join(path, "models", "0", name)
            if not os.path.isdir(model_dir):
                continue  # the "Mean" row
            d = {key: float(row[key]) * 100 for _, key in METRICS}
            stats_path = os.path.join(model_dir, "training_stats.json")
            if os.path.exists(stats_path):
                with open(stats_path) as s:
                    d["history"] = json.load(s)["history"]
            stage_path = os.path.join(model_dir, "eval_last", "stage.json")
            if os.path.exists(stage_path):
                with open(stage_path) as s:
                    d["stage"] = json.load(s)
            out[name.split("_", 1)[1]] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()

    runs = {os.path.basename(p): load_run(p) for p in glob.glob(os.path.join(args.root, "*")) if os.path.isdir(p)}
    runs = {k: runs[k] for k in sorted(runs, key=lambda k: (ORDER.index(k) if k in ORDER else 99, k)) if runs[k]}
    if not runs:
        raise SystemExit(f"no finished runs under {args.root}")

    overall, per_class, sizes, epochs = [], [], [], []
    for name, classes in runs.items():
        stage = [c["stage"]["overall"] for c in classes.values() if "stage" in c]
        dsc = mean([s["dsc_smooth"]["pixel_ap"] * 100 for s in stage])
        knn = mean([s["adapter_knn_smooth"]["pixel_ap"] * 100 for s in stage])
        # training statistics: mean over the last 10 meta epochs and all classes
        last10 = [h["train_stats"] for c in classes.values() for h in c.get("history", [])[-10:]
                  if h.get("train_stats")]
        collapses = mean([sum(h["collapse"] for h in c["history"]) for c in classes.values() if "history" in c])
        overall.append([name, " ".join(sorted(classes))]
                       + [fmt(mean([c[key] for c in classes.values()])) for _, key in METRICS]
                       + [fmt(knn), fmt(None if dsc is None or knn is None else knn - dsc), fmt(collapses)]
                       + [fmt(mean([s.get(k) for s in last10]), 4) for k in STATS])
        for cls, c in sorted(classes.items()):
            history = c.get("history", [])
            per_class.append([name, cls] + [fmt(c[key]) for _, key in METRICS]
                             + [sum(h["collapse"] for h in history) if history else "-"])
            for h in history:
                epochs.append({"run": name, "class": cls, "meta_epoch": h["meta_epoch"], "i_auroc": h["i_auroc"],
                               "collapse": int(h["collapse"]), **(h.get("train_stats") or {})})
        images = [r for c in classes.values() if "stage" in c for r in c["stage"]["per_image"]]
        for label, lo, hi in BINS:
            part = [r for r in images if lo <= r["area"] < hi]
            if part:
                sizes.append([name, label, len(part),
                              fmt(mean([r["adapter_knn_smooth"] * 100 for r in part])),
                              fmt(mean([r["dsc_smooth"] * 100 for r in part]))])

    text = ["## Mean over the classes of each run (last checkpoint)\n",
            table(["run", "classes"] + [m for m, _ in METRICS]
                  + ["adapter kNN Pixel-AP", "gap (kNN - dsc)", "collapses/class"] + STATS, overall),
            "Compare runs only when they cover the same classes.\n",
            "\n## Per class\n",
            table(["run", "class"] + [m for m, _ in METRICS] + ["collapses"], per_class),
            "\n## Per defect size (mean per-image Pixel-AP)\n",
            table(["run", "defect area", "images", "adapter kNN", "discriminator"], sizes)]
    with open(os.path.join(args.root, "summary.md"), "w") as f:
        f.write("\n".join(text))
    if epochs:
        keys = list(dict.fromkeys(k for e in epochs for k in e))
        with open(os.path.join(args.root, "epochs.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(epochs)
    print("\n".join(text))


if __name__ == "__main__":
    main()
