"""Report tables and figures from a finished run (HW2 addition, CPU only).

    python make_figures.py --run results/MVTecAD_Results/simplenet_mvtec_paper/baseline

Reads results.csv, training_stats.json, tb/ event files and eval_* outputs, and writes
<run>/figures/:
    results.csv / .md       last vs best(oracle), last-10 mean±std, collapse count
    efficiency.csv / .md    training time / VRAM + inference (needs evaluate.py --bench)
    layer.csv / .md         layer2 / layer3 kNN analysis (needs evaluate.py --layer_analysis)
    stage_summary.md, stage.csv, defect_size.md/.png, defect_type.csv
                            E1: signal lost per stage / per defect size (needs --stage_analysis)
    knn_summary.md, knn.csv E2: kNN vs SimpleNet accuracy / speed / memory (needs --knn_bench)
    epoch_auroc.png         I-AUROC per meta epoch, every class
    train_dynamics.png      loss / p_true / p_fake per iteration
    feature_dynamics.png    fa/* statistics per meta epoch (needs --feat_analysis)
    features_<class>.png    PCA / t-SNE before vs after the adapter (needs --feat_dump)
    scores_<class>.png      anomaly-score and nearest-neighbour-distance histograms
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Validated categorical slots (light mode) + neutral for context
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, MUTED = "#9a9893", "#0b0b0b", "#52514e"
SET_STYLE = {  # patch set -> (label, color)
    "train": ("normal (train)", GRAY),
    "good": ("normal (test)", BLUE),
    "defect": ("real defect", ORANGE),
    "fake": ("fake (noise)", AQUA),
}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 10,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e5e1",
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 150,
})


def class_dirs(run):
    dirs = sorted(glob.glob(os.path.join(run, "models", "0", "*_*")))  # mvtec_<class> / mvtec2_<class>
    return {os.path.basename(d).split("_", 1)[1]: d for d in dirs}


def load_history(d):
    p = os.path.join(d, "training_stats.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def save_table(df, out, name):
    df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    fmt = lambda v: f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    with open(os.path.join(out, f"{name}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def mark_collapses(ax, hist):
    for h in hist:
        if h.get("collapse"):
            ax.axvline(h["meta_epoch"], color=MUTED, lw=0.8, ls=":", zorder=0)


# ---------------------------------------------------------------- tables
def results_table(run, classes, out):
    if not os.path.exists(os.path.join(run, "results.csv")):
        return None
    res = pd.read_csv(os.path.join(run, "results.csv"), index_col=0)
    rows = []
    for c, d in classes.items():
        st = load_history(d)
        key = os.path.basename(d)
        if st is None or key not in res.index:
            continue
        r, h = res.loc[key], st["history"]
        tail = np.array([x["i_auroc"] for x in h[-10:]]) * 100
        rows.append({
            "class": c,
            "last I-AUROC": r["last_instance_auroc"] * 100, "last P-AUROC": r["last_full_pixel_auroc"] * 100,
            "last AUPRO": r["last_anomaly_pixel_auroc"] * 100, "last Pixel-AP": r["last_pixel_ap"] * 100,
            "best I-AUROC": r["instance_auroc"] * 100, "best P-AUROC": r["full_pixel_auroc"] * 100,
            "best AUPRO": r["anomaly_pixel_auroc"] * 100, "best Pixel-AP": r["pixel_ap"] * 100,
            "last10 I-AUROC mean": tail.mean(), "last10 I-AUROC std": tail.std(),
            "collapses": sum(bool(x.get("collapse")) for x in h),
        })
    df = pd.DataFrame(rows)
    if len(df):
        mean = df.drop(columns="class").mean().to_dict()
        df = pd.concat([df, pd.DataFrame([{"class": "Mean", **mean}])], ignore_index=True)
        save_table(df, out, "results")
    return df


def efficiency_table(run, classes, out):
    ev_path = os.path.join(run, "eval_last.csv")
    ev = pd.read_csv(ev_path).set_index("class") if os.path.exists(ev_path) else None
    rows = []
    for c, d in classes.items():
        st = load_history(d)
        if st is None:
            continue
        row = {"class": c, "train time (min)": st["total_train_time_sec"] / 60,
               "train peak VRAM (MiB)": st["max_train_vram_mib"]}
        if ev is not None and c in ev.index:
            for path in ("model", "lean", "original"):
                for k, label in (("fps", "FPS"), ("latency_b1_ms", "latency b1 (ms)"),
                                 ("peak_vram_mib", "VRAM (MiB)")):
                    col = f"{path}_{k}"
                    if col in ev.columns:
                        row[f"{path} {label}"] = ev.loc[c, col]
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        mean = df.drop(columns="class").mean().to_dict()
        df = pd.concat([df, pd.DataFrame([{"class": "Mean", **mean}])], ignore_index=True)
        save_table(df, out, "efficiency")
    return df


def layer_table(classes, out):
    rows = []
    for c, d in classes.items():
        p = os.path.join(d, "eval_last", "layer.json")
        if not os.path.exists(p):
            continue
        with open(p) as f:
            layer = json.load(f)
        with open(os.path.join(d, "eval_last", "eval.json")) as f:
            sn = json.load(f)
        row = {"class": c}
        for k, v in layer.items():
            row[f"{k} I-AUROC"] = v["i_auroc"] * 100
            row[f"{k} P-AUROC"] = v["p_auroc"] * 100
            row[f"{k} Pixel-AP"] = v["pixel_ap"] * 100
        row.update({"SimpleNet I-AUROC": sn["i_auroc"] * 100, "SimpleNet P-AUROC": sn["p_auroc"] * 100,
                    "SimpleNet Pixel-AP": sn["pixel_ap"] * 100})
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        mean = df.drop(columns="class").mean().to_dict()
        df = pd.concat([df, pd.DataFrame([{"class": "Mean", **mean}])], ignore_index=True)
        save_table(df, out, "layer")
    return df


STAGES = [("backbone_knn", "backbone kNN"), ("adapter_knn", "adapter kNN"), ("dsc", "discriminator")]
SIZE_BINS = [0, 0.005, 0.02, 0.08, 1.01]
SIZE_NAMES = ["<0.5%", "0.5-2%", "2-8%", ">8%"]


def load_eval(d, name):
    p = os.path.join(d, "eval_last", name)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def stage_tables(classes, out):
    """E1: per-class csv + mean summary (rows = stage x smoothing)."""
    rows, per_image = [], []
    for c, d in classes.items():
        st = load_eval(d, "stage.json")
        if st is None:
            continue
        row = {"class": c}
        for k, v in st["overall"].items():
            row.update({f"{k} {m}": v[m] * 100 for m in ("i_auroc", "p_auroc", "pixel_ap")})
        rows.append(row)
        per_image += [{"class": c, **r} for r in st["per_image"]]
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "stage.csv"), index=False)
    mean = df.drop(columns="class").mean()
    summary = []
    for s, label in STAGES:
        for sm in ("raw", "smooth"):
            summary.append({"stage": label, "upsampling": "bilinear" if sm == "raw" else "bilinear + gaussian",
                            "I-AUROC": mean[f"{s}_{sm} i_auroc"], "P-AUROC": mean[f"{s}_{sm} p_auroc"],
                            "Pixel-AP": mean[f"{s}_{sm} pixel_ap"]})
    save_table(pd.DataFrame(summary), out, "stage_summary")

    # defect size: mean per-image AP per area bin (pooled over classes)
    pi = pd.DataFrame(per_image)
    pi["size"] = pd.cut(pi["area"], SIZE_BINS, labels=SIZE_NAMES, right=False)
    pi.to_csv(os.path.join(out, "defect_images.csv"), index=False)
    keys = [f"{s}_{sm}" for s, _ in STAGES for sm in ("raw", "smooth")]
    size = pi.groupby("size", observed=False)[keys].mean() * 100
    size.insert(0, "images", pi.groupby("size", observed=False).size())
    save_table(size.reset_index(), out, "defect_size")
    kind = pi.groupby(["class", "anomaly"])[keys].mean() * 100
    kind.insert(0, "images", pi.groupby(["class", "anomaly"]).size())
    kind.reset_index().to_csv(os.path.join(out, "defect_type.csv"), index=False)

    series = [("backbone_knn_smooth", "backbone kNN", BLUE, "-"), ("adapter_knn_smooth", "adapter kNN", AQUA, "-"),
              ("dsc_raw", "discriminator (no smoothing)", ORANGE, "--"),
              ("dsc_smooth", "discriminator (SimpleNet)", ORANGE, "-")]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    x = np.arange(len(SIZE_NAMES))
    for key, label, color, ls in series:
        ax.plot(x, size[key].values, ls, color=color, marker="o", ms=5, label=label)
    ax.set_xticks(x, [f"{n}\n(n={int(k)})" for n, k in zip(SIZE_NAMES, size["images"].values)])
    ax.set_xlabel("defect area / image area")
    ax.set_ylabel("per-image Pixel-AP (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Localization vs defect size (last checkpoint, all classes)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "defect_size.png"))
    plt.close(fig)


def knn_table(classes, out):
    """E2: memory-bank kNN vs SimpleNet (lean inference path): accuracy, speed, memory."""
    rows = []
    for c, d in classes.items():
        kn, ev = load_eval(d, "knn.json"), load_eval(d, "eval.json")
        if kn is None or ev is None:
            continue
        lean = ev.get("efficiency", {}).get("lean", {})
        lean = {k: lean.get(k, np.nan) for k in ("fps", "latency_b1_ms", "peak_vram_mib")}
        rows.append({"class": c, "method": "SimpleNet", "bank patches": 0,
                     "storage (MiB)": kn["simplenet_param_mib"], "I-AUROC": ev["i_auroc"] * 100,
                     "P-AUROC": ev["p_auroc"] * 100, "Pixel-AP": ev["pixel_ap"] * 100, "FPS": lean["fps"],
                     "latency b1 (ms)": lean["latency_b1_ms"], "VRAM (MiB)": lean["peak_vram_mib"]})
        for r, e in kn.items():
            if not isinstance(e, dict):
                continue
            rows.append({"class": c, "method": f"kNN {float(r) * 100:g}%", "bank patches": e["bank_patches"],
                         "storage (MiB)": e["bank_mib"], "I-AUROC": e["i_auroc"] * 100,
                         "P-AUROC": e["p_auroc"] * 100, "Pixel-AP": e["pixel_ap"] * 100, "FPS": e["fps"],
                         "latency b1 (ms)": e["latency_b1_ms"], "VRAM (MiB)": e["peak_vram_mib"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "knn.csv"), index=False)
    order = list(dict.fromkeys(df["method"]))
    summary = df.drop(columns="class").groupby("method", sort=False).mean().reindex(order).reset_index()
    save_table(summary, out, "knn_summary")


# ---------------------------------------------------------------- figures
def epoch_auroc(classes, out):
    hists = {c: load_history(d) for c, d in classes.items()}
    hists = {c: h["history"] for c, h in hists.items() if h}
    if not hists:
        return
    n = len(hists)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.0 * rows), sharex=True, squeeze=False)
    for ax, (c, h) in zip(axes.flat, hists.items()):
        x = [e["meta_epoch"] for e in h]
        y = np.array([e["i_auroc"] for e in h]) * 100
        ax.plot(x, y, color=BLUE)
        b = int(np.argmax(y))
        ax.plot(x[b], y[b], "*", color=INK, ms=8, zorder=3)
        ax.plot(x[-1], y[-1], "o", color=INK, ms=5, zorder=3)
        mark_collapses(ax, h)
        ax.set_title(f"{c}  last {y[-1]:.1f} / best {y[b]:.1f}")
        ax.set_ylim(max(40, y.min() - 3), 101)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("meta epoch")
    fig.suptitle("Test I-AUROC per meta epoch  (★ best, ● last, dotted = collapse)", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "epoch_auroc.png"))
    plt.close(fig)


def train_dynamics(classes, focus, out):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tags = ["loss", "p_true", "p_fake"]
    data = {}
    for c in focus:
        if c not in classes or not os.path.isdir(os.path.join(classes[c], "tb")):
            continue
        acc = EventAccumulator(os.path.join(classes[c], "tb"), size_guidance={"scalars": 0})
        acc.Reload()
        if not set(tags) <= set(acc.Tags()["scalars"]):
            continue
        data[c] = {t: np.array([(e.step, e.value) for e in acc.Scalars(t)]) for t in tags}
    if not data:
        return
    fig, axes = plt.subplots(len(data), 3, figsize=(9.5, 2.0 * len(data)), squeeze=False, sharex=True)
    for r, (c, d) in enumerate(data.items()):
        total = d["loss"][:, 0].max() + 1
        for j, t in enumerate(tags):
            ax = axes[r, j]
            x = d[t][:, 0] / total * 40
            ax.plot(x, d[t][:, 1], color=BLUE, lw=1)
            if t == "loss":
                ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_title(f"{c} — {t}")
    for ax in axes[-1]:
        ax.set_xlabel("meta epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "train_dynamics.png"))
    plt.close(fig)


def feature_dynamics(classes, focus, out):
    hists = {}
    for c in focus:
        st = load_history(classes[c]) if c in classes else None
        if st and st["history"][0].get("feature_analysis"):
            hists[c] = st["history"]
    if not hists:
        return
    panels = [
        ("anomaly score (mean)", [(f"score_mean/{k}", k) for k in ("train", "good", "defect", "fake")]),
        # nn_after/fake is left out: it always equals the noise norm (its own source patch is in the bank)
        ("NN distance to train (after adapter)", [(f"nn_after/{k}", k) for k in ("good", "defect")]),
        ("patch AUROC: defect vs normal", [("auroc/defect_vs_good", "defect")]),
        ("relative weight change", [("weight_change/adapter", "adapter"), ("weight_change/dsc", "dsc")]),
    ]
    extra = {"adapter": ("adapter", BLUE), "dsc": ("discriminator", ORANGE)}
    fig, axes = plt.subplots(len(hists), len(panels), figsize=(3.2 * len(panels), 2.2 * len(hists)),
                             squeeze=False, sharex=True)
    for r, (c, h) in enumerate(hists.items()):
        x = [e["meta_epoch"] for e in h]
        for j, (title, series) in enumerate(panels):
            ax = axes[r, j]
            for key, name in series:
                label, color = SET_STYLE.get(name, extra.get(name, (name, BLUE)))
                y = [e["feature_analysis"].get(key, np.nan) for e in h]
                ax.plot(x, y, color=color, label=label)
            mark_collapses(ax, h)
            ax.set_title(f"{c} — {title}")
            if r == 0 and len(series) > 1:
                ax.legend(fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("meta epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "feature_dynamics.png"))
    plt.close(fig)


def features_2d(classes, out, n_tsne=600, seed=0):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    rng = np.random.RandomState(seed)
    for c, d in classes.items():
        p = os.path.join(d, "eval_last", "features.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        fig, axes = plt.subplots(2, 2, figsize=(8, 7))
        for col, space in enumerate(("before", "after")):
            # draw order: context first, real defects on top
            keys = [k for k in ("train", "fake", "good", "defect") if f"{space}_{k}" in z]
            subs = {}
            for k in keys:
                x = z[f"{space}_{k}"].astype(np.float32)
                subs[k] = x[rng.choice(len(x), min(n_tsne, len(x)), replace=False)]
            allx = np.concatenate(list(subs.values()))
            lab = np.concatenate([[k] * len(v) for k, v in subs.items()])
            emb = {"PCA": PCA(2, random_state=seed).fit_transform(allx),
                   "t-SNE": TSNE(2, random_state=seed, init="pca", perplexity=30).fit_transform(allx)}
            for row, (method, e) in enumerate(emb.items()):
                ax = axes[row, col]
                for k in keys:
                    label, color = SET_STYLE[k]
                    m = lab == k
                    ax.scatter(e[m, 0], e[m, 1], s=8, color=color, label=label, alpha=0.7,
                               edgecolors="white", linewidths=0.3)
                ax.set_title(f"{method} — {space} adapter")
                ax.set_xticks([])
                ax.set_yticks([])
        axes[0, 1].legend(loc="best", fontsize=8, markerscale=1.5)
        fig.suptitle(f"{c}: patch features (last checkpoint)", color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"features_{c}.png"))
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(9, 3))
        for ax, prefix, title in ((axes[0], "score", "anomaly score  −D(x)"),
                                  (axes[1], "nn", "NN distance to normal train (after adapter)")):
            sets = ("train", "good", "defect", "fake") if prefix == "score" else ("train", "good", "defect")
            vals = {k: z[f"{prefix}_{k}"] for k in sets if f"{prefix}_{k}" in z}
            bins = np.linspace(min(v.min() for v in vals.values()), max(v.max() for v in vals.values()), 60)
            for k, v in vals.items():
                label, color = SET_STYLE[k]
                ax.hist(v, bins=bins, density=True, histtype="step", lw=2, color=color, label=label)
            ax.set_title(title)
        axes[0].legend(fontsize=8)
        fig.suptitle(f"{c} (last checkpoint)", color=INK)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"scores_{c}.png"))
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--focus", nargs="+", default=["screw", "cable", "grid", "bottle"],
                    help="classes for the per-iteration / per-epoch dynamics figures")
    args = ap.parse_args()
    out = os.path.join(args.run, "figures")
    os.makedirs(out, exist_ok=True)
    classes = class_dirs(args.run)

    results_table(args.run, classes, out)
    efficiency_table(args.run, classes, out)
    layer_table(classes, out)
    stage_tables(classes, out)
    knn_table(classes, out)
    epoch_auroc(classes, out)
    train_dynamics(classes, args.focus, out)
    feature_dynamics(classes, args.focus, out)
    features_2d(classes, out)
    print("figures ->", out)
    for f in sorted(os.listdir(out)):
        print("  ", f)


if __name__ == "__main__":
    main()
