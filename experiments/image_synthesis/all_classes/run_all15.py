import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from synthesis_utils import CLASSES, PROJECT_ROOT
from run_one_class import run_class


def write_summary(rows: list[dict], summary_path: Path):
    lines = [
        "# General15 `F2_GD` Progress Summary",
        "",
        f"Updated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
        "| # | Class | Status | Kept | HighN | Ep40 I-AUC | Ep40 P-AUC | Ep40 P-AP | Ep40 PRO | Mean(21-40) P-AP | Mean(36-40) PRO | Wall(m) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    for idx, cls in enumerate(CLASSES, 1):
        match = [r for r in rows if r.get("cls") == cls]
        if not match:
            lines.append(f"| {idx} | `{cls}` | pending | - | - | - | - | - | - | - | - | - |")
            continue
        r = match[-1]
        if r.get("status") != "ok":
            lines.append(f"| {idx} | `{cls}` | **ERROR** | - | - | - | - | - | - | - | - | {r.get('wall_seconds', 0)/60:.1f} |")
            continue
        ep40 = r["ep_last"]
        m20 = r["mean_21_40"]
        m5 = r["mean_36_40"]
        lines.append(
            f"| {idx} | `{cls}` | done | {r['kept_total']} | {r['n_hn']} | "
            f"{ep40['i_auroc']*100:.2f} | {ep40['pixel_auroc']*100:.2f} | "
            f"{ep40['pixel_ap']*100:.2f} | {ep40['pro']*100:.2f} | "
            f"{m20['pixel_ap']['mean']*100:.2f}±{m20['pixel_ap']['std']*100:.2f} | "
            f"{m5['pro']['mean']*100:.2f}±{m5['pro']['std']*100:.2f} | "
            f"{r['wall_seconds']/60:.1f} |"
        )
    if ok_rows:
        mean_i = np.mean([r["ep_last"]["i_auroc"] * 100 for r in ok_rows])
        mean_p = np.mean([r["ep_last"]["pixel_auroc"] * 100 for r in ok_rows])
        mean_ap = np.mean([r["ep_last"]["pixel_ap"] * 100 for r in ok_rows])
        mean_pro = np.mean([r["ep_last"]["pro"] * 100 for r in ok_rows])
        mean_ap20 = np.mean([r["mean_21_40"]["pixel_ap"]["mean"] * 100 for r in ok_rows])
        mean_pro5 = np.mean([r["mean_36_40"]["pro"]["mean"] * 100 for r in ok_rows])
        lines.append(
            f"| - | **Mean ({len(ok_rows)}/15)** | - | - | - | "
            f"**{mean_i:.2f}** | **{mean_p:.2f}** | **{mean_ap:.2f}** | **{mean_pro:.2f}** | "
            f"**{mean_ap20:.2f}** | **{mean_pro5:.2f}** | - |"
        )
    summary_path.write_text("\n".join(lines) + "\n")


def main():
    progress_path = PROJECT_ROOT / "PROGRESS.jsonl"
    summary_path = PROJECT_ROOT / "SUMMARY.md"
    rows: list[dict] = []
    if progress_path.exists():
        for line in progress_path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    write_summary(rows, summary_path)

    for idx, cls in enumerate(CLASSES, 1):
        t0 = time.monotonic()
        print(f"\n================ [{idx}/15] START {cls} ================\n", flush=True)
        try:
            row = run_class(cls, smoke=False)
            row["timestamp"] = datetime.now(timezone.utc).isoformat()
        except Exception as e:
            row = {
                "cls": cls,
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
                "wall_seconds": round(time.monotonic() - t0, 2),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            print(f"ERROR on {cls}: {e}\n{row['traceback']}", flush=True)
        rows.append(row)
        with open(progress_path, "a") as f:
            print(json.dumps(row), file=f, flush=True)
        write_summary(rows, summary_path)

    print("\n================ ALL 15 CLASSES FINISHED ================\n", flush=True)


if __name__ == "__main__":
    main()
