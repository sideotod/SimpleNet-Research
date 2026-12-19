import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from synthesis_utils import EDITOR_PY, PROJECT_ROOT, SIMPLENET_PY


def run_step(cmd: list[str], cwd: Path, label: str):
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    print(f"=== [{label}] {' '.join(cmd)} ===", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    print(f"=== [{label}] DONE in {time.monotonic() - t0:.1f}s ===", flush=True)


def run_class(cls: str, smoke: bool = False) -> dict:
    t0 = time.monotonic()
    out_dir = (PROJECT_ROOT / "smoke" / cls) if smoke else (PROJECT_ROOT / "classes" / cls)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Foreground boxes (train/good only)
    if not (out_dir / "boxes_summary.json").exists():
        run_step(
            [SIMPLENET_PY, "-Bu", str(PROJECT_ROOT / "boxes.py"), "--cls", cls, "--out", str(out_dir)],
            PROJECT_ROOT,
            f"{cls}:boxes",
        )

    # Stage 2: Automated VLM anomaly proposals (5 evenly spaced train/good images)
    if not (out_dir / "types.json").exists():
        run_step(
            [SIMPLENET_PY, "-Bu", str(PROJECT_ROOT / "vlm_types.py"), "--cls", cls, "--out", str(out_dir)],
            PROJECT_ROOT,
            f"{cls}:vlm",
        )

    # Stage 3: FLUX paired (N, D) generation + size-stratified High/Low N split
    if not (out_dir / "generated.json").exists():
        gen_cmd = [
            EDITOR_PY,
            "-Bu",
            str(PROJECT_ROOT / "generate.py"),
            "--cls",
            cls,
            "--out",
            str(out_dir),
        ]
        if smoke:
            gen_cmd += ["--target", "4", "--max-nN", "80", "--max-nD", "60", "--max-wall", "300"]
        else:
            gen_cmd += ["--target", "200", "--max-nN", "1800", "--max-nD", "1000", "--max-wall", "2700"]
        run_step(gen_cmd, PROJECT_ROOT, f"{cls}:generate")

    # Stage 4: Feature cache (X + High N) + direct F(D) teacher bank
    if not (out_dir / "teacher.json").exists() or (
        not (out_dir / "report.json").exists() and not (out_dir / "features_X_HN.npy").exists()
    ):
        run_step(
            [SIMPLENET_PY, "-Bu", str(PROJECT_ROOT / "build_cache_and_bank.py"), "--cls", cls, "--out", str(out_dir)],
            PROJECT_ROOT,
            f"{cls}:cache_bank",
        )

    # Stage 5: F2_GD training
    last_ep = 2 if smoke else 40
    if not (out_dir / "f2_gd" / f"{last_ep}.pt").exists() and not (out_dir / "report.json").exists():
        train_cmd = [
            SIMPLENET_PY,
            "-Bu",
            str(PROJECT_ROOT / "train_graded_distance.py"),
            "--cls",
            cls,
            "--out",
            str(out_dir),
        ]
        if smoke:
            train_cmd += ["--epochs", "2", "--steps", "20", "--save-from", "1"]
        else:
            train_cmd += ["--epochs", "40", "--steps", "320", "--save-from", "21"]
        run_step(train_cmd, PROJECT_ROOT, f"{cls}:train")

    # Stage 6: Evaluation + disk cleanup
    if not (out_dir / "report.json").exists():
        eval_cmd = [
            SIMPLENET_PY,
            "-Bu",
            str(PROJECT_ROOT / "evaluate_graded_distance.py"),
            "--cls",
            cls,
            "--out",
            str(out_dir),
            "--cleanup",
        ]
        if smoke:
            eval_cmd += ["--eval-from", "1", "--eval-to", "2", "--pro-from", "2"]
        else:
            eval_cmd += ["--eval-from", "21", "--eval-to", "40", "--pro-from", "36"]
        run_step(eval_cmd, PROJECT_ROOT, f"{cls}:eval")

    gen_meta = json.loads((out_dir / "generated.json").read_text())
    teacher = json.loads((out_dir / "teacher.json").read_text())
    report = json.loads((out_dir / "report.json").read_text())

    summary_row = {
        "cls": cls,
        "smoke": smoke,
        "status": "ok",
        "wall_seconds": round(time.monotonic() - t0, 2),
        "n_train": gen_meta["n_train"],
        "kept_total": gen_meta["kept_total"],
        "n_hn": teacher["n_hn"],
        "low_N_in_bank": teacher["low_N_in_bank"],
        "confirmed_patches": teacher["confirmed_patches_total"],
        "ep_last": report["ep_last"],
        "mean_21_40": report["summary_all_eval_epochs"],
        "mean_36_40": report["summary_pro_epochs"],
    }
    return summary_row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    res = run_class(args.cls, smoke=args.smoke)
    print("CLASS_COMPLETE", json.dumps(res), flush=True)
