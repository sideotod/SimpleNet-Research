import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from synthesis_utils import VLM_DIR, list_train_good

CHAT_TEMPLATE = (
    '{% for message in messages %}'
    '{{ "<|im_start|>" + message["role"] + "\\n" + message["content"] + "<|im_end|>\\n" }}'
    '{% endfor %}'
    '{{ "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n" }}'
)

PROMPT = (
    "Look at all five normal photographs together. Propose physically plausible, visually distinct "
    "local surface anomalies that can be applied on arbitrary foreground patches while preserving "
    "outline, geometry and topology. Assume normal texture can be reconstructed from surrounding "
    "context. Prefer 3 to 5, no minimum, omit anything requiring specific parts or locations. "
    "Return ONLY a JSON array of objects with exactly two string fields name and prompt. "
    "Each prompt is a short direct image editing instruction for a single patch. "
    "No coordinates, no location constraints. /no_think"
)


def parse_types_json(raw: str) -> list[dict]:
    """Extract and validate a JSON array of {name, prompt} objects from VLM output."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()

    # Find outermost JSON array
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        raise ValueError("No JSON array brackets found in VLM output")
    arr = json.loads(text[start : end + 1])
    if not isinstance(arr, list):
        raise ValueError("Parsed JSON is not a list")

    cleaned = []
    seen = set()
    for item in arr:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        prompt = item.get("prompt")
        if not isinstance(name, str) or not isinstance(prompt, str):
            continue
        name = name.strip()
        prompt = prompt.strip()
        if not name or not prompt:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"name": name, "prompt": prompt})
    return cleaned[:5]


def run_vlm_once(img_paths: list[Path], out_dir: Path, temp: float, seed: int, suffix: str = "") -> tuple[str, str, int]:
    cli = VLM_DIR / "llama-b13265/llama-mtmd-cli"
    model = VLM_DIR / "Qwen3.5-9B-Q4_K_M.gguf"
    mmproj = VLM_DIR / "mmproj-F16.gguf"

    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{VLM_DIR / 'llama-b13265'}:{VLM_DIR}"

    cmd = [
        str(cli),
        "-m",
        str(model),
        "--mmproj",
        str(mmproj),
        "--image",
        ",".join(str(p) for p in img_paths),
        "-ngl",
        "0",
        "-t",
        "6",
        "-c",
        "16384",
        "-n",
        "2600",
        "--seed",
        str(seed),
        "--temp",
        str(temp),
        "--jinja",
        "--chat-template",
        CHAT_TEMPLATE,
        "-p",
        PROMPT,
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    (out_dir / f"proposal{suffix}.txt").write_text(proc.stdout)
    (out_dir / f"vlm{suffix}.log").write_text(proc.stderr)
    return proc.stdout, proc.stderr, proc.returncode


def generate_vlm_types(cls: str, out_dir: Path) -> list[dict]:
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = list_train_good(cls)
    n_train = len(files)
    idxs = np.linspace(0, n_train - 1, 5, dtype=int).tolist()
    img_paths = [files[i] for i in idxs]

    attempts = []
    parsed = None
    for attempt_idx, (temp, seed, suffix) in enumerate([(0.0, 0, ""), (0.2, 1, "_retry")]):
        t_a = time.monotonic()
        stdout, stderr, rc = run_vlm_once(img_paths, out_dir, temp=temp, seed=seed, suffix=suffix)
        encoded_count = len(re.findall(r"mtmd batch encoding done", stderr))
        deprecated_warn = "DEPRECATED: argument '--image'" in stderr
        err_msg = None
        try:
            cand = parse_types_json(stdout)
            if len(cand) < 2:
                raise ValueError(f"Only {len(cand)} valid anomaly types (< 2)")
            parsed = cand
        except Exception as e:
            err_msg = str(e)
        attempts.append(
            {
                "attempt": attempt_idx,
                "temp": temp,
                "seed": seed,
                "rc": rc,
                "encoded_images_logged": encoded_count,
                "deprecated_image_warn": deprecated_warn,
                "seconds": round(time.monotonic() - t_a, 2),
                "error": err_msg,
                "n_types": len(parsed) if parsed is not None else 0,
            }
        )
        if parsed is not None:
            break

    if parsed is None:
        raise RuntimeError(f"VLM failed to produce >=2 valid anomaly types for {cls}: {attempts}")

    (out_dir / "types.json").write_text(json.dumps(parsed, indent=2))
    meta = {
        "cls": cls,
        "selected_indices": idxs,
        "selected_files": [p.name for p in img_paths],
        "n_types": len(parsed),
        "attempts": attempts,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    (out_dir / "vlm_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"VLM_DONE cls={cls} n_types={len(parsed)} encoded={attempts[-1]['encoded_images_logged']} "
        f"sec={meta['wall_seconds']:.1f} names={[t['name'] for t in parsed]}",
        flush=True,
    )
    return parsed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    generate_vlm_types(args.cls, Path(args.out))
