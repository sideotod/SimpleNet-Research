import json
import time
from pathlib import Path

from boxes import extract_class_boxes
from synthesis_utils import CLASSES, PROJECT_ROOT


def main():
    t0 = time.monotonic()
    results = []
    print(
        f"{'class':12s} {'N':>4s} {'obj%':>6s} {'s64%':>6s} {'fb':>3s} "
        f"{'img32':>5s} {'img48':>5s} {'img64':>5s} {'tot32':>7s} {'tot48':>7s} {'tot64':>7s}",
        flush=True,
    )
    for cls in CLASSES:
        res = extract_class_boxes(cls, out_dir=None)
        results.append(res)
        print(
            f"{cls:12s} {res['n_train']:4d} {res['is_obj_frac']*100:5.1f}% {res['strict_64_img_frac']*100:5.1f}% "
            f"{'Y' if res['used_fallback'] else 'N':>3s} "
            f"{res['imgs_with_size']['32']:5d} {res['imgs_with_size']['48']:5d} {res['imgs_with_size']['64']:5d} "
            f"{res['total_boxes_by_size']['32']:7d} {res['total_boxes_by_size']['48']:7d} {res['total_boxes_by_size']['64']:7d}",
            flush=True,
        )
        for w in ("32", "48", "64"):
            assert res["total_boxes_by_size"][w] > 0, f"{cls} has 0 boxes for size {w}!"

    out_path = PROJECT_ROOT / "all15_boxes_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"wall_seconds": round(time.monotonic() - t0, 2), "classes": results}, indent=2))
    print(f"ALL 15 CLASSES PASSED in {time.monotonic() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
