import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw


def review_sort_key(key: str) -> int:
    return int.from_bytes(hashlib.sha256(("0:review" + key).encode()).digest()[:4], "big")


def crop_context(img: Image.Image, box: list[int], pad: int = 32, out_size: int = 192) -> Image.Image:
    l, t, u, v = box
    cl, ct = max(0, l - pad), max(0, t - pad)
    cu, cv = min(512, u + pad), min(512, v + pad)
    crop = img.crop((cl, ct, cu, cv)).resize((out_size, out_size), Image.Resampling.NEAREST)
    return crop


def main():
    root = Path.home() / "Projects/SimpleNet_NeonAuto_1215"
    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"

    sources = json.loads((bauto / "sources.json").read_text())
    types = json.loads((bauto / "types.json").read_text())
    kept = json.loads((root / "kept.json").read_text())

    out_dir = root / "review_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)

    review_manifest = {}
    tile = 256
    ztile = 192
    hdr = 34
    row_h = tile + 26
    cols_w = tile * 3 + ztile * 3 + 50

    for typ_idx, tinfo in enumerate(types):
        sub = [r for r in kept if r["typ"] == typ_idx]
        sub.sort(key=lambda r: review_sort_key(r["key"]))
        picked = sub[:8]
        review_manifest[str(typ_idx)] = {
            "type_name": tinfo["name"],
            "prompt": tinfo["prompt"],
            "total_in_type": len(sub),
            "selected_keys": [r["key"] for r in picked],
            "selected_meta": [
                {
                    "row": idx,
                    "key": r["key"],
                    "hash4_hex": hashlib.sha256(("0:review" + r["key"]).encode()).hexdigest()[:8],
                    "i": r["i"],
                    "file": r["file"],
                    "w": r["w"],
                    "box": r["box"],
                }
                for idx, r in enumerate(picked)
            ],
        }
        if not picked:
            continue

        canvas = Image.new("RGB", (cols_w, hdr + row_h * len(picked)), (245, 245, 245))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (10, 8),
            f"Type {typ_idx}: {tinfo['name']} | Blind Review (scores hidden) | Columns: X | N | D | X-zoom | N-zoom | D-zoom",
            fill=(15, 15, 15),
        )

        for r_idx, rec in enumerate(picked):
            y0 = hdr + r_idx * row_h
            src_row = sources[rec["i"]]
            x_img = Image.open(dataset_root / src_row["file"]).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
            n_img = Image.open(root / "main" / f"{rec['key']}N.png").convert("RGB")
            d_img = Image.open(root / "main" / f"{rec['key']}D.png").convert("RGB")
            box = rec["box"]

            # Draw subtle green box on a copy of X (full view only) to show edit location
            x_vis = x_img.copy()
            d_x = ImageDraw.Draw(x_vis)
            d_x.rectangle(box, outline=(0, 220, 0), width=2)

            label = f"[{r_idx}] key={rec['key']} | src={rec['file']} | w={rec['w']}px"
            draw.text((10, y0 + 4), label, fill=(20, 20, 20))

            img_y = y0 + 22
            x_off = 10
            for im in (x_vis, n_img, d_img):
                canvas.paste(im.resize((tile, tile), Image.Resampling.LANCZOS), (x_off, img_y))
                x_off += tile + 6
            x_off += 6
            for im in (x_img, n_img, d_img):
                z = crop_context(im, box, pad=28, out_size=ztile)
                canvas.paste(z, (x_off, img_y + (tile - ztile) // 2))
                x_off += ztile + 6

        out_path = out_dir / f"review_sheet_t{typ_idx}.jpg"
        canvas.save(out_path, quality=92)
        print(f"SAVED {out_path} ({len(picked)} pairs)", flush=True)

    (out_dir / "review_manifest.json").write_text(json.dumps(review_manifest, indent=2))
    print("REVIEW_SHEETS_DONE", flush=True)


if __name__ == "__main__":
    main()
