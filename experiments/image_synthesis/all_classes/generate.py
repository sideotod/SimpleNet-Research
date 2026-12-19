import argparse
import gc
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline as Pipeline
from PIL import Image, ImageDraw
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

from synthesis_utils import (
    DATASET_ROOT,
    FLUX_DIR,
    block8_color_diff,
    is_mag,
    seed_of,
    support,
)


def quotas(types: list[dict], target_total: int = 200) -> dict[str, int]:
    k = len(types)
    out = {}
    for i in range(k):
        n = target_total // k + int(i < target_total % k)
        vals = [n * t for t in [5, 3, 2]]
        freq = [v // 10 for v in vals]
        for j in sorted(range(3), key=lambda z: (-(vals[z] % 10), z))[: n - sum(freq)]:
            freq[j] += 1
        for w, t in zip([32, 48, 64], freq):
            out[f"{i}_{w}"] = t
    assert sum(out.values()) == target_total
    return out


def schedule(
    types: list[dict],
    coords: list[list[list[int]]],
    main_pool_ids: list[int],
    counts: dict[str, int],
    tally: dict[str, int],
    accepted_per_src: Counter,
    target_total: int = 200,
):
    """Round-robin multi-box source cycling across ALL N_train images without permanent source exclusion."""
    q = quotas(types, target_total)
    freq = Counter()
    visited = set()
    tried = Counter()
    r = random.Random(0)
    for tag in q:
        counts[tag] = 0
        tally[tag] = 0
    exhausted = set()
    n_pool = max(len(main_pool_ids), 1)
    max_q = max(q.values()) if q else 1
    max_tries_per_src = max(3, (max_q // n_pool) + 3)

    while True:
        todo = [k for k in q if counts[k] < q[k] and k not in exhausted]
        if not todo:
            break
        first = [k for k in todo if tally[k] < q[k]]
        if first:
            tag = min(first, key=lambda t: (tally[t] / max(q[t], 1), r.random()))
        else:
            tag = min(todo, key=lambda t: ((counts[t] + 1) / (q[t] + 1), tally[t] / max(q[t], 1), r.random()))
        typ, w = map(int, tag.split("_"))
        possible = [i for i in main_pool_ids if tried[tag, i] < max_tries_per_src]
        possible.sort(key=lambda i: (accepted_per_src[i], tried[tag, i], freq[i], r.random()))
        found = False
        for i in possible:
            locs = [(l, t) for l, t, size in coords[i] if size == w]
            if not locs:
                continue
            r.shuffle(locs)
            for l, t in locs:
                if (i, l, t, w) in visited:
                    continue
                b = [l, t, l + w, t + w]
                visited.add((i, l, t, w))
                freq[i] += 1
                tried[tag, i] += 1
                tally[tag] += 1
                yield typ, w, i, b
                found = True
                break
            if found:
                break
        if not found:
            exhausted.add(tag)


def assign_high_low(kept: list[dict], frac: float = 0.375) -> dict:
    """Size-stratified quantile High N split: lowest `c` within each box size `w`."""
    n_total = len(kept)
    if n_total == 0:
        raise RuntimeError("Zero accepted pairs; cannot split High/Low N")
    n_high_target = round(frac * n_total)
    if n_total >= 2:
        n_high_target = max(1, min(n_total - 1, n_high_target))
    else:
        n_high_target = 1

    by_size: dict[int, list[int]] = {}
    for idx, rec in enumerate(kept):
        by_size.setdefault(int(rec["w"]), []).append(idx)

    k_by_size = {w: round(frac * len(idxs)) for w, idxs in by_size.items()}

    # Adjust by +1/-1 on largest group(s) so sum(k_by_size) == n_high_target exactly
    while sum(k_by_size.values()) < n_high_target:
        cand = sorted(
            [w for w, idxs in by_size.items() if k_by_size[w] < len(idxs)],
            key=lambda w: (-len(by_size[w]), w),
        )
        if not cand:
            break
        k_by_size[cand[0]] += 1

    while sum(k_by_size.values()) > n_high_target:
        cand = sorted(
            [w for w in by_size if k_by_size[w] > 0],
            key=lambda w: (-len(by_size[w]), w),
        )
        if not cand:
            break
        k_by_size[cand[0]] -= 1

    high_indices = set()
    per_size_summary = {}
    for w in sorted(by_size):
        idxs = sorted(by_size[w], key=lambda idx: (float(kept[idx]["c"]), idx))
        k_w = k_by_size[w]
        chosen_h = idxs[:k_w]
        high_indices.update(chosen_h)
        c_vals = [float(kept[idx]["c"]) for idx in idxs]
        per_size_summary[str(w)] = {
            "total": len(idxs),
            "high": k_w,
            "low": len(idxs) - k_w,
            "c_min": round(min(c_vals), 4),
            "c_high_max": round(float(kept[chosen_h[-1]]["c"]), 4) if chosen_h else None,
            "c_max": round(max(c_vals), 4),
        }

    for idx, rec in enumerate(kept):
        rec["is_high"] = idx in high_indices

    n_high = sum(1 for r in kept if r["is_high"])
    assert n_high == n_high_target, f"High N count mismatch: {n_high} vs {n_high_target}"
    return {
        "total_pairs": n_total,
        "high_pairs": n_high,
        "low_pairs": n_total - n_high,
        "target_frac": frac,
        "by_size": per_size_summary,
    }


def make_audit_sheet(out_dir: Path, cls: str, kept: list[dict], sources: list[dict], max_rows: int = 12):
    """Save one compact visual audit_sheet.jpg showing X | N | D | Box/Delta for up to 12 pairs."""
    if not kept:
        return
    dataset_root = DATASET_ROOT / cls / "train/good"
    main_dir = out_dir / "main"
    # Sample evenly across kept (mix of High and Low)
    n_show = min(max_rows, len(kept))
    idxs = np.linspace(0, len(kept) - 1, n_show, dtype=int).tolist()
    tile = 192
    pad = 4
    header_h = 20
    row_h = tile + header_h + pad
    sheet_w = 4 * (tile + pad) + pad
    sheet_h = n_show * row_h + pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    for r_i, k_idx in enumerate(idxs):
        rec = kept[k_idx]
        src_path = dataset_root / sources[rec["i"]]["file"]
        x = Image.open(src_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
        n_im = Image.open(main_dir / f"{rec['key']}N.png").convert("RGB")
        d_im = Image.open(main_dir / f"{rec['key']}D.png").convert("RGB")

        l, t, u, v = rec["box"]
        # Create overlay showing box + amplified |D-N|
        dn = np.abs(np.asarray(d_im, dtype=np.float32) - np.asarray(n_im, dtype=np.float32))
        ov = np.clip(dn * 3.0, 0, 255).astype(np.uint8)
        ov_im = Image.fromarray(ov)
        od = ImageDraw.Draw(ov_im)
        od.rectangle([l, t, u - 1, v - 1], outline=(0, 255, 0), width=3)

        x_box = x.copy()
        ImageDraw.Draw(x_box).rectangle([l, t, u - 1, v - 1], outline=(255, 255, 0), width=3)

        y0 = pad + r_i * row_h
        lbl = f"#{k_idx} src={rec['i']} typ={rec['typ']} w={rec['w']} c={rec['c']:.1f} {'HIGH' if rec['is_high'] else 'LOW'} p95={rec['mask']['p95']:.1f} n_pat={len(rec['mask']['idx'])}"
        draw.text((pad + 2, y0 + 2), lbl, fill=(235, 235, 235))

        for c_i, im in enumerate([x_box, n_im, d_im, ov_im]):
            thumb = im.resize((tile, tile), Image.Resampling.BILINEAR)
            sheet.paste(thumb, (pad + c_i * (tile + pad), y0 + header_h))

    sheet.save(out_dir / "audit_sheet.jpg", quality=88)


def generate_class(
    cls: str,
    out_dir: Path,
    target_total: int = 200,
    max_nN: int = 1800,
    max_nD: int = 1000,
    max_wall: float = 2700.0,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = json.loads((out_dir / "sources.json").read_text())
    types = json.loads((out_dir / "types.json").read_text())
    coords = json.loads((out_dir / "boxes.json").read_text())

    n_train = len(sources)
    main_pool_ids = list(range(n_train))
    print(
        f"GEN_START cls={cls} n_train={n_train} types={len(types)} target={target_total} "
        f"budget=(N<={max_nN}, D<={max_nD}, wall<={max_wall}s)",
        flush=True,
    )

    prefix = (
        "Restore the photograph by completely replacing the magenta square with the missing part of "
        "the same object. Match the surface, geometry, light and background exactly. "
    )
    normal = prefix + "Reconstruct an intact normal surface, continuing the existing contours and texture naturally."
    defects = [prefix + r["prompt"] for r in types]
    kwargs = dict(local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)

    t0 = time.monotonic()
    torch.manual_seed(0)
    dataset_root = DATASET_ROOT / cls / "train/good"

    with torch.inference_mode():
        tok = Qwen2TokenizerFast.from_pretrained(FLUX_DIR / "tokenizer", local_files_only=True)
        enc = Qwen3ForCausalLM.from_pretrained(FLUX_DIR / "text_encoder", **kwargs).eval().to("cuda")
        emb = {s: Pipeline._get_qwen3_prompt_embeds(enc, tok, s).cpu() for s in [normal] + defects}
        del tok, enc
        gc.collect()
        torch.cuda.empty_cache()

        pipe = Pipeline.from_pretrained(FLUX_DIR, text_encoder=None, tokenizer=None, **kwargs).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        load_sec = time.monotonic() - t0
        print(f"GEN_LOADED cls={cls} {load_sec:.2f}s", flush=True)

        def setup(x: Image.Image, b: list[int]):
            l, t, u, v = b
            m = np.zeros((512, 512), dtype=bool)
            m[t:v, l:u] = True
            assert m.sum() > 0
            cond = x.copy()
            cond.paste((255, 0, 255), (l, t, u, v))
            gate = torch.tensor(m[::16, ::16].copy(), device="cuda").reshape(1, -1, 1)
            tensor = pipe.image_processor.preprocess(x, height=512, width=512).to("cuda", pipe.vae.dtype)
            clean = pipe._encode_vae_image(tensor, generator=None)
            packed = pipe._pack_latents(clean)

            z_dec = clean * torch.sqrt(
                pipe.vae.bn.running_var.view(1, -1, 1, 1) + pipe.vae.config.batch_norm_eps
            ).to(clean) + pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(clean)
            vae = np.asarray(
                pipe.image_processor.postprocess(
                    pipe.vae.decode(pipe._unpatchify_latents(z_dec), return_dict=False)[0], output_type="pil"
                )[0]
            )
            x_arr = np.asarray(x)
            orig_inner_mag = is_mag(x_arr[m].astype(np.float64))

            def call(prompt: str, rand_seed: int):
                start = time.monotonic()
                eps = torch.randn(
                    clean.shape, dtype=emb[prompt].dtype, generator=torch.Generator().manual_seed(rand_seed)
                ).to("cuda")
                noise = pipe._pack_latents(eps)
                errors, sigmas = [], []

                def restrict(p, j, timestep, kw):
                    s = float(p.scheduler.sigmas[j + 1])
                    sigmas.append(s)
                    assert float(p.scheduler.sigmas[0]) == 1
                    anchor = ((1 - s) * packed.float() + s * noise.float()).to(kw["latents"])
                    z = torch.where(gate, kw["latents"], anchor)
                    errors.append(float((z - anchor).masked_select(~gate).abs().max()))
                    return {"latents": z}

                out = pipe(
                    image=cond,
                    prompt_embeds=emb[prompt].to("cuda"),
                    height=512,
                    width=512,
                    latents=eps.clone(),
                    num_inference_steps=4,
                    guidance_scale=1.0,
                    generator=torch.Generator().manual_seed(rand_seed),
                    callback_on_step_end=restrict,
                ).images[0]
                assert len(errors) == 4 and max(errors) == 0 and sigmas[-1] == 0
                a = np.asarray(out)
                e = np.abs(a.astype(float) - vae)
                ex = np.abs(a.astype(float) - x_arr.astype(float))
                info = dict(
                    seed=rand_seed,
                    seconds=round(time.monotonic() - start, 4),
                    out_vae=float(e[~m].mean()),
                    out_x=float(ex[~m].mean()),
                    in_vae=float(e[m].mean()),
                    in_x=float(ex[m].mean()),
                    noise=hashlib.sha256(eps.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                )
                # Relative magenta check (Fix 4)
                inner = a[m].astype(np.float64)
                pink = float((is_mag(inner) & ~orig_inner_mag).mean())
                info["pink"] = pink
                info["valid"] = bool(pink <= 0.01 and min(info["in_x"], info["in_vae"]) > 1.0)
                return out, info

            return call, x_arr

        main_dir = out_dir / "main"
        main_dir.mkdir(parents=True, exist_ok=True)
        nN = nD = 0
        keep = []
        counts: dict[str, int] = {}
        tally: dict[str, int] = {}
        accepted_per_src = Counter()
        fail_reasons = Counter()

        def limit():
            return nN >= max_nN or nD >= max_nD or (time.monotonic() - t0) >= max_wall

        with open(out_dir / "attempts.jsonl", "w") as log:
            for no, (typ, w, i, b) in enumerate(
                schedule(types, coords, main_pool_ids, counts, tally, accepted_per_src, target_total=target_total)
            ):
                if limit():
                    break
                tag = f"{typ}_{w}"
                src_row = sources[i]
                src_path = dataset_root / src_row["file"]
                x = Image.open(src_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
                call, x_arr = setup(x, b)
                for j in range(3):
                    if limit():
                        break
                    key = f"{no}_{j}"
                    rand_seed = seed_of(f"gen15_{cls}_{key}")
                    n_img, a = call(normal, rand_seed)
                    nN += 1
                    c_val = block8_color_diff(x_arr, np.asarray(n_img), b)
                    rec = dict(
                        i=i,
                        file=src_row["file"],
                        key=key,
                        typ=typ,
                        w=w,
                        j=j,
                        box=b,
                        N=a,
                        c=round(c_val, 6),
                    )
                    # Fix 3: Do NOT reject N with c_gen; only reject if invalid
                    if not a["valid"]:
                        rec["fail_reason"] = "N_invalid"
                        fail_reasons["N_invalid"] += 1
                    elif not limit():
                        d_img, f = call(defects[typ], rand_seed)
                        nD += 1
                        assert a["noise"] == f["noise"]
                        sup = support(x, n_img, d_img, b)
                        rec.update(D=f, mask=sup)
                        if not f["valid"]:
                            rec["fail_reason"] = "D_invalid"
                            fail_reasons["D_invalid"] += 1
                        elif not sup["good"]:
                            rec["fail_reason"] = "D_support_fail"
                            fail_reasons["D_support_fail"] += 1
                        else:
                            rec["accepted"] = True
                            counts[tag] += 1
                            accepted_per_src[i] += 1
                            keep.append(rec)
                            n_img.save(main_dir / f"{key}N.png")
                            d_img.save(main_dir / f"{key}D.png")
                            if len(keep) % 10 == 0 or len(keep) == target_total or target_total <= 10:
                                print(
                                    f"GEN cls={cls} keep={len(keep)}/{target_total} N={nN} D={nD} "
                                    f"tag={tag} src={i} c={c_val:.2f} p95={sup['p95']:.1f} thr={sup['thr']:.1f} "
                                    f"wall={round(time.monotonic()-t0)}s",
                                    flush=True,
                                )
                    else:
                        rec["fail_reason"] = "budget_limit"
                        fail_reasons["budget_limit"] += 1
                    print(json.dumps(rec), file=log, flush=True)
                    if rec.get("accepted"):
                        break

    split_summary = assign_high_low(keep, frac=0.375)
    make_audit_sheet(out_dir, cls, keep, sources)

    (out_dir / "kept.json").write_text(json.dumps(keep, indent=1))
    (out_dir / "targets.json").write_text(json.dumps(quotas(types, target_total), indent=1))
    (out_dir / "split_summary.json").write_text(json.dumps(split_summary, indent=2))
    gen_meta = {
        "cls": cls,
        "target_total": target_total,
        "kept_total": len(keep),
        "unique_sources_used": len(accepted_per_src),
        "max_pairs_per_source": max(accepted_per_src.values()) if accepted_per_src else 0,
        "counts": counts,
        "N": nN,
        "D": nD,
        "fail_reasons": dict(fail_reasons),
        "split_summary": split_summary,
        "load_seconds": round(load_sec, 2),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "hit_limit": limit(),
        "n_train": n_train,
    }
    (out_dir / "generated.json").write_text(json.dumps(gen_meta, indent=2))
    print(
        f"GEN_DONE cls={cls} kept={len(keep)}/{target_total} high={split_summary['high_pairs']} "
        f"uniq_src={gen_meta['unique_sources_used']}/{n_train} N={nN} D={nD} wall={gen_meta['wall_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=200)
    ap.add_argument("--max-nN", type=int, default=1800)
    ap.add_argument("--max-nD", type=int, default=1000)
    ap.add_argument("--max-wall", type=float, default=2700.0)
    args = ap.parse_args()
    generate_class(
        args.cls,
        Path(args.out),
        target_total=args.target,
        max_nN=args.max_nN,
        max_nD=args.max_nD,
        max_wall=args.max_wall,
    )
