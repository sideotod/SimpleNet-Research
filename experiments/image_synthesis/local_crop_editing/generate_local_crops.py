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
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM

from synthesis_utils import (
    DATASET_ROOT,
    FLUX_DIR,
    block8_color_diff,
    grid,
    is_mag,
    seed_of,
)

REF_PREFIX = (
    "Image 1 is the detailed crop to edit. Image 2 marks the edit region in magenta on that crop. "
    "Output the crop with exactly the framing of image 1. "
    "Use image 1 as a reference for geometry, color, surface texture and markings. "
    "Preserve all details unrelated to the requested change. "
)
BASE_PREFIX = (
    "Restore the photograph by completely replacing the magenta square with the missing part of "
    "the same object. Match the surface, geometry, light and background exactly. "
)
NORMAL_PROMPT = (
    REF_PREFIX
    + BASE_PREFIX
    + "Reconstruct an intact normal surface, continuing the existing contours and texture naturally."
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
    """Exact PromptV2 round-robin multi-box source cycling across all train/good images."""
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


def gate_patch36(x_arr: np.ndarray, n_arr: np.ndarray, d_arr: np.ndarray, box: list[int]) -> dict:
    """Exact V3Review60/gate.py 36x36 confirmed anomaly patch calculation (no extra filters)."""
    l, t, u, v = box
    m = np.zeros((512, 512), dtype=bool)
    m[t:v, l:u] = True
    far = np.ones_like(m)
    far[max(0, t - 16) : min(512, v + 16), max(0, l - 16) : min(512, u + 16)] = False

    xf = x_arr.astype(np.float64)
    nf = n_arr.astype(np.float64)
    df = d_arr.astype(np.float64)

    delta = np.minimum(np.abs(df - xf).mean(axis=2), np.abs(df - nf).mean(axis=2))
    cov = grid(m)
    h = grid(delta * m)
    g = (cov >= 0.25) & (h >= max(8.0, 0.4 * float(h.max())))
    idx = np.flatnonzero(g).tolist()
    return dict(
        idx=idx,
        n_patch36=len(idx),
        inner=round(float(delta[m].mean()), 4),
        outer=round(float(delta[far].mean()), 4),
    )


def generate_class(
    cls: str,
    out_dir: Path,
    target_total: int = 200,
    max_j: int = 3,
    max_nN: int = 1800,
    max_nD: int = 1000,
    max_wall: float = 2700.0,
):
    if (out_dir / "generated.json").exists():
        print(f"GEN_SKIP cls={cls} generated.json already exists", flush=True)
        return

    t0 = time.monotonic()
    sources = json.loads((out_dir / "sources.json").read_text())
    coords = json.loads((out_dir / "boxes.json").read_text())
    types = json.loads((out_dir / "types.json").read_text())
    dataset_root = DATASET_ROOT / cls / "train/good"
    n_train = len(sources)
    assert len(coords) == n_train

    main_dir = out_dir / "main"
    main_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "attempts.jsonl"
    if log_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing {log_path}")

    defects = [REF_PREFIX + BASE_PREFIX + t["prompt"] for t in types]
    all_prompts = sorted({NORMAL_PROMPT} | set(defects))
    kwargs = dict(local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)

    torch.manual_seed(0)
    print(
        f"GEN_INIT cls={cls} n_train={n_train} target={target_total} "
        f"max_j={max_j} max_nN={max_nN} max_nD={max_nD} max_wall={max_wall}",
        flush=True,
    )

    counts: dict[str, int] = {}
    tally: dict[str, int] = {}
    accepted_per_src: Counter = Counter()
    fail_reasons: Counter = Counter()
    keep: list[dict] = []
    nN = 0
    nD = 0

    def limit() -> bool:
        return nN >= max_nN or nD >= max_nD or (time.monotonic() - t0) >= max_wall

    with torch.inference_mode():
        # 1. Encode all prompts sequentially and free text encoder VRAM
        tok = Qwen2TokenizerFast.from_pretrained(FLUX_DIR / "tokenizer", local_files_only=True)
        enc = Qwen3ForCausalLM.from_pretrained(FLUX_DIR / "text_encoder", **kwargs).eval().to("cuda")
        emb = {s: Pipeline._get_qwen3_prompt_embeds(enc, tok, s).cpu() for s in all_prompts}
        del tok, enc
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Load FLUX.2-klein-4B without text encoder
        pipe = Pipeline.from_pretrained(FLUX_DIR, text_encoder=None, tokenizer=None, **kwargs).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        load_sec = time.monotonic() - t0
        print(f"FLUX_LOADED cls={cls} sec={load_sec:.2f}", flush=True)

        def setup(zoom_im: Image.Image, local_box: list[int]):
            ll, tt, uu, vv = local_box
            zm = np.zeros((512, 512), dtype=bool)
            zm[tt:vv, ll:uu] = True
            assert zm.sum() == (uu - ll) * (vv - tt) and zm.sum() > 0
            cond = zoom_im.copy()
            cond.paste((255, 0, 255), (ll, tt, uu, vv))
            gate = torch.tensor(zm[::16, ::16].copy(), device="cuda").reshape(1, -1, 1)
            tensor = pipe.image_processor.preprocess(zoom_im, height=512, width=512).to("cuda", pipe.vae.dtype)
            clean = pipe._encode_vae_image(tensor, generator=None)
            packed = pipe._pack_latents(clean)
            z_arr = np.asarray(zoom_im)
            orig_inner_mag = is_mag(z_arr[zm].astype(np.float64))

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

                # Zoom2: two references ONLY [zoom, zoom+magenta]
                refs = [zoom_im, cond]
                assert len(refs) == 2
                out = pipe(
                    image=refs,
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
                inner = a[zm].astype(np.float64)
                zoom_pink = float((is_mag(inner) & ~orig_inner_mag).mean())
                info = dict(
                    seed=rand_seed,
                    dual=True,
                    n_refs=2,
                    seconds=round(time.monotonic() - start, 4),
                    zoom_pink=zoom_pink,
                    noise=hashlib.sha256(eps.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                    max_outside_latent_err=float(max(errors)),
                    steps=len(errors),
                )
                return out, info

            return call

        main_pool_ids = list(range(n_train))
        gen_sched = schedule(types, coords, main_pool_ids, counts, tally, accepted_per_src, target_total=target_total)

        with open(log_path, "w") as log:
            for no, (typ, w, i, b) in enumerate(gen_sched):
                if len(keep) >= target_total or limit():
                    break
                tag = f"{typ}_{w}"
                src_row = sources[i]
                src_path = dataset_root / src_row["file"]
                src = Image.open(src_path).convert("RGB")
                full = src.resize((512, 512), Image.Resampling.LANCZOS)
                x_arr = np.asarray(full)

                l, t, u, v = b
                left, top = [max(0, min(256, q)) for q in ((l + u) // 2 - 128, (t + v) // 2 - 128)]
                cropbox = (left, top, left + 256, top + 256)
                local = [2 * (z - o) for z, o in zip(b, (left, top, left, top))]
                assert all(z % 16 == 0 for z in local)

                zoom = src.resize(
                    (512, 512),
                    Image.Resampling.LANCZOS,
                    box=tuple(z * src.size[k % 2] / 512 for k, z in enumerate(cropbox)),
                )
                call = setup(zoom, local)

                m = np.zeros((512, 512), dtype=bool)
                m[t:v, l:u] = True
                orig_f = x_arr.astype(np.float64)
                orig_mag_full = is_mag(orig_f[m])

                yy, xx = np.indices((256, 256))
                ramp = np.minimum.reduce([xx, yy, 255 - xx, 255 - yy]).clip(0, 8) / 8
                ramp[max(0, t - top) : v - top, max(0, l - left) : u - left] = 1
                ramp_im = Image.fromarray(np.uint8(255 * ramp))

                def restore(img: Image.Image, info: dict) -> Image.Image:
                    small = img.resize((256, 256), Image.Resampling.LANCZOS)
                    dst = full.copy()
                    dst.paste(small, (left, top), ramp_im)
                    a = np.asarray(dst, dtype=np.float64)
                    pink = float((is_mag(a[m]) & ~orig_mag_full).mean())
                    info.update(
                        pink=pink,
                        in_x=float(np.abs(a - orig_f)[m].mean()),
                        out_x=float(np.abs(a - orig_f)[~m].mean()),
                        valid=bool(pink <= 0.01),
                    )
                    return dst

                for j in range(max_j):
                    if limit():
                        break
                    key = f"{no}_{j}"
                    rand_seed = seed_of(f"zoom2train_{cls}_{key}")
                    n_zoom, n_info = call(NORMAL_PROMPT, rand_seed)
                    nN += 1
                    n_img = restore(n_zoom, n_info)
                    c_val = block8_color_diff(x_arr, np.asarray(n_img), b)

                    rec = dict(
                        i=i,
                        file=src_row["file"],
                        key=key,
                        typ=typ,
                        w=w,
                        j=j,
                        box=b,
                        crop=list(cropbox),
                        local=local,
                        seed=rand_seed,
                        dual=True,
                        n_refs=2,
                        N=n_info,
                        c=round(c_val, 6),
                    )

                    if not n_info["valid"]:
                        rec["fail_reason"] = "N_pink_gt_1pct"
                        fail_reasons["N_pink_gt_1pct"] += 1
                    elif not limit():
                        d_zoom, d_info = call(defects[typ], rand_seed)
                        nD += 1
                        assert n_info["noise"] == d_info["noise"], f"Noise mismatch on {cls}:{key}"
                        assert n_info["seed"] == d_info["seed"] == rand_seed
                        d_img = restore(d_zoom, d_info)
                        sup = gate_patch36(x_arr, np.asarray(n_img), np.asarray(d_img), b)
                        rec.update(D=d_info, mask=sup)
                        if not d_info["valid"]:
                            rec["fail_reason"] = "D_pink_gt_1pct"
                            fail_reasons["D_pink_gt_1pct"] += 1
                        elif sup["n_patch36"] < 1:
                            rec["fail_reason"] = "D_patch36_zero"
                            fail_reasons["D_patch36_zero"] += 1
                        else:
                            rec["accepted"] = True
                            counts[tag] += 1
                            accepted_per_src[i] += 1
                            keep.append(rec)
                            n_img.save(main_dir / f"{key}N.png")
                            d_img.save(main_dir / f"{key}D.png")
                            if len(keep) % 20 == 0 or len(keep) == target_total or len(keep) == 1:
                                print(
                                    f"GEN cls={cls} keep={len(keep)}/{target_total} N={nN} D={nD} "
                                    f"tag={tag} src={i} c={c_val:.2f} p36={sup['n_patch36']} "
                                    f"wall={round(time.monotonic()-t0)}s",
                                    flush=True,
                                )
                    else:
                        rec["fail_reason"] = "budget_limit"
                        fail_reasons["budget_limit"] += 1

                    print(json.dumps(rec), file=log, flush=True)
                    if rec.get("accepted"):
                        break

        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    if len(keep) == 0:
        raise RuntimeError(f"Zero pairs accepted for {cls}!")

    (out_dir / "kept_raw.json").write_text(json.dumps(keep, indent=1))
    (out_dir / "targets.json").write_text(json.dumps(quotas(types, target_total), indent=1))
    gen_meta = {
        "cls": cls,
        "method": "zoom2_2ref_gate_v3review60",
        "target_total": target_total,
        "limits": {"max_j": max_j, "max_nN": max_nN, "max_nD": max_nD, "max_wall": max_wall},
        "kept_total": len(keep),
        "unique_sources_used": len(accepted_per_src),
        "max_pairs_per_source": max(accepted_per_src.values()) if accepted_per_src else 0,
        "counts": counts,
        "N": nN,
        "D": nD,
        "pass_rate_over_D": round(len(keep) / max(nD, 1), 4),
        "fail_reasons": dict(fail_reasons),
        "load_seconds": round(load_sec, 2),
        "wall_seconds": round(time.monotonic() - t0, 2),
        "hit_limit": limit(),
        "n_train": n_train,
    }
    (out_dir / "generated.json").write_text(json.dumps(gen_meta, indent=2))
    print(
        f"GEN_DONE cls={cls} kept={len(keep)}/{target_total} uniq_src={gen_meta['unique_sources_used']}/{n_train} "
        f"N={nN} D={nD} pass_rate={gen_meta['pass_rate_over_D']*100:.1f}% wall={gen_meta['wall_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", type=int, default=200)
    ap.add_argument("--max-j", type=int, default=3)
    ap.add_argument("--max-nN", type=int, default=1800)
    ap.add_argument("--max-nD", type=int, default=1000)
    ap.add_argument("--max-wall", type=float, default=2700.0)
    args = ap.parse_args()
    generate_class(
        args.cls,
        Path(args.out),
        target_total=args.target,
        max_j=args.max_j,
        max_nN=args.max_nN,
        max_nD=args.max_nD,
        max_wall=args.max_wall,
    )
