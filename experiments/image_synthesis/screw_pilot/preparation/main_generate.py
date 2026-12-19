import gc
import hashlib
import json
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline as Pipeline
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3ForCausalLM


def seed_of(s: str) -> int:
    return int.from_bytes(hashlib.sha256(("0:" + s).encode()).digest()[:4], "big")


def block8_color_diff(x_arr: np.ndarray, n_arr: np.ndarray, box: list[int]) -> float:
    l, t, u, v = box
    w, h = u - l, v - t
    x_c = x_arr[t:v, l:u, :].astype(np.float32).reshape(h // 8, 8, w // 8, 8, 3).mean(axis=(1, 3))
    n_c = n_arr[t:v, l:u, :].astype(np.float32).reshape(h // 8, 8, w // 8, 8, 3).mean(axis=(1, 3))
    return float(np.abs(x_c - n_c).max())


def grid(a: np.ndarray) -> np.ndarray:
    p = np.array(Image.fromarray(a.astype("float32")).resize((329, 329), Image.Resampling.BILINEAR))[20:308, 20:308]
    return p.reshape(36, 8, 36, 8).mean((1, 3))


def support(x: Image.Image, n: Image.Image, d: Image.Image, b: list[int]) -> dict:
    l, t, u, v = b
    m = np.zeros((512, 512), bool)
    m[t:v, l:u] = 1
    far = np.ones_like(m)
    far[t - 16 : v + 16, l - 16 : u + 16] = 0
    delta = np.minimum(*[np.abs(np.asarray(d, dtype=float) - np.asarray(p)).mean(2) for p in (x, n)])
    h = grid(delta * m)
    cov = grid(m)
    g = (cov >= 0.25) & (h >= max(10, 0.4 * h.max()))
    good = (
        np.quantile(delta[m], 0.95) >= 24
        and (delta[m] >= 24).mean() >= 0.02
        and delta[m].mean() >= 2 * delta[far].mean()
        and g.any()
    )
    return dict(
        good=bool(good),
        idx=np.flatnonzero(g).tolist(),
        inner=float(delta[m].mean()),
        outer=float(delta[far].mean()),
        p95=float(np.quantile(delta[m], 0.95)),
    )


def quotas(types: list[dict]) -> dict[str, int]:
    k = len(types)
    out = {}
    for i in range(k):
        n = 200 // k + int(i < 200 % k)
        vals = [n * t for t in [5, 3, 2]]
        freq = [v // 10 for v in vals]
        for j in sorted(range(3), key=lambda z: (-(vals[z] % 10), z))[: n - sum(freq)]:
            freq[j] += 1
        for w, t in zip([32, 48, 64], freq):
            out[f"{i}_{w}"] = t
    assert sum(out.values()) == 200
    return out


def schedule(types, coords, main_pool_ids, counts, tally, chosen):
    q = quotas(types)
    freq = Counter()
    visited = set()
    tried = Counter()
    r = random.Random(0)
    for tag in q:
        counts[tag] = 0
        tally[tag] = 0
    exhausted = set()
    while True:
        todo = [k for k in q if counts[k] < q[k] and k not in exhausted]
        if not todo:
            break
        first = [k for k in todo if tally[k] < q[k]]
        if first:
            tag = min(first, key=lambda t: (tally[t] / q[t], r.random()))
        else:
            tag = min(todo, key=lambda t: ((counts[t] + 1) / (q[t] + 1), tally[t] / q[t], r.random()))
        typ, w = map(int, tag.split("_"))
        possible = [i for i in main_pool_ids if i not in chosen and tried[tag, i] < 3]
        possible.sort(key=lambda i: (tried[tag, i], freq[i], r.random()))
        found = False
        for i in possible:
            locs = [(at, l, t) for at, l, t, size in coords[i] if size == w]
            r.shuffle(locs)
            for at, l, t in locs:
                if (i, l, t, w) in visited:
                    continue
                b = [l, t, l + w, t + w]
                visited.add((i, l, t, w))
                freq[i] += 1
                tried[tag, i] += 1
                tally[tag] += 1
                yield typ, w, i, at, b
                found = True
                break
            if found:
                break
        if not found:
            exhausted.add(tag)


def main():
    procs = subprocess.check_output(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    ).strip()
    assert not procs, f"GPU busy: {procs}"

    root = Path.home() / "Projects/SimpleNet_NeonAuto_1215"
    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    sources = json.loads((bauto / "sources.json").read_text())
    types = json.loads((bauto / "types.json").read_text())
    coords = json.loads((root / "eligible_all.json").read_text())
    split = json.loads((root / "pilot/split.json").read_text())
    main_pool_ids = split["main_pool_ids"]
    pilot_all = set(split["pilot_select_ids"] + split["pilot_holdout_ids"])
    assert len(set(main_pool_ids) & pilot_all) == 0

    c_gen = float(json.loads((root / "locked_gen_cut.json").read_text())["c_gen"])
    print(f"MAIN_START c_gen={c_gen} main_pool={len(main_pool_ids)} types={len(types)}", flush=True)

    model = Path.home() / "models/FLUX.2-klein-4B"
    prefix = "Restore the photograph by completely replacing the magenta square with the missing part of the same object. Match the surface, geometry, light and background exactly. "
    normal = prefix + "Reconstruct an intact normal surface, continuing the existing contours and texture naturally."
    defects = [prefix + r["prompt"] for r in types]
    kwargs = dict(local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)

    t0 = time.monotonic()
    torch.manual_seed(0)
    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"

    with torch.inference_mode():
        tok = Qwen2TokenizerFast.from_pretrained(model / "tokenizer", local_files_only=True)
        enc = Qwen3ForCausalLM.from_pretrained(model / "text_encoder", **kwargs).eval().to("cuda")
        emb = {s: Pipeline._get_qwen3_prompt_embeds(enc, tok, s).cpu() for s in [normal] + defects}
        del tok, enc
        gc.collect()
        torch.cuda.empty_cache()
        pipe = Pipeline.from_pretrained(model, text_encoder=None, tokenizer=None, **kwargs).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        load_sec = time.monotonic() - t0
        print(f"MAIN_LOADED {load_sec:.2f}s", flush=True)

        def setup(x, b):
            l, t, u, v = b
            m = np.zeros((512, 512), bool)
            m[t:v, l:u] = 1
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

            def call(prompt, rand_seed):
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
                    seconds=time.monotonic() - start,
                    sigmas=sigmas,
                    errors=errors,
                    out_vae=float(e[~m].mean()),
                    out_x=float(ex[~m].mean()),
                    in_vae=float(e[m].mean()),
                    in_x=float(ex[m].mean()),
                    noise=hashlib.sha256(eps.view(torch.uint8).cpu().numpy().tobytes()).hexdigest(),
                )
                inner = a[m].astype(float)
                pink = float(((inner[:, 0] - inner[:, 1] > 45) & (inner[:, 2] - inner[:, 1] > 45)).mean())
                info["pink"] = pink
                info["valid"] = bool(pink <= 0.01 and min(info["in_x"], info["in_vae"]) > 1.0)
                return out, info

            return call, x_arr

        main_dir = root / "main"
        main_dir.mkdir(exist_ok=False)
        nN = nD = 0
        keep = []
        counts = {}
        tally = {}
        chosen = set()
        fail_reasons = Counter()

        def limit():
            return nN >= 1800 or nD >= 900 or time.monotonic() - t0 >= 3600

        with open(root / "attempts.jsonl", "x") as log:
            for no, (typ, w, i, at, b) in enumerate(schedule(types, coords, main_pool_ids, counts, tally, chosen)):
                if limit():
                    break
                tag = f"{typ}_{w}"
                assert i not in pilot_all and i not in chosen
                src_row = sources[i]
                src_path = dataset_root / src_row["file"]
                assert hashlib.sha256(src_path.read_bytes()).hexdigest() == src_row["sha"]
                x = Image.open(src_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
                call, x_arr = setup(x, b)
                for j in range(3):
                    if limit():
                        break
                    key = f"{no}_{j}"
                    rand_seed = seed_of("neon_auto_" + key)
                    n_img, a = call(normal, rand_seed)
                    nN += 1
                    c_val = block8_color_diff(x_arr, np.asarray(n_img), b)
                    rec = dict(
                        i=i,
                        file=src_row["file"],
                        key=key,
                        typ=typ,
                        w=w,
                        at=at,
                        j=j,
                        box=b,
                        N=a,
                        c=round(c_val, 6),
                    )
                    if not a["valid"]:
                        rec["fail_reason"] = "N_invalid"
                        fail_reasons["N_invalid"] += 1
                    elif c_val > c_gen:
                        rec["fail_reason"] = "N_color_cut"
                        fail_reasons["N_color_cut"] += 1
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
                            keep.append(rec)
                            chosen.add(i)
                            n_img.save(main_dir / f"{key}N.png")
                            d_img.save(main_dir / f"{key}D.png")
                            if len(keep) % 10 == 0 or len(keep) == 200:
                                print(
                                    f"keep {len(keep)}/200 N={nN} D={nD} tag={tag} c={c_val:.2f} wall={round(time.monotonic()-t0)}s",
                                    flush=True,
                                )
                    else:
                        rec["fail_reason"] = "budget_limit"
                        fail_reasons["budget_limit"] += 1
                    print(json.dumps(rec), file=log, flush=True)
                    if rec.get("accepted"):
                        break

    (root / "kept.json").write_text(json.dumps(keep, indent=1))
    (root / "targets.json").write_text(json.dumps(quotas(types), indent=1))
    (root / "generated.json").write_text(json.dumps({
        "c_gen": c_gen,
        "kept_total": len(keep),
        "counts": counts,
        "N": nN,
        "D": nD,
        "fail_reasons": dict(fail_reasons),
        "load_seconds": round(load_sec, 2),
        "wall": round(time.monotonic() - t0, 2),
        "limit": limit(),
        "main_pool_size": len(main_pool_ids),
        "pilot_pool_size": len(pilot_all),
    }, indent=2))
    print("MAIN_DONE", len(keep), nN, nD, round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
