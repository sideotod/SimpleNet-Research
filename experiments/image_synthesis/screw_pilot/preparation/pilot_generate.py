import gc
import hashlib
import json
import random
import subprocess
import time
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


def main():
    # Ensure exclusive GPU access
    procs = subprocess.check_output(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    ).strip()
    assert not procs, f"GPU busy: {procs}"

    root = Path.home() / "Projects/SimpleNet_NeonAuto_1215"
    bauto = Path.home() / "Projects/SimpleNet_Bauto_1215"
    sources = json.loads((bauto / "sources.json").read_text())
    kept_bauto = json.loads((bauto / "kept.json").read_text())
    bauto_used = set(r["i"] for r in kept_bauto)
    eligible = json.loads((root / "eligible_all.json").read_text())

    def has_w(idx, w):
        return any(v[3] == w for v in eligible[idx])

    disjoint_all3 = [i for i in range(len(sources)) if i not in bauto_used and all(has_w(i, w) for w in (32, 48, 64))]
    rng = random.Random(0)
    rng.shuffle(disjoint_all3)
    pilot_select_ids = disjoint_all3[:18]
    pilot_holdout_ids = disjoint_all3[18:30]
    pilot_all_set = set(pilot_select_ids + pilot_holdout_ids)
    main_pool_ids = [i for i in range(len(sources)) if i not in pilot_all_set]

    assert len(pilot_select_ids) == 18
    assert len(pilot_holdout_ids) == 12
    assert len(set(pilot_select_ids) & set(pilot_holdout_ids)) == 0
    assert len(pilot_all_set & bauto_used) == 0
    assert len(main_pool_ids) == 290

    # Assign sizes balanced: 6 each for select, 4 each for holdout
    plan = []
    for split_name, ids, per_size in [("select", pilot_select_ids, 6), ("holdout", pilot_holdout_ids, 4)]:
        sizes = [32] * per_size + [48] * per_size + [64] * per_size
        for idx_pos, (src_i, w) in enumerate(zip(ids, sizes)):
            locs = [(at, l, t) for at, l, t, sz in eligible[src_i] if sz == w]
            at, l, t = rng.choice(locs)
            plan.append({
                "split": split_name,
                "site_id": f"{split_name}_{idx_pos:02d}",
                "i": src_i,
                "file": sources[src_i]["file"],
                "sha": sources[src_i]["sha"],
                "w": w,
                "at": at,
                "box": [l, t, l + w, t + w],
            })

    pilot_dir = root / "pilot"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    (pilot_dir / "split.json").write_text(json.dumps({
        "seed": 0,
        "pilot_select_ids": pilot_select_ids,
        "pilot_holdout_ids": pilot_holdout_ids,
        "main_pool_ids": main_pool_ids,
        "plan": plan,
    }, indent=2))

    # Load FLUX.2-klein-4B exactly as bauto/generate.py
    model = Path.home() / "models/FLUX.2-klein-4B"
    prefix = "Restore the photograph by completely replacing the magenta square with the missing part of the same object. Match the surface, geometry, light and background exactly. "
    normal_prompt = prefix + "Reconstruct an intact normal surface, continuing the existing contours and texture naturally."
    kwargs = dict(local_files_only=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)

    t0 = time.monotonic()
    torch.manual_seed(0)
    dataset_root = Path.home() / "datasets/MVTec_ad/screw/train/good"

    with torch.inference_mode():
        tok = Qwen2TokenizerFast.from_pretrained(model / "tokenizer", local_files_only=True)
        enc = Qwen3ForCausalLM.from_pretrained(model / "text_encoder", **kwargs).eval().to("cuda")
        emb_normal = Pipeline._get_qwen3_prompt_embeds(enc, tok, normal_prompt).cpu()
        del tok, enc
        gc.collect()
        torch.cuda.empty_cache()
        pipe = Pipeline.from_pretrained(model, text_encoder=None, tokenizer=None, **kwargs).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        load_sec = time.monotonic() - t0
        print(f"PILOT_MODEL_LOADED {load_sec:.2f}s", flush=True)

        records = []
        img_dir = pilot_dir / "images"
        img_dir.mkdir(exist_ok=True)
        log_path = pilot_dir / "pilot_attempts.jsonl"

        with open(log_path, "w") as logf:
            for item in plan:
                src_path = dataset_root / item["file"]
                assert hashlib.sha256(src_path.read_bytes()).hexdigest() == item["sha"]
                x = Image.open(src_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
                x_arr = np.asarray(x)
                l, t, u, v = item["box"]
                m = np.zeros((512, 512), bool)
                m[t:v, l:u] = True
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

                for j in range(3):
                    key = f"{item['site_id']}_{j}"
                    rand_seed = seed_of("neon_pilot_" + key)
                    st = time.monotonic()
                    eps = torch.randn(
                        clean.shape, dtype=emb_normal.dtype, generator=torch.Generator().manual_seed(rand_seed)
                    ).to("cuda")
                    noise = pipe._pack_latents(eps)
                    errors, sigmas = [], []

                    def restrict(p, step_j, timestep, kw):
                        s = float(p.scheduler.sigmas[step_j + 1])
                        sigmas.append(s)
                        assert float(p.scheduler.sigmas[0]) == 1
                        anchor = ((1 - s) * packed.float() + s * noise.float()).to(kw["latents"])
                        z = torch.where(gate, kw["latents"], anchor)
                        errors.append(float((z - anchor).masked_select(~gate).abs().max()))
                        return {"latents": z}

                    out = pipe(
                        image=cond,
                        prompt_embeds=emb_normal.to("cuda"),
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
                    e_vae = np.abs(a.astype(float) - vae)
                    e_x = np.abs(a.astype(float) - x_arr.astype(float))
                    inner = a[m].astype(float)
                    pink = float(((inner[:, 0] - inner[:, 1] > 45) & (inner[:, 2] - inner[:, 1] > 45)).mean())
                    in_vae = float(e_vae[m].mean())
                    in_x = float(e_x[m].mean())
                    valid = bool(pink <= 0.01 and min(in_x, in_vae) > 1.0)
                    c_val = block8_color_diff(x_arr, a, item["box"])
                    sec = time.monotonic() - st

                    out.save(img_dir / f"{key}N.png")
                    rec = {
                        "split": item["split"],
                        "site_id": item["site_id"],
                        "key": key,
                        "i": item["i"],
                        "file": item["file"],
                        "w": item["w"],
                        "at": item["at"],
                        "j": j,
                        "box": item["box"],
                        "seed": rand_seed,
                        "seconds": round(sec, 3),
                        "pink": round(pink, 6),
                        "in_x": round(in_x, 4),
                        "in_vae": round(in_vae, 4),
                        "out_x": round(float(e_x[~m].mean()), 4),
                        "out_vae": round(float(e_vae[~m].mean()), 4),
                        "valid": valid,
                        "c": round(c_val, 6),
                    }
                    records.append(rec)
                    print(json.dumps(rec), file=logf, flush=True)
                print(
                    f"PILOT_SITE {item['site_id']} w={item['w']} c={[r['c'] for r in records[-3:]]} valid={[r['valid'] for r in records[-3:]]} wall={time.monotonic()-t0:.1f}s",
                    flush=True,
                )

    (pilot_dir / "pilot_summary.json").write_text(json.dumps({
        "load_seconds": round(load_sec, 2),
        "total_wall_seconds": round(time.monotonic() - t0, 2),
        "total_N": len(records),
        "valid_N": sum(1 for r in records if r["valid"]),
    }, indent=2))
    print("PILOT_DONE", round(time.monotonic() - t0, 2), flush=True)


if __name__ == "__main__":
    main()
