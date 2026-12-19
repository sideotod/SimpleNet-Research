#!/usr/bin/env python3
"""Night queue scheduler for ~/Projects/SimpleNet_Night_1218.

Run inside tmux:  tmux new -d -s night '$HOME/miniconda3/envs/simplenet/bin/python night.py'
Preview only:     python night.py --dry   (prints every command + current slot/VRAM/stagger state; no lock, no writes)
Pause new starts: touch STOP   (running jobs are never touched; remove STOP to resume)
"""
import datetime as dt, fcntl, glob, json, os, subprocess, sys, time

HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, "Projects/SimpleNet_Night_1218")
PY = os.path.join(HOME, "miniconda3/envs/simplenet/bin/python")
AD1_DATA = os.path.join(HOME, "datasets/MVTec_ad")
AD2_DATA = os.path.join(HOME, "datasets/MVTec_ad2/mvtec_ad_2")
S_DIR = os.path.join(HOME, "Projects/simplenet_srs_gd/results/MVTecAD_Results/simplenet_mvtec_srs")
STATE, LOGS, STOP = (os.path.join(ROOT, p) for p in ("night_state", "night_logs", "STOP"))

KST = dt.timezone(dt.timedelta(hours=9))
DEADLINE = dt.datetime(2026, 12, 18, 23, 59, tzinfo=KST)  # no launches at/after this
MAX_PROCS, MIN_FREE_MIB, STAGGER_S, POLL_S = 2, 6800, 60, 30

AD2_CLASSES = "walnuts can fabric rice wallplugs vial fruit_jelly sheet_metal".split()
AD1_CLASSES = ("screw pill hazelnut cable carpet grid zipper leather tile capsule metal_nut "
               "transistor wood bottle toothbrush").split()
QUEUE = [("AD2", "GD", c) for c in AD2_CLASSES] + [("AD1", a, c) for a in ("GDSt", "GDS") for c in AD1_CLASSES]
ARM_FLAGS = {"GD": "", "GDSt": "--graded_grad 0.03 --graded_grad_mode tangential",
             "GDS": "--graded_grad 0.03 --graded_grad_mode sobolev"}
NET = ("net -b wideresnet50 -le layer2 -le layer3 --pretrain_embed_dimension 1536 --target_embed_dimension 1536 "
       "--patchsize 3 --meta_epochs 40 --embedding_size 256 --gan_epochs 4 --noise_std 0.015 --dsc_hidden 1024 "
       "--dsc_layers 2 --dsc_margin 0.5 --pre_proj 1")


def build():
    jobs = []
    for proj, arm, cls in QUEUE:
        ad2, name = proj == "AD2", f"{arm}_{cls}"
        cmd = ([PY, "main.py", "--gpu", "0", "--seed", "0", "--log_group", "night", "--log_project", proj,
                "--results_path", "results", "--run_name", name, "--train_stats", "--synth_mode", "srs",
                "--srs_iso_frac", "0", "--dsc_loss", "graded", "--graded_target", "dist"]
               + ARM_FLAGS[arm].split() + NET.split() + ["dataset", "--batch_size", "4"]
               + ["--resize", "256" if ad2 else "329", "--imagesize", "256" if ad2 else "288",
                  "-d", cls, "mvtec2" if ad2 else "mvtec", AD2_DATA if ad2 else AD1_DATA])
        jobs.append({"key": f"{proj}_{name}", "proj": proj, "name": name, "cmd": cmd})
    assert len(jobs) == 8 + 15 + 15 and len({j["key"] for j in jobs}) == len(jobs)
    return jobs


def now():
    return dt.datetime.now(KST)


def log(msg):
    line = f"[{now():%Y-%m-%d %H:%M:%S} KST] {msg}"
    print(line, flush=True)
    if os.path.isdir(STATE):
        with open(os.path.join(STATE, "scheduler.log"), "a") as f:
            f.write(line + "\n")


def main_parents():
    """{pid: argv} of `python main.py` parents; forked dataloader children (ppid is also main.py) are ignored."""
    found = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/cmdline", "rb") as f:
                a = [x.decode(errors="ignore") for x in f.read().split(b"\0")]
            with open(f"/proc/{p}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if a and os.path.basename(a[0]).startswith("python") and any(os.path.basename(x) == "main.py" for x in a[1:4]):
            found[int(p)] = (ppid, a)
    return {p: a for p, (pp, a) in found.items() if pp not in found}


def count_entries(path):
    if os.path.isdir(path):
        return len(os.listdir(path))
    if os.path.isfile(path):
        with open(path) as f:
            return sum(1 for l in f if l.strip() and not l.lstrip().startswith("#"))
    return 0


def free_vram():
    try:
        out = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30, check=True).stdout
        return int(out.split()[0])
    except Exception as e:  # no reading -> no start
        log(f"nvidia-smi failed: {e}")
        return None


def last_start():
    t = [os.path.getmtime(p) for p in glob.glob(os.path.join(STATE, "*.started"))]
    return max(t) if t else 0.0


def slots():
    procs = main_parents()
    mine = sum(1 for a in procs.values() if "--log_group" in a and a[a.index("--log_group") + 1:][:1] == ["night"])
    queued = count_entries(os.path.join(S_DIR, "S_queue.txt"))
    inflight = max(count_entries(os.path.join(S_DIR, "S_inflight")), count_entries(os.path.join(S_DIR, "S_inflight.txt")))
    reserved = min(2, inflight + queued)
    # running S0 runs are already in len(procs); max() instead of a sum avoids counting them twice
    used = max(len(procs), mine + reserved)
    return {"procs": len(procs), "mine": mine, "S0_inflight": inflight, "S0_queued": queued,
            "S0_reserved": reserved, "used": used, "free_slots": MAX_PROCS - used}


def can_start():
    s = slots()
    wait = STAGGER_S - (time.time() - last_start())
    v = free_vram()
    why = []
    if now() >= DEADLINE: why.append("past deadline")
    if os.path.exists(STOP): why.append("STOP file")
    if s["free_slots"] <= 0: why.append("no free slot")
    if wait > 0: why.append(f"stagger {wait:.0f}s left")
    if v is None or v < MIN_FREE_MIB: why.append(f"VRAM free {v} < {MIN_FREE_MIB}")
    return not why, why, s, v


def mark(j, ext, text=""):
    """Create state file exclusively; False if it already exists (never overwrite)."""
    try:
        fd = os.open(os.path.join(STATE, f"{j['key']}.{ext}"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return True


def has(j, ext):
    return os.path.exists(os.path.join(STATE, f"{j['key']}.{ext}"))


def result_exists(j):
    return bool(glob.glob(os.path.join(ROOT, "results", j["proj"], "night", j["name"])))


def next_job(jobs):
    for j in jobs:
        if has(j, "started") or has(j, "skip"):
            continue
        if result_exists(j):
            if mark(j, "skip", "results already exist"):
                log(f"SKIP {j['key']}: results already exist (no overwrite)")
            continue
        return j
    return None


def launch(j, children):
    stamp = now().strftime("%Y%m%d_%H%M%S_%f")
    logf, exitf = os.path.join(LOGS, f"{j['key']}_{stamp}.log"), os.path.join(STATE, f"{j['key']}.exit")
    if not mark(j, "started", json.dumps({"log": logf, "time": stamp, "cmd": j["cmd"]})):
        return
    # sh wrapper writes the exit code even if this scheduler dies; "$@" is the untouched main.py command
    wrap = 'out=$1; ex=$2; shift 2; "$@" >"$out" 2>&1; echo $? >"$ex"'
    try:
        children.append(subprocess.Popen(["/bin/sh", "-c", wrap, "sh", logf, exitf] + j["cmd"], cwd=ROOT,
                                         stdin=subprocess.DEVNULL, start_new_session=True,
                                         env={**os.environ, "PYTHONUNBUFFERED": "1"}))
        log(f"START {j['key']} log={logf}")
    except Exception as e:
        with open(exitf, "w") as f:
            f.write("spawn-failed\n")
        log(f"SPAWN FAILED {j['key']}: {e}")


def verify(j):
    """Best effort: run dir has last.pth and a history with 40 epochs. Informational only."""
    dirs = [d for d in glob.glob(os.path.join(ROOT, "results", "**", j["name"]), recursive=True)
            if os.path.isdir(d) and f"{os.sep}{j['proj']}{os.sep}" in d and "night" in d]
    if not dirs:
        return "WARN no run dir found"
    notes = []
    for d in dirs:
        last = glob.glob(os.path.join(d, "**", "last.pth"), recursive=True)
        hist = [h for h in glob.glob(os.path.join(d, "**", "training_stats.json"), recursive=True) if os.path.isfile(h)]
        ok40 = False
        for h in hist:
            try:
                txt = open(h).read()
                try:
                    x = json.loads(txt)
                    n = max([len(x)] + [len(v) for v in x.values() if isinstance(v, list)]) if isinstance(x, dict) else len(x)
                    ok40 |= n == 40
                except ValueError:
                    ok40 |= sum(1 for l in txt.splitlines() if l.strip()) in (40, 41)  # 41 = csv header
            except OSError:
                pass
        if last and ok40:
            return f"OK {d}"
        notes.append(f"{d}: last.pth={'yes' if last else 'NO'} history40={'yes' if ok40 else 'NO/unknown'}")
    return "WARN " + "; ".join(notes)


def sweep(jobs):
    """Log finished jobs once and verify successful ones (also picks up runs orphaned by a scheduler restart)."""
    for j in jobs:
        if has(j, "exit") and not has(j, "verified"):
            code = open(os.path.join(STATE, f"{j['key']}.exit")).read().strip()
            res = verify(j) if code == "0" else f"not verified (exit {code})"
            mark(j, "verified", res)
            log(f"DONE {j['key']} exit={code} verify={res}")


def dry(jobs):
    ok, why, s, v = can_start()
    print(f"now={now():%Y-%m-%d %H:%M:%S} KST deadline={DEADLINE:%Y-%m-%d %H:%M} cwd={ROOT}")
    print(f"slots={s} free_vram_MiB={v} can_start_now={ok} blockers={why}")
    for i, j in enumerate(jobs, 1):
        st = next((e for e in ("verified", "exit", "started", "skip") if has(j, e)), "pending")
        print(f"{i:2d} [{st}] {' '.join(j['cmd'])}")


def main():
    jobs = build()
    if "--dry" in sys.argv:
        return dry(jobs)
    assert os.path.isfile(PY) and os.path.isfile(os.path.join(ROOT, "main.py")), "python or main.py missing"
    os.makedirs(STATE, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    lock = open(os.path.join(STATE, "night.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("another night.py scheduler holds the lock")
    log(f"scheduler up, pid={os.getpid()}, {len(jobs)} jobs")
    children = []
    while True:
        try:
            children = [c for c in children if c.poll() is None]  # poll() reaps zombies
            sweep(jobs)
            if now() >= DEADLINE:
                log("deadline reached: no more launches")
                break
            j = next_job(jobs)
            if j is None:
                log("queue exhausted")
                break
            ok, why, s, v = can_start()
            if ok:
                launch(j, children)
        except Exception as e:  # keep the scheduler alive no matter what
            log(f"loop error: {e!r}")
        time.sleep(POLL_S)
    while children:  # wait for our own runs (never kill them), then record final exits
        children = [c for c in children if c.poll() is None]
        time.sleep(5)
    sweep(jobs)
    log("scheduler finished")


if __name__ == "__main__":
    main()
