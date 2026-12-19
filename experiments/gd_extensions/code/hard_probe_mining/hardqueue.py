#!/usr/bin/env python3
"""AD1 HPM arm (GD flags, no gradient term) in ~/Projects/SimpleNet_HPM_1218, started after the night GDS arm is done.

Run:      python hardqueue.py        (waits, then runs queue38.main)
Preview:  python hardqueue.py --dry  (no wait, no lock, no writes)
"""
import fcntl, os, sys, time
import queue38 as q

ORIG_STATE, ORIG_AD1 = q.STATE, [c for c in q.AD1_CLASSES]


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def night_done():
    for c in ORIG_AD1:
        k = os.path.join(ORIG_STATE, f"AD1_GDS_{c}")
        if read(k + ".exit") != "0" or not (read(k + ".verified") or "").startswith("OK"):
            return False
    try:  # original scheduler's lock must be free
        with open(os.path.join(ORIG_STATE, "night.lock"), "r") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


# queue38.build() asserts 38 jobs: keep 23 originals as padding, add the 15 HPM jobs, then keep only HPM
q.ROOT = os.path.join(q.HOME, "Projects/SimpleNet_HPM_1218")
q.STATE, q.LOGS, q.STOP = (os.path.join(q.ROOT, p) for p in ("night_state", "night_logs", "STOP"))
q.ARM_FLAGS["HPM"] = ""  # GD flags
q.QUEUE = q.QUEUE[:23] + [("AD1", "HPM", c) for c in ORIG_AD1]
_build = q.build
q.build = lambda: [j for j in _build() if j["name"].startswith("HPM_")]

if __name__ == "__main__":
    if "--dry" not in sys.argv:
        print("Waiting for all 15 GDS verifications",flush=True)
        while not night_done():
            if q.now() >= q.DEADLINE:
                sys.exit("deadline reached while waiting for the night GDS arm")
            time.sleep(60)
        print(f"[{q.now():%F %T} KST] night GDS arm done, lock free -> starting HPM", flush=True)
    q.main()
    if "--dry" not in sys.argv:
        jobs=q.build()
        while any(q.has(j,"started") and not q.has(j,"verified") for j in jobs):
            time.sleep(30)
            q.sweep(jobs)
        assert all(q.has(j,"verified") and read(os.path.join(q.STATE,j["key"]+".verified")).startswith("OK") for j in jobs)
        q.log("HPM all 15 verified")
