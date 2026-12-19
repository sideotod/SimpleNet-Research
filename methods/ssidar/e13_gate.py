"""[E13] Pre-registered early stop (EXPERIMENTS.md, Round 14 pre-registrations), applied without a human in the loop.
Waits until GDp1r288_screw and GDp1r288_transistor have exit codes, then compares ep means (meta-epochs 21-40,
training_stats.json) with GDr288 seed 0. Rule: drop the rest of the E13 queue if screw dAP < 0, transistor dI < -1.0
or transistor dAP < -2.0 (points). Any non-zero exit code also stops the queue. Writes E13_gate.json."""
import fcntl, json, os, statistics as st, time

R = os.path.expanduser("~/Projects/SimpleNet_final_20261209/results/MVTecAD_Results/simplenet_mvtec_srs")
M = ["pixel_ap", "i_auroc", "p_auroc", "pro"]


def codes():
    out = {}
    for line in open(f"{R}/E13_exit_codes.txt"):
        p = line.split()
        if len(p) >= 2 and p[1].isdigit():
            out[p[0]] = int(p[1])
    return out


def ep(run, c):
    h = json.load(open(f"{R}/{run}/models/0/mvtec_{c}/training_stats.json"))["history"]
    assert len(h) >= 40, (run, len(h))
    return {k: st.mean(e[k] for e in h[20:40]) for k in M}


need = ["GDp1r288_screw", "GDp1r288_transistor"]
while not all(n in codes() for n in need):
    time.sleep(60)
cd = codes()
res = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "exit": {n: cd[n] for n in need}}
if any(cd[n] != 0 for n in need):
    stop, res["reason"] = True, "non-zero exit code"
else:
    d = {}
    for c in ("screw", "transistor"):
        a, b = ep(f"GDp1r288_{c}", c), ep(f"GDr288_{c}", c)
        d[c] = {k: round(100 * (a[k] - b[k]), 2) for k in M}
    res["delta_pts"] = d
    s, t = d["screw"], d["transistor"]
    stop = s["pixel_ap"] < 0 or t["i_auroc"] < -1.0 or t["pixel_ap"] < -2.0
    res["reason"] = "rule hit" if stop else "continue"
res["stop"] = stop
if stop:
    Q = f"{R}/E13_queue.txt"
    with open(Q + ".lock", "w") as lk:  # same lock as run_q.sh's pop()
        fcntl.flock(lk, fcntl.LOCK_EX)
        res["dropped"] = [l.strip() for l in open(Q) if l.strip()]
        open(Q, "w").close()
json.dump(res, open(f"{R}/E13_gate.json", "w"), indent=1)
print(json.dumps(res), flush=True)
