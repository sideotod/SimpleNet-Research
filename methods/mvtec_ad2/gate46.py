#!/usr/bin/env python3
"""Gate wrapper around queue38: AD1 GDSt result decides whether 8 AD2 GDSt run before AD1 GDS.

Run:   python gate46.py          (same as queue38: lock, sweep, STOP, deadline, VRAM/stagger all kept)
Dry:   python gate46.py --dry    (queue38 dry, 46 jobs listed in build order)
Test:  python gate46.py --check  (synthetic metrics + command asserts; launches nothing)
Order: 8 AD2 GD, 15 AD1 GDSt, [wait for all AD1 GDSt exits, gate], [8 AD2 GDSt if pass], 15 AD1 GDS.
"""
import glob, json, math, os, sys, time
import queue38 as q

_build, _next = q.build, q.next_job
EPS = 1e-9          # float slack on the pp thresholds (inclusive ones only)
DEAD_AGE_S = 120    # a started job without exit/process younger than this is still "starting"
_DEC, _SEEN_DEAD = None, set()


def build():
    jobs = _build()
    assert len(jobs) == 38 and all(j["proj"] == "AD2" for j in jobs[:8])
    flags = q.ARM_FLAGS["GDSt"].split()
    for g in jobs[:8]:
        cmd, cls = list(g["cmd"]), g["name"][3:]  # name is GD_<class>
        assert cmd.count("net") == 1 and g["name"].startswith("GD_")
        cmd[cmd.index("--run_name") + 1] = f"GDSt_{cls}"
        cmd[cmd.index("net"):cmd.index("net")] = flags
        jobs.append({"key": f"AD2_GDSt_{cls}", "proj": "AD2", "name": f"GDSt_{cls}", "cmd": cmd})
    assert len(jobs) == 46 and len({j["key"] for j in jobs}) == 46
    return jobs


# ---- metrics -------------------------------------------------------------------------------
def get(x, key):
    """training_stats.json: list of per-epoch dicts, or dict of lists (optionally under history/epochs)."""
    if isinstance(x, list):
        return [e[key] for e in x]
    if key in x:
        return x[key]
    for k in ("history", "epochs"):
        if k in x:
            return get(x[k], key)
    raise KeyError(key)


def hist(x, key):
    v = get(x, key)
    assert isinstance(v, list) and len(v) == 40 and all(math.isfinite(float(e)) for e in v), f"{key}: need 40 epochs"
    return [float(e) for e in v]


def collapse(x):
    for k in ("collapse_total", "collapse"):
        try:
            v = get(x, k)
        except KeyError:
            continue
        return sum(int(e) for e in v) if isinstance(v, list) else int(v)
    raise KeyError("collapse")


def macro(stats):  # class macro mean, unrounded, metrics in 0..1
    rows = []
    for s in stats.values():
        ap = hist(s, "pixel_ap")
        rows.append((ap[-1], math.fsum(ap[20:]) / 20, hist(s, "i_auroc")[-1], hist(s, "p_auroc")[-1], hist(s, "pro")[-1]))
    return dict(zip(("ap_last", "ap_mean", "i_auroc", "p_auroc", "pro"),
                    (math.fsum(r[k] for r in rows) / len(rows) for k in range(5))))


def decide_stats(cand, base):
    assert set(cand) == set(base) == set(q.AD1_CLASSES), "class set mismatch"
    c, b, col = macro(cand), macro(base), sum(collapse(s) for s in cand.values())
    chk = {"ap_last_+1.0pp": c["ap_last"] - b["ap_last"] >= 0.01 - EPS,
           "ap_mean_ep21_40_up": c["ap_mean"] > b["ap_mean"],
           **{f"{k}_drop<=0.2pp": b[k] - c[k] <= 0.002 + EPS for k in ("i_auroc", "p_auroc", "pro")},
           "collapse_total_0": col == 0}
    return {"trigger": all(chk.values()), "checks": chk, "cand": c, "base": b, "collapse_total": col}


# ---- gate ----------------------------------------------------------------------------------
def evaluate():
    run = lambda c: os.path.join(q.ROOT, "results", "AD1", "night", f"GDSt_{c}")
    bad = []
    for c in q.AD1_CLASSES:
        try:
            with open(os.path.join(q.STATE, f"AD1_GDSt_{c}.exit")) as f:
                ok = f.read().strip() == "0"
        except OSError:
            ok = False
        if not (ok and glob.glob(os.path.join(run(c), "**", "last.pth"), recursive=True)):
            bad.append(c)
    if bad:
        return {"trigger": False, "reason": f"AD1 GDSt not complete/exit 0/last.pth: {bad}"}
    js = lambda p: json.load(open(p))
    cand = {c: js(os.path.join(run(c), "models", "0", f"mvtec_{c}", "training_stats.json")) for c in q.AD1_CLASSES}
    base = {c: js(os.path.join(q.S_DIR, f"GDr288_{c}", "models", "0", f"mvtec_{c}", "training_stats.json"))
            for c in q.AD1_CLASSES}
    return decide_stats(cand, base)


def load():
    """Existing decision (this run or a previous scheduler run), else None."""
    global _DEC
    if _DEC is None:
        try:
            with open(os.path.join(q.STATE, "decision.json")) as f:
                d = json.load(f)
            assert isinstance(d["trigger"], bool)
        except FileNotFoundError:
            return None
        except Exception as e:  # unreadable decision -> fail closed
            d = {"trigger": False, "error": f"decision.json unreadable: {e!r}"}
            q.log(f"GATE ERROR: {d['error']} -> AD2 GDSt skipped, GDS continues")
        _DEC = d
    return _DEC


def decide():
    global _DEC
    try:
        d = evaluate()
    except Exception as e:  # technical failure -> skip AD2 GDSt, keep going
        d = {"trigger": False, "error": repr(e)}
        q.log(f"GATE ERROR: {e!r} -> AD2 GDSt skipped, GDS continues")
    d["time"] = q.now().isoformat()
    try:
        fd = os.open(os.path.join(q.STATE, "decision.json"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, "w") as f:
            json.dump(d, f, indent=1)
    except FileExistsError:  # someone decided first: theirs wins
        _DEC = None
        return load() or {"trigger": False, "error": "decision.json vanished"}
    except OSError as e:
        q.log(f"GATE ERROR: cannot write decision.json: {e!r} (decision kept in memory)")
    _DEC = d
    q.log(f"GATE trigger={d['trigger']} checks={d.get('checks')} reason={d.get('reason') or d.get('error')} "
          f"cand={d.get('cand')} base={d.get('base')}")
    return d


def _age(j):
    try:
        return time.time() - os.path.getmtime(os.path.join(q.STATE, f"{j['key']}.started"))
    except OSError:
        return float("inf")


def pending(j):
    """True while j may still write .exit. Skipped/dead jobs are final (gate then fails closed)."""
    if q.has(j, "exit") or q.has(j, "skip") or not q.has(j, "started"):
        return False
    if _age(j) < DEAD_AGE_S:
        return True
    live = any("--run_name" in a and a[a.index("--run_name") + 1:][:1] == [j["name"]]
               and "--log_project" in a and a[a.index("--log_project") + 1:][:1] == [j["proj"]]
               for a in q.main_parents().values())
    if live:
        _SEEN_DEAD.discard(j["key"])
        return True
    if j["key"] in _SEEN_DEAD:  # dead on two consecutive looks (guards the exit-file write race)
        return False
    _SEEN_DEAD.add(j["key"])
    return True


def next_job(jobs):
    j = _next(jobs[:23])  # first 23 exactly as queue38 (AD2 GD, AD1 GDSt)
    if j:
        return j
    d = load()
    if d is None:
        while any(pending(x) for x in jobs[8:23]):  # blocks inside q.main's loop; sweep keeps logging DONE
            if q.now() >= q.DEADLINE:
                return None
            try:
                q.sweep(jobs)
            except Exception as e:
                q.log(f"sweep error in gate wait: {e!r}")
            time.sleep(q.POLL_S)
        d = decide()
    return _next(jobs[:23] + (jobs[38:] if d["trigger"] else []) + jobs[23:38])


# ---- self test -----------------------------------------------------------------------------
def check():
    global _DEC
    jobs, base = build(), _build()
    assert jobs[:38] == base and len(jobs) == 46
    for g, s in zip(jobs[:8], jobs[38:]):
        cls, i = g["name"][3:], s["cmd"].index("net")
        assert (s["key"], s["proj"], s["name"]) == (f"AD2_GDSt_{cls}", "AD2", f"GDSt_{cls}")
        assert s["cmd"][i - 4:i] == ["--graded_grad", "0.03", "--graded_grad_mode", "tangential"]
        ref = list(g["cmd"])
        ref[ref.index("--run_name") + 1] = f"GDSt_{cls}"
        assert s["cmd"][:i - 4] + s["cmd"][i:] == ref and g["cmd"] == base[jobs.index(g)]["cmd"]

    def syn(fmt, last, mid, i=.98, p=.97, pro=.9, col=0):
        ap = [.1] * 20 + [mid] * 19 + [last]
        if fmt == "list":
            return [{"pixel_ap": a, "i_auroc": i, "p_auroc": p, "pro": pro, "collapse": bool(col and k == 0)}
                    for k, a in enumerate(ap)]
        return {"history": {"pixel_ap": ap, "i_auroc": [i] * 40, "p_auroc": [p] * 40, "pro": [pro] * 40,
                            "collapse_total": col}}

    def run(fmt, **kw):
        return decide_stats({c: syn(fmt, **kw) for c in q.AD1_CLASSES}, {c: syn(fmt, .50, .50) for c in q.AD1_CLASSES})
    for fmt in ("list", "dict"):
        assert run(fmt, last=.51, mid=.505)["trigger"]                       # exactly +1.0pp passes
        assert not run(fmt, last=.509, mid=.505)["trigger"]                  # +0.9pp
        assert not run(fmt, last=.52, mid=.49)["trigger"]                    # ep21-40 mean not improved
        assert not run(fmt, last=.51, mid=.50 + 1e-3, i=.977)["trigger"]     # i_auroc -0.3pp
        assert run(fmt, last=.51, mid=.505, i=.978, p=.968, pro=.898)["trigger"]  # -0.2pp each ok
        assert not run(fmt, last=.51, mid=.505, pro=.897)["trigger"]
        assert not run(fmt, last=.51, mid=.505, col=1)["trigger"]
    try:
        decide_stats({c: syn("list", .5, .5)[:39] for c in q.AD1_CLASSES}, {c: syn("list", .5, .5) for c in q.AD1_CLASSES})
        raise SystemExit("short history accepted")
    except AssertionError:
        pass

    S = set()  # in-memory scheduler state; q.launch is never called
    q.has, q.result_exists = (lambda j, e: (j["key"], e) in S), (lambda j: False)
    _DEC = None
    assert next_job(jobs)["key"] == "AD2_GD_walnuts"
    for trig, want in ((True, [j["key"] for j in jobs[38:] + jobs[23:38]]), (False, [j["key"] for j in jobs[23:38]])):
        S.clear()
        S.update((j["key"], "started") for j in jobs[:23])
        _DEC, seq = {"trigger": trig}, []
        for _ in range(60):
            j = next_job(jobs)
            if j is None:
                break
            S.add((j["key"], "started"))
            seq.append(j["key"])
        assert seq == want, seq
    # pending(): exit/skip final; dead only on second sighting; live process keeps waiting
    global _age
    _age, S = (lambda j: 1e9), set()
    j = jobs[8]
    S.add((j["key"], "started"))
    q.main_parents = lambda: {}
    assert pending(j) and not pending(j)
    _SEEN_DEAD.clear()
    q.main_parents = lambda: {1: ["python", "main.py", "--log_project", "AD1", "--run_name", j["name"]]}
    assert pending(j) and pending(j)
    S.add((j["key"], "exit"))
    assert not pending(j)
    print("gate46 --check OK: 46 jobs, AD2 GDSt cmds, gate cases, ordering, dead-job handling")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        q.build, q.next_job = build, next_job
        q.main()
