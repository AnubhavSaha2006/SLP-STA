# Time breakdown of the LP flow (run_slp.py, ICCAD mode) without changing its code: wraps the key functions
# with exclusive-time timers and runs the exact command of the verified slp_v_cts_sizer runs.
#   openroad -python -q profile_lp.py <design> [tag]
import sys, os, os.path as osp, time, json, collections, functools
sys.path.insert(0, osp.dirname(__file__))
import sta_graph, iccad_common as icc, iccad_power, slp_sizer, run_slp, rs_common

d = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "prof_lp"
EXCL = collections.defaultdict(float)
CALLS = collections.Counter()
STACK = []


def wrap(owner, name, label):
    f = getattr(owner, name)

    @functools.wraps(f)
    def g(*a, **k):
        t = time.perf_counter()
        STACK.append(0.0)
        try:
            return f(*a, **k)
        finally:
            dt = time.perf_counter() - t
            child = STACK.pop()
            EXCL[label] += dt - child
            CALLS[label] += 1
            if STACK:
                STACK[-1] += dt
    setattr(owner, name, g)


S = slp_sizer.SLPSizer
for owner, name, label in [
    (S, "refresh", "STA: re-estimate parasitics (estimate_parasitics -placement)"),
    (S, "endpoint_slacks", "STA: per-endpoint slack queries"),
    (S, "exact_state", "STA: TNS/WNS query"),
    (S, "power_total_nw", "STA: total power query (report design power)"),
    (S, "worst_path_insts", "STA: worst-path queries (repair)"),
    (S, "drv_all_nets", "STA: slew/cap check, all nets"),
    (S, "drv_of_nets", "STA: slew/cap check, touched nets"),
    (sta_graph, "dump", "Snapshot: dump OpenSTA graph (Tcl)"),
    (sta_graph, "load", "Snapshot: parse graph dump (Python)"),
    (S, "snapshot", "Snapshot: build arrays, propagate"),
    (S, "build_model", "Model: timing terms (Python)"),
    (S, "_power_model", "Model: power terms (Python)"),
    (iccad_power, "dump", "Model: power/activity dump (OpenSTA Tcl)"),
    (iccad_power, "dump_inst_power", "Model: power/activity dump (OpenSTA Tcl)"),
    (S, "build_lp", "LP: build matrix"),
    (S, "solve_lp", "LP: solve (HiGHS + row generation)"),
    (S, "round_moves", "Round LP solution"),
    (S, "model_prerepair", "Pre-repair on the model"),
    (S, "_fanin_moved", "Repair: fan-in cone search"),
    (S, "_side_input_moved", "Repair: side-input search"),
    (S, "apply", "Apply moves (swapMaster)"),
    (icc, "legalize", "Legalization"),
    (icc, "official_eval", "Final official evaluation (fresh OpenROAD run)"),
    (icc, "write_outputs", "Write DEF + changelist"),
    (run_slp, "measure", "Metrics (measure)"),
    (icc, "load_iccad", "Load design"),
]:
    wrap(owner, name, label)

_thr = int(os.environ.get("STA_THREADS", "1"))         # OpenSTA thread count (default 1 = unchanged)
if _thr != 1:
    _load = icc.load_iccad

    def _load_thr(*a, **k):
        tech, design = _load(*a, **k)
        design.evalTclString("set_thread_count %d" % _thr)
        print("STA threads:", design.evalTclString("sta::thread_count"), flush=True)
        return tech, design
    icc.load_iccad = _load_thr

R = osp.join(icc.RUNS, d, "cts")
_def, _pre = osp.join(R, d + ".sol.def"), osp.join(R, d + ".sol.changelist")
if os.environ.get("SLP_START") == "orig":                # no CTS: start from the original input DEF
    _def = osp.join(icc.IC_TC, d, d + ".def")
    _pre = osp.join(icc.RUNS, d, "empty.changelist")
    os.makedirs(osp.dirname(_pre), exist_ok=True)
    open(_pre, "w").close()
sys.argv = ["run_slp.py", "--iccad", "1", "--design", d, "--def", _def,
            "--pre_changelist", _pre, "--flow", "T,P", "--size", "1", "--fit_gap", "0",
            "--tag", tag, "--solver", "highs", "--rowgen", "1", "--prerepair", "1", "--round_threshold", "0.9",
            "--t_round_fast", "0.5", "--tr_abs", "15", "--tr_rel", "0.3", "--mu_p", "0.001", "--mu_rel", "0.0",
            "--p_both", "1", "--tol", "1.0", "--global_guard", "1", "--max_iters", "15", "--verbose", "1"]
for k_, v_ in (kv.split("=", 1) for kv in os.environ.get("SLP_ARGS", "").split()):   # flag overrides, e.g. p_both=0
    if "--" + k_ in sys.argv:
        sys.argv[sys.argv.index("--" + k_) + 1] = v_
    else:
        sys.argv += ["--" + k_, v_]
T0 = time.perf_counter()
C0 = os.times()                  # CPU time (user + system), this process and reaped children
_exit = os._exit


def report_and_exit(code=0):
    total = time.perf_counter() - T0
    acc = sum(EXCL.values())
    EXCL["Other (Python glue, repair bookkeeping, logging)"] = total - acc
    rows = sorted(EXCL.items(), key=lambda kv: -kv[1])
    out = osp.join(icc.RUNS, d, "slp_" + tag)
    c1 = os.times()
    cpu = dict(cpu_self_s=(c1.user - C0.user) + (c1.system - C0.system),
               cpu_children_s=(c1.children_user - C0.children_user) + (c1.children_system - C0.children_system))
    json.dump(dict(total_s=total, **cpu, breakdown={k: dict(s=v, calls=CALLS.get(k, 0)) for k, v in rows}),
              open(osp.join(out, "time_breakdown.json"), "w"), indent=1)
    print("\nTIME BREAKDOWN %s (total %.1f s wall, CPU %.1f s self + %.1f s children)" % (
        d, total, cpu["cpu_self_s"], cpu["cpu_children_s"]))
    for k, v in rows:
        print("  %7.1f s  %5.1f%%  %5d calls  %s" % (v, 100 * v / total, CALLS.get(k, 0), k))
    sys.stdout.flush()
    _exit(code)


# Python's cyclic GC time (diagnostic only: a callback timing each collection; spread over the rows above)
import gc as _gc
_GC = [0.0, 0, 0, 0.0]


def _gc_cb(phase, info):
    if phase == "start":
        _GC[3] = time.perf_counter()
    else:
        _GC[0] += time.perf_counter() - _GC[3]
        _GC[1] += 1
        _GC[2] += info["generation"] == 2


_gc.callbacks.append(_gc_cb)
_rep0 = report_and_exit


def _report_gc(code=0):
    print("\nGC: %.1f s in %d collections (%d full)" % (_GC[0], _GC[1], _GC[2]))
    sys.stdout.flush()
    _rep0(code)


os._exit = _report_gc
run_slp.main()
