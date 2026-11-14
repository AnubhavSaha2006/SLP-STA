# Driver for SLP-STA experiments.
#
#   openroad -python -q run_slp.py --design ac97_top --flow P --tag p_vt
#   openroad -python -q run_slp.py --design fpu --flow T,P --size 1 --mu 0.05 --tag tp
#
# --flow  comma list of stages; each stage iterates until its gain stalls:
#         P = TNS-preserving leakage recovery (Vt-up [+ downsize if --size])
#         T = joint TNS/WNS/leakage step (Vt both ways [+ up/down size if --size])
# Writes output/research/<design>/slp_<tag>/{log.csv, summary.json, final.v, eval.json}

import argparse
import csv
import json
import os
import os.path as osp
import subprocess
import sys
import time

sys.path.insert(0, osp.dirname(__file__))
from rs_common import REPO, PLATFORM, load_design, place_and_route, measure, is_touchable, write_json, log
import liberty
from slp_sizer import SLPSizer
from openroad import Timing

import paths
OPENROAD = paths.OPENROAD


class Opts:
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", required=True)
    ap.add_argument("--verilog", default=None)
    ap.add_argument("--flow", default="P")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--size", type=int, default=0, help="allow drive-strength moves")
    ap.add_argument("--mu", type=float, default=0.05, help="ps of TNS per nW of leakage (T-mode)")
    ap.add_argument("--mu_p", type=float, default=1.0, help="leakage weight in P-mode")
    ap.add_argument("--beta", type=float, default=0.0, help="WNS weight (ps per ps)")
    ap.add_argument("--rho", type=float, default=50.0, help="LP penalty per ps of slew excess")
    ap.add_argument("--rho_exact", type=float, default=1e4, help="exact penalty per ns of slew/fF cap")
    ap.add_argument("--vt_radius", type=int, default=1)
    ap.add_argument("--model_margin", type=float, default=0.05)
    ap.add_argument("--p_margin", type=float, default=0.2)
    ap.add_argument("--repair_mode", default="victim")
    ap.add_argument("--size_cost", type=float, default=0.0, help="cost per footprint-changing move")
    ap.add_argument("--move_cost", type=float, default=1e-4)
    ap.add_argument("--max_iters", type=int, default=12)
    ap.add_argument("--min_gain", type=float, default=0.002, help="relative stop criterion")
    ap.add_argument("--no_eval", action="store_true")
    ap.add_argument("--lp_method", default="highs-ipm")
    ap.add_argument("--repair_rounds", type=int, default=25)
    ap.add_argument("--round_threshold", type=float, default=0.5)
    ap.add_argument("--pass_guard", type=float, default=1.0)
    ap.add_argument("--t_repair", type=int, default=1)
    ap.add_argument("--topk", type=int, default=400)
    ap.add_argument("--verbose", type=int, default=0)
    ap.add_argument("--rowgen", type=int, default=0)
    ap.add_argument("--slack_only", type=int, default=0)
    ap.add_argument("--t_round_fast", type=float, default=0.2)
    ap.add_argument("--t_round_slow", type=float, default=0.9)
    ap.add_argument("--solver", default="scipy", help="scipy | highs | mip")
    ap.add_argument("--solver_t", default=None, help="override solver for T stages")
    ap.add_argument("--solver_p", default=None, help="override solver for P stages")
    ap.add_argument("--mip_gap", type=float, default=0.01)
    ap.add_argument("--abs_margin", type=float, default=0.05)
    ap.add_argument("--prerepair", type=int, default=0)
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--lp_time", type=float, default=600.0)
    ap.add_argument("--pre_changelist", default=None, help="ICCAD: ECO commands that produced --def (prepended)")
    ap.add_argument("--def", dest="def_file", default=None, help="ICCAD: start from this placed DEF (e.g. after CTS)")
    ap.add_argument("--iccad", type=int, default=0, help="ICCAD'25 Problem C setting (placed DEF, total power)")
    ap.add_argument("--mu_rel", type=float, default=None,
                    help="ICCAD: T/G power weight relative to equal %%-weighting, mu = mu_rel*|TNS0|/P0 (ps/nW)")
    ap.add_argument("--legalize", type=int, default=1, help="ICCAD: detailed_placement after size moves")
    ap.add_argument("--p_both", type=int, default=0,
                    help="P stage may also speed cells up (Vt-down / upsize) to pay for larger power savings")
    ap.add_argument("--tr_abs", type=float, default=0.0, help="trust region: max own delay/slew increase (ps), 0 = off")
    ap.add_argument("--tr_rel", type=float, default=0.3)
    ap.add_argument("--fit_gap", type=int, default=0, help="ICCAD: upsizes only into free space to the right")
    ap.add_argument("--g_speedup_only", type=int, default=0, help="G stage: only moves that speed their own arcs")
    ap.add_argument("--global_guard", type=int, default=0, help="P stage: exact TNS/WNS must not degrade")
    ap.add_argument("--guard_tns_ps", type=float, default=0.0)
    ap.add_argument("--guard_wns_ps", type=float, default=0.0)
    a = ap.parse_args()
    tag = a.tag or ("%s_s%d" % (a.flow.replace(",", ""), a.size))
    if a.iccad:
        out = osp.join(paths.RUNS, a.design, "slp_" + tag)
    else:
        out = osp.join(paths.RUNS, "research", a.design, "slp_" + tag)
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    if a.iccad:
        import iccad_common as icc
        os.makedirs(paths.RUNS, exist_ok=True)
        libcells = liberty.load_library(icc.IC_LIB, osp.join(paths.RUNS, "lib_cache.pkl"))
        tech, design = icc.load_iccad(a.design, a.def_file)
        timing = Timing(design)
        timing.makeEquivCells()
        m0 = measure(design, timing, detail=True)
        orig_master = {i.getName(): i.getMaster().getName() for i in design.getBlock().getInsts()}
        pos0, site_w, site_h = icc.placement_of(design.getBlock())
    else:
        libcells = liberty.load_library(osp.join(PLATFORM, "lib"),
                                        osp.join(paths.RUNS, "research", "lib_cache.pkl"))
        tech, design = load_design(a.design, a.verilog)
        place_and_route(design)
        timing = Timing(design)
        timing.makeEquivCells()
        m0 = measure(design, timing, detail=True)
    log("baseline: %s", {k: round(v, 4) if isinstance(v, float) else v for k, v in m0.items()})

    o = Opts()
    o.vt_radius = a.vt_radius
    o.size_moves = bool(a.size)
    o.model_margin = a.model_margin
    o.p_margin = a.p_margin
    o.repair_mode = a.repair_mode
    o.pass_guard = a.pass_guard
    o.t_repair = bool(a.t_repair)
    o.t_tol = 0.05
    o.verbose = bool(a.verbose)
    o.rowgen = bool(a.rowgen)
    o.slack_only = bool(a.slack_only)
    o.solver = a.solver
    o.abs_margin = a.abs_margin
    o.prerepair = bool(a.prerepair)
    o.mip_gap = a.mip_gap
    o.lp_time_limit = a.lp_time
    o.rowgen_tau = 2.0
    o.rowgen_lambda = 200.0
    o.keep_unconstrained = False
    o.beta = a.beta
    o.rho = a.rho
    o.rho_exact = a.rho_exact
    o.drv_window = 0.2
    o.size_cost = a.size_cost
    o.move_cost = a.move_cost
    o.lp_method = a.lp_method
    o.round_threshold = a.round_threshold
    o.tol_ps = a.tol
    o.max_repair_rounds = a.repair_rounds
    o.max_bisect = 8
    o.accept_eps = 1e-3
    o.iccad = bool(a.iccad)
    o.g_speedup_only = bool(a.g_speedup_only)
    o.tr_abs = a.tr_abs if a.tr_abs > 0 else None
    o.tr_rel = a.tr_rel
    o.fit_gap = bool(a.fit_gap)
    o.global_guard = bool(a.global_guard)
    o.guard_tns_ps = a.guard_tns_ps
    o.guard_wns_ps = a.guard_wns_ps
    sizer = SLPSizer(design, timing, libcells, osp.join(out, "work"), o)
    if a.iccad:
        # "leakage" columns hold total power (uW) in this setting
        sizer.total_leak_uw = lambda touch_only=False: sizer.power_total_nw() / 1000.0
        m0["power_uw"] = sizer.total_leak_uw()
        mu_eq = abs(m0["tns"] * 1000.0) / (m0["power_uw"] * 1000.0)       # ps per nW at equal %-weight
        log("ICCAD baseline total power %.3f uW; equal-%% exchange rate %.3e ps/nW", m0["power_uw"], mu_eq)

    rows = []
    leak_comb0 = sizer.total_leak_uw(touch_only=True)
    rows.append(dict(stage="base", it=0, tns=m0["tns"], wns=m0["wns"], leak=m0["leakage"],
                     comb_leak=leak_comb0, accepted=0, proposed=0, seconds=round(time.time() - t0, 1)))

    for stage in [s.strip().upper() for s in a.flow.split(",") if s.strip()]:
        o.round_threshold = a.round_threshold
        o.round_fast = a.round_threshold
        o.solver = (a.solver_p or a.solver) if stage == "P" else (a.solver_t or a.solver)
        o.slack_only = bool(a.slack_only) and stage == "P"     # ablation applies to the power stage only
        if stage == "P":
            o.mu = a.mu_p
            o.vt_up, o.vt_down = True, bool(a.p_both)
            o.size_up, o.size_down = bool(a.p_both), True
        elif stage in ("T", "G"):
            o.mu = a.mu if not (a.iccad and a.mu_rel is not None) else a.mu_rel * mu_eq
            o.round_threshold = a.t_round_slow
            o.round_fast = a.t_round_fast
            o.vt_up, o.vt_down = not os.environ.get("SLP_T_NO_VTUP"), True     # Vt-up cannot reduce TNS (mu = 0)
            o.size_up, o.size_down = True, True
        else:
            continue
        K = a.topk
        sizer.tabu = set()
        legal_guard = bool(os.environ.get("SLP_LEGAL_GUARD")) and a.iccad and stage == "P"
        for it in range(1, a.max_iters + 1):
            ts = time.time()
            if legal_guard:      # state before the iteration (masters + placement) for a post-legalization rollback
                snap = {i.getName(): (i.getMaster().getName(), i.getLocation(), i.getOrient())
                        for i in design.getBlock().getInsts()}
                tns_start = sizer.exact_state()["tns"]
            if stage == "P":
                r = sizer.p_iteration()
            elif stage == "T":
                r = sizer.t_iteration()
            else:
                r = sizer.g_iteration(K)
                acc, prop = r.get("accepted", 0), max(r.get("proposed", 0), 1)
                K = int(K * 1.5) if acc >= 0.9 * prop else max(20, K // 2) if acc < 0.7 * prop else K
            if a.iccad and a.size and a.legalize and r.get("accepted"):
                # keep the placement legal inside the loop: the next snapshot sees the legalized netlist
                tl = time.time()
                if os.environ.get("SLP_LEGAL_OLD"):
                    icc.legalize(design)
                    sizer.dirty = True
                else:
                    inc_ = sizer.can_incr_legal()
                    moved_ = icc.legalize(design, incr=inc_) if sizer.needs_legalize() else None
                    if moved_ is not None:                     # no second full estimate; no-op if nothing moved
                        sizer.legal_done(moved_, icc.LAST_MOVED if inc_ else None)
                    log("  legal path: %s", {None: "skipped (no footprint change)", False: "legal, nothing moved",
                                             True: "moved cells"}[moved_])
                    if not moved_ and os.environ.get("SLP_INCR_CHECK"):
                        # debug: incremental state vs a full re-estimate at this point
                        epa = sizer.endpoint_slacks()
                        pa = design.evalTclString("lindex [sta::design_power [sta::cmd_corner]] 3")
                        sizer.dirty = True
                        epb = sizer.endpoint_slacks()
                        pb = design.evalTclString("lindex [sta::design_power [sta::cmd_corner]] 3")
                        dif = [(k, epa[k], epb[k]) for k in epa if epa[k] != epb.get(k)]
                        mx = max((abs((a_ or 0) - (b_ or 0)) for _, a_, b_ in dif), default=0.0)
                        log("  INCRCHECK: %d of %d endpoint slacks differ (max %.6g ps), power %s vs %s; e.g. %s",
                            len(dif), len(epa), mx, pa, pb, dif[:3])
                stl = sizer.exact_state()
                r["legal_tns"], r["legal_wns"] = stl["tns"], stl["wns"]
                r["legal_s"] = round(time.time() - tl, 1)
                if r.get("tns") is not None:
                    log("  legalized: TNS %.4f -> %.4f ns", r["tns"], stl["tns"])
                r["tns"], r["wns"] = stl["tns"], stl["wns"]
                if legal_guard and stl["tns"] < tns_start - 1e-6:
                    # P must not degrade TNS; legalization did -> restore the pre-iteration masters + placement, stop P
                    n_rb = 0
                    for i in design.getBlock().getInsts():
                        m0, loc0, or0 = snap.get(i.getName(), (None, None, None))
                        if m0 is None:
                            continue
                        if i.getMaster().getName() != m0:
                            i.swapMaster(sizer.db.findMaster(m0))
                            n_rb += 1
                        if i.getLocation() != loc0 or i.getOrient() != or0:
                            i.setOrient(or0)
                            i.setLocation(*loc0)
                    sizer.dirty = True
                    stb = sizer.exact_state()
                    log("  legalization degraded TNS (%.4f < start %.4f ns): rolled back %d swaps -> TNS %.4f ns; P stage ends",
                        stl["tns"], tns_start, n_rb, stb["tns"])
                    r["tns"], r["wns"] = stb["tns"], stb["wns"]
                    r["rolled_back"] = n_rb
                    r["accepted"] = 0
            if not r.get("accepted") and rows and rows[-1].get("stage") not in ("base", None) \
                    and not os.environ.get("SLP_LEGAL_OLD"):
                leak, comb = rows[-1]["leak"], rows[-1]["comb_leak"]   # netlist unchanged since that row
            else:
                leak = sizer.total_leak_uw()
                comb = sizer.total_leak_uw(touch_only=True)
            row = dict(stage=stage, it=it, tns=r.get("tns"), wns=r.get("wns"), leak=leak, comb_leak=comb,
                       accepted=r.get("accepted"), proposed=r.get("proposed"),
                       iter_s=round(time.time() - ts, 1), seconds=round(time.time() - t0, 1))
            row.update({k: v for k, v in r.items() if k not in row})
            rows.append(row)
            log("%s it %d: %s", stage, it, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
            prev = rows[-2]
            if not r.get("accepted"):
                break
            stop_frac = float(os.environ.get("SLP_STOP_FRAC", "0"))     # opt-in: diminishing-returns stop
            if it == 1:
                first_acc = r.get("accepted", 0)
            elif stop_frac > 0 and r.get("accepted", 0) < stop_frac * max(first_acc, 1):
                log("  %s stage stops: %d accepted < %.0f%% of the first iteration's %d", stage, r.get("accepted", 0),
                    100 * stop_frac, first_acc)
                break
            if stage == "P" and abs(r.get("dleak_nw", 0.0)) < a.min_gain * max(comb, 1e-9) * 1000.0:
                break
            if stage in ("T", "G") and r.get("tns") is not None and prev.get("tns") is not None:
                gain = abs(r["tns"] - prev["tns"]) / max(abs(prev["tns"]), 1e-9)
                if gain < a.min_gain and abs(r.get("dleak_nw", 0)) < a.min_gain * comb * 1000.0:
                    break

    if a.iccad:
        blk = design.getBlock()
        changes = [(i.getName(), i.getMaster().getName()) for i in blk.getInsts()
                   if i.getMaster().getName() != orig_master[i.getName()]]
        n_fp = sum(1 for n, m in changes if not sizer.eq.same_footprint(m, orig_master[n]))
        if n_fp and a.legalize:
            log("legalizing %d footprint changes", n_fp)
            if os.environ.get("SLP_LEGAL_OLD"):
                icc.legalize(design)
                sizer.dirty = True
            elif sizer.needs_legalize():
                inc_ = sizer.can_incr_legal()
                sizer.legal_done(icc.legalize(design, incr=inc_), icc.LAST_MOVED if inc_ else None)
        pos1, _, _ = icc.placement_of(blk)
        m1 = measure(design, timing, detail=True)
        m1["power_uw"] = sizer.total_leak_uw()
        m1["comb_leakage"] = m1["power_uw"]
        m1["n_changes"] = len(changes)
        m1["n_footprint_changes"] = n_fp
        m1["avg_disp_sites"] = icc.avg_displacement(pos0, pos1, site_w, site_h)
        sol_def = icc.write_outputs(design, out, a.design, changes)
        if a.pre_changelist:
            cl = osp.join(out, a.design + ".sol.changelist")
            body = open(cl).read()
            open(cl, "w").write(open(a.pre_changelist).read() + body)
        final_v = sol_def
    else:
        m1 = measure(design, timing, detail=True)
        m1["comb_leakage"] = sizer.total_leak_uw(touch_only=True)
        final_v = osp.join(out, "final.v")
        design.evalTclString("write_verilog %s" % final_v)
    keys = sorted({k for r in rows for k in r})
    with open(osp.join(out, "log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summ = dict(design=a.design, tag=tag, args=vars(a), baseline=m0, baseline_comb_leak=leak_comb0,
                in_tool_final=m1, runtime_s=time.time() - t0)
    write_json(osp.join(out, "summary.json"), summ)
    log("in-tool final: %s", {k: round(v, 4) if isinstance(v, float) else v for k, v in m1.items()})
    if a.iccad and not a.no_eval:
        ev = icc.official_eval(a.design, final_v, osp.join(out, "eval.log"))
        # baseline of the original input is constant -> stored in baselines.json instead of a second evaluation:
        # ev0 = icc.official_eval(a.design, osp.join(icc.IC_TC, a.design, a.design + ".def"), osp.join(out, "eval0.log"))
        ev0 = icc.baseline(a.design)
        ev.update(changes=len(changes), footprint_changes=n_fp, avg_disp_sites=m1["avg_disp_sites"],
                  runtime_s=time.time() - t0, baseline=ev0)
        write_json(osp.join(out, "eval.json"), ev)
        try:
            log("OFFICIAL EVAL: TNS %.3f -> %.3f ps (%+.2f%%), WNS %.3f -> %.3f ps, power %.6f -> %.6f W (%+.2f%%), "
                "%d changes, disp %.3f sites", ev0["tns_ps"], ev["tns_ps"],
                100 * (abs(ev["tns_ps"]) - abs(ev0["tns_ps"])) / abs(ev0["tns_ps"]), ev0["wns_ps"], ev["wns_ps"],
                ev0["power_w"], ev["power_w"], 100 * (ev["power_w"] - ev0["power_w"]) / ev0["power_w"],
                len(changes), m1["avg_disp_sites"])
        except Exception as e:
            log("evaluation parse failed: %s", e)
    elif not a.no_eval:
        cmd = [OPENROAD, "-python", "-q", osp.join(osp.dirname(__file__), "evaluate.py"),
               "--design", a.design, "--verilog", final_v, "--out", osp.join(out, "eval.json")]
        subprocess.run(cmd, stdout=open(osp.join(out, "eval.log"), "w"), stderr=subprocess.STDOUT)
        try:
            ev = json.load(open(osp.join(out, "eval.json")))
            log("EVALUATED: tns %.4f wns %.4f leak %.4f comb %.4f slew %.4f cap %.4f viol_ep %s",
                ev["tns"], ev["wns"], ev["leakage"], ev["comb_leakage"], ev["slew"], ev["cap"],
                ev["n_viol_endpoints"])
        except Exception as e:
            log("evaluation failed: %s", e)
    log("total %.1fs", time.time() - t0)
    os._exit(0)


if __name__ == "__main__":
    main()
