# ICCAD'25 Problem C setting (Pan et al. DAC'26 benchmarks): load / refresh / legalize / write.
#
# Official evaluation (openRoad_eval_script/eval_def.tcl): read all *nldm*.lib, tech LEF + cell LEFs,
# read_def <placed def>, read_sdc, setRC, estimate_parasitics -placement, report_tns/wns/power.
# Rules (problem statement): any cell may be resized / Vt-swapped to a same-function library cell
# (sequential cells included); placement must stay legal; power = total power.

import glob
import os
import os.path as osp

from openroad import Tech, Design

import paths
REPO = paths.ROOT
IC = paths.DATA                  # ICCAD'25 Problem C package (ASAP7/, ICCAD25_testcases/, ...)
RUNS = paths.RUNS
IC_LIB = osp.join(IC, "ASAP7", "LIB")
IC_TC = osp.join(IC, "ICCAD25_testcases")


def load_iccad(design_name, def_file=None):
    tech = Tech()
    for lib in sorted(glob.glob(osp.join(IC_LIB, "*nldm*.lib"))):
        tech.readLiberty(lib)
    tech.readLef(osp.join(IC, "ASAP7", "techlef", "asap7_tech_1x_201209.lef"))
    for lef in sorted(glob.glob(osp.join(IC, "ASAP7", "LEF", "*.lef"))):
        tech.readLef(lef)
    design = Design(tech)
    design.evalTclString("read_def %s" % (def_file or osp.join(IC_TC, design_name, design_name + ".def")))
    design.evalTclString("read_sdc %s" % osp.join(IC_TC, design_name, design_name + ".sdc"))
    design.evalTclString("source %s" % osp.join(IC, "ASAP7", "setRC.tcl"))
    design.evalTclString("estimate_parasitics -placement")
    return tech, design


REFRESH_CMD = "estimate_parasitics -placement"


LAST_MOVED = None


def legalize(design, incr=False):
    """Legalize after drive-strength changes (contest requires a legal placement).

    OpenDP re-orients cells to its own row convention even when the placement is already legal
    (des: 1120 flips, -68 ps TNS, zero moves), so: run it only if check_placement fails, and restore
    the original orientation of every cell that stayed in its row. Returns True if it ran.
    incr=True: no full estimate_parasitics; LAST_MOVED = names of the cells whose location or orientation
    differs from before, whose nets the caller re-estimates with the same per-net estimator (all other nets keep
    the same pins, so their parasitics are what a full estimate would give)."""
    global LAST_MOVED
    LAST_MOVED = None
    if design.evalTclString("catch {check_placement} _err").strip() == "0":
        return False
    block = design.getBlock()
    before = {i.getName(): (i.getLocation(), i.getOrient()) for i in block.getInsts()}
    design.evalTclString("detailed_placement")
    for i in block.getInsts():
        (x0, y0), o0 = before[i.getName()][0], before[i.getName()][1]
        if i.getLocation()[1] == y0 and i.getOrient() != o0:
            x, y = i.getLocation()
            i.setOrient(o0)
            i.setLocation(x, y)
    if incr:
        LAST_MOVED = [i.getName() for i in block.getInsts()
                      if (tuple(i.getLocation()), i.getOrient()) != (tuple(before[i.getName()][0]), before[i.getName()][1])]
    else:
        design.evalTclString("estimate_parasitics -placement")
    return True


def write_outputs(design, out_dir, design_name, changes):
    os.makedirs(out_dir, exist_ok=True)
    d = osp.join(out_dir, design_name + ".sol.def")
    design.evalTclString("write_def %s" % d)
    with open(osp.join(out_dir, design_name + ".sol.changelist"), "w") as fh:
        for inst, master in changes:
            fh.write("size_cell %s %s\n" % (inst, master))
    return d


OPENROAD = paths.OPENROAD
EVAL_TCL = osp.join(paths.TCL, "eval_official.tcl")


def official_eval(design_name, def_file, log_file):
    """Run the organizers' evaluation (eval_def.tcl equivalent) in a fresh OpenROAD process."""
    import re
    import subprocess
    env = dict(os.environ, DESIGN=design_name, DEF=def_file, ICCAD_DATA=IC)
    with open(log_file, "w") as fh:
        subprocess.run([OPENROAD, "-exit", EVAL_TCL], cwd=osp.dirname(EVAL_TCL), env=env,
                       stdout=fh, stderr=subprocess.STDOUT)
    txt = open(log_file).read()
    out = {}
    m = re.search(r"^tns\s+(?:max\s+)?(-?[\d.eE+-]+)", txt, re.M)
    if m:
        out["tns_ps"] = float(m.group(1))
    m = re.search(r"^wns\s+(?:max\s+)?(-?[\d.eE+-]+)", txt, re.M)
    if m:
        out["wns_ps"] = float(m.group(1))
    for grp in ("Sequential", "Combinational", "Total"):
        m = re.search(r"^%s\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)" % grp, txt, re.M)
        if m:
            out[grp.lower()] = dict(internal=float(m.group(1)), switching=float(m.group(2)),
                                    leakage=float(m.group(3)), total=float(m.group(4)))
    if "total" in out:
        out["power_w"] = out["total"]["total"]
    return out


BASELINES = osp.join(paths.CONFIG, "baselines.json")


def baseline(design_name):
    """Organizers' evaluation of the ORIGINAL input DEF, read from output/iccad25/baselines.json. It is constant
    (one distinct value per design over 84 earlier runs), so it is no longer re-evaluated in every run."""
    import json
    return json.load(open(BASELINES))["designs"][design_name]


def placement_of(block):
    site_w = block.getRows()[0].getSite().getWidth()
    site_h = block.getRows()[0].getSite().getHeight()
    return {i.getName(): i.getLocation() for i in block.getInsts()}, site_w, site_h


def avg_displacement(p0, p1, site_w, site_h):
    """Average Manhattan displacement per cell in site units (x in site widths, y in row heights)."""
    tot, n = 0.0, 0
    for k, (x0, y0) in p0.items():
        x1, y1 = p1.get(k, (x0, y0))
        tot += abs(x1 - x0) / site_w + abs(y1 - y0) / site_h
        n += 1
    return tot / max(n, 1)


def cts_start(design_name):
    """The common starting point of every method compared on ICCAD'25: the verified OpenROAD CTS."""
    d = osp.join(RUNS, design_name, "cts")
    return osp.join(d, design_name + ".sol.def"), osp.join(d, design_name + ".sol.changelist")


def finalize(design, timing, design_name, out_dir, start_masters, pre_changelist, t0, extra=None):
    """Legalize (only if needed), write sol.def + changelist (CTS ECOs + size_cell vs the start), and run
    the organizers' evaluation on it and on the original input. Returns the eval dict."""
    import json
    import time
    blk = design.getBlock()
    ran = legalize(design)
    changes = [(i.getName(), i.getMaster().getName()) for i in blk.getInsts()
               if i.getName() in start_masters and i.getMaster().getName() != start_masters[i.getName()]]
    sol = write_outputs(design, out_dir, design_name, changes)
    cl = osp.join(out_dir, design_name + ".sol.changelist")
    body = open(cl).read()
    open(cl, "w").write(open(pre_changelist).read() + body)
    ev = official_eval(design_name, sol, osp.join(out_dir, "eval.log"))
    # baseline of the original input is constant -> stored in baselines.json instead of a second evaluation run:
    # ev0 = official_eval(design_name, osp.join(IC_TC, design_name, design_name + ".def"), osp.join(out_dir, "eval0.log"))
    ev0 = baseline(design_name)
    ev.update(baseline=ev0, changes=len(changes), legalized=ran, runtime_s=time.time() - t0)
    if extra:
        ev.update(extra)
    json.dump(ev, open(osp.join(out_dir, "eval.json"), "w"), indent=1)
    print("OFFICIAL EVAL %s: TNS %.1f -> %.1f ps (%+.2f%%), power %.6f -> %.6f W (%+.2f%%), %d size changes, %.0fs" % (
        design_name, ev0["tns_ps"], ev["tns_ps"], 100 * (abs(ev["tns_ps"]) - abs(ev0["tns_ps"])) / abs(ev0["tns_ps"]),
        ev0["power_w"], ev["power_w"], 100 * (ev["power_w"] - ev0["power_w"]) / ev0["power_w"], len(changes),
        ev["runtime_s"]), flush=True)
    return ev
