# Independent checker for an ICCAD'25 Problem C solution (does not use the optimizer's code).
#   openroad -python -q iccad_verify.py apply <design> <changelist> <out.json>   (original DEF + ECOs)
#   openroad -python -q iccad_verify.py sol   <design> <sol.def>    <out.json>   (submitted DEF)
# Then `python3 iccad_verify.py compare <design> <sol_dir>` compares both, runs the organizers'
# eval_def.tcl verbatim (paths substituted) on the original and the submitted DEF, and reports.
import json
import os
import os.path as osp
import re
import subprocess
import sys

HERE = osp.dirname(osp.abspath(__file__))
sys.path.insert(0, HERE)
import paths
IC = paths.DATA
TC = osp.join(IC, "ICCAD25_testcases")
OPENROAD = paths.OPENROAD


def load(design, def_file):
    from openroad import Tech, Design
    import glob
    tech = Tech()
    for lib in glob.glob(osp.join(IC, "ASAP7", "LIB", "*nldm*.lib")):
        tech.readLiberty(lib)
    tech.readLef(osp.join(IC, "ASAP7", "techlef", "asap7_tech_1x_201209.lef"))
    for lef in glob.glob(osp.join(IC, "ASAP7", "LEF", "*.lef")):
        tech.readLef(lef)
    des = Design(tech)
    des.evalTclString("read_def %s" % def_file)
    des.evalTclString("read_sdc %s" % osp.join(TC, design, design + ".sdc"))
    return tech, des


def signature(des):
    blk = des.getBlock()
    sig = {}
    for i in blk.getInsts():
        pins = {}
        for it in i.getITerms():
            n = it.getNet()
            if n is not None and n.getSigType() not in ("POWER", "GROUND"):
                pins[it.getMTerm().getName()] = n.getName()
        sig[i.getName()] = dict(master=i.getMaster().getName(), pins=pins, loc=list(i.getLocation()),
                                status=i.getPlacementStatus(), w=i.getMaster().getWidth())
    io = {}
    for b in blk.getBTerms():
        bb = [list(p.getBBox().ll()) + list(p.getBBox().ur()) for p in b.getBPins()]
        io[b.getName()] = dict(net=b.getNet().getName() if b.getNet() else None, shapes=bb)
    row = blk.getRows()[0].getSite()
    return dict(insts=sig, io=io, site_w=row.getWidth(), site_h=row.getHeight())


def func_sig(timing, master):
    return {m.getName() for m in timing.equivCells(master)} | {master.getName()}


def apply_mode(design, changelist, out):
    import odb
    from openroad import Timing
    tech, des = load(design, osp.join(TC, design, design + ".def"))
    timing = Timing(des)
    timing.makeEquivCells()
    blk = des.getBlock()
    db = des.getTech().getDB()
    errors, n_size, n_buf = [], 0, 0
    unesc = lambda s: s
    for ln, line in enumerate(open(changelist), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("size_cell"):
            _, cell, lc = line.split()
            inst = blk.findInst(cell)
            m = db.findMaster(lc)
            if inst is None or m is None:
                errors.append("line %d: unknown cell/libcell %s %s" % (ln, cell, lc))
                continue
            if lc not in func_sig(timing, inst.getMaster()):
                errors.append("line %d: %s -> %s not function-equivalent" % (ln, inst.getMaster().getName(), lc))
                continue
            inst.swapMaster(m)
            n_size += 1
        elif line.startswith("insert_buffer"):
            mm = re.match(r"insert_buffer\s+\{([^}]*)\}\s+(\S+)\s+(\S+)\s+(\S+)$", line)
            if not mm:
                errors.append("line %d: cannot parse" % ln)
                continue
            loads, lc, bname, nname = mm.group(1).split(), mm.group(2), mm.group(3), mm.group(4)
            m = db.findMaster(lc)
            if m is None or "BUF" not in lc:
                errors.append("line %d: %s is not a library buffer" % (ln, lc))
                continue
            its = []
            for p in loads:
                cn, pn = p.rsplit("/", 1)
                inst = blk.findInst(cn)
                it = inst.findITerm(pn) if inst else None
                if it is None:
                    errors.append("line %d: unknown load pin %s" % (ln, p))
                    break
                its.append(it)
            else:
                nets = {it.getNet().getName() for it in its}
                if len(nets) != 1:
                    errors.append("line %d: loads on different nets %s" % (ln, sorted(nets)[:3]))
                    continue
                old = its[0].getNet()
                newn = odb.dbNet_create(blk, nname)
                b = odb.dbInst_create(blk, m, bname)
                for it in b.getITerms():
                    if it.isInputSignal():
                        it.connect(old)
                    elif it.isOutputSignal():
                        it.connect(newn)
                for it in its:
                    it.disconnect()
                    it.connect(newn)
                n_buf += 1
        else:
            errors.append("line %d: unknown command" % ln)
    s = signature(des)
    s.update(errors=errors, n_size=n_size, n_buf=n_buf)
    json.dump(s, open(out, "w"))
    sys.stdout.flush()
    os._exit(0)


def sol_mode(design, sol_def, out):
    tech, des = load(design, sol_def)
    s = signature(des)
    s["check_placement_ok"] = des.evalTclString("catch {check_placement} _e").strip() == "0"
    json.dump(s, open(out, "w"))
    sys.stdout.flush()
    os._exit(0)


def official(design, def_file, log):
    """Organizers' eval_def.tcl text, only the hard-coded aes_cipher_top paths replaced."""
    src = open(osp.join(IC, "openRoad_eval_script", "eval_def.tcl")).read()
    src = src.replace("../aes_cipher_top/aes_cipher_top.def", def_file)
    src = src.replace("../aes_cipher_top/aes_cipher_top.sdc", osp.join(TC, design, design + ".sdc"))
    src = src.replace("../ASAP7", osp.join(IC, "ASAP7"))
    tcl = log + ".tcl"
    open(tcl, "w").write(src)
    with open(log, "w") as fh:
        subprocess.run([OPENROAD, "-exit", tcl], stdout=fh, stderr=subprocess.STDOUT, cwd=osp.dirname(log),
                       env=dict(os.environ, LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libgomp.so.1"))
    t = open(log).read()
    tns = float(re.search(r"^tns\s+(?:max\s+)?(\S+)", t, re.M).group(1))
    wns = float(re.search(r"^wns\s+(?:max\s+)?(\S+)", t, re.M).group(1))
    pw = float(re.search(r"^Total\s+\S+\s+\S+\s+\S+\s+(\S+)", t, re.M).group(1))
    return dict(tns=tns, wns=wns, power=pw)


def run_or(args):
    cmd = ["bash", osp.join(HERE, "run_or.sh"), "iccad_verify.py"] + args
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def compare(design, sol_dir):
    cl = osp.join(sol_dir, design + ".sol.changelist")
    sd = osp.join(sol_dir, design + ".sol.def")
    ja, js = osp.join(sol_dir, "verify_apply.json"), osp.join(sol_dir, "verify_sol.json")
    run_or(["apply", design, cl, ja])
    run_or(["sol", design, sd, js])
    A, S = json.load(open(ja)), json.load(open(js))
    O = None
    rep = dict(design=design, sol=sol_dir, eco_errors=A["errors"][:10], n_eco_errors=len(A["errors"]),
               n_size_cell=A["n_size"], n_insert_buffer=A["n_buf"], check_placement_ok=S["check_placement_ok"])
    # netlist: ECO-applied original vs submitted DEF
    ia, isl = A["insts"], S["insts"]
    rep["missing_in_sol"] = sorted(set(ia) - set(isl))[:5]
    rep["extra_in_sol"] = sorted(set(isl) - set(ia))[:5]
    mm = [k for k in ia if k in isl and (ia[k]["master"] != isl[k]["master"] or ia[k]["pins"] != isl[k]["pins"])]
    rep["n_netlist_mismatch"] = len(mm) + len(rep["missing_in_sol"]) + len(rep["extra_in_sol"])
    rep["netlist_mismatch_examples"] = [(k, ia[k]["master"], isl[k]["master"]) for k in mm[:3]]
    # IO ports and fixed cells (original = ECO-applied original, positions untouched by ECOs)
    rep["io_changed"] = [k for k in A["io"] if A["io"][k] != S["io"].get(k)][:5]
    rep["fixed_moved"] = [k for k, v in ia.items() if v["status"] in ("FIRM", "LOCKED") and isl.get(k, {}).get("loc") != v["loc"]][:5]
    # displacement of original cells, site units
    sw, sh = A["site_w"], A["site_h"]
    orig = [k for k in ia if not k.startswith("clkbuf")]
    disp = [abs(isl[k]["loc"][0] - ia[k]["loc"][0]) / sw + abs(isl[k]["loc"][1] - ia[k]["loc"][1]) / sh for k in orig if k in isl]
    rep["avg_disp_sites"] = sum(disp) / max(len(disp), 1)
    rep["n_moved"] = sum(1 for x in disp if x > 0)
    # official metrics
    e0 = official(design, osp.join(TC, design, design + ".def"), osp.join(sol_dir, "verify_eval0.log"))
    e1 = official(design, sd, osp.join(sol_dir, "verify_eval.log"))
    rep["initial"], rep["final"] = e0, e1
    rep["dTNS_pct"] = 100.0 * (abs(e1["tns"]) - abs(e0["tns"])) / abs(e0["tns"])
    rep["dPower_pct"] = 100.0 * (e1["power"] - e0["power"]) / e0["power"]
    rep["VALID"] = (rep["n_eco_errors"] == 0 and rep["n_netlist_mismatch"] == 0 and rep["check_placement_ok"]
                    and not rep["io_changed"] and not rep["fixed_moved"])
    json.dump(rep, open(osp.join(sol_dir, "verify_report.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "apply":
        apply_mode(*sys.argv[2:5])
    elif mode == "sol":
        sol_mode(*sys.argv[2:5])
    else:
        compare(sys.argv[2], sys.argv[3])
