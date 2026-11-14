# Research utilities shared by the sizing/VT experiments (run with `openroad -python`).
#
# Everything here mirrors the official evaluator (src/evaluation/OpenROAD_flow.py):
#   read netlist + floorplan DEF + SDC + setRC  ->  global_placement (fresh)  ->  detailed placement
#   ->  global routing  ->  estimate_parasitics -global_routing  ->  OpenSTA metrics.
# Leakage is taken from OpenSTA (timing.staticPower), i.e. from Liberty, never from the CircuitOps
# IR table (its libcell_leakage column is zero for 376/808 ASAP7 cells -- see tryout.md, F1).

import os
import re
import sys
import json
import time
import glob
import os.path as osp
from pathlib import Path

import odb
import openroad as ord
from openroad import Tech, Design, Timing

REPO = osp.abspath(osp.join(osp.dirname(__file__), ".."))
PLATFORM = osp.join(REPO, "platform", "ASAP7")
DESIGNS = osp.join(REPO, "designs")

VT_RANK = {"SL": 0, "L": 1, "R": 2, "SRAM": 3}       # fast/leaky -> slow/low-leak
VT_NAMES = ["SL", "L", "R", "SRAM"]


def log(msg, *a):
    sys.stdout.write("[rs %s] " % time.strftime("%H:%M:%S") + (msg % a if a else msg) + "\n")
    sys.stdout.flush()


# ----------------------------------------------------------------------------------------------
# Design loading / evaluator-identical placement and routing
# ----------------------------------------------------------------------------------------------
def design_files(design_name, verilog=None):
    d = osp.join(DESIGNS, design_name, "EDA_files")
    return dict(
        verilog=verilog or osp.join(d, "%s.v" % design_name),
        def_file=osp.join(d, "%s_fp.def.gz" % design_name),
        sdc=osp.join(d, "%s.sdc" % design_name),
    )


def config_gnc(design):
    block = design.getBlock()
    for net in block.getNets():
        if net.getSigType() in ("POWER", "GROUND"):
            net.setSpecial()
    vdd = block.findNet("VDD")
    vss = block.findNet("VSS")
    if vdd is None:
        vdd = odb.dbNet_create(block, "VDD")
        vdd.setSpecial()
        vdd.setSigType("POWER")
        odb.dbBTerm_create(vdd, "VDD")
    if vss is None:
        vss = odb.dbNet_create(block, "VSS")
        vss.setSpecial()
        vss.setSigType("GROUND")
        odb.dbBTerm_create(vss, "VSS")
    for pat, net in (("^VDD$", vdd), ("^VDDPE$", vdd), ("^VDDCE$", vdd), ("^VSS$", vss), ("^VSSE$", vss)):
        block.addGlobalConnect(region=None, instPattern=".*", pinPattern=pat, net=net, do_connect=True)
    block.globalConnect()


def load_design(design_name, verilog=None):
    """Load netlist + floorplan exactly like the evaluator (cells unplaced)."""
    f = design_files(design_name, verilog)
    tech = Tech()
    for lib in sorted(glob.glob(osp.join(PLATFORM, "lib", "*.lib"))):
        tech.readLiberty(lib)
    for lef in sorted(glob.glob(osp.join(PLATFORM, "lef", "*tech*.lef"))):
        tech.readLef(lef)
    for lef in sorted(glob.glob(osp.join(PLATFORM, "lef", "*.lef"))):
        tech.readLef(lef)
    design = Design(tech)
    design.readVerilog(f["verilog"])
    design.link(design_name)
    config_gnc(design)
    design.evalTclString("read_def -floorplan_initialize " + f["def_file"])
    design.evalTclString("read_sdc %s" % f["sdc"])
    design.evalTclString("source %s" % osp.join(PLATFORM, "setRC.tcl"))
    return tech, design


def place_and_route(design):
    """Evaluator-identical: fresh global placement, legalization, global route, GR parasitics."""
    config_gnc(design)
    design.evalTclString("global_placement -routability_driven -init_density_penalty 0.05 "
                         "-initial_place_max_iter 10")
    block = design.getBlock()
    site = block.getRows()[0].getSite()
    max_dx = int((block.getBBox().xMax() - block.getBBox().xMin()) / site.getWidth())
    max_dy = int((block.getBBox().yMax() - block.getBBox().yMin()) / site.getHeight())
    design.getOpendp().detailedPlacement(max_dx, max_dy, "")
    tech = design.getTech().getDB().getTech()
    lo = tech.findLayer("M1").getRoutingLevel()
    hi = tech.findLayer("M8").getRoutingLevel()
    grt = design.getGlobalRouter()
    grt.clear()
    grt.setAllowCongestion(True)
    grt.setMinRoutingLayer(lo)
    grt.setMaxRoutingLayer(hi)
    grt.setMinLayerForClock(lo)
    grt.setMaxLayerForClock(hi)
    grt.setAdjustment(0.5)
    grt.setVerbose(False)
    grt.globalRoute(False)
    design.evalTclString("estimate_parasitics -global_routing")


# ----------------------------------------------------------------------------------------------
# Metrics (same definitions as run_evaluation() in the official flow)
# ----------------------------------------------------------------------------------------------
def scored_pin(it):
    net = it.getNet()
    if net is None or net.getSigType() in ("POWER", "GROUND", "CLOCK"):
        return False
    if it.getInst().getMaster().isBlock():
        return False                  # macros (e.g. ariane SRAMs): no Liberty model loaded, no limits to query
    n = it.getName()
    return not (n.endswith("/SETN") or n.endswith("/RESETN"))


def tns_wns(design):
    """(TNS, WNS) in ns, via OpenSTA (same numbers as report_tns / report_wns)."""
    tns = float(design.evalTclString("sta::total_negative_slack_cmd max")) * 1e9
    wns = float(design.evalTclString("sta::worst_slack_cmd max")) * 1e9
    return tns, min(wns, 0.0)


def measure(design, timing=None, detail=False):
    """Contest metrics: leakage (uW), tns/wns (ns), slew (ns, summed excess), cap (fF), overflow."""
    timing = timing or Timing(design)
    corner = timing.getCorners()[0]
    tns, wns = tns_wns(design)
    if os.environ.get("SLP_LIGHT_MEASURE"):     # ICCAD scoring uses TNS/WNS/power only: skip the logging-only scans
        return dict(leakage=0.0, tns=tns, wns=wns, slew=0.0, cap=0.0, overflow=0, n_slew=0, n_cap=0)
    slew = cap = 0.0
    n_slew = n_cap = 0
    for it in design.getBlock().getITerms():
        if not scored_pin(it):
            continue
        mt = it.getMTerm()
        lim = timing.getMaxSlewLimit(mt)
        s = timing.getPinSlew(it)
        if lim < s:
            slew += (s - lim) * 1e9
            n_slew += 1
        if it.isOutputSignal():
            clim = timing.getMaxCapLimit(mt)
            c = timing.getNetCap(it.getNet(), corner, timing.Max)
            if clim < c:
                cap += (c - clim) * 1e15
                n_cap += 1
    leak = sum(timing.staticPower(i, corner) for i in design.getBlock().getInsts()) * 1e6
    ovf = design.getGlobalRouter().getOverflow()
    m = dict(leakage=leak, tns=tns, wns=wns, slew=slew, cap=cap, overflow=ovf,
             n_slew=n_slew, n_cap=n_cap)
    if detail:
        m.update(endpoint_stats(design, timing))
    return m


def pin_slack(timing, it):
    return min(timing.getPinSlack(it, timing.Rise, timing.Max),
               timing.getPinSlack(it, timing.Fall, timing.Max))


def endpoint_stats(design, timing):
    """Number of timing endpoints and of violating endpoints (ITerm endpoints + output ports)."""
    sl = []
    for it in design.getBlock().getITerms():
        if it.getNet() is None or it.getNet().getSigType() in ("POWER", "GROUND"):
            continue
        if timing.isEndpoint(it):
            sl.append(pin_slack(timing, it))
    for bt in design.getBlock().getBTerms():
        if bt.getNet() is None or bt.getNet().getSigType() in ("POWER", "GROUND"):
            continue
        if timing.isEndpoint(bt):
            sl.append(min(timing.getPinSlack(bt, timing.Rise, timing.Max),
                          timing.getPinSlack(bt, timing.Fall, timing.Max)))
    sl = [s for s in sl if abs(s) < 1e20]
    return dict(n_endpoints=len(sl), n_viol_endpoints=sum(1 for s in sl if s < 0))


# ----------------------------------------------------------------------------------------------
# Library model: func-equivalence groups, VT / drive / footprint per master
# ----------------------------------------------------------------------------------------------
def split_master(name):
    """INVx1_ASAP7_75t_SL -> ('INVx1', 'SL').  Non-ASAP7 names -> (name, None)."""
    if "_ASAP7_75t_" not in name:
        return name, None
    stem, vt = name.split("_ASAP7_75t_")
    return stem, vt


def drive_of(stem):
    """Numeric drive strength from the stem suffix: x1 -> 1, xp5 -> 0.5, x6p67 -> 6.67, x12f -> 12."""
    m = re.search(r"x(p?)(\d+)(?:p(\d+))?[a-z]*$", stem)
    if not m:
        return 1.0
    if m.group(1):                       # xp5, xp33, xp67
        return float("0." + m.group(2))
    v = float(m.group(2))
    if m.group(3):
        v += float("0." + m.group(3))
    return v


class Library:
    """Equivalence classes from OpenSTA (timing.equivCells), plus VT/drive/footprint per master."""

    def __init__(self, design, timing):
        self.design = design
        self.timing = timing
        self.db = ord.get_db()
        self.equiv = {}          # master name -> sorted list of equivalent master names
        self.info = {}           # master name -> dict(stem, vt, vt_rank, drive, w, h, area)

    def masters_for(self, master):
        name = master.getName()
        if name not in self.equiv:
            eq = sorted({m.getName() for m in self.timing.equivCells(master)} | {name})
            for e in eq:
                self.equiv[e] = eq
                self._info(e)
        return self.equiv[name]

    def _info(self, name):
        if name in self.info:
            return self.info[name]
        m = self.db.findMaster(name)
        stem, vt = split_master(name)
        self.info[name] = dict(stem=stem, vt=vt, vt_rank=VT_RANK.get(vt, 9), drive=drive_of(stem),
                               w=m.getWidth(), h=m.getHeight(), area=m.getWidth() * m.getHeight())
        return self.info[name]

    def same_footprint(self, a, b):
        ia, ib = self._info(a), self._info(b)
        return ia["w"] == ib["w"] and ia["h"] == ib["h"]


def is_touchable(design, inst):
    """Combinational, non-clock, non-macro standard cell (sequentials are kept for LEC/net names)."""
    m = inst.getMaster()
    if m.isBlock() or design.isSequential(m) or design.isInClock(inst):
        return False
    if m.getName().startswith("TAPCELL") or m.isFiller():
        return False
    try:
        if inst.isDoNotTouch():
            return False
    except AttributeError:
        pass
    return True


def is_touchable_iccad(design, inst):
    """ICCAD'25 Problem C: any standard cell may change to a same-function master (sequentials too)."""
    m = inst.getMaster()
    if m.isBlock() or design.isInClock(inst):
        return False
    if m.getName().startswith("TAPCELL") or m.isFiller():
        return False
    if inst.getPlacementStatus() in ("FIRM", "LOCKED", "COVER"):
        return False
    try:
        if inst.isDoNotTouch():
            return False
    except AttributeError:
        pass
    return True


def write_json(path, obj):
    os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
