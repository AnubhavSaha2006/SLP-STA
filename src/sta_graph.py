# Exact OpenSTA timing-graph snapshot -> numpy arrays.
#
# One Tcl proc walks every graph vertex/edge inside the interpreter and writes a text dump:
#   V <idx> <pin> <is_bidir_drv> <arr_r> <arr_f> <slk_r> <slk_f> <slew_r> <slew_f>
#   E <from> <to> <role> <sense> {<from_rf><to_rf>:<delay> ...}
# Times are in seconds (OpenSTA internal units); INF values are kept as large numbers.
# The snapshot is exact for the current netlist/placement/parasitics: arc delays, slews,
# arrivals and slacks are OpenSTA's own.

import os
import os.path as osp
import time
import numpy as np

_TCL = r"""
proc rs_dump_graph { fname } {
  set fh [open $fname w]
  set corner [sta::cmd_corner]
  set vi [sta::vertex_iterator]
  set n 0
  array unset vid
  while {[$vi has_next]} {
    set v [$vi next]
    set vid($v) $n
    incr n
  }
  $vi finish
  set vi [sta::vertex_iterator]
  while {[$vi has_next]} {
    set v [$vi next]
    set pin [$v pin]
    set name [get_full_name $pin]
    set ar [get_property $pin arrival_max_rise]
    set af [get_property $pin arrival_max_fall]
    set sr [get_property $pin slack_max_rise]
    set sf [get_property $pin slack_max_fall]
    set wr [get_property $pin slew_max_rise]
    set wf [get_property $pin slew_max_fall]
    puts $fh "V $vid($v) $name [$v is_bidirect_driver] $ar $af $sr $sf $wr $wf"
    set ei [$v out_edge_iterator]
    while {[$ei has_next]} {
      set e [$ei next]
      set to [$e to]
      set role [$e role]
      if { [$e is_disabled_loop] || [$e is_disabled_constraint] || [$e is_disabled_constant] } {
        set role "disabled"
      }
      set arcs ""
      foreach arc [$e timing_arcs] {
        set d [$e arc_delay $arc $corner max]
        append arcs " [string index [$arc from_edge_name] 0][string index [$arc to_edge_name] 0]:$d"
      }
      set cond [string map {" " ""} [$e cond]]
      puts $fh "E $vid($v) $vid($to) {$role} [$e sense] |$cond|$arcs"
    }
    $ei finish
  }
  $vi finish
  close $fh
  return $n
}
"""

_BIG = 1e20


def norm_cond(c):
    """Canonical form of a timing-arc condition (Liberty 'when' or OpenSTA FuncExpr string)."""
    if not c:
        return ""
    c = c.replace(" ", "").replace("(", "").replace(")", "").replace("&", "*").replace("~", "!")
    return c


def _num(s):
    try:
        v = float(s)
    except ValueError:
        return _BIG            # "INF" / "-INF" / ""
    return v


class TimingGraph:
    """Pins (vertices) with rise/fall arrival, slack, slew; arcs with rise/fall delays.

    Arc storage: one row per (edge, from_rf, to_rf) with rf index 0=rise, 1=fall.
    """

    def __init__(self):
        self.pin_names = []
        self.arr = None      # [N,2]
        self.slk = None      # [N,2]
        self.slew = None     # [N,2]
        self.bidir = None
        self.e_from = self.e_to = None          # per edge
        self.e_role = []
        self.e_sense = []
        self.a_edge = self.a_frf = self.a_trf = self.a_delay = None   # per arc


try:                                   # C++ port of rs_dump_graph (rsgraph.cpp): same parsed graph, 3-4x faster
    import _rsgraph
except ImportError:
    _rsgraph = None


def dump(design, path):
    t = time.time()
    if _rsgraph is not None and not os.environ.get("SLP_GRAPH_TCL"):
        n = _rsgraph.dump(path)
        return n, time.time() - t
    design.evalTclString(_TCL)
    t = time.time()
    n = int(design.evalTclString("rs_dump_graph {%s}" % path))
    return n, time.time() - t


def load(path):
    g = TimingGraph()
    names, arr, slk, slew, bid = [], [], [], [], []
    e_from, e_to, e_role, e_sense, e_cond = [], [], [], [], []
    a_edge, a_frf, a_trf, a_d = [], [], [], []
    rf = {"r": 0, "f": 1, "^": 0, "v": 1}
    with open(path) as fh:
        for line in fh:
            if line[0] == "V":
                p = line.split()
                names.append(p[2])
                bid.append(p[3] == "1")
                arr.append((_num(p[4]), _num(p[5])))
                slk.append((_num(p[6]), _num(p[7])))
                slew.append((_num(p[8]), _num(p[9])))
            elif line[0] == "E":
                # E from to {role words} sense arcs...
                head, rest = line[2:].split("{", 1)
                role, tail = rest.split("}", 1)
                fr, to = head.split()
                sense, tail = tail.split("|", 1)
                cond, tail = tail.split("|", 1)
                sense = sense.strip()
                tparts = [""] + tail.split()
                ei = len(e_from)
                e_from.append(int(fr))
                e_to.append(int(to))
                e_role.append(role)
                e_sense.append(sense)
                e_cond.append(norm_cond(cond))
                for tok in tparts[1:]:
                    k, d = tok.split(":")
                    a_edge.append(ei)
                    a_frf.append(rf[k[0]])
                    a_trf.append(rf[k[1]])
                    a_d.append(_num(d))
    g.pin_names = names
    g.bidir = np.array(bid)
    g.arr = np.array(arr)
    g.slk = np.array(slk)
    g.slew = np.array(slew)
    g.e_from = np.array(e_from, dtype=np.int64)
    g.e_to = np.array(e_to, dtype=np.int64)
    g.e_role = e_role
    g.e_sense = e_sense
    g.e_cond = e_cond
    g.a_edge = np.array(a_edge, dtype=np.int64)
    g.a_frf = np.array(a_frf, dtype=np.int64)
    g.a_trf = np.array(a_trf, dtype=np.int64)
    g.a_delay = np.array(a_d)
    return g


_COND_CACHE = {}


def graph_direct():
    """The graph load(dump()) would return, built in C++ without the text file (None if not available)."""
    if _rsgraph is None or not hasattr(_rsgraph, "graph") or os.environ.get("SLP_GRAPH_TCL"):
        return None
    fast = hasattr(_rsgraph, "graph2") and not os.environ.get("SLP_GRAPH_OLD")
    r = _rsgraph.graph2() if fast else _rsgraph.graph()     # graph2: cached structure + direct reads (same values)
    g = TimingGraph()
    g.pin_names = r["names"]
    V = len(g.pin_names)
    g.bidir = np.frombuffer(r["bidir"], dtype=np.uint8).astype(bool)
    g.arr = np.frombuffer(r["arr"], dtype=np.float64).reshape(V, 2).copy()
    g.slk = np.frombuffer(r["slk"], dtype=np.float64).reshape(V, 2).copy()
    g.slew = np.frombuffer(r["slew"], dtype=np.float64).reshape(V, 2).copy()
    g.e_from = np.frombuffer(r["e_from"], dtype=np.int64).copy()
    g.e_to = np.frombuffer(r["e_to"], dtype=np.int64).copy()
    g.e_role = r["roles"]
    g.e_sense = r["senses"]
    sid = r.get("structure_id")
    if sid is not None and _COND_CACHE.get("sid") == sid:      # same structure strings: same normalised list
        g.e_cond = list(_COND_CACHE["e_cond"])
    else:
        memo = {}
        g.e_cond = [memo[c] if c in memo else memo.setdefault(c, norm_cond(c)) for c in r["conds"]]   # pure function
        if sid is not None:
            _COND_CACHE.update(sid=sid, e_cond=list(g.e_cond))
    g.a_edge = np.frombuffer(r["a_edge"], dtype=np.int64).copy()
    g.a_frf = np.frombuffer(r["a_frf"], dtype=np.int64).copy()
    g.a_trf = np.frombuffer(r["a_trf"], dtype=np.int64).copy()
    g.a_delay = np.frombuffer(r["a_delay"], dtype=np.float64).copy()
    return g
