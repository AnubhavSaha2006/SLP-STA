# Minimal NLDM Liberty reader for ASAP7 (delay/slew tables, pin caps, leakage, limits).
#
# Only the groups needed for sizing are kept: cell area, unconditional leakage, pin direction and
# capacitance, max_capacitance / max_transition, and timing() groups with cell_rise, cell_fall,
# rise_transition, fall_transition (index_1 = input slew [ps], index_2 = load [fF]).
# Result is cached as a pickle next to the research outputs.

import glob
import os
import os.path as osp
import pickle
import bisect
import re

import numpy as np

_TABLES = ("cell_rise", "cell_fall", "rise_transition", "fall_transition", "rise_constraint", "fall_constraint")
_PTABLES = ("rise_power", "fall_power")
_NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


class Arc:
    __slots__ = ("related", "to", "sense", "ttype", "tables", "when")

    def __init__(self, related, to, sense, ttype):
        self.related, self.to, self.sense, self.ttype = related, to, sense, ttype
        self.when = ""
        self.tables = {}          # name -> (idx1 [S], idx2 [C], values [S x C])


class IPower:
    """One internal_power() group of a pin (energy tables: index_1 = input slew, index_2 = load)."""
    __slots__ = ("related", "pg", "when", "tables")

    def __init__(self):
        self.related, self.pg, self.when = None, None, None
        self.tables = {}          # rise_power / fall_power -> (idx1, idx2, values)


class Cell:
    __slots__ = ("name", "area", "leak", "pins", "arcs", "ipower")

    def __init__(self, name):
        self.name = name
        self.area = 0.0
        self.leak = 0.0           # unconditional VDD leakage, pW
        self.pins = {}            # pin -> dict(dir, cap, max_cap, max_tran, func)
        self.arcs = []
        self.ipower = {}          # pin -> [IPower]


def _parse_file(path, cells):
    stack = []                    # group names
    cell = pin = arc = None
    tab_name = None
    tab = {}
    collecting = None             # 'values' while inside a multi-line values(...)
    buf = []
    leak_block = None
    ipw = None
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if collecting:
                buf.append(line)
                if ");" in line:
                    nums = [float(x) for x in _NUM.findall(" ".join(buf).replace("values", ""))]
                    tab["values"] = nums
                    collecting = None
                continue
            if not line or line.startswith("/*") or line.startswith("*"):
                continue
            if line.endswith("{"):
                head = line[:-1].strip()
                name = head.split("(")[0].strip()
                arg = head[head.find("(") + 1: head.rfind(")")].strip().strip('"') if "(" in head else ""
                stack.append(name)
                if name == "cell" and len(stack) == 2:
                    cell = Cell(arg)
                    cells[arg] = cell
                elif name == "pin" and cell is not None and len(stack) == 3:
                    pin = arg
                    cell.pins[pin] = dict(dir=None, cap=0.0, max_cap=None, max_tran=None)
                elif name == "timing" and pin is not None and len(stack) == 4:
                    arc = Arc(None, pin, None, None)
                elif name in _TABLES and arc is not None and len(stack) == 5:
                    tab_name = name
                    tab = {}
                elif name == "internal_power" and pin is not None and len(stack) == 4:
                    ipw = IPower()
                elif name in _PTABLES and ipw is not None and len(stack) == 5:
                    tab_name = name
                    tab = {}
                elif name == "leakage_power" and cell is not None and len(stack) == 3:
                    leak_block = {}
                continue
            if line.startswith("}"):
                name = stack.pop() if stack else None
                if name == "cell" and len(stack) == 1:
                    cell = None
                elif name == "pin" and len(stack) == 2:
                    pin = None
                elif name == "timing" and len(stack) == 3 and arc is not None:
                    if arc.tables:
                        cell.arcs.append(arc)
                    arc = None
                elif name == "internal_power" and len(stack) == 3 and ipw is not None:
                    if ipw.tables:
                        cell.ipower.setdefault(pin, []).append(ipw)
                    ipw = None
                elif (name in _TABLES or name in _PTABLES) and len(stack) == 4 and tab_name:
                    dst = ipw.tables if name in _PTABLES else arc.tables
                    i1, i2, v = tab.get("index_1"), tab.get("index_2"), tab.get("values")
                    if i1 and i2 and v and len(v) == len(i1) * len(i2):
                        dst[tab_name] = (np.array(i1), np.array(i2),
                                         np.array(v).reshape(len(i1), len(i2)))
                    elif i1 and v and len(v) == len(i1):          # 1-D table
                        dst[tab_name] = (np.array(i1), np.array([0.0]),
                                         np.array(v).reshape(len(i1), 1))
                    elif v and len(v) == 1:                        # scalar
                        dst[tab_name] = (np.array([0.0]), np.array([0.0]), np.array(v).reshape(1, 1))
                    tab_name = None
                elif name == "leakage_power" and len(stack) == 2 and leak_block is not None:
                    if leak_block.get("pg") == "VDD" and not leak_block.get("when"):
                        cell.leak = leak_block.get("value", 0.0)
                    leak_block = None
                continue
            # attributes
            if tab_name is not None:
                if line.startswith("index_1"):
                    tab["index_1"] = [float(x) for x in _NUM.findall(line[7:])]
                elif line.startswith("index_2"):
                    tab["index_2"] = [float(x) for x in _NUM.findall(line[7:])]
                elif line.startswith("values"):
                    if ");" in line:
                        tab["values"] = [float(x) for x in _NUM.findall(line[6:])]
                    else:
                        collecting = "values"
                        buf = [line[6:]]
                continue
            if leak_block is not None:
                if line.startswith("value"):
                    leak_block["value"] = float(_NUM.findall(line)[0])
                elif line.startswith("when"):
                    leak_block["when"] = True
                elif line.startswith("related_pg_pin"):
                    leak_block["pg"] = line.split(":")[1].strip(" ;\"")
                continue
            if ipw is not None and len(stack) == 4:
                key, _, val = line.partition(":")
                key, val = key.strip(), val.strip(" ;\"")
                if key == "related_pin":
                    ipw.related = val
                elif key == "related_pg_pin":
                    ipw.pg = val
                elif key == "when":
                    ipw.when = val
                continue
            if arc is not None and len(stack) == 4:
                key, _, val = line.partition(":")
                key, val = key.strip(), val.strip(" ;\"")
                if key == "related_pin":
                    arc.related = val
                elif key == "timing_sense":
                    arc.sense = val
                elif key == "timing_type":
                    arc.ttype = val
                elif key == "when":
                    arc.when = val.replace(" ", "").replace("(", "").replace(")", "").replace("&", "*").replace("~", "!")
                continue
            if pin is not None and len(stack) == 3:
                key, _, val = line.partition(":")
                key, val = key.strip(), val.strip(" ;\"")
                p = cell.pins[pin]
                if key == "direction":
                    p["dir"] = val
                elif key == "function":
                    p["func"] = val
                elif key in ("capacitance", "rise_capacitance", "fall_capacitance"):
                    p["cap"] = max(p["cap"], float(val))
                elif key == "max_capacitance":
                    p["max_cap"] = float(val)
                elif key == "max_transition":
                    p["max_tran"] = float(val)
                continue
            if cell is not None and len(stack) == 2 and line.startswith("area"):
                cell.area = float(_NUM.findall(line)[0])


def load_library(lib_dir, cache=None):
    if cache and osp.exists(cache):
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    cells = {}
    for f in sorted(glob.glob(osp.join(lib_dir, "asap7sc7p5t_*.lib"))):
        _parse_file(f, cells)
    if cache:
        os.makedirs(osp.dirname(cache), exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(cells, fh)
    return cells


# ---------------------------------------------------------------------------------------------
# Bilinear interpolation (with linear extrapolation, as OpenSTA does) and its partial derivatives
# ---------------------------------------------------------------------------------------------
def _seg(idx, x):
    n = len(idx)
    if n == 1:
        return 0, 0, 0.0
    j = int(np.searchsorted(idx, x) - 1)
    j = min(max(j, 0), n - 2)
    t = (x - idx[j]) / (idx[j + 1] - idx[j])
    return j, j + 1, t


_LISTS = {}
try:                                    # exact C port of the fast path below (fastlut.c); None if not built
    import _fastlut
except ImportError:
    _fastlut = None
_HANDLES = {}


def table_handle(table):
    """C handle of a table (registered once; the table object is kept alive so id() stays unique); -1 if None."""
    if table is None or _fastlut is None:
        return -1
    h = _HANDLES.get(id(table))
    if h is None:
        i1, i2, v = table
        if (all(isinstance(a, np.ndarray) and a.dtype == np.float64 for a in (i1, i2, v)) and v.ndim == 2
                and not os.environ.get("SLP_TH_SLOW")):
            h = _fastlut.register(i1.tolist(), i2.tolist(), v.tolist())   # the same Python floats, faster
        else:
            h = _fastlut.register([float(x) for x in i1], [float(x) for x in i2], [[float(y) for y in row] for row in v])
        _HANDLES[id(table)] = h
        _LISTS.setdefault(("keep", id(table)), table)
    return h


def _seg_list(idx, x):
    """_seg on a plain list: bisect_left == np.searchsorted(side='left'); identical arithmetic."""
    n = len(idx)
    if n == 1:
        return 0, 0, 0.0
    j = bisect.bisect_left(idx, x) - 1
    j = min(max(j, 0), n - 2)
    t = (x - idx[j]) / (idx[j + 1] - idx[j])
    return j, j + 1, t


def lut(table, s, c):
    """Value and partials (d/dslew, d/dcap) of an NLDM table at input slew s [ps], load c [fF].
    Fast path on cached Python lists (same values, same IEEE-754 operations in the same order as the numpy
    path below); NaN inputs keep the numpy path because bisect orders NaN differently from searchsorted."""
    if _fastlut is not None:
        h = _HANDLES.get(id(table)) if table is not None else -1
        if h is None:
            h = table_handle(table)
        r = _fastlut.lut(h, s, c)
        return r if r is not None else _lut_np(table, s, c)
    if s == s and c == c:
        t = _LISTS.get(id(table))
        if t is None:
            i1, i2, v = table
            t = _LISTS[id(table)] = (table, [float(x) for x in i1], [float(x) for x in i2],
                                     [[float(y) for y in row] for row in v])
        _, i1, i2, v = t
        n1 = len(i1)                               # _seg_list inlined (identical operations)
        if n1 == 1:
            a0, a1, ta = 0, 0, 0.0
        else:
            j = bisect.bisect_left(i1, s) - 1
            j = min(max(j, 0), n1 - 2)
            a0, a1, ta = j, j + 1, (s - i1[j]) / (i1[j + 1] - i1[j])
        if len(i2) == 1:
            y0, y1 = v[a0][0], v[a1][0]
            val = y0 + ta * (y1 - y0)
            ds = (y1 - y0) / (i1[a1] - i1[a0]) if a1 != a0 else 0.0
            return val, ds, 0.0
        if a1 == a0:                               # single-point slew index: numpy semantics (inf/nan)
            return _lut_np(table, s, c)
        n2 = len(i2)
        j = bisect.bisect_left(i2, c) - 1
        j = min(max(j, 0), n2 - 2)
        b0, b1, tb = j, j + 1, (c - i2[j]) / (i2[j + 1] - i2[j])
        r0, r1 = v[a0], v[a1]
        v00, v01, v10, v11 = r0[b0], r0[b1], r1[b0], r1[b1]
        val = (1 - ta) * (1 - tb) * v00 + (1 - ta) * tb * v01 + ta * (1 - tb) * v10 + ta * tb * v11
        ds = ((1 - tb) * (v10 - v00) + tb * (v11 - v01)) / (i1[a1] - i1[a0])
        dc = ((1 - ta) * (v01 - v00) + ta * (v11 - v10)) / (i2[b1] - i2[b0])
        return val, ds, dc
    return _lut_np(table, s, c)


def _lut_np(table, s, c):
    i1, i2, v = table
    a0, a1, ta = _seg(i1, s)
    if len(i2) == 1:
        y0, y1 = v[a0, 0], v[a1, 0]
        val = y0 + ta * (y1 - y0)
        ds = (y1 - y0) / (i1[a1] - i1[a0]) if a1 != a0 else 0.0
        return val, ds, 0.0
    b0, b1, tb = _seg(i2, c)
    v00, v01, v10, v11 = v[a0, b0], v[a0, b1], v[a1, b0], v[a1, b1]
    val = (1 - ta) * (1 - tb) * v00 + (1 - ta) * tb * v01 + ta * (1 - tb) * v10 + ta * tb * v11
    ds = ((1 - tb) * (v10 - v00) + tb * (v11 - v01)) / (i1[a1] - i1[a0])
    dc = ((1 - ta) * (v01 - v00) + ta * (v11 - v10)) / (i2[b1] - i2[b0])
    return val, ds, dc
