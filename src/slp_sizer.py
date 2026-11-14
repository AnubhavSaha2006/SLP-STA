# SLP-STA: sequential linear programming on the exact OpenSTA timing graph for joint
# gate sizing + Vt assignment, with exact certification of every accepted move set.
#
# One iteration:
#   1. snapshot()  : dump OpenSTA's timing graph (arrivals, slews, slacks, per-arc rise/fall delays)
#   2. candidates  : per touchable cell, the library-native neighbourhood (all Vt of the same stem,
#                    next smaller / larger drive of the same Vt)
#   3. linear model: arc delay(x) = d_STA + own change + load change (fan-out input caps)
#                    + input-slew change (driver output slew); NLDM tables at the OpenSTA operating
#                    point, scaled by the per-arc calibration ratio d_STA / d_NLDM(current master)
#   4. LP          : T-mode  min  sum_e t_e + beta*W + mu*leak(x) + rho*drv + move cost
#                    P-mode  min  mu*leak(x) + rho*drv + move cost   s.t. AT_e <= max(RAT_e, AT0_e)
#   5. round, apply, re-time with OpenSTA, accept / repair / bisect (exact objective only)
#
# Units inside: ps, fF, nW.

import os
import os.path as osp
import re
import time
import collections
import gc

import sys
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

try:
    import highspy
except ImportError:          # scipy fallback only
    highspy = None
try:                         # drv_all_nets in C++ (rsdrv.cpp)
    import _rsdrv
except ImportError:
    _rsdrv = None
try:                         # exact C arrival propagation (fastprop.c); Python loop if not built
    import _fastprop
except ImportError:
    _fastprop = None
try:                         # exact incremental parasitics (rszinc.cpp); full estimate if not built
    import _rszinc
except ImportError:
    _rszinc = None

import sta_graph
import lp_backend
import liberty as libmod
from rs_common import Library, is_touchable, is_touchable_iccad, scored_pin, tns_wns, log

RISE, FALL = 0, 1
PROP_ROLES = ("combinational", "Reg Clk to Q")
INF = 1e19
_UNESC = re.compile(r"\\(.)")


def sta_name(odb_name):
    """ODB escapes [ ] / in names with a backslash; OpenSTA reports them unescaped."""
    return _UNESC.sub(r"\1", odb_name)


class Snapshot:
    def __getattr__(self, name):
        # arc_own may be kept as flat arrays (_own_flat, set by the C merge); its list form [(xi, dd), ...] / None
        # per arc is built from them, with the same Python values, the first time anything asks for it
        if name == "arc_own" and "_own_flat" in self.__dict__:
            st, en, xi, dd = self._own_flat
            xl, dl = xi.tolist(), dd.tolist()
            own = [None] * len(st)
            for a, b, e in zip(*[np.nonzero(st >= 0)[0].tolist()] + [x[st >= 0].tolist() for x in (st, en)]):
                own[a] = list(zip(xl[b:e], dl[b:e]))
            self.arc_own = own
            return own
        raise AttributeError(name)


class _PredView:
    """dict-like view of the C propagation's predecessor arrays: get((v, rf)) -> (u, urf) or None."""

    def __init__(self, pv, prf):
        self.pv, self.prf = pv, prf

    def get(self, key, default=None):
        v, rf = key
        u = self.pv[v, rf]
        return (int(u), int(self.prf[v, rf])) if u >= 0 else default


_REAL_EXIT = os._exit          # captured at import (profile_lp.py replaces os._exit later)


def n_procs(part=None, size=None):
    """Worker processes for the model build (env SLP_PROCS, default 1 = serial). SLP_PROCS_TIMING overrides it
    for the timing terms; below SLP_PROCS_MIN candidate cells the build stays serial (fork costs ~0.5 s)."""
    p = int(os.environ.get("SLP_PROCS", "1"))
    if part == "timing" and os.environ.get("SLP_PROCS_TIMING"):
        p = int(os.environ["SLP_PROCS_TIMING"])
    if size is not None and size < int(os.environ.get("SLP_PROCS_MIN", "0")):
        p = 1
    return max(1, p)


def S_cand_names(sizer):
    """Assignment rows of the LP, in build order (one per candidate cell)."""
    return list(sizer.S.cand)


def chunks_by_weight(items, weight, k):
    """Split items into <= k contiguous chunks of about equal total weight (order preserved)."""
    tot = float(sum(weight(i) for i in items)) or 1.0
    out, cur, acc = [], [], 0.0
    for i in items:
        cur.append(i)
        acc += weight(i)
        if acc >= tot * (len(out) + 1) / k and len(out) < k - 1:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def fork_map(fn, chunks):
    """[fn(c) for c in chunks], each in a forked child. The children inherit the whole process state
    (copy-on-write) and run exactly the same Python code on the same data, so the results are
    bit-identical to the serial loop; they come back pickled (doubles round-trip exactly)."""
    import gc
    import pickle
    if len(chunks) <= 1:
        return [fn(c) for c in chunks]
    sys.stdout.flush()
    sys.stderr.flush()
    _reap(block=True)                 # children of the previous call (exited long ago)
    gc.freeze()                       # keep the collector from touching (= copying) inherited pages
    kids = []
    try:
        for c in chunks:
            r, w = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r)
                code = 0
                try:
                    data = pickle.dumps(("ok", fn(c)), protocol=pickle.HIGHEST_PROTOCOL)
                except BaseException:
                    import traceback
                    data = pickle.dumps(("err", traceback.format_exc()))
                    code = 1
                with os.fdopen(w, "wb") as fh:
                    fh.write(data)
                _REAL_EXIT(code)
            os.close(w)
            kids.append((pid, r))
        out = []
        for (pid, r), c in zip(kids, chunks):
            with os.fdopen(r, "rb") as fh:
                data = fh.read()
            _ZOMBIES.append(pid)      # reaped later: a child's exit (freeing its copied pages) takes time
            try:
                st, val = pickle.loads(data) if data else (None, None)
            except (pickle.UnpicklingError, EOFError, ValueError):
                st = None                 # killed while writing its result: partial data
            if st is None:            # worker killed (e.g. out of memory): compute this chunk here (same result)
                log("worker %d died; computing its chunk in the parent", pid)
                out.append(fn(c))
                continue
            if st != "ok":
                raise RuntimeError("model worker failed:\n" + val)
            out.append(val)
        return out
    finally:
        gc.unfreeze()
        _reap(block=False)


_ZOMBIES = []


def _reap(block):
    for pid in list(_ZOMBIES):
        try:
            done, _ = os.waitpid(pid, 0 if block else os.WNOHANG)
        except ChildProcessError:
            done = pid
        if done:
            _ZOMBIES.remove(pid)


class SLPSizer:
    def __init__(self, design, timing, libcells, workdir, opts):
        self.design = design
        self.timing = timing
        self.lib = libcells                      # Liberty cells (liberty.Cell)
        self.block = design.getBlock()
        self.corner = timing.getCorners()[0]
        self.eq = Library(design, timing)        # OpenSTA equivalence classes + Vt/drive info
        self.db = self.eq.db
        self.workdir = workdir
        self.o = opts
        os.makedirs(workdir, exist_ok=True)
        self.inst_by_name = {sta_name(i.getName()): i for i in self.block.getInsts()}
        self.bterm_by_name = {sta_name(b.getName()): b for b in self.block.getBTerms()}
        self._arc_cache = {}
        self.dirty = False
        self.tabu = set()                     # (inst, master) pairs rejected by exact certification
        self.n_refresh = 0
        self.t_refresh = 0.0
        self.endpoint_names = self._endpoint_names()
        self.history = []
        # ICCAD'25 Problem C setting: placed DEF, placement parasitics, total-power objective,
        # sequential cells resizable (setup / clk->Q modelled)
        self.iccad = bool(getattr(opts, "iccad", False))
        self.touchable = is_touchable_iccad if self.iccad else is_touchable
        self.par_cmd = "estimate_parasitics -placement" if self.iccad else "estimate_parasitics -global_routing"

    # ------------------------------------------------------------------------------------------
    # OpenSTA access
    # ------------------------------------------------------------------------------------------
    def _endpoint_names(self):
        """Endpoint pins as {sta name: dbITerm/dbBTerm} (OpenSTA isEndpoint)."""
        t = self.timing
        self.endpoint_objs = {}
        self.tcl_name = {}          # sta name -> escaped name accepted by sta::find_pin
        for it in self.block.getITerms():
            n = it.getNet()
            if n is None or n.getSigType() in ("POWER", "GROUND"):
                continue
            if t.isEndpoint(it):
                key = sta_name(it.getInst().getName()) + "/" + it.getMTerm().getName()
                self.endpoint_objs[key] = it
                self.tcl_name[key] = it.getInst().getName() + "/" + it.getMTerm().getName()
        for bt in self.block.getBTerms():
            n = bt.getNet()
            if n is None or n.getSigType() in ("POWER", "GROUND"):
                continue
            if t.isEndpoint(bt):
                self.endpoint_objs[sta_name(bt.getName())] = bt
        return list(self.endpoint_objs)

    def endpoint_slacks(self):
        """Exact worst slack (ps) per endpoint name; non-finite -> None."""
        self.refresh()
        if sta_graph._rsgraph is not None and hasattr(sta_graph._rsgraph, "pin_slacks") and not os.environ.get("SLP_EP_SLOW"):
            names = self.__dict__.get("_ep_name_list")
            if names is None:
                names = self._ep_name_list = list(self.endpoint_objs)
            arr = np.frombuffer(sta_graph._rsgraph.pin_slacks(names), dtype=np.float64)
            if not np.isnan(arr).any():          # every endpoint found by name (else: original path)
                return {n: (s * 1e12 if abs(s) < 1e20 else None) for n, s in zip(names, arr.tolist())}
        t = self.timing
        out = {}
        for n, obj in self.endpoint_objs.items():
            s = min(t.getPinSlack(obj, t.Rise, t.Max), t.getPinSlack(obj, t.Fall, t.Max))
            out[n] = s * 1e12 if abs(s) < 1e20 else None
        return out

    def leak_nw(self, inst):
        return self.timing.staticPower(inst, self.corner) * 1e9

    def power_total_nw(self):
        """OpenSTA total power (internal + switching + leakage), nW. OpenSTA recomputes design power on every
        call (1.5 s on pci even with no change), so the value is memoized on the netlist/parasitics state
        version, which apply() and every real refresh() advance."""
        tr = os.environ.get("SLP_PW_TRACE")
        if tr:
            import inspect
            t_tr = time.time()
            fr = inspect.stack()[1:4]
            who = " < ".join("%s:%d" % (f.function, f.lineno) for f in fr)
            was_dirty = self.dirty
        self.refresh()
        ver = self.__dict__.get("_state_ver", 0)
        if tr:
            hit = self.__dict__.get("_pw_cache_ver") == ver
        if self.__dict__.get("_pw_cache_ver") != ver:
            if os.environ.get("SLP_FRESH_ACT"):
                sta_graph._rsgraph.invalidate_activities()     # activities of the current cells (official evaluator)
            if os.environ.get("SLP_POWER_INCR_OFF") or not hasattr(sta_graph._rsgraph, "power_incr"):
                self._pw_cache = float(self.design.evalTclString("lindex [sta::design_power [sta::cmd_corner]] 3")) * 1e9
            else:   # same double as design_power; only instances whose power inputs changed are re-evaluated
                self._pw_cache = sta_graph._rsgraph.power_incr(None)[1] * 1e9
            self._pw_cache_ver = ver
        if tr:
            print("PWTRACE %s %.2f s dirty=%s | %s" % ("hit " if hit else "MISS", time.time() - t_tr, was_dirty, who), flush=True)
        return self._pw_cache

    def _pw_mark(self, moves):
        if self.iccad:
            return self.power_total_nw()
        return {m[0]: self.leak_nw(self.inst_by_name[m[0]]) for m in moves}

    def _pw_delta(self, mark, names):
        """Exact change of the power objective since _pw_mark (ICCAD: total power; else leakage)."""
        if self.iccad:
            return self.power_total_nw() - mark
        return sum(self.leak_nw(self.inst_by_name[n]) - mark[n] for n in names)

    def total_leak_uw(self, touch_only=False):
        s = 0.0
        for inst in self.block.getInsts():
            if touch_only and not self.touchable(self.design, inst):
                continue
            s += self.timing.staticPower(inst, self.corner)
        return s * 1e6

    def drv_of_nets(self, nets):
        """Evaluator-style slew (ns) / cap (fF) violation sums restricted to the given nets."""
        self.refresh()
        t, corner = self.timing, self.corner
        slew = cap = 0.0
        for net in nets:
            for it in net.getITerms():
                if not scored_pin(it):
                    continue
                mt = it.getMTerm()
                lim = t.getMaxSlewLimit(mt)
                s = t.getPinSlew(it)
                if lim < s:
                    slew += (s - lim) * 1e9
                if it.isOutputSignal():
                    clim = t.getMaxCapLimit(mt)
                    c = t.getNetCap(net, corner, t.Max)
                    if clim < c:
                        cap += (c - clim) * 1e15
        return slew, cap

    def drv_all_nets(self):
        """{net name: (slew excess ns, cap excess fF)} for every net with a violation (evaluator rules)."""
        self.refresh()
        if _rsdrv is not None and not os.environ.get("SLP_DRV_SLOW"):
            return _rsdrv.drv_all(int(self.block.this))     # C++ port: same calls, values, order (t_drvall)
        t, corner = self.timing, self.corner
        out = {}
        for it in self.block.getITerms():
            if not scored_pin(it):
                continue
            mt = it.getMTerm()
            lim = t.getMaxSlewLimit(mt)
            sl = t.getPinSlew(it)
            ds = (sl - lim) * 1e9 if lim < sl else 0.0
            dc = 0.0
            if it.isOutputSignal():
                clim = t.getMaxCapLimit(mt)
                c = t.getNetCap(it.getNet(), corner, t.Max)
                dc = (c - clim) * 1e15 if clim < c else 0.0
            if ds > 0 or dc > 0:
                nn = it.getNet().getName()
                o = out.get(nn, (0.0, 0.0))
                out[nn] = (o[0] + ds, o[1] + dc)
        return out

    def _upstream_moved(self, net_names, active):
        """Moved cells that drive the given nets, drive their drivers' inputs, or load them."""
        found = set()
        for nn in net_names:
            net = self.block.findNet(nn)
            if net is None:
                continue
            for it in net.getITerms():
                n = sta_name(it.getInst().getName())
                if n in active:
                    found.add(n)
                if it.isOutputSignal():
                    for it2 in it.getInst().getITerms():
                        if it2.isInputSignal() and it2.getNet() is not None:
                            for it3 in it2.getNet().getITerms():
                                m = sta_name(it3.getInst().getName())
                                if it3.isOutputSignal() and m in active:
                                    found.add(m)
        return found

    def drv_by_net(self, nets):
        self.refresh()
        return {n.getName(): self.drv_of_nets([n]) for n in nets}

    def nets_of(self, insts):
        nets = {}
        for inst in insts:
            for it in inst.getITerms():
                n = it.getNet()
                if n is not None and n.getSigType() not in ("POWER", "GROUND"):
                    nets[n.getName()] = n
        return list(nets.values())

    def worst_path_insts(self, pin_name):
        """Instance names on the worst-slack path into an endpoint pin (OpenSTA)."""
        self.refresh()
        pin_name = self.tcl_name.get(pin_name, pin_name)
        tcl = ("set _p [sta::find_pin {%s}]; set _r {}; if {$_p != \"\"} { foreach _v [$_p vertices] {"
               " set _path [sta::vertex_worst_slack_path $_v max]; if {$_path != \"NULL\"} {"
               " foreach _q [$_path pins] { lappend _r [get_full_name $_q] } } } }; set _r") % pin_name
        try:
            res = self.design.evalTclString(tcl)
        except Exception:
            return []
        insts = []
        for p in res.split():
            p = p.strip("{}")
            if "/" in p:
                insts.append(p.rsplit("/", 1)[0])
        return insts

    # ------------------------------------------------------------------------------------------
    # Snapshot of the exact timing graph
    # ------------------------------------------------------------------------------------------
    def snapshot(self):
        self.refresh()
        t0 = time.time()
        path = osp.join(self.workdir, "graph.txt")
        g = sta_graph.graph_direct()                    # C++ (rsgraph.cpp): the same arrays, no text round trip
        if g is None:
            sta_graph.dump(self.design, path)
            g = sta_graph.load(path)
        S = Snapshot()
        S.g = g
        V = len(g.pin_names)
        ps = lambda a: np.where(np.abs(a) < 1e19, a, np.nan)           # dump values already in ps
        S.arr, S.slk, S.slew = ps(g.arr), ps(g.slk), ps(g.slew)
        S.name2v = {n: i for i, n in enumerate(g.pin_names)}
        role = np.array(g.e_role)
        dly = g.a_delay * 1e12

        if os.environ.get("SLP_SNAP_SLOW") or _fastprop is None or not hasattr(_fastprop, "topo"):
            self._snapshot_body_py(S, g, V, role, dly)
        else:
            self._snapshot_body_np(S, g, V, role, dly)

        # endpoints: required time from clean (clocked-only) arrivals, RAT = AT_clocked + slack
        S.ep = []
        for n in self.endpoint_names:
            v = S.name2v.get(n)
            if v is None:
                continue
            rat = S.arrm[v] + S.slk[v]
            if np.isfinite(rat).any():
                S.ep.append((v, rat))
        S.dump_seconds = time.time() - t0
        self.S = S
        return S

    def _snapshot_body_py(self, S, g, V, role, dly):
        """Reference (Python loops) for _snapshot_body_np."""
        # vertex -> (inst name, pin)
        S.vinst = [None] * V
        S.vpin = [None] * V
        for v, n in enumerate(g.pin_names):
            if "/" in n:
                a, b = n.rsplit("/", 1)
                if a in self.inst_by_name:
                    S.vinst[v], S.vpin[v] = a, b
                    continue
            S.vpin[v] = n

        # wire edges: sink -> (driver, wire delay per rf)
        S.drv = np.full(V, -1, dtype=np.int64)
        S.wdel = np.zeros((V, 2))
        S.sinks = collections.defaultdict(list)
        ckq = set(np.nonzero(role == "Reg Clk to Q")[0].tolist())
        S.ck_pins = set(g.e_from[list(ckq)].tolist()) if ckq else set()
        for e in np.nonzero(role == "wire")[0]:
            u, v = g.e_from[e], g.e_to[e]
            if v in S.ck_pins:
                continue
            S.drv[v] = u
            S.sinks[u].append(v)
        for i in np.nonzero(role[g.a_edge] == "wire")[0]:
            v = g.e_to[g.a_edge[i]]
            if S.drv[v] >= 0 and g.a_frf[i] == g.a_trf[i]:
                S.wdel[v, g.a_trf[i]] = dly[i]

        # cell arcs
        cm = np.isin(role[g.a_edge], PROP_ROLES)
        A = np.nonzero(cm)[0]
        S.arc_from = g.e_from[g.a_edge[A]]
        S.arc_to = g.e_to[g.a_edge[A]]
        S.arc_frf = g.a_frf[A]
        S.arc_trf = g.a_trf[A]
        S.arc_d = dly[A]
        S.arc_sense = [g.e_sense[e] for e in g.a_edge[A]]
        S.arc_cond = [g.e_cond[e] for e in g.a_edge[A]]
        S.arc_role = [g.e_role[e] for e in g.a_edge[A]]
        S.has_in_arc = np.zeros(V, dtype=bool)
        S.has_in_arc[S.arc_to] = True
        # setup checks CK -> D (the capture flip-flop's master sets the required time)
        sm = np.nonzero(role[g.a_edge] == "setup")[0]
        S.setup = [(g.e_from[g.a_edge[i]], g.e_to[g.a_edge[i]], g.a_frf[i], g.a_trf[i], dly[i],
                    g.e_cond[g.a_edge[i]]) for i in sm]

        # launch (ideal clock) arrival at CK pins = Q arrival - clk->Q delay
        S.src_arr = np.full((V, 2), np.nan)
        for k in range(len(A)):
            if S.arc_role[k] == "Reg Clk to Q":
                u, v = S.arc_from[k], S.arc_to[k]
                q = S.arr[v, S.arc_trf[k]]
                if np.isfinite(q):
                    val = q - S.arc_d[k]
                    if np.isnan(S.src_arr[u, S.arc_frf[k]]) or val > S.src_arr[u, S.arc_frf[k]]:
                        S.src_arr[u, S.arc_frf[k]] = val
        # unclocked launches (e.g. FFs on clocks not defined in the SDC) start no constrained path:
        # keep a CK source only if one of its Q pins has finite slack
        q_of = collections.defaultdict(list)
        for k in range(len(A)):
            if S.arc_role[k] == "Reg Clk to Q":
                q_of[S.arc_from[k]].append(S.arc_to[k])
        S.n_unclocked = 0
        for u, qs in q_of.items():
            if not any(np.isfinite(S.slk[q]).any() for q in qs):
                S.src_arr[u] = np.nan
                S.n_unclocked += 1
        # other sources: no driver and no incoming cell arc -> OpenSTA arrival (ports, ties)
        for v in range(V):
            if v in S.ck_pins:
                continue
            if S.drv[v] < 0 and not S.has_in_arc[v]:
                S.src_arr[v] = S.arr[v]
        # input ports that start no constrained path (false-path sources, e.g. rst_i) are dropped
        for v in range(V):
            if S.vinst[v] is None and S.drv[v] < 0 and not S.has_in_arc[v]:
                if not np.isfinite(S.slk[v]).any():
                    S.src_arr[v] = np.nan

        # model arrivals at the anchor (same semantics as the LP: sources + wire + cell arcs)
        S.arrm = self._propagate(S)

    def _snapshot_body_np(self, S, g, V, role, dly):
        """_snapshot_body_py with the per-vertex / per-arc Python loops vectorised or in C (same values, same
        container orders; t_snapshot checks every field)."""
        # vertex -> (inst name, pin): depends only on the pin names (unchanged by swaps) -> cached
        prev = getattr(self, "_vname_cache", None)
        if prev is not None and prev[0] == g.pin_names:
            S.vinst, S.vpin = list(prev[1]), list(prev[2])
        else:
            vinst, vpin = [None] * V, [None] * V
            ibn = self.inst_by_name
            for v, n in enumerate(g.pin_names):
                if "/" in n:
                    a, b = n.rsplit("/", 1)
                    if a in ibn:
                        vinst[v], vpin[v] = a, b
                        continue
                vpin[v] = n
            self._vname_cache = (list(g.pin_names), vinst, vpin)
            S.vinst, S.vpin = list(vinst), list(vpin)

        # wire edges: sink -> (driver, wire delay per rf)
        S.drv = np.full(V, -1, dtype=np.int64)
        S.wdel = np.zeros((V, 2))
        S.sinks = collections.defaultdict(list)
        ckq = np.nonzero(role == "Reg Clk to Q")[0]
        S.ck_pins = set(g.e_from[ckq].tolist()) if len(ckq) else set()
        ck_mask = np.zeros(V, dtype=bool)
        if S.ck_pins:
            ck_mask[np.fromiter(S.ck_pins, dtype=np.int64)] = True
        we = np.nonzero(role == "wire")[0]
        wu, wv = g.e_from[we], g.e_to[we]
        keep = ~ck_mask[wv]
        wu, wv = wu[keep], wv[keep]
        if len(wv):
            # last edge wins per sink, as in the loop
            rv = wv[::-1]
            _, first = np.unique(rv, return_index=True)
            last = len(wv) - 1 - first
            S.drv[wv[last]] = wu[last]
        sinks = S.sinks
        for u, v in zip(g.e_from[we][keep], g.e_to[we][keep]):   # numpy scalars like the loop (dict order kept)
            sinks[u].append(v)
        ai = np.nonzero(role[g.a_edge] == "wire")[0]
        av = g.e_to[g.a_edge[ai]]
        sel = (S.drv[av] >= 0) & (g.a_frf[ai] == g.a_trf[ai])
        ai, av = ai[sel], av[sel]
        if len(ai):
            key = av * 2 + g.a_trf[ai]
            _, first = np.unique(key[::-1], return_index=True)
            last = len(key) - 1 - first
            S.wdel[av[last], g.a_trf[ai][last]] = dly[ai[last]]

        # cell arcs
        cm = np.isin(role[g.a_edge], PROP_ROLES)
        A = np.nonzero(cm)[0]
        S.arc_from = g.e_from[g.a_edge[A]]
        S.arc_to = g.e_to[g.a_edge[A]]
        S.arc_frf = g.a_frf[A]
        S.arc_trf = g.a_trf[A]
        S.arc_d = dly[A]
        ea = g.a_edge[A].tolist()
        S.arc_sense = [g.e_sense[e] for e in ea]
        S.arc_cond = [g.e_cond[e] for e in ea]
        S.arc_role = [g.e_role[e] for e in ea]
        S.has_in_arc = np.zeros(V, dtype=bool)
        S.has_in_arc[S.arc_to] = True
        sm = np.nonzero(role[g.a_edge] == "setup")[0]
        S.setup = [(g.e_from[g.a_edge[i]], g.e_to[g.a_edge[i]], g.a_frf[i], g.a_trf[i], dly[i],
                    g.e_cond[g.a_edge[i]]) for i in sm]

        # launch (ideal clock) arrival at CK pins = Q arrival - clk->Q delay (same order as the loop over arcs)
        S.src_arr = np.full((V, 2), np.nan)
        cq = np.nonzero(role[g.a_edge[A]] == "Reg Clk to Q")[0]
        for k in cq:
            u, v = S.arc_from[k], S.arc_to[k]
            q = S.arr[v, S.arc_trf[k]]
            if np.isfinite(q):
                val = q - S.arc_d[k]
                if np.isnan(S.src_arr[u, S.arc_frf[k]]) or val > S.src_arr[u, S.arc_frf[k]]:
                    S.src_arr[u, S.arc_frf[k]] = val
        q_of = collections.defaultdict(list)
        for k in cq:
            q_of[S.arc_from[k]].append(S.arc_to[k])
        S.n_unclocked = 0
        for u, qs in q_of.items():
            if not any(np.isfinite(S.slk[q]).any() for q in qs):
                S.src_arr[u] = np.nan
                S.n_unclocked += 1
        free = (S.drv < 0) & ~S.has_in_arc
        m = free & ~ck_mask
        S.src_arr[m] = S.arr[m]
        noinst = np.fromiter((x is None for x in S.vinst), dtype=bool, count=V)
        m = noinst & free & ~np.isfinite(S.slk).any(axis=1)
        S.src_arr[m] = np.nan

        # model arrivals at the anchor: the C propagation in _topo's order (= _propagate's stack order)
        topo = np.empty(V, dtype=np.int64)
        nt = _fastprop.topo(np.ascontiguousarray(S.drv), np.ascontiguousarray(S.arc_from, dtype=np.int64),
                            np.ascontiguousarray(S.arc_to, dtype=np.int64), topo)
        S.topo = topo[:nt].tolist()
        S.arrm = self._propagate_c(S, S.arc_d)

    def _propagate_c(self, S, d):
        """_propagate in C (fastprop.prop in _topo's order; the same max/mask updates, no caching on S)."""
        V = len(S.g.pin_names)
        at = np.asarray(S.arc_to, dtype=np.int64)
        order = np.argsort(at, kind="stable").astype(np.int64)
        ptr = np.zeros(V + 1, dtype=np.int64)
        np.add.at(ptr, at + 1, 1)
        arr = np.empty((V, 2))
        pv = np.empty((V, 2), dtype=np.int64)
        prf = np.empty((V, 2), dtype=np.int64)
        _fastprop.prop(np.asarray(S.topo, dtype=np.int64), np.ascontiguousarray(S.drv, dtype=np.int64),
                       np.ascontiguousarray(S.wdel, dtype=np.float64), np.cumsum(ptr), order,
                       np.ascontiguousarray(S.arc_from, dtype=np.int64), np.ascontiguousarray(S.arc_frf, dtype=np.int64),
                       np.ascontiguousarray(S.arc_trf, dtype=np.int64), np.ascontiguousarray(d, dtype=np.float64),
                       np.ascontiguousarray(S.src_arr, dtype=np.float64),
                       np.ascontiguousarray(~np.isfinite(S.slk), dtype=np.uint8), arr, pv, prf)
        return arr

    def _propagate(self, S, arc_delay=None):
        """Forward arrival propagation (ps) over wire + cell arcs from S.src_arr."""
        V = len(S.g.pin_names)
        d = S.arc_d if arc_delay is None else arc_delay
        ins = collections.defaultdict(list)
        for k in range(len(d)):
            ins[S.arc_to[k]].append(k)
        indeg = np.zeros(V, dtype=np.int64)
        outs = collections.defaultdict(list)
        for v in range(V):
            if S.drv[v] >= 0:
                indeg[v] += 1
                outs[S.drv[v]].append(v)
        for k in range(len(d)):
            indeg[S.arc_to[k]] += 1
            outs[S.arc_from[k]].append(S.arc_to[k])
        arr = np.full((V, 2), -np.inf)
        src = ~np.isnan(S.src_arr)
        arr[src] = S.src_arr[src]
        stack = [v for v in range(V) if indeg[v] == 0]
        deg = indeg.copy()
        unc = ~np.isfinite(S.slk)                 # (pin, rf) on no constrained path
        while stack:
            v = stack.pop()
            if S.drv[v] >= 0:
                arr[v] = np.maximum(arr[v], arr[S.drv[v]] + S.wdel[v])
            for k in ins.get(v, ()):
                val = arr[S.arc_from[k], S.arc_frf[k]] + d[k]
                if val > arr[v, S.arc_trf[k]]:
                    arr[v, S.arc_trf[k]] = val
            if not src[v].any():
                arr[v][unc[v]] = -np.inf
            for w in outs.get(v, ()):
                deg[w] -= 1
                if deg[w] == 0:
                    stack.append(w)
        return arr

    # ------------------------------------------------------------------------------------------
    # Candidates and NLDM-based local model
    # ------------------------------------------------------------------------------------------
    def _lib_arc(self, master, frm, to, sense, cond=""):
        key = (master, frm, to, sense, cond)
        if key in self._arc_cache:
            return self._arc_cache[key]
        cell = self.lib.get(master)
        found = None
        if cell is not None:
            fallback = None
            for a in cell.arcs:
                if a.related != frm or a.to != to:
                    continue
                s = a.sense or "non_unate"
                if sense in ("positive_unate", "negative_unate") and s != sense:
                    continue
                if (a.when or "") == cond:
                    found = a
                    break
                if fallback is None:
                    fallback = a
            if found is None:
                found = fallback
        self._arc_cache[key] = found
        return found

    def _merge_arcs_fused(self, S, F, out_slew, out_slew_dC):
        """build_model's per-arc merge, straight from the C arrays: calibration ratio, arc_dS/dC and n_uncal
        vectorized (same element-wise operations); candidate arcs in a Python loop in arc order; the slew-only arcs
        of other cells grouped with numpy. out_slew keys are inserted in the order of their first arc, as in the loop."""
        st, o6 = F["st"], F["out6"]
        ok = st == 1
        d0 = o6[:, 0]
        dsta = np.asarray(S.arc_d, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            q = dsta / d0
        cal = ok & (d0 > 1.0) & (0.5 <= q) & (q <= 2.0)
        r = np.where(cal, q, 1.0)
        S.n_uncal += int((ok & ~cal).sum())
        S.arc_dS[ok] = (r * o6[:, 1])[ok]
        S.arc_dC[ok] = (r * o6[:, 2])[ok]
        at, atrf, a_inst, has_cand = F["at"], F["atrf"], F["a_inst"], F["has_cand"]
        hc = np.zeros(len(st), dtype=bool)
        m = a_inst >= 0
        hc[m] = has_cand[a_inst[m]] == 1
        cand_arcs = np.nonzero(ok & hc)[0]
        s0_arcs = np.nonzero(ok & ~hc & (F["has_s0"] == 1))[0]
        first = {}                     # key -> first arc index that inserts it into out_slew
        temp = {}
        cp, cf, cdk, csk = F["c_ptr"], F["cflag"], F["cdk"], F["csk"]
        rl, d0l = r.tolist(), d0.tolist()
        cpl = cp.tolist()
        cfl, cdkl = cf.tolist(), cdk.tolist()
        sk0l, sk2l = csk[:, 0].tolist(), csk[:, 2].tolist()
        fl = libmod._fastlut
        if (fl is not None and hasattr(fl, "merge_cand_flat") and not os.environ.get("SLP_MERGE_SLOW")
                and not os.environ.get("SLP_OWN_LIST")):
            # the same loop in C with the own terms in flat arrays (no per-term tuples); S.arc_own becomes the
            # lazily built list view of them (Snapshot.__getattr__)
            xo = np.array([S.xoff[S.vinst[v]] for v in at[cand_arcs].tolist()], dtype=np.int64)
            c64 = lambda x, t: np.ascontiguousarray(x, dtype=t)
            cand64 = c64(cand_arcs, np.int64)
            cp64 = c64(cp, np.int64)
            ntot = int((cp64[cand64 + 1] - cp64[cand64]).sum()) if len(cand64) else 0
            na_ = len(st)
            ost = np.full(na_, -1, dtype=np.int64)
            oen = np.full(na_, -1, dtype=np.int64)
            oxi = np.empty(ntot, dtype=np.int64)
            odd = np.empty(ntot, dtype=np.float64)
            w = fl.merge_cand_flat(cand64, c64(at, np.int64), c64(atrf, np.int64), xo,
                                   c64(r, np.float64), c64(d0, np.float64), cp64, c64(cf, np.int64),
                                   c64(cdk, np.float64), c64(csk[:, 0], np.float64), c64(csk[:, 2], np.float64),
                                   ost, oen, oxi, odd, S.invalid, temp, first, out_slew_dC)
            S._own_flat = (ost, oen, oxi[:w].copy(), odd[:w].copy())
            del S.arc_own
            cand_arcs = cand_arcs[:0]                        # done; the Python loop below runs over nothing
        elif (fl is not None and hasattr(fl, "merge_cand") and isinstance(S.arc_own, list)
                and not os.environ.get("SLP_MERGE_SLOW")):
            # the same loop in C (fastlut.merge_cand): same objects, same insertion order, Python's max rule
            xo = np.array([S.xoff[S.vinst[v]] for v in at[cand_arcs].tolist()], dtype=np.int64)
            c64 = lambda x, t: np.ascontiguousarray(x, dtype=t)
            # millions of small tuples: the cyclic GC would scan the growing heap many times (no effect on values)
            gc_on = gc.isenabled() and not os.environ.get("SLP_MERGE_GC")
            if gc_on:
                gc.disable()
            try:
                fl.merge_cand(c64(cand_arcs, np.int64), c64(at, np.int64), c64(atrf, np.int64), xo,
                              c64(r, np.float64), c64(d0, np.float64), c64(cp, np.int64), c64(cf, np.int64),
                              c64(cdk, np.float64), c64(csk[:, 0], np.float64), c64(csk[:, 2], np.float64),
                              S.arc_own, S.invalid, temp, first, out_slew_dC)
            finally:
                if gc_on:
                    gc.enable()
            cand_arcs = cand_arcs[:0]                        # done; the Python loop below runs over nothing
        atl, trl = at.tolist(), atrf.tolist()
        for a in cand_arcs.tolist():
            v, trf = atl[a], trl[a]
            n = S.vinst[v]
            xo = S.xoff[n]
            key = (v, trf)
            ra, da = rl[a], d0l[a]
            own = []
            for k, c in enumerate(range(cpl[a], cpl[a + 1])):
                f = cfl[c]
                if not f & 1:
                    S.invalid.add(xo + k)
                    continue
                if k > 0:
                    own.append((xo + k, ra * (cdkl[c] - da)))
                if f & 2:
                    if key not in temp:
                        temp[key] = {}
                        first[key] = a
                    prev = temp[key]
                    prev[k] = max(prev.get(k, -1e9), sk0l[c])
                    if k == 0:
                        out_slew_dC[key] = max(out_slew_dC.get(key, 0.0), sk2l[c])
            S.arc_own[a] = own
        if len(s0_arcs):
            kk = at[s0_arcs] * 2 + atrf[s0_arcs]
            uk, fi = np.unique(kk, return_index=True)
            mx = np.full(len(uk), 0.0)
            np.maximum.at(mx, np.searchsorted(uk, kk), o6[s0_arcs, 5])
            for u_, f_, x_ in zip(uk.tolist(), s0_arcs[fi].tolist(), mx.tolist()):
                key = (u_ // 2, u_ % 2)
                first[key] = f_
                out_slew_dC[key] = x_
        for key in sorted(first, key=first.get):
            out_slew[key] = temp.get(key, {})

    def _arc_evals_c(self, S, arc_eval, raw=False):
        """arc_eval(a) for every arc, computed by fastlut.arcs_eval: library arcs are memoized per (master, arc
        signature) as table handles, every lookup runs through the same C lut as libmod.lut. Arcs the C path cannot
        take (numpy fallback cases) are evaluated by arc_eval itself. Returns the list arc_eval would build."""
        fl = libmod._fastlut
        na = len(S.arc_d)
        V = len(S.g.pin_names)
        memo = self.__dict__.setdefault("_arcs_memo", {})        # (master id, sig id) -> entry (-1 = no arc)
        mid = self.__dict__.setdefault("_arcs_mid", {})
        mnames = self.__dict__.setdefault("_arcs_mnames", [])
        sid = self.__dict__.setdefault("_arcs_sid", {})
        sigs = self.__dict__.setdefault("_arcs_sigs", [])
        ents = self.__dict__.setdefault("_arcs_ents", [])         # [h cell_rise, h cell_fall, h rise_tr, h fall_tr]

        def m_id(m):
            i = mid.get(m)
            if i is None:
                i = mid[m] = len(mnames)
                mnames.append(m)
            return i
        # instances, current masters, candidate lists
        slow_c = os.environ.get("SLP_AEV_SLOW")
        vc = self.__dict__.get("_aev_vi")
        if not slow_c and vc is not None and vc[0] == S.vinst:      # same vertex -> instance map: same numbering
            inames, vi = vc[1], vc[2]
        else:
            iid, inames = {}, []
            vi = np.full(V, -1, dtype=np.int64)
            for v in range(V):
                n = S.vinst[v]
                if n is not None:
                    k = iid.get(n)
                    if k is None:
                        k = iid[n] = len(inames)
                        inames.append(n)
                    vi[v] = k
            self._aev_vi = (list(S.vinst), inames, vi)
        ni = len(inames)
        inst_cur = np.array([m_id(self.inst_by_name[n].getMaster().getName()) for n in inames], dtype=np.int64)
        has_cand = np.array([1 if n in S.cand else 0 for n in inames], dtype=np.uint8)
        cand_ptr = np.zeros(ni + 1, dtype=np.int64)
        cm = []
        for k, n in enumerate(inames):
            c = S.cand.get(n)
            if c is not None:
                cm.extend(m_id(m) for m in c)
            cand_ptr[k + 1] = len(cm)
        cand_m = np.array(cm, dtype=np.int64)
        # per arc
        af, at = np.asarray(S.arc_from, dtype=np.int64), np.asarray(S.arc_to, dtype=np.int64)
        afrf, atrf = np.asarray(S.arc_frf, dtype=np.int64), np.asarray(S.arc_trf, dtype=np.int64)
        a_inst = vi[at]
        sc = self.__dict__.get("_aev_sig")
        if (not slow_c and sc is not None and sc[0] == S.vpin and np.array_equal(sc[1], af) and np.array_equal(sc[2], at)
                and sc[3] == S.arc_sense and sc[4] == S.arc_cond):
            a_sig = sc[5]                       # identical arcs: identical signature ids (sid only grows)
        else:
            a_sig = np.empty(na, dtype=np.int64)
            for a in range(na):
                key = (S.vpin[af[a]], S.vpin[at[a]], S.arc_sense[a], S.arc_cond[a])
                j = sid.get(key)
                if j is None:
                    j = sid[key] = len(sigs)
                    sigs.append(key)
                a_sig[a] = j
            self._aev_sig = (list(S.vpin), af.copy(), at.copy(), list(S.arc_sense), list(S.arc_cond), a_sig)
        s1 = S.slew[af, afrf]
        s2 = S.slew[af, 1 - afrf]
        a_sin = np.where(np.isfinite(s1), s1, np.where(np.isfinite(s2), s2, 10.0)).astype(np.float64)
        lv = np.zeros(V)
        for u, c in S.load.items():
            lv[u] = c
        a_cl = lv[at]
        nc_arc = np.where((a_inst >= 0) & (has_cand[np.maximum(a_inst, 0)] == 1),
                          np.diff(cand_ptr)[np.maximum(a_inst, 0)], 0)
        c_ptr = np.zeros(na + 1, dtype=np.int64)
        np.cumsum(nc_arc, out=c_ptr[1:])
        nc = int(c_ptr[-1])
        st = np.zeros(na, dtype=np.int8)
        out6 = np.zeros(na * 6)
        has_s0 = np.zeros(na, dtype=np.uint8)
        cflag = np.zeros(max(nc, 1), dtype=np.uint8)
        cdk = np.zeros(max(nc, 1))
        csk = np.zeros(max(nc, 1) * 3)
        miss = np.zeros(2 * 200000, dtype=np.int64)
        for _ in range(20):
            NM, NS = len(mnames), max(len(sigs), 1)
            E = np.full(NM * NS, -2, dtype=np.int32)
            if memo:
                ks = np.array(list(memo.keys()), dtype=np.int64)
                E[ks[:, 0] * NS + ks[:, 1]] = np.array(list(memo.values()), dtype=np.int32)
            ent_h = np.array(ents if ents else [[-1, -1, -1, -1]], dtype=np.int64).reshape(-1)
            nmiss = fl.arcs_eval(a_inst, a_sig, atrf, a_sin, a_cl, inst_cur, has_cand, cand_ptr, cand_m, c_ptr, E, NS,
                                 ent_h, st, out6, has_s0, cflag, cdk, csk, miss)
            if nmiss == 0:
                break
            for q in range(nmiss):
                m, g = int(miss[2 * q]), int(miss[2 * q + 1])
                frm, to, sense, cond = sigs[g]
                la = self._lib_arc(mnames[m], frm, to, sense, cond)
                if la is None:
                    memo[(m, g)] = -1
                else:
                    tb = la.tables
                    ents.append([libmod.table_handle(tb.get("cell_rise")), libmod.table_handle(tb.get("cell_fall")),
                                 libmod.table_handle(tb.get("rise_transition")),
                                 libmod.table_handle(tb.get("fall_transition"))])
                    memo[(m, g)] = len(ents) - 1
        if raw:
            return dict(st=st, out6=out6.reshape(na, 6), has_s0=has_s0, c_ptr=c_ptr, cflag=cflag, cdk=cdk,
                        csk=csk.reshape(-1, 3), at=at, atrf=atrf, a_inst=a_inst, has_cand=has_cand)
        stl = st.tolist()
        o6 = out6.tolist()
        hs0 = has_s0.tolist()
        cf, dk_, sk_ = cflag.tolist(), cdk.tolist(), csk.tolist()
        cp = c_ptr.tolist()
        evals = [None] * na
        for a in range(na):
            sa = stl[a]
            if sa == 0:
                continue
            if sa != 1:
                evals[a] = arc_eval(a)
                continue
            b6 = 6 * a
            s0 = (o6[b6 + 3], o6[b6 + 4], o6[b6 + 5]) if hs0[a] else None
            cres = None
            c0, c1 = cp[a], cp[a + 1]
            if c1 > c0 or S.vinst[S.arc_to[a]] in S.cand:
                cres = []
                for k, c in enumerate(range(c0, c1)):
                    f = cf[c]
                    if not f & 1:
                        cres.append((k, None, None))
                    else:
                        cres.append((k, dk_[c], (sk_[3 * c], sk_[3 * c + 1], sk_[3 * c + 2]) if f & 2 else None))
            evals[a] = (o6[b6], o6[b6 + 1], o6[b6 + 2], s0, cres)
        return evals

    def _lib_check(self, master, frm, to, kind, cond=""):
        """Liberty constraint arc (kind = 'setup' | 'hold') of `to` related to `frm`."""
        key = (master, frm, to, kind, cond)
        if key in self._arc_cache:
            return self._arc_cache[key]
        cell = self.lib.get(master)
        found = fallback = None
        if cell is not None:
            for a in cell.arcs:
                if a.related != frm or a.to != to or not (a.ttype or "").startswith(kind):
                    continue
                if (a.when or "") == cond:
                    found = a
                    break
                if fallback is None:
                    fallback = a
        found = found or fallback
        self._arc_cache[key] = found
        return found

    def _inst_min_slack(self, n, S):
        if not hasattr(S, "_inst_slack"):
            S._inst_slack = collections.defaultdict(lambda: np.inf)
            for v, m in enumerate(S.vinst):
                if m is not None and np.isfinite(S.slk[v]).any():
                    S._inst_slack[m] = min(S._inst_slack[m], np.nanmin(S.slk[v]))
        return S._inst_slack[n]

    def right_gaps(self):
        """Free width (dbu) to the right of every placed cell in its row (next cell or row end)."""
        rows = collections.defaultdict(list)
        for inst in self.block.getInsts():
            x, y = inst.getLocation()
            rows[y].append((x, x + inst.getMaster().getWidth(), inst))
        row_end = collections.defaultdict(lambda: None)
        for r in self.block.getRows():
            bb = r.getBBox()
            row_end[bb.yMin()] = max(row_end[bb.yMin()] or bb.xMax(), bb.xMax())
        gaps = {}
        for y, cells in rows.items():
            cells.sort(key=lambda c: c[0])
            end = row_end[y] if row_end[y] is not None else cells[-1][1]
            for i, (x0, x1, inst) in enumerate(cells):
                nxt = cells[i + 1][0] if i + 1 < len(cells) else end
                gaps[sta_name(inst.getName())] = max(nxt - x1, 0)
        # multi-row cells / overlaps are not handled: such cells simply get gap 0
        return gaps

    def candidates(self, inst):
        o = self.o
        cur = inst.getMaster().getName()
        if not getattr(o, "fit_gap", False) and not os.environ.get("SLP_CAND_SLOW"):
            # without fit_gap the list depends only on the current master and the move options
            key = (cur, o.vt_up, o.vt_down, o.vt_radius, o.size_moves, o.size_up, o.size_down)
            memo = self.__dict__.setdefault("_cand_memo", {})
            r = memo.get(key)
            if r is None:
                r = memo[key] = self._candidates(inst, cur)
            return list(r)
        return self._candidates(inst, cur)

    def _candidates(self, inst, cur):
        o = self.o
        eq = self.eq.masters_for(inst.getMaster())
        info = self.eq.info
        ci = info[cur]
        out = [cur]
        if ci["vt"] is None:
            return out
        for m in eq:
            if m == cur or m not in self.lib:
                continue
            mi = info[m]
            if mi["stem"] == ci["stem"]:
                d = mi["vt_rank"] - ci["vt_rank"]
                if (d > 0 and o.vt_up and d <= o.vt_radius) or (d < 0 and o.vt_down and -d <= o.vt_radius):
                    out.append(m)
        if o.size_moves:
            same_vt = [m for m in eq if m in self.lib and info[m]["vt"] == ci["vt"] and m != cur]
            drives = sorted({info[m]["drive"] for m in same_vt} | {ci["drive"]})
            j = drives.index(ci["drive"])
            nbr = []
            if o.size_up and j + 1 < len(drives):
                nbr.append(drives[j + 1])
            if o.size_down and j - 1 >= 0:
                nbr.append(drives[j - 1])
            gap = None
            if getattr(o, "fit_gap", False):
                gap = self._gaps.get(sta_name(inst.getName()), 0)
            for m in same_vt:
                if info[m]["drive"] in nbr and info[m]["stem"] != ci["stem"]:
                    if gap is not None and info[m]["w"] - ci["w"] > gap:
                        continue          # would overlap the right neighbour -> needs legalization
                    out.append(m)
        return out

    def build_model(self):
        """Per-arc linear delay model and per-cell candidate data on the current snapshot."""
        S, o = self.S, self.o
        g = S.g
        t_start = time.time()
        corner, t = self.corner, self.timing

        if getattr(o, "fit_gap", False):
            self._gaps = self.right_gaps()
        # T-stage scoping (opt-in SLP_T_SCOPE = slack window ps): with mu = 0 only cells on near-critical paths or
        # loading a near-critical driver can lower TNS; all other cells keep their master (smaller LP)
        scope = float(os.environ.get("SLP_T_SCOPE", "nan"))
        keep = None
        if np.isfinite(scope) and getattr(o, "mu", 0.0) == 0.0:
            vs = np.where(np.isfinite(S.slk), S.slk, np.inf).min(axis=1)
            if os.environ.get("SLP_CAND_SLOW"):
                keep = set()
                for v in range(len(g.pin_names)):
                    n = S.vinst[v]
                    if n is None:
                        continue
                    if vs[v] < scope or (S.drv[v] >= 0 and vs[S.drv[v]] < scope):
                        keep.add(n)
            else:               # same set, vectorised
                drv = np.asarray(S.drv)
                hit = vs < scope
                hit[drv >= 0] |= vs[drv[drv >= 0]] < scope
                keep = {S.vinst[v] for v in np.nonzero(hit)[0].tolist() if S.vinst[v] is not None}
        # touchable instances with >1 candidate
        S.cand = {}          # inst name -> list of masters (first = current)
        fast = not os.environ.get("SLP_CAND_SLOW")
        seen = set()         # an instance's result is the same at each of its pins: decide it once
        for v in range(len(g.pin_names)):
            n = S.vinst[v]
            if n is None or n in S.cand:
                continue
            if fast:
                if n in seen:
                    continue
                seen.add(n)
                if keep is not None and n not in keep:
                    continue     # would be cut to its current master below -> never a candidate
            inst = self.inst_by_name[n]
            if not self.touchable(self.design, inst):
                continue
            c = self.candidates(inst)
            if len(c) > 1 and getattr(o, "slack_only", False):
                # ablation: only cells whose worst pin slack is >= 0 may change (classic recovery rule)
                ws = self._inst_min_slack(n, S)
                if ws < 0:
                    c = c[:1]
            if keep is not None and n not in keep:
                c = c[:1]
            if len(c) > 1:
                S.cand[n] = c
        names = sorted(S.cand)
        S.xoff = {}
        nx = 0
        for n in names:
            S.xoff[n] = nx
            nx += len(S.cand[n])
        S.nx = nx

        # per-vertex net load (fF) for driver pins
        S.load = {}
        for u in S.sinks:
            n = S.vinst[u]
            if n is not None:
                it = self.inst_by_name[n].findITerm(S.vpin[u])
                net = it.getNet() if it is not None else None
            else:
                bt = self.bterm_by_name.get(S.vpin[u])
                net = bt.getNet() if bt is not None else None
            if net is not None:
                S.load[u] = t.getNetCap(net, corner, t.Max) * 1e15

        # load terms: for a driver vertex u, list of (x index, delta cap fF) of its sinks
        S.load_terms = collections.defaultdict(list)
        for u, sinks in S.sinks.items():
            for v in sinks:
                n = S.vinst[v]
                if n is None or n not in S.cand:
                    continue
                cands = S.cand[n]
                pin = S.vpin[v]
                c0 = self.lib[cands[0]].pins.get(pin, {}).get("cap", 0.0)
                for k, m in enumerate(cands[1:], start=1):
                    dc = self.lib[m].pins.get(pin, {}).get("cap", c0) - c0
                    if dc != 0.0:
                        S.load_terms[u].append((S.xoff[n] + k, dc))

        # arc-level model
        na = len(S.arc_d)
        S.__dict__.pop("_own_flat", None)
        S.arc_own = [None] * na          # list of (x index, delta delay)
        S.arc_dS = np.zeros(na)          # d delay / d input slew (calibrated)
        S.arc_dC = np.zeros(na)          # d delay / d load      (calibrated)
        S.invalid = set()
        out_slew = {}                    # (out vertex, trf) -> {k: model slew} per candidate
        out_slew_dC = {}
        S.n_uncal = 0

        def arc_eval(a):
            """NLDM lookups of arc a for the current master and every candidate (pure function of the snapshot)."""
            u, v = S.arc_from[a], S.arc_to[a]
            n = S.vinst[v]
            if n is None:
                return None
            inst = self.inst_by_name[n]
            cur = inst.getMaster().getName()
            frf, trf = S.arc_frf[a], S.arc_trf[a]
            sin = S.slew[u, frf]
            if not np.isfinite(sin):
                sin = S.slew[u, 1 - frf] if np.isfinite(S.slew[u, 1 - frf]) else 10.0
            cl = S.load.get(v, 0.0)
            la = self._lib_arc(cur, S.vpin[u], S.vpin[v], S.arc_sense[a], S.arc_cond[a])
            if la is None:
                return None
            dname = "cell_rise" if trf == RISE else "cell_fall"
            sname = "rise_transition" if trf == RISE else "fall_transition"
            if dname not in la.tables:
                return None
            d0, ds, dc = libmod.lut(la.tables[dname], sin, cl)
            s0 = libmod.lut(la.tables[sname], sin, cl) if sname in la.tables else None
            cres = None
            if n in S.cand:
                cres = []
                for k, m in enumerate(S.cand[n]):
                    lk = self._lib_arc(m, S.vpin[u], S.vpin[v], S.arc_sense[a], S.arc_cond[a])
                    if lk is None or dname not in lk.tables:
                        cres.append((k, None, None))
                        continue
                    dk = libmod.lut(lk.tables[dname], sin, cl)[0]
                    sk = libmod.lut(lk.tables[sname], sin, cl) if sname in lk.tables else None
                    cres.append((k, dk, sk))
            return d0, ds, dc, s0, cres

        procs = n_procs("timing", len(S.cand))
        if procs > 1:
            arcs = list(range(na))
            evals = [e for part in fork_map(lambda ch: [arc_eval(a) for a in ch],
                                            chunks_by_weight(arcs, lambda a: 1, procs)) for e in part]
        elif getattr(libmod._fastlut, "arcs_eval", None) is not None and not os.environ.get("SLP_ARCS_SLOW"):
            F = self._arc_evals_c(S, arc_eval, raw=True)  # same values, one C call (fastlut.arcs_eval)
            if (F["st"] >= 2).any() or os.environ.get("SLP_ARCS_NOFUSE"):
                evals = self._arc_evals_c(S, arc_eval)
            else:
                evals = "fused"
                self._merge_arcs_fused(S, F, out_slew, out_slew_dC)
        else:
            evals = None
        for a in (range(na) if evals != "fused" else ()):
            e = evals[a] if evals is not None else arc_eval(a)
            if e is None:
                continue
            d0, ds, dc, s0, cres = e
            v = S.arc_to[a]
            n = S.vinst[v]
            trf = S.arc_trf[a]
            dsta = S.arc_d[a]
            if d0 > 1.0 and 0.5 <= dsta / d0 <= 2.0:
                r = dsta / d0
            else:
                r = 1.0
                S.n_uncal += 1
            S.arc_dS[a] = r * ds
            S.arc_dC[a] = r * dc
            key = (v, trf)
            if cres is not None:
                own = []
                for k, dk, sk in cres:
                    if dk is None:
                        S.invalid.add(S.xoff[n] + k)          # no matching arc: forbid candidate
                        continue
                    if k > 0:
                        own.append((S.xoff[n] + k, r * (dk - d0)))
                    if sk is not None:
                        prev = out_slew.setdefault(key, {})
                        prev[k] = max(prev.get(k, -1e9), sk[0])
                        if k == 0:
                            out_slew_dC[key] = max(out_slew_dC.get(key, 0.0), sk[2])
                S.arc_own[a] = own
            elif s0 is not None:
                out_slew.setdefault(key, {})
                out_slew_dC[key] = max(out_slew_dC.get(key, 0.0), s0[2])

        # trust region: the linear model is unreliable for large slow-downs (heavy loads, extrapolated
        # NLDM tables; e.g. INVx2->INVx1 on a buffer-tree net: -460 ps exact). Forbid candidates whose
        # own arc delay or output slew grows by more than max(abs, rel * current).
        tr_abs, tr_rel = getattr(o, "tr_abs", None), getattr(o, "tr_rel", None)
        if tr_abs is not None:
            # clk->Q arcs are exempt: their model is near-exact (MAE 0.03 ps) and flip-flop Vt-up moves
            # (+20..25 ps clk->Q) carry most of the power savings
            if "_own_flat" in S.__dict__ and not os.environ.get("SLP_TR_SLOW"):
                # the same test over the flat own terms, in arc order (same set insertion order)
                st_, en_, oxi, odd = S._own_flat
                has = st_ >= 0
                oa = np.repeat(np.nonzero(has)[0], (en_ - st_)[has])
                clk = np.fromiter((rl_ == "Reg Clk to Q" for rl_ in S.arc_role), dtype=bool, count=na)
                y = tr_rel * np.asarray(S.arc_d, dtype=np.float64)
                lim = np.where(y > tr_abs, y, tr_abs)        # Python's max(tr_abs, y): tr_abs unless y > tr_abs
                bad = ~clk[oa] & (odd > lim[oa])
                S.invalid.update(oxi[bad].tolist())
            else:
                for a in range(na):
                    if S.arc_role[a] == "Reg Clk to Q":
                        continue
                    for xi, dd in (S.arc_own[a] or ()):
                        if dd > max(tr_abs, tr_rel * S.arc_d[a]):
                            S.invalid.add(xi)
            seq_out = {S.arc_to[a] for a in range(na) if S.arc_role[a] == "Reg Clk to Q"}
            for (v, trf), dct in out_slew.items():
                n = S.vinst[v]
                if n not in S.cand or 0 not in dct or v in seq_out:
                    continue
                for k, sk in dct.items():
                    if k > 0 and sk - dct[0] > max(tr_abs, tr_rel * dct[0]):
                        S.invalid.add(S.xoff[n] + k)
        # output-slew change per candidate (calibrated) -> slew terms for downstream arcs
        S.slew_terms = {}                # (driver vertex, rf) -> list of (x index, delta slew ps)
        S.slew_dC = {}
        for (v, trf), dct in out_slew.items():
            n = S.vinst[v]
            ssta = S.slew[v, trf]
            S.slew_dC[(v, trf)] = out_slew_dC.get((v, trf), 0.0)
            if n not in S.cand or 0 not in dct or not np.isfinite(ssta):
                continue
            rs = ssta / dct[0] if dct[0] > 1.0 and 0.5 <= ssta / dct[0] <= 2.0 else 1.0
            S.slew_dC[(v, trf)] *= rs
            terms = []
            for k, sk in dct.items():
                if k > 0:
                    terms.append((S.xoff[n] + k, rs * (sk - dct[0])))
            S.slew_terms[(v, trf)] = terms

        # leakage per candidate (nW), calibrated to OpenSTA's state-dependent value
        S.leak = np.zeros(nx)
        S.area = np.zeros(nx)
        S.footprint_change = np.zeros(nx, dtype=bool)
        S.is_move = np.zeros(nx)
        # ICCAD: _power_model overwrites S.leak of every cell whose master is in the library -> skip their
        # OpenSTA leakage query (39% of this function); the values are unchanged
        pw_overwrites = self.iccad and not getattr(o, "skip_power", False)
        for n, cands in S.cand.items():
            S.is_move[S.xoff[n] + 1:S.xoff[n] + len(cands)] = 1.0
            inst = self.inst_by_name[n]
            l_lib = self.lib[cands[0]].leak / 1000.0
            if pw_overwrites and cands[0] in self.lib:
                ratio = 1.0
            else:
                l_sta = self.leak_nw(inst)
                ratio = l_sta / l_lib if l_lib > 0 else 1.0
            for k, m in enumerate(cands):
                S.leak[S.xoff[n] + k] = ratio * self.lib[m].leak / 1000.0
                S.area[S.xoff[n] + k] = self.lib[m].area
                S.footprint_change[S.xoff[n] + k] = not self.eq.same_footprint(m, cands[0])

        # setup-time change of candidate capture flip-flops: (D vertex, rf) -> {x index: d setup ps}
        S.setup_terms = {}
        for (u, v, frf, trf, d0, cond) in getattr(S, "setup", ()):
            n = S.vinst[v]
            if n is None or n not in S.cand:
                continue
            sD, sC = S.slew[v, trf], S.slew[u, frf]
            if not (np.isfinite(sD) and np.isfinite(sC)):
                continue
            tname = "rise_constraint" if trf == RISE else "fall_constraint"
            cands = S.cand[n]
            base = self._lib_check(cands[0], S.vpin[u], S.vpin[v], "setup", cond)
            if base is None or tname not in base.tables:
                continue
            b0 = libmod.lut(base.tables[tname], sD, sC)[0]
            dct = S.setup_terms.setdefault((v, trf), {})
            for k, m in enumerate(cands[1:], start=1):
                lk = self._lib_check(m, S.vpin[u], S.vpin[v], "setup", cond)
                if lk is None or tname not in lk.tables:
                    S.invalid.add(S.xoff[n] + k)
                    continue
                dk = libmod.lut(lk.tables[tname], sD, sC)[0] - b0
                xi = S.xoff[n] + k
                dct[xi] = max(dct.get(xi, -1e9), dk)
        S.setup_terms = {key: list(d.items()) for key, d in S.setup_terms.items()}
        # mu == 0 (T stage): the LP objective is mu * S.leak + move cost, so the power costs cannot change the LP;
        # skip the power model there (SLP_T_NOPOWER=0 restores it)
        t_nopower = getattr(o, "mu", 0.0) == 0.0 and os.environ.get("SLP_T_NOPOWER", "1") == "1"
        if self.iccad and not getattr(o, "skip_power", False) and not t_nopower:
            self._power_model(S)
        S.model_seconds = time.time() - t_start
        return S

    def _power_model(self, S):
        """S.leak := per-candidate total-power cost (nW): OpenSTA-replica internal power of the cell
        (calibrated per instance), leakage, fan-in switching + fan-in driver internal power (load
        change), fan-out internal power (output-slew change)."""
        import iccad_power as ip
        t0 = time.time()
        ip.refresh_flags()
        if os.environ.get("SLP_FRESH_ACT"):                    # activities depend on the current cells: re-read
            sta_graph._rsgraph.invalidate_activities()
            self._act_cache = None
        if getattr(self, "_act_cache", None) is None:          # first snapshot: activities + instance powers
            inst_pw, act, _ = ip.dump(self.design, osp.join(self.workdir, "power.txt"))
            self._act_cache = act
        else:                                                   # activities unchanged by sizing: powers only
            inst_pw = ip.dump_inst_power(self.design, osp.join(self.workdir, "power.txt"))
            act = self._act_cache
        if ip.LAST_TOTAL_W is not None and not self.dirty:      # the same pass gave the exact design total
            self._pw_cache = ip.LAST_TOTAL_W * 1e9
            self._pw_cache_ver = self.__dict__.get("_state_ver", 0)
        if not os.environ.get("SLP_PWC_OFF") and not os.environ.get("SLP_PW_SLOW") and not os.environ.get("SLP_PW_C_OFF"):
            if self._power_model_c(S, inst_pw, act, ip):
                S.power_model_seconds = time.time() - t0
                return
        pins_of = collections.defaultdict(list)
        for v, n in enumerate(S.vinst):
            if n is not None:
                pins_of[n].append(v)
        lib = self.lib
        ctx_cache = {}

        def ctx_of(n):
            c = ctx_cache.get(n)
            if c is not None:
                return c
            c = {}
            for v in pins_of.get(n, ()):
                a = act.get(S.g.pin_names[v])
                if a is None:
                    continue
                sl = tuple(float(x) if np.isfinite(x) else None for x in S.slew[v])
                c[S.vpin[v]] = dict(dens=a[0], duty=a[1], slew=sl, load=S.load.get(v, 0.0))
            ctx_cache[n] = c
            return c

        # per instance: duties depend only on its pins' activities (read once per run, unchanged by sizing) ->
        # shared by all candidates and kept across iterations
        duty_caches = self.__dict__.setdefault("_duty_caches", {})
        base_cache = {}           # per instance: internal power of its current master in its own context

        ipf = ip.internal_power if os.environ.get("SLP_PW_SLOW") else ip.internal_power_fast   # same values

        use_c = ipf is ip.internal_power_fast and not os.environ.get("SLP_PW_C_OFF")
        arrs_cache = {}

        def pmodel(n, master, ctx=None, dc=None, load_pin=None, slew_pin=None):
            """internal power of n with master; load_pin / slew_pin: n's context with that pin's load + 1 fF /
            slews + 1 ps (built here for the Python path; the C path applies it in place, same value)."""
            if dc is None:
                dc = duty_caches.setdefault(n, {})
            if use_c and ctx is None:
                a = arrs_cache.get(n)
                if a is None:
                    a = arrs_cache[n] = ip.ctx_arrays(ctx_of(n))
                r = ip.internal_power_c(lib[master], ctx_of(n), dc, a, load_pin, slew_pin)
                if r is not None:
                    return r
            c = ctx if ctx is not None else ctx_of(n)
            if load_pin is not None:
                c = dict(c)
                c[load_pin] = dict(c[load_pin], load=c[load_pin]["load"] + 1.0)
            if slew_pin is not None:
                c = dict(c)
                pc = c[slew_pin]
                c[slew_pin] = dict(pc, slew=(pc["slew"][0] + 1.0, pc["slew"][1] + 1.0))
            return ipf(lib[master], c, dc)

        def base(n):
            b = base_cache.get(n)
            if b is None:
                b = base_cache[n] = pmodel(n, self.inst_by_name[n].getMaster().getName())
            return b

        ratio_cache = {}

        def ratio(n):
            r = ratio_cache.get(n)
            if r is None:
                cur = self.inst_by_name[n].getMaster().getName()
                pm = base(n) if cur in lib else 0.0
                ps = inst_pw.get(n, (0.0,))[0]
                r = ps / pm if pm > 1e-15 and 0.5 <= ps / pm <= 2.0 else 1.0
                ratio_cache[n] = r
            return r

        dPdC, dPds = {}, {}

        def d_load(v):                 # W per fF of extra load at output vertex v (current master)
            if v not in dPdC:
                n = S.vinst[v]
                cur = self.inst_by_name[n].getMaster().getName()
                c = ctx_of(n)
                if cur not in lib or S.vpin[v] not in c:
                    dPdC[v] = 0.0
                else:
                    dPdC[v] = ratio(n) * (pmodel(n, cur, load_pin=S.vpin[v]) - base(n))
            return dPdC[v]

        def d_slew(v):                 # W per ps of extra input slew at sink vertex v (current master)
            if v not in dPds:
                n = S.vinst[v]
                cur = self.inst_by_name[n].getMaster().getName()
                c = ctx_of(n)
                pc = c.get(S.vpin[v])
                if cur not in lib or pc is None or pc["slew"][0] is None or pc["slew"][1] is None:
                    dPds[v] = 0.0
                else:
                    dPds[v] = ratio(n) * (pmodel(n, cur, slew_pin=S.vpin[v]) - base(n))
            return dPds[v]

        procs = n_procs("power", len(S.cand))

        def fan_out_of(mine=None):
            # fan-out term needs the candidate output-slew changes: (x index) -> sum_sinks dP/ds * dslew.
            # The terms of key (q, rf) all belong to q's instance, so restricting to a set of instances
            # (`mine`, one worker) keeps every x index's additions and their order unchanged.
            fan_out = collections.defaultdict(float)
            for (q, trf), terms in S.slew_terms.items():
                if mine is not None and S.vinst[q] not in mine:
                    continue
                g = sum(d_slew(s) for s in S.sinks.get(q, ()) if S.vinst[s] is not None)
                if g == 0.0:
                    continue
                for xi, dsl in terms:
                    fan_out[xi] += 0.5 * g * dsl          # each rf carries half of the transitions
            return fan_out
        fan_out = fan_out_of() if procs == 1 else None
        nW = 1e9
        S.pw_parts = {}

        def cost_of(n, cands, fan_out):     # [(x index, total-power cost nW)] of one instance's candidates
            res = []
            cur = cands[0]
            if cur not in lib:
                return res
            c = ctx_of(n)
            r = ratio(n)
            ps = inst_pw.get(n, (0.0, 0.0, 0.0))
            l_lib = lib[cur].leak
            in_pins = [v for v in pins_of[n] if S.drv[v] >= 0 and lib[cur].pins.get(S.vpin[v], {}).get("dir") == "input"]
            for k, m in enumerate(cands):
                xi = S.xoff[n] + k
                p_int = r * (base(n) if k == 0 else pmodel(n, m))
                p_leak = ps[2] * (lib[m].leak / l_lib) if l_lib > 0 else ps[2]
                p_in = 0.0
                if k > 0:
                    for v in in_pins:
                        d = S.drv[v]
                        if S.vinst[d] is None:
                            continue                 # port-driven net: OpenSTA charges no switching power
                        pin = S.vpin[v]
                        dcap = lib[m].pins.get(pin, {}).get("cap", 0.0) - lib[cur].pins.get(pin, {}).get("cap", 0.0)
                        if dcap == 0.0:
                            continue
                        dens = act.get(S.g.pin_names[d], (0.0, 0.0))[0]
                        p_in += 0.5 * ip.VDD ** 2 * dens * dcap * 1e-15 + d_load(d) * dcap
                res.append((xi, (p_int + p_leak + p_in + fan_out.get(xi, 0.0)) * nW))
            return res

        items = list(S.cand.items())
        if procs > 1:
            def work(ch):
                fo = fan_out_of({n for n, _ in ch})
                return [cost_of(n, cands, fo) for n, cands in ch]
            parts = fork_map(work, chunks_by_weight(items, lambda it: len(it[1]), procs))
        else:
            parts = [[cost_of(n, cands, fan_out) for n, cands in items]]
        for part in parts:
            for res in part:
                for xi, val in res:
                    S.leak[xi] = val
        S.power_model_seconds = time.time() - t0

    def _power_model_c(self, S, inst_pw, act, ip):
        """_power_model's candidate costs computed by fastlut.pw_assemble (same values, same order of every sum;
        independent internal-power evaluations in parallel). Static per-instance data (pins, context slots, pin ids,
        activities) is cached while the vertex -> instance map and the activities are unchanged; plans and duty
        vectors are registered in C once. Returns False (caller uses the Python path) if the C path is unavailable or
        a table lookup needs the numpy path."""
        fl = libmod._fastlut
        if fl is None or not hasattr(fl, "pw_assemble"):
            return False
        lib = self.lib
        V = len(S.g.pin_names)
        vc = self.__dict__.get("_vname_cache")
        skey = (id(vc[1]) if vc else None, id(act), V)
        st = self.__dict__.get("_pwc_static")
        if st is None or st["key"] != skey:
            pins_of = collections.defaultdict(list)
            for v, n in enumerate(S.vinst):
                if n is not None:
                    pins_of[n].append(v)
            inames = list(pins_of)
            iid = {n: i for i, n in enumerate(inames)}
            pid = self.__dict__.setdefault("_pwc_pinid", {})
            v_inst = np.full(V, -1, dtype=np.int64)
            v_slot = np.full(V, -1, dtype=np.int64)
            v_pinid = np.zeros(V, dtype=np.int64)
            v_densact = np.zeros(V, dtype=np.float64)
            names = S.g.pin_names
            for v in range(V):
                a = act.get(names[v])
                v_densact[v] = a[0] if a is not None else 0.0
            i_ptr = [0]; i_slotv = []; s_dens = []; i_pinptr = [0]; i_pinv = []; keys_of = []; duty_ctx = []
            for i, n in enumerate(inames):
                vs = pins_of[n]
                for v in vs:
                    v_inst[v] = i
                    pn = S.vpin[v]
                    j = pid.get(pn)
                    if j is None:
                        j = pid[pn] = len(pid)
                    v_pinid[v] = j
                i_pinv.extend(vs)
                i_pinptr.append(len(i_pinv))
                ctxv = [(S.vpin[v], v) for v in vs if act.get(names[v]) is not None]
                ctxp = {}
                for pn, v in ctxv:
                    ctxp[pn] = v                       # ctx_of keeps the last vertex of a pin name
                order = sorted(ctxp)
                for k, pn in enumerate(order):
                    v = ctxp[pn]
                    v_slot[v] = k
                    i_slotv.append(v)
                    s_dens.append(act[names[v]][0])
                i_ptr.append(len(i_slotv))
                keys_of.append(frozenset(order))
                duty_ctx.append({pn: {"duty": act[names[ctxp[pn]]][1]} for pn in order})
            # vertices that are not the kept slot vertex of their pin name keep slot -1 only if their pin name is
            # absent from the context; others map to the slot of the same pin name (ctx is keyed by pin name)
            for i, n in enumerate(inames):
                pos = {S.vpin[i_slotv[k]]: k - i_ptr[i] for k in range(i_ptr[i], i_ptr[i + 1])}
                for v in pins_of[n]:
                    v_slot[v] = pos.get(S.vpin[v], -1)
            masters = list(lib)
            mid = {m: k for k, m in enumerate(masters)}
            st = self._pwc_static = dict(
                key=skey, inames=inames, iid=iid, v_inst=v_inst, v_slot=v_slot, v_pinid=v_pinid, v_densact=v_densact,
                i_ptr=np.array(i_ptr, dtype=np.int64), i_slotv=np.array(i_slotv, dtype=np.int64),
                s_dens=np.array(s_dens, dtype=np.float64), i_pinptr=np.array(i_pinptr, dtype=np.int64),
                i_pinv=np.array(i_pinv, dtype=np.int64), keys_of=keys_of, duty_ctx=duty_ctx, mid=mid, masters=masters)
        # master tables (pin-name ids may have grown)
        pid = self._pwc_pinid
        NP = max(len(pid), 1)
        mt = self.__dict__.get("_pwc_mtab")
        if mt is None or mt[0] != (len(st["masters"]), NP):
            cap = np.zeros(len(st["masters"]) * NP)
            isin = np.zeros(len(st["masters"]) * NP, dtype=np.uint8)
            for m, k in st["mid"].items():
                for pn, info in lib[m].pins.items():
                    j = pid.get(pn)
                    if j is not None:
                        cap[k * NP + j] = info.get("cap", 0.0)
                        isin[k * NP + j] = 1 if info.get("dir") == "input" else 0
            mt = self._pwc_mtab = ((len(st["masters"]), NP), cap, isin)
        cap, isin = mt[1], mt[2]
        duty_caches = self.__dict__.setdefault("_duty_caches", {})
        pids = self.__dict__.setdefault("_pwc_planid", {})

        def ids(n, i, m):
            """(plan id, duty id) of instance n with master m (registered once)."""
            cell = lib[m]
            keys = st["keys_of"][i]
            pk = (m, keys)
            pl = pids.get(pk)
            T, dks, _slot = ip._plan(cell, keys)
            if pl is None:
                pl = pids[pk] = fl.reg_plan(np.ascontiguousarray(T, dtype=np.int64))
            dc = duty_caches.setdefault(n, {})
            dk = ("duty_id", m)
            du = dc.get(dk)
            if du is None:
                dv = ip._duty_vec(cell, st["duty_ctx"][i], dc, dks)
                du = dc[dk] = fl.reg_duty(np.ascontiguousarray(dv, dtype=np.float64))
            return pl, du
        inames = st["inames"]
        I = len(inames)
        i_curplan = np.full(I, -1, dtype=np.int64)
        i_curduty = np.zeros(I, dtype=np.int64)
        i_psint = np.zeros(I); i_psleak = np.zeros(I); i_curleak = np.zeros(I)
        i_curm = np.zeros(I, dtype=np.int64)
        mid = st["mid"]
        for i, n in enumerate(inames):
            cur = self.inst_by_name[n].getMaster().getName()
            ps = inst_pw.get(n, (0.0, 0.0, 0.0))
            i_psint[i] = inst_pw.get(n, (0.0,))[0]
            i_psleak[i] = ps[2]
            if cur in lib:
                pl, du = ids(n, i, cur)
                i_curplan[i], i_curduty[i] = pl, du
                i_curleak[i] = lib[cur].leak
                i_curm[i] = mid[cur]
        c_inst, c_ptr, k_plan, k_duty, k_leak, k_m, k_xi = [], [0], [], [], [], [], []
        iid = st["iid"]
        for n, cands in S.cand.items():
            i = iid[n]
            c_inst.append(i)
            ok = cands[0] in lib
            for k, m in enumerate(cands):
                if ok and k > 0:
                    pl, du = ids(n, i, m)
                else:
                    pl, du = 0, 0
                k_plan.append(pl); k_duty.append(du)
                k_leak.append(lib[m].leak if ok else 0.0)
                k_m.append(mid[m] if ok else 0)
                k_xi.append(S.xoff[n] + k)
            c_ptr.append(len(k_xi))
        sl = np.asarray(S.slew, dtype=np.float64)
        v_sr = np.where(np.isfinite(sl[:, 0]), sl[:, 0], np.nan)
        v_sf = np.where(np.isfinite(sl[:, 1]), sl[:, 1], np.nan)
        v_ld = np.zeros(V)
        for v, cv in S.load.items():
            v_ld[v] = cv
        a64 = lambda x: np.ascontiguousarray(x, dtype=np.int64)
        f64 = lambda x: np.ascontiguousarray(x, dtype=np.float64)
        nx = int(S.nx)
        out = np.zeros(nx)
        done = np.zeros(nx, dtype=np.uint8)
        scratch = np.zeros(2 * max(I, 1))
        rc = fl.pw_assemble(st["i_ptr"], st["i_slotv"], i_curplan, i_curduty, i_psint, i_psleak, i_curleak,
                            st["i_pinptr"], st["i_pinv"], i_curm, st["v_inst"], st["v_slot"], a64(S.drv), v_sr, v_sf,
                            v_ld, st["v_densact"], st["v_pinid"], st["s_dens"], a64(c_inst), a64(c_ptr), a64(k_plan),
                            a64(k_duty), f64(k_leak), a64(k_m), a64(k_xi), f64(cap), np.ascontiguousarray(isin), out,
                            done, scratch, int(NP), float(ip.VDD ** 2), S.slew_terms, S.sinks)
        if rc != 0:
            log("power model: C path needs the Python path (%s)", rc)
            return False
        S.pw_parts = {}
        for xi in np.nonzero(done)[0].tolist():
            S.leak[xi] = float(out[xi])
        return True

    # ------------------------------------------------------------------------------------------
    # LP
    # ------------------------------------------------------------------------------------------
    def build_lp(self, mode):
        S, o = self.S, self.o
        V = len(S.g.pin_names)
        nx = S.nx
        # arrival variables at every vertex that is the target of a cell arc
        avar = -np.ones((V, 2), dtype=np.int64)
        tgt = np.unique(S.arc_to)
        if os.environ.get("SLP_LPBUILD_SLOW"):
            na_var = 0
            for v in tgt:
                for rf in (0, 1):
                    avar[v, rf] = nx + na_var
                    na_var += 1
        else:                            # same numbering: (v, rf) of the i-th target -> nx + 2 i + rf
            na_var = 2 * len(tgt)
            avar[tgt, 0] = nx + 2 * np.arange(len(tgt), dtype=np.int64)
            avar[tgt, 1] = avar[tgt, 0] + 1
        nvar = nx + na_var
        rows, cols, vals, rhs = [], [], [], []
        rkeys = []                       # stable row names (LP warm start across iterations)
        PN = S.g.pin_names
        r = 0

        def expr(u, rf):
            """arrival(u, rf) = a0(u, rf) + [delta var]   ->  (var or -1, a0).  None if not timed."""
            d = S.drv[u]
            base = d if d >= 0 else u
            a0 = S.arrm[u, rf]
            if not np.isfinite(a0):
                return None
            if avar[base, rf] >= 0:
                return avar[base, rf], a0
            return -1, a0

        gamma = o.model_margin
        eps_c = 1e-5
        self.arc_row = np.full(len(S.arc_d), -1, dtype=np.int64)
        fast = not os.environ.get("SLP_LPBUILD_SLOW")
        if fast:
            # arc rows built with numpy: same rows, same triplets in the same order, same values (see the loop below)
            na = len(S.arc_d)
            at, af = np.asarray(S.arc_to, dtype=np.int64), np.asarray(S.arc_from, dtype=np.int64)
            atrf, afrf = np.asarray(S.arc_trf, dtype=np.int64), np.asarray(S.arc_frf, dtype=np.int64)
            drv = np.asarray(S.drv, dtype=np.int64)
            ok = np.isfinite(S.slk[at, atrf]) | bool(o.keep_unconstrained)
            a0u = S.arrm[af, afrf]
            ok &= np.isfinite(a0u) & np.isfinite(S.arrm[at, atrf])
            base = np.where(drv[af] >= 0, drv[af], af)
            var_u = avar[base, afrf]
            kept = np.nonzero(ok)[0]
            nk = len(kept)
            self.arc_row[kept] = np.arange(nk)
            const = a0u[kept] + np.asarray(S.arc_d, dtype=np.float64)[kept] - S.arrm[at[kept], atrf[kept]]
            ra, rk, rx, rv = self._arc_terms_raw()
            tm = ok[ra]
            ra, rk, rx, rv = ra[tm], rk[tm], rx[tm], rv[tm]
            am = o.abs_margin
            tval = np.where(rk == 0, np.where(rv > 0, rv * (1 + gamma) + am, rv * (1 - gamma)),
                            np.where(rv > 0, rv * (1 + gamma), rv * (1 - gamma)))
            hu = (var_u[kept] >= 0).astype(np.int64)
            nterm = np.bincount(ra, minlength=na)[kept]
            cnt = hu + 1 + nterm
            start = np.zeros(nk + 1, dtype=np.int64)
            np.cumsum(cnt, out=start[1:])
            tot = int(start[-1])
            R = np.empty(tot, dtype=np.int64)
            C = np.empty(tot, dtype=np.int64)
            Vv = np.empty(tot, dtype=np.float64)
            rid = np.arange(nk, dtype=np.int64)
            R[:] = np.repeat(rid, cnt)
            pu = start[:-1][hu == 1]
            C[pu] = var_u[kept][hu == 1]
            Vv[pu] = 1.0
            pv = start[:-1] + hu
            C[pv] = avar[at[kept], atrf[kept]]
            Vv[pv] = -1.0
            if len(ra):
                row_of_arc = self.arc_row[ra]
                first = np.zeros(len(ra), dtype=bool)
                first[0] = True
                first[1:] = ra[1:] != ra[:-1]
                grp = np.cumsum(first) - 1
                gstart = np.nonzero(first)[0]
                j = np.arange(len(ra)) - gstart[grp]
                pt = start[row_of_arc] + hu[row_of_arc] + 1 + j
                C[pt] = rx
                Vv[pt] = tval
            r = nk
            arc_R, arc_C, arc_V = R, C, Vv
            rhs = (-const).tolist()
            if os.environ.get("SLP_LP_WARM") or os.environ.get("SLP_LP_DUMP"):
                rkeys = [("arc", PN[S.arc_from[a]], PN[S.arc_to[a]], S.arc_frf[a], S.arc_trf[a], S.arc_cond[a])
                         for a in kept.tolist()]
            else:
                rkeys = [("arc",)] * nk
        # arc rows (offset form):  da_u + dd(x) - da_v <= a0_v - a0_u - d0  (= arc slack >= 0)
        for a in (range(len(S.arc_d)) if not fast else ()):
            v, trf = S.arc_to[a], S.arc_trf[a]
            if not np.isfinite(S.slk[v, trf]) and not o.keep_unconstrained:
                continue
            ex = expr(S.arc_from[a], S.arc_frf[a])
            if ex is None or not np.isfinite(S.arrm[v, trf]):
                continue
            var_u, a0u = ex
            const = a0u + S.arc_d[a] - S.arrm[v, trf]      # <= 0 at the anchor
            self.arc_row[a] = r
            if var_u >= 0:
                rows.append(r); cols.append(var_u); vals.append(1.0)
            rows.append(r); cols.append(avar[v, trf]); vals.append(-1.0)
            own = S.arc_own[a]
            if own:
                am = o.abs_margin
                for xi, dd in own:
                    rows.append(r); cols.append(xi); vals.append(dd * (1 + gamma) + am if dd > 0 else dd * (1 - gamma))
            dC = S.arc_dC[a]
            if dC != 0.0:
                for xi, dc in S.load_terms.get(v, ()):
                    c = dC * dc
                    rows.append(r); cols.append(xi); vals.append(c * (1 + gamma) if c > 0 else c * (1 - gamma))
            dS = S.arc_dS[a]
            if dS != 0.0:
                u = S.arc_from[a]
                du = S.drv[u] if S.drv[u] >= 0 else u
                for xi, ds in S.slew_terms.get((du, S.arc_frf[a]), ()):
                    c = dS * ds
                    rows.append(r); cols.append(xi); vals.append(c * (1 + gamma) if c > 0 else c * (1 - gamma))
            rhs.append(-const)
            rkeys.append(("arc", PN[S.arc_from[a]], PN[S.arc_to[a]], S.arc_frf[a], trf, S.arc_cond[a]))
            r += 1
        n_arc_rows = r

        # endpoint rows
        nt = 0
        tvar0 = nvar
        ep_used = []
        am = o.abs_margin
        for (v, rat) in S.ep:
            ok = False
            for rf in (0, 1):
                if not np.isfinite(rat[rf]):
                    continue
                ex = expr(v, rf)
                st = S.setup_terms.get((v, rf), ())
                if ex is None or (ex[0] < 0 and not st):
                    continue
                var, a0 = ex

                def lhs():
                    # arrival change + setup change of the capture flip-flop (required time moves)
                    if var >= 0:
                        rows.append(r); cols.append(var); vals.append(1.0)
                    for xi, ds in st:
                        rows.append(r); cols.append(xi); vals.append(ds * (1 + gamma) + am if ds > 0 else ds * (1 - gamma))
                if mode == "P":
                    lhs()
                    rhs.append(max(rat[rf] - a0 - o.p_margin, 0.0))
                    rkeys.append(("ep", PN[v], rf))
                    r += 1
                else:
                    lhs()
                    rows.append(r); cols.append(tvar0 + nt); vals.append(-1.0)
                    rhs.append(rat[rf] - a0)
                    rkeys.append(("ep", PN[v], rf))
                    r += 1
                    ok = True
                    s0 = rat[rf] - a0
                    if o.pass_guard > 0 and s0 >= 0:
                        # endpoints that pass now keep min(slack, guard): no new violations
                        lhs()
                        rhs.append(max(s0 - o.pass_guard, 0.0))
                        rkeys.append(("guard", PN[v], rf))
                        r += 1
            if ok:
                ep_used.append(v)
                nt += 1
        nvar += nt
        wvar = -1
        if mode != "P" and o.beta > 0 and nt > 0:
            wvar = nvar
            nvar += 1
            for j in range(nt):
                rows.append(r); cols.append(tvar0 + j); vals.append(1.0)
                rows.append(r); cols.append(wvar); vals.append(-1.0)
                rhs.append(0.0)
                rkeys.append(("w", PN[ep_used[j]]))
                r += 1

        # DRV rows (soft): output slew and net cap of drivers whose slew/load can change
        drv_rows = []
        sig0 = nvar
        nsig = 0
        if o.rho > 0:
            for (v, trf), terms in list(S.slew_terms.items()) + [((u, rf), []) for u in S.load_terms for rf in (0, 1)]:
                ssta = S.slew[v, trf]
                if not np.isfinite(ssta):
                    continue
                lt = S.load_terms.get(v, ())
                if not terms and not lt:
                    continue
                lim = self._slew_limit(v)
                if lim is None:
                    continue
                deg = max([S.slew[s, trf] - ssta for s in S.sinks.get(v, []) if np.isfinite(S.slew[s, trf])] or [0.0])
                cap_room = lim - ssta - deg
                if cap_room > o.drv_window * lim:
                    # far from the limit: only constrain if a large slew increase is possible
                    worst = sum(max(dd, 0) for _, dd in terms) + S.slew_dC.get((v, trf), 0.0) * sum(max(dc, 0) for _, dc in lt)
                    if worst < cap_room:
                        continue
                for xi, dd in terms:
                    rows.append(r); cols.append(xi); vals.append(dd)
                sdc = S.slew_dC.get((v, trf), 0.0)
                for xi, dc in lt:
                    rows.append(r); cols.append(xi); vals.append(sdc * dc)
                rows.append(r); cols.append(sig0 + nsig); vals.append(-1.0)
                rhs.append(cap_room)
                rkeys.append(("drv", PN[v], trf))
                drv_rows.append((v, trf))
                r += 1
                nsig += 1
        nvar += nsig

        # objective
        c = np.zeros(nvar)
        c[:nx] = o.mu * S.leak + o.move_cost * S.is_move
        # area / footprint cost (placement perturbation risk)
        c[:nx] += o.size_cost * S.footprint_change
        if mode != "P":
            c[tvar0:tvar0 + nt] = 1.0
            if wvar >= 0:
                c[wvar] = o.beta
        if nsig:
            c[sig0:sig0 + nsig] = o.rho

        vals = np.array(vals, dtype=np.float64)
        rows = np.array(rows, dtype=np.int64)
        cols = np.array(cols, dtype=np.int64)
        if fast:
            vals = np.concatenate([arc_V, vals])
            rows = np.concatenate([arc_R, rows])
            cols = np.concatenate([arc_C, cols])
        keep = np.abs(vals) >= eps_c
        A = sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(r, nvar))
        b = np.array(rhs)
        # assignment equalities
        er, ec = [], []
        for j, n in enumerate(S.cand):
            for k in range(len(S.cand[n])):
                er.append(j); ec.append(S.xoff[n] + k)
        Aeq = sp.csr_matrix((np.ones(len(er)), (er, ec)), shape=(len(S.cand), nvar))
        beq = np.ones(len(S.cand))
        bounds = [(0, 1)] * nx + [(None, None)] * na_var + [(0, None)] * (nvar - nx - na_var)
        for xi in S.invalid:
            bounds[xi] = (0, 0)
        for n, cands in S.cand.items():
            for k in range(1, len(cands)):
                if (n, cands[k]) in self.tabu:
                    bounds[S.xoff[n] + k] = (0, 0)
        assert len(rkeys) == r
        ckeys = [None] * nvar            # stable column names
        for n, cands in S.cand.items():
            for k, m in enumerate(cands):
                ckeys[S.xoff[n] + k] = ("x", n, m)
        if os.environ.get("SLP_LPBUILD_SLOW"):
            for v in tgt:
                for rf in (0, 1):
                    ckeys[avar[v, rf]] = ("a", PN[v], rf)
        elif len(tgt):                   # the targets' columns are the contiguous block nx .. nx + 2 len(tgt)
            ckeys[nx:nx + 2 * len(tgt)] = [("a", PN[v], rf) for v in tgt.tolist() for rf in (0, 1)]
        for j, v in enumerate(ep_used):
            ckeys[tvar0 + j] = ("t", PN[v])
        if wvar >= 0:
            ckeys[wvar] = ("W",)
        for j, key in enumerate(drv_rows):
            ckeys[sig0 + j] = ("sig", PN[key[0]], key[1])
        LP = dict(c=c, A=A, b=b, Aeq=Aeq, beq=beq, bounds=bounds, nx=nx, avar=avar, rkeys=rkeys, ckeys=ckeys,
                  n_arc_rows=n_arc_rows, nt=nt, tvar0=tvar0, wvar=wvar, nsig=nsig, ep_used=ep_used, mode=mode)
        return LP

    def _slew_limit(self, v):
        S = self.S
        lims = []
        for p in [v] + S.sinks.get(v, []):
            n = S.vinst[p]
            if n is None:
                continue
            it = self.inst_by_name[n].findITerm(S.vpin[p])
            if it is None or it.getInst().getMaster().isBlock():
                continue                  # macros: no Liberty model -> no slew limit
            lim = self.timing.getMaxSlewLimit(it.getMTerm()) * 1e12
            if lim > 0:
                lims.append(lim)
        return min(lims) if lims else None

    def solve_lp(self, LP):
        t0 = time.time()
        if getattr(self.o, "solver", "scipy") in ("highs", "mip") and highspy is not None:
            return self._solve_highs(LP, t0, mip=self.o.solver == "mip")
        if getattr(self.o, "rowgen", False):
            return self._solve_rowgen(LP, t0)
        res = linprog(LP["c"], A_ub=LP["A"], b_ub=LP["b"], A_eq=LP["Aeq"], b_eq=LP["beq"],
                      bounds=LP["bounds"], method=self.o.lp_method,
                      options=dict(presolve=True, time_limit=self.o.lp_time_limit))
        if res.x is not None and res.status in (0, 4):
            res.status = 0
        LP["seconds"] = time.time() - t0
        LP["status"] = res.status
        LP["message"] = res.message
        LP["x"] = res.x
        LP["fun"] = res.fun
        try:
            LP["duals"] = res.ineqlin.marginals
        except Exception:
            LP["duals"] = None
        return res

    # ------------------------------------------------------------------------------------------
    # Moves: round LP, apply, revert
    # ------------------------------------------------------------------------------------------
    def _solve_highs(self, LP, t0, mip=False):
        """highspy backend: optional warm-started constraint generation and integrality on x."""
        o = self.o
        A, b = LP["A"].tocsr(), LP["b"]
        Aeq = LP["Aeq"].tocsr()
        nvar = A.shape[1]
        lb = np.array([bd[0] if bd[0] is not None else -highspy.kHighsInf for bd in LP["bounds"]], dtype=float)
        ub = np.array([bd[1] if bd[1] is not None else highspy.kHighsInf for bd in LP["bounds"]], dtype=float)
        nar = LP["n_arc_rows"]
        if o.rowgen:
            active = np.zeros(A.shape[0], dtype=bool)
            active[nar:] = True
            active[:nar] = b[:nar] <= o.rowgen_tau
            av = LP["avar"]
            for v in range(av.shape[0]):
                for rf in (0, 1):
                    if av[v, rf] >= 0:
                        lb[av[v, rf]] = -o.rowgen_lambda
        else:
            active = np.ones(A.shape[0], dtype=bool)
        K = int(os.environ.get("SLP_PART", "1"))
        stages = os.environ.get("SLP_PART_STAGES", "P")           # partition only these stages (T: see lp_partition)
        K = min(K, max(1, len(self.S.cand) // int(os.environ.get("SLP_PART_MINCELLS", "10000"))))
        if K > 1 and not mip and "ckeys" in LP and LP.get("mode", "T") in stages:
            import lp_partition
            x, pinfo = lp_partition.solve_partitioned(self, LP, A, b, Aeq, lb, ub, active, K, fork_map,
                                                      o.lp_time_limit)
            log("LP partitioned: %s", pinfo)
            LP["seconds"] = time.time() - t0
            LP["status"] = 0 if x is not None else 1
            LP["message"] = "partitioned"
            LP["x"] = x
            LP["fun"] = float(np.dot(LP["c"], x)) if x is not None else None
            LP["duals"] = None
            LP["rowgen_rounds"] = max([p[3] for p in pinfo["part_sub"]], default=0) if False else 0
            LP["rowgen_rows"] = 0

            class R:
                pass
            r = R()
            r.x, r.status, r.message, r.fun = x, LP["status"], LP["message"], LP["fun"]
            return r
        h = lp_backend.make(None if mip else os.environ.get("SLP_LP_BACKEND"))   # default: highspy.Highs()
        if hasattr(h, "set_keys") and "ckeys" in LP:            # remote GPU: column names for its warm start
            h.set_keys(LP["ckeys"], LP.get("mode", "T"))
        h.setOptionValue("output_flag", False)
        h.setOptionValue("time_limit", float(o.lp_time_limit))
        for k_, v_ in (getattr(o, "highs_options", None) or {}).items():     # default: none (unchanged)
            h.setOptionValue(k_, v_)
        for k_, v_ in lp_backend.env_options().items():                        # SLP_HIGHS_OPTS (default none)
            h.setOptionValue(k_, v_)
        if mip:
            h.setOptionValue("mip_rel_gap", float(o.mip_gap))
        warm = bool(os.environ.get("SLP_LP_WARM")) and not mip and "rkeys" in LP
        if warm:                            # warm start: begin with every row of the previous LP's final row set
            prev = self.__dict__.get("_lp_basis", {}).get(LP.get("mode", "T"))
            if prev is not None:
                pr = prev[1]
                rk = LP["rkeys"]
                for i in np.nonzero(~active)[0]:
                    if rk[i] in pr:
                        active[i] = True
        if o.rowgen and os.environ.get("SLP_ROWGEN_ALL"):   # LPs that reach the (GPU) backend, not split ones:
            active[:nar] = True                              # every row from the start, the full LP in one solve
        idx = np.nonzero(active)[0]
        M = sp.vstack([Aeq, A[idx]]).tocsc()
        lp = highspy.HighsLp()
        lp.num_col_ = nvar
        lp.num_row_ = M.shape[0]
        lp.col_cost_ = np.asarray(LP["c"], dtype=float)
        lp.col_lower_ = lb
        lp.col_upper_ = ub
        lp.row_lower_ = np.concatenate([LP["beq"], np.full(len(idx), -highspy.kHighsInf)])
        lp.row_upper_ = np.concatenate([LP["beq"], b[idx]])
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = M.indptr
        lp.a_matrix_.index_ = M.indices
        lp.a_matrix_.value_ = M.data
        if mip:
            integ = [highspy.HighsVarType.kContinuous] * nvar
            for j in range(LP["nx"]):
                integ[j] = highspy.HighsVarType.kInteger
            lp.integrality_ = integ
        h.passModel(lp)
        y0 = None
        if mip:
            # MIP start: the current assignment is always feasible (offsets 0, slack vars = residual)
            y0 = self._anchor_feasible(LP, A, b)
            sol0 = highspy.HighsSolution()
            sol0.col_value = list(y0)
            sol0.value_valid = True
            try:
                h.setSolution(sol0)
            except Exception as e:
                log("MIP start not accepted: %s", e)
        rounds = 0
        x = None
        devex_from = int(os.environ.get("SLP_LP_DEVEX_FROM", "0"))
        row_keys = None
        if warm:
            row_keys = [("eq", n) for n in S_cand_names(self)] + [LP["rkeys"][i] for i in idx]
            self._warm_basis(h, LP, row_keys, lb, ub, M.shape[0])
        while True:
            rounds += 1
            if devex_from and rounds >= devex_from:
                h.setOptionValue("simplex_dual_edge_weight_strategy", 1)
            h.run()
            st = h.getModelStatus()
            sol = h.getSolution()
            x = np.array(sol.col_value) if sol.value_valid else None
            if x is None or not o.rowgen:
                break
            viol = (A @ x - b) > 1e-6
            new = np.nonzero(viol & ~active)[0]
            if len(new) == 0 or rounds >= 30:
                break
            active[new] = True
            if row_keys is not None:
                row_keys += [LP["rkeys"][i] for i in new]
            sub = A[new].tocsr()
            h.addRows(len(new), np.full(len(new), -highspy.kHighsInf), b[new], sub.nnz,
                      sub.indptr[:-1].astype(np.int32), sub.indices.astype(np.int32), sub.data)
        if warm and row_keys is not None and len(row_keys) and (x is None or st not in (
                highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kTimeLimit)) and not getattr(self, "_cold_retry", False):
            log("LP warm start failed (%s): cold retry", st)
            self._lp_basis.pop(LP.get("mode", "T"), None)
            self._cold_retry = True
            try:
                return self._solve_highs(LP, t0, mip=mip)
            finally:
                self._cold_retry = False
        if warm and x is not None:
            bs = h.getBasis()
            if bs.valid:
                self._lp_basis[LP.get("mode", "T")] = (dict(zip(LP["ckeys"], bs.col_status)),
                                                       dict(zip(row_keys, bs.row_status)))
        if os.environ.get("SLP_LP_DUMP") and not mip:
            lp_backend.dump(os.environ["SLP_LP_DUMP"], self, LP, A, b, Aeq, lb, ub, active, x, st,
                            time.time() - t0, rounds)
        ok = x is not None and st in (highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kTimeLimit,
                                      highspy.HighsModelStatus.kInterrupt) or (x is not None and mip)
        if mip and (x is None or (y0 is not None and np.dot(LP["c"], x) >= np.dot(LP["c"], y0) - 1e-9)):
            # no improving incumbent within the time limit: fall back to the LP relaxation + rounding
            log("MIP made no progress (%s); falling back to LP relaxation", st)
            return self._solve_highs(LP, t0, mip=False)
        LP["seconds"] = time.time() - t0
        LP["status"] = 0 if ok else 1
        LP["message"] = str(st)
        LP["x"] = x
        LP["fun"] = h.getInfo().objective_function_value if ok else None
        LP["duals"] = None
        LP["rowgen_rounds"] = rounds
        LP["rowgen_rows"] = int(active.sum())

        class R:
            pass
        r = R()
        r.x, r.status, r.message, r.fun = x, LP["status"], LP["message"], LP["fun"]
        return r

    def _warm_basis(self, h, LP, row_keys, lb, ub, nrow):
        """Start HiGHS from the previous LP's optimal basis (same stage), mapped by stable row/column names.
        New columns start nonbasic at a finite bound, new rows basic; the basic count is then repaired."""
        prev = self.__dict__.setdefault("_lp_basis", {}).get(LP.get("mode", "T"))
        if prev is None:
            return False
        BS = highspy.HighsBasisStatus
        pc, pr = prev
        inf = highspy.kHighsInf

        def nonbasic(l_, u_):
            return BS.kLower if l_ > -inf else (BS.kUpper if u_ < inf else BS.kZero)
        cs = []
        for j, key in enumerate(LP["ckeys"]):
            st = pc.get(key)
            if st is None or (st == BS.kLower and lb[j] <= -inf) or (st == BS.kUpper and ub[j] >= inf):
                st = nonbasic(lb[j], ub[j]) if st != BS.kBasic else st
            cs.append(st)
        rs = [pr.get(key, BS.kBasic) for key in row_keys]
        for i, st in enumerate(rs):
            if st == BS.kLower and row_keys[i][0] != "eq":
                rs[i] = BS.kUpper          # <= rows only have an upper bound
        nb = sum(1 for x in cs if x == BS.kBasic) + sum(1 for x in rs if x == BS.kBasic)
        log("LP warm start: %d rows (%d new), %d cols (%d new), basic %d (%+d)", nrow, sum(1 for k in row_keys if k not in pr),
            len(cs), sum(1 for k in LP["ckeys"] if k not in pc), nb, nb - nrow)
        if nb > nrow:                       # too many basic: make some carried basic rows tight
            for i in range(len(rs)):
                if nb == nrow:
                    break
                if rs[i] == BS.kBasic and row_keys[i] in pr:
                    rs[i] = BS.kLower if row_keys[i][0] == "eq" else BS.kUpper
                    nb -= 1
            for j in range(len(cs)):       # still too many: basic columns -> nonbasic
                if nb == nrow:
                    break
                if cs[j] == BS.kBasic:
                    cs[j] = nonbasic(lb[j], ub[j])
                    nb -= 1
        elif nb < nrow:                     # too few: make some tight rows basic
            for i in range(len(rs)):
                if nb == nrow:
                    break
                if rs[i] != BS.kBasic:
                    rs[i] = BS.kBasic
                    nb += 1
        hb = highspy.HighsBasis()
        hb.col_status = cs
        hb.row_status = rs
        hb.valid = True
        ok = h.setBasis(hb) == highspy.HighsStatus.kOk
        if not ok:
            log("LP warm start: basis rejected, cold start")
        return ok

    def _anchor_feasible(self, LP, A, b):
        """Feasible point: x = current masters, arrival offsets 0, t/W/sigma = their residual."""
        S = self.S
        y = np.zeros(A.shape[1])
        for n in S.cand:
            y[S.xoff[n]] = 1.0
        for _ in range(3):                      # t_e then W (W rows depend on t)
            r = A @ y - b
            bad = np.nonzero(r > 1e-9)[0]
            if len(bad) == 0:
                break
            Ab = A[bad].tocsr()
            for i, row in enumerate(bad):
                cols = Ab.indices[Ab.indptr[i]:Ab.indptr[i + 1]]
                vals = Ab.data[Ab.indptr[i]:Ab.indptr[i + 1]]
                relief = [c for c, v in zip(cols, vals) if v < 0 and c >= LP["nx"] and LP["bounds"][c][0] == 0]
                if relief:
                    c = relief[-1]
                    y[c] += r[row] / -vals[list(cols).index(c)]
        return y

    def _solve_rowgen(self, LP, t0):
        """Exact constraint generation: start from near-critical arc rows + all non-arc rows,
        add every violated row of the full LP and re-solve until none is violated."""
        o = self.o
        A, b = LP["A"].tocsr(), LP["b"]
        nar = LP["n_arc_rows"]
        active = np.zeros(A.shape[0], dtype=bool)
        active[nar:] = True
        active[:nar] = b[:nar] <= o.rowgen_tau
        bounds = list(LP["bounds"])
        av = LP["avar"]
        for v in range(av.shape[0]):
            for rf in (0, 1):
                if av[v, rf] >= 0:
                    bounds[av[v, rf]] = (-o.rowgen_lambda, None)
        rounds = 0
        res = None
        while True:
            rounds += 1
            idx = np.nonzero(active)[0]
            res = linprog(LP["c"], A_ub=A[idx], b_ub=b[idx], A_eq=LP["Aeq"], b_eq=LP["beq"],
                          bounds=bounds, method=o.lp_method,
                          options=dict(presolve=True, time_limit=o.lp_time_limit))
            if res.x is None or res.status not in (0, 4):
                break
            viol = (A @ res.x - b) > 1e-6
            new = viol & ~active
            if not new.any() or rounds >= 15:
                break
            active |= new
        if res.x is not None and res.status in (0, 4):
            res.status = 0
        LP["seconds"] = time.time() - t0
        LP["status"] = res.status
        LP["message"] = res.message
        LP["x"] = res.x
        LP["fun"] = res.fun
        LP["duals"] = None
        LP["rowgen_rounds"] = rounds
        LP["rowgen_rows"] = int(active.sum())
        return res

    def round_moves(self, LP):
        S = self.S
        x = LP["x"]
        moves = []
        info = self.eq.info
        for n, cands in S.cand.items():
            off = S.xoff[n]
            xs = x[off:off + len(cands)]
            ks = [k for k in range(1, len(cands)) if xs[k] > 1e-6]
            if not ks:
                continue
            # asymmetric rounding: speed-ups (lower Vt / larger drive) from a lower threshold
            def faster(k):
                a, b = info[cands[k]], info[cands[0]]
                return a["vt_rank"] < b["vt_rank"] or a["drive"] > b["drive"]
            k = max(ks, key=lambda j: xs[j])
            thr = getattr(self.o, "round_fast", self.o.round_threshold) if faster(k) else self.o.round_threshold
            if xs[k] > thr:
                moves.append((n, cands[0], cands[k], float(xs[k])))
        # order: most confident first, then by predicted own-leakage effect
        moves.sort(key=lambda m: -m[3])
        # predicted largest own-arc delay increase of each move (used to pick repair victims)
        chosen = {S.xoff[m[0]] + S.cand[m[0]].index(m[2]): m[0] for m in moves}
        self.move_ds = collections.defaultdict(float)
        for key, terms in S.slew_terms.items():
            for xi, ds in terms:
                n = chosen.get(xi)
                if n is not None and ds > self.move_ds[n]:
                    self.move_ds[n] = ds
        self.move_dd = collections.defaultdict(float)
        if "_own_flat" in S.__dict__ and not os.environ.get("SLP_MOVEDD_SLOW"):
            # only own terms of chosen candidates do anything: the same loop over those, in arc order
            _, _, oxi, odd = S._own_flat
            sel_ = np.isin(oxi, np.fromiter(chosen.keys(), dtype=np.int64, count=len(chosen)))
            for xi, dd in zip(oxi[sel_].tolist(), odd[sel_].tolist()):
                n = chosen[xi]
                if dd > self.move_dd[n]:
                    self.move_dd[n] = dd
        else:
            for a in range(len(S.arc_d)):
                own = S.arc_own[a]
                if not own:
                    continue
                for xi, dd in own:
                    n = chosen.get(xi)
                    if n is not None and dd > self.move_dd[n]:
                        self.move_dd[n] = dd
        for terms in S.setup_terms.values():
            for xi, dd in terms:
                n = chosen.get(xi)
                if n is not None and dd > self.move_dd[n]:
                    self.move_dd[n] = dd
        return moves

    # dirty = parasitics must be re-estimated. Set by apply() (swaps only: incremental update of the nets of
    # the swapped cells is exact) or by external code (legalization, other tools: full re-estimate).
    @property
    def dirty(self):
        return self.__dict__.get("_dirty", False)

    @dirty.setter
    def dirty(self, v):
        self.__dict__["_dirty"] = v
        if v:
            self.__dict__["_need_full"] = True

    def _swap_nets(self, n):
        cache = self.__dict__.setdefault("_inst_nets", {})
        nets = cache.get(n)
        if nets is None:
            nets = cache[n] = [int(it.getNet().this) for it in self.inst_by_name[n].getITerms()
                               if it.getNet() is not None and it.getNet().getSigType() not in ("POWER", "GROUND")]
        return nets

    def can_incr_legal(self):
        """Legalization without a full re-estimate: only the nets of moved cells are re-estimated (rszinc).
        Default on (SLP_LEGAL_FULL=1 restores the full re-estimate). Timing agrees with a full re-estimate to
        ~1e-18 s per arc; on ariane that flips one T-stage move (it 2: 112 vs 113 accepted) but every final result
        (changelist, TNS, power) is identical on all six designs; ariane 634 -> 560 s."""
        return (_rszinc is not None and self.iccad and getattr(self.o, "incr_parasitics", True)
                and not os.environ.get("SLP_LEGAL_FULL"))

    def legal_done(self, moved, moved_insts=None):
        """After iccad_common.legalize(): placement is known legal. If it moved cells it also ran a full
        estimate_parasitics, so the netlist state advanced and every pending net is up to date (no second estimate).
        moved_insts (legalize(incr=True)): no full estimate ran; the nets of these cells join the pending nets and
        the next refresh() re-estimates them with the same per-net estimator."""
        self._known_legal = True
        self._fp_changed = False
        if moved and moved_insts is not None:
            pend = self.__dict__.setdefault("_pending_nets", set())
            for n in moved_insts:
                pend.update(self._swap_nets(sta_name(n)))
            self.__dict__["_dirty"] = True
            self._state_ver = self.__dict__.get("_state_ver", 0) + 1
            return
        if moved:
            self.__dict__["_pending_nets"] = set()
            self.__dict__["_need_full"] = False
            self.__dict__["_dirty"] = False
            self._state_ver = self.__dict__.get("_state_ver", 0) + 1

    def needs_legalize(self):
        """check_placement can only fail if the placement was not known legal or a swap changed a footprint."""
        return not getattr(self, "_known_legal", False) or getattr(self, "_fp_changed", True)

    def apply(self, moves, forward=True):
        for n, old, new, _ in moves:
            m = self.db.findMaster(new if forward else old)
            self.inst_by_name[n].swapMaster(m)
            if not self.eq.same_footprint(old, new):
                self._fp_changed = True
        if moves:
            pend = self.__dict__.setdefault("_pending_nets", set())
            for n, _, _, _ in moves:
                pend.update(self._swap_nets(n))
            self.__dict__["_dirty"] = True                      # swaps only (does not force a full estimate)
            self._state_ver = self.__dict__.get("_state_ver", 0) + 1

    def refresh(self):
        """swapMaster drops the parasitics of touched nets in OpenSTA (optimistic timing).
        Re-estimating from the stored global routes restores the evaluator-exact parasitics."""
        if self.dirty:
            t = time.time()
            if (_rszinc is not None and self.iccad and getattr(self.o, "incr_parasitics", True)
                    and not self.__dict__.get("_need_full", False)):
                # exact: OpenROAD's own per-net estimator on the nets of the swapped cells only
                _rszinc.invalidate(list(self.__dict__.get("_pending_nets", ())))
                _rszinc.update()
                self.n_incr = getattr(self, "n_incr", 0) + 1
            else:
                self.design.evalTclString(self.par_cmd)
            self.__dict__["_pending_nets"] = set()
            self.__dict__["_need_full"] = False
            self.__dict__["_dirty"] = False
            self._state_ver = self.__dict__.get("_state_ver", 0) + 1
            self.n_refresh += 1
            self.t_refresh += time.time() - t

    # ------------------------------------------------------------------------------------------
    # Exact evaluation helpers
    # ------------------------------------------------------------------------------------------
    def exact_state(self, with_endpoints=False):
        self.refresh()
        ver = self.__dict__.get("_state_ver", 0)
        if self.__dict__.get("_tns_cache_ver") == ver:
            tns, wns = self._tns_cache                  # netlist and parasitics unchanged since the last query
        else:
            tns, wns = tns_wns(self.design)
            self._tns_cache, self._tns_cache_ver = (tns, wns), ver
        st = dict(tns=tns, wns=wns)
        if with_endpoints:
            st["ep"] = self.endpoint_slacks()
        return st

    def objective(self, tns, wns, dleak_nw, ddrv):
        o = self.o
        return -tns * 1000.0 + o.beta * (-wns * 1000.0) + o.mu * dleak_nw + o.rho_exact * ddrv

    # ------------------------------------------------------------------------------------------
    # Iterations
    # ------------------------------------------------------------------------------------------
    def _model_key(self):
        o = self.o
        return (self.__dict__.get("_state_ver", 0), os.environ.get("SLP_T_SCOPE") if getattr(o, "mu", 0.0) == 0.0 else None,
                getattr(o, "mu", 0.0) == 0.0,
                o.vt_up, o.vt_down, o.size_up, o.size_down, o.vt_radius,
                o.size_moves, getattr(o, "slack_only", False), getattr(o, "tr_abs", None), getattr(o, "tr_rel", None),
                getattr(o, "fit_gap", False), getattr(o, "skip_power", False))

    def _prepare(self, mode):
        self.refresh()
        key = self._model_key()
        if getattr(self, "_model_cache_key", None) == key:
            S = self.S                                   # identical state and options: reuse exactly
        else:
            S = self.snapshot()
            self.build_model()
            self._model_cache_key = self._model_key()
        LP = self.build_lp(mode)
        self.solve_lp(LP)
        info = dict(dump_s=round(S.dump_seconds, 2), model_s=round(S.model_seconds, 2),
                    lp_s=round(LP["seconds"], 2), lp_rows=LP["A"].shape[0], lp_cols=LP["A"].shape[1],
                    lp_status=int(LP["status"]), n_cand_cells=len(S.cand), n_uncal=S.n_uncal,
                    rg_rounds=LP.get("rowgen_rounds", 0), rg_rows=LP.get("rowgen_rows", 0))
        return LP, info

    def p_iteration(self):
        """TNS-preserving leakage recovery: no endpoint slack may decrease (RAT' = max(RAT, AT))."""
        o = self.o
        LP, info = self._prepare("P")
        if LP["status"] != 0 or LP["x"] is None:
            log("P: LP failed (%s)", LP["message"])
            return dict(info, accepted=0, proposed=0, dleak_nw=0.0)
        moves = self.round_moves(LP)
        if moves and getattr(o, "prerepair", False):
            n0 = len(moves)
            moves = self.model_prerepair(moves)
            info["prerepair_dropped"] = n0 - len(moves)
        if not moves:
            return dict(info, accepted=0, proposed=0, dleak_nw=0.0)
        ep0 = self.endpoint_slacks()
        st0 = self.exact_state()
        insts = [self.inst_by_name[m[0]] for m in moves]
        leak0 = self._pw_mark(moves)
        nets = self.nets_of(insts)
        net_obj = {n.getName(): n for n in nets}
        drv0_all = self.drv_all_nets()
        self.apply(moves)
        active = {m[0]: m for m in moves}
        tol = o.tol_ps
        n_repair = 0
        R = o.max_repair_rounds
        for rnd in range(R + 4):
            ep1 = self.endpoint_slacks()
            bad = [e for e, s0 in ep0.items()
                   if s0 is not None and ep1.get(e) is not None and ep1[e] < min(s0, 0.0) - tol]
            if o.verbose:
                worst = min([ep1[e] - min(ep0[e], 0.0) for e in bad], default=0.0)
                log("  P repair round %d: %d bad endpoints (worst %.3f ps), %d active moves", rnd, len(bad), worst, len(active))
            if not bad or not active:
                break
            revert = set()
            if rnd < R // 2:
                # phase 1: one victim per bad endpoint: a moved cell on its worst path, else a moved
                # cell driving a side input of a worst-path gate (slew enters through the max-slew rule)
                for e in bad:
                    path = self.worst_path_insts(e)
                    on_path = [n for n in path if n in active]
                    if on_path:
                        revert.add(max(on_path, key=lambda n: self.move_dd.get(n, 0.0)))
                        continue
                    side = self._side_input_moved(path, active)
                    if side:
                        revert.add(max(side, key=lambda n: getattr(self, "move_ds", {}).get(n, 0.0)))
            if not revert:
                # phase 2: graded revert inside fan-in cones (incl. side loads); phase 3: whole cones
                cone = sorted(self._fanin_moved(bad, active), key=lambda n: -self.move_dd.get(n, 0.0))
                frac = 4 if rnd < R else 1
                revert = set(cone[:max(1, len(cone) // frac)])
                if o.verbose:
                    log("    cone fallback: %d moves in cones, reverting %d", len(cone), len(revert))
            if not revert:
                if o.verbose:
                    log("    %d bad endpoints have no moved cell in their cones; stopping repair", len(bad))
                break
            self.apply([active[n] for n in revert], forward=False)
            for n in revert:
                self.tabu.add((n, active[n][2]))
                del active[n]
            n_repair += len(revert)
        # DRV guard over ALL nets (slew propagates past the moved cell's own net)
        for rnd in range(4):
            if not active:
                break
            drv1 = self.drv_all_nets()
            worse = [nn for nn, d1 in drv1.items()
                     if d1[0] > drv0_all.get(nn, (0.0, 0.0))[0] + 1e-6 or d1[1] > drv0_all.get(nn, (0.0, 0.0))[1] + 1e-6]
            if not worse:
                break
            undo = self._upstream_moved(worse, active)
            if o.verbose:
                log("  DRV guard round %d: %d nets worse, undoing %d moves", rnd, len(worse), len(undo))
            if not undo:
                break
            self.apply([active[n] for n in undo], forward=False)
            for n in undo:
                self.tabu.add((n, active[n][2]))
                del active[n]
        # global guard (exact): TNS and WNS must not degrade. Needed when moves interact through a
        # shared net the model does not see (ICCAD: flip-flop CLK pin caps on an unbuffered clock net
        # shift the clock slew / latency of every flip-flop). Bisect: drop the moves with the
        # smallest predicted power gain first.
        st = self.exact_state()
        n_guard = 0
        if getattr(o, "global_guard", False):
            S = self.S
            def gain(n):
                m = active[n]
                off = S.xoff[n]
                return S.leak[off] - S.leak[off + S.cand[n].index(m[2])]
            tol_t, tol_w = getattr(o, "guard_tns_ps", 0.0) / 1000.0, getattr(o, "guard_wns_ps", 0.0) / 1000.0
            for rnd in range(o.max_bisect):
                if st["tns"] >= st0["tns"] - tol_t and st["wns"] >= st0["wns"] - tol_w:
                    break
                order = sorted(active, key=gain)
                drop = order[:max(1, len(order) // 2)] if rnd < o.max_bisect - 1 else order
                if os.environ.get("SLP_GUARD_CONE") and rnd < o.max_bisect - 1:
                    # targeted: only moved cells in the fan-in cones of endpoints whose slack got worse (and
                    # that are failing), largest predicted own-delay increase first; half of them per round
                    ep2 = self.endpoint_slacks()
                    worse = [e for e, s0 in ep0.items() if s0 is not None and ep2.get(e) is not None
                             and ep2[e] < s0 - 1e-6 and ep2[e] < 0.0]
                    cone = sorted(self._fanin_moved(worse, active),
                                  key=lambda n: (-self.move_dd.get(n, 0.0), gain(n)))
                    if cone:
                        drop = cone[:max(1, (len(cone) + 1) // 2)]
                if o.verbose:
                    log("  global guard round %d: TNS %.4f vs %.4f, WNS %.4f vs %.4f -> dropping %d of %d moves",
                        rnd, st["tns"], st0["tns"], st["wns"], st0["wns"], len(drop), len(active))
                self.apply([active[n] for n in drop], forward=False)
                for n in drop:
                    del active[n]
                n_guard += len(drop)
                st = self.exact_state()
                if not active:
                    break
        dleak = self._pw_delta(leak0, active)
        res = dict(info, proposed=len(moves), accepted=len(active), repaired=n_repair, guard_dropped=n_guard,
                   dleak_nw=dleak, tns=st["tns"], wns=st["wns"])
        self.history.append(("P", res))
        return res

    def t_iteration(self):
        """Joint timing/leakage step; accept the largest exact-improving prefix of the LP moves."""
        o = self.o
        LP, info = self._prepare("T")
        if LP["status"] != 0 or LP["x"] is None:
            log("T: LP failed (%s)", LP["message"])
            return dict(info, accepted=0, proposed=0, dleak_nw=0.0)
        moves = self.round_moves(LP)
        if not moves:
            return dict(info, accepted=0, proposed=0, dleak_nw=0.0)
        return self._certify_t(moves, info)

    def _certify_t(self, moves, info):
        o = self.o
        if not moves:
            return dict(info, accepted=0, proposed=0, dleak_nw=0.0)
        S = self.S
        # most critical cells first (worst output slack), so prefixes fix the worst paths first
        def crit(m):
            n = m[0]
            vs = [v for v in self._out_vertices(n)]
            s = [np.nanmin(S.slk[v]) for v in vs if np.isfinite(S.slk[v]).any()]
            return min(s) if s else 1e9
        moves.sort(key=crit)
        st0 = self.exact_state()
        insts_all = [self.inst_by_name[m[0]] for m in moves]
        nets = self.nets_of(insts_all)
        drv0 = sum(self.drv_of_nets(nets))
        leak0 = self._pw_mark(moves)
        J0 = self.objective(st0["tns"], st0["wns"], 0.0, 0.0)
        # with mu == 0 the power change cannot affect J (mu * dl == 0), so it is computed only for the move set
        # that is finally accepted (reported dleak_nw unchanged; rejected tries no longer query OpenSTA power)
        lazy = o.mu == 0

        # (1) apply all, repair endpoints that end up worse than both before and predicted
        n_rep = 0
        if o.t_repair:
            arr_p = self.predict_arrivals(moves)
            pred_slk = {}
            for v, rat in S.ep:
                sl = [rat[rf] - arr_p[v, rf] for rf in (0, 1) if np.isfinite(rat[rf]) and np.isfinite(arr_p[v, rf])]
                if sl:
                    pred_slk[S.g.pin_names[v]] = min(sl)
            ep0 = self.endpoint_slacks()
            self.apply(moves)
            active = {m[0]: m for m in moves}
            for rnd in range(o.max_repair_rounds):
                ep1 = self.endpoint_slacks()
                bad = [e for e, s0 in ep0.items() if s0 is not None and ep1.get(e) is not None
                       and ep1[e] < min(s0, pred_slk.get(e, s0)) - o.t_tol]
                if not bad:
                    break
                revert = set()
                for e in bad:
                    path = self.worst_path_insts(e)
                    on_path = [n for n in path if n in active and self.move_dd.get(n, 0.0) > 0]
                    if on_path:
                        revert.add(max(on_path, key=lambda n: self.move_dd.get(n, 0.0)))
                        continue
                    side = [n for n in self._side_input_moved(path, active)
                            if getattr(self, "move_ds", {}).get(n, 0.0) > 0]
                    if side:
                        revert.add(max(side, key=lambda n: self.move_ds.get(n, 0.0)))
                if not revert:
                    break
                self.apply([active[n] for n in revert], forward=False)
                for n in revert:
                    del active[n]
                n_rep += len(revert)
            st = self.exact_state()
            kept = list(active.values())
            dl = 0.0 if lazy else self._pw_delta(leak0, [m[0] for m in kept])
            dd = sum(self.drv_of_nets(nets)) - drv0
            J = self.objective(st["tns"], st["wns"], dl, dd)
            if J < J0 - o.accept_eps:
                if lazy:
                    dl = self._pw_delta(leak0, [m[0] for m in kept])
                res = dict(info, proposed=len(moves), accepted=len(kept), repaired=n_rep, tries=1, J0=J0, J=J,
                           tns=st["tns"], wns=st["wns"], dleak_nw=dl, ddrv=dd,
                           n_footprint=sum(1 for m in kept if not self.eq.same_footprint(m[1], m[2])))
                self.history.append(("T", res))
                return res
            self.apply(kept, forward=False)

        def try_prefix(k):
            sub = moves[:k]
            self.apply(sub)
            st = self.exact_state()
            dl = 0.0 if lazy else self._pw_delta(leak0, [m[0] for m in sub])
            dd = sum(self.drv_of_nets(nets)) - drv0
            J = self.objective(st["tns"], st["wns"], dl, dd)
            return J, st, dl, dd

        best = None
        k = len(moves)
        tries = 0
        while k >= 1 and tries < o.max_bisect:
            J, st, dl, dd = try_prefix(k)
            tries += 1
            if J < J0 - o.accept_eps:
                if lazy:
                    dl = self._pw_delta(leak0, [m[0] for m in moves[:k]])
                best = (k, J, st, dl, dd)
                break
            self.apply(moves[:k], forward=False)
            k //= 2
        if best is None:
            res = dict(info, proposed=len(moves), accepted=0, tries=tries, J0=J0, tns=st0["tns"],
                       wns=st0["wns"], dleak_nw=0.0)
        else:
            k, J, st, dl, dd = best
            res = dict(info, proposed=len(moves), accepted=k, tries=tries, J0=J0, J=J,
                       tns=st["tns"], wns=st["wns"], dleak_nw=dl, ddrv=dd,
                       n_footprint=sum(1 for m in moves[:k]
                                       if not self.eq.same_footprint(m[1], m[2])))
        self.history.append(("T", res))
        return res

    def _side_input_moved(self, path_insts, active):
        """Moved cells that drive any input pin of the given (worst-path) instances."""
        # sizing never changes connectivity, so each instance's input drivers are walked once per run and
        # cached in ODB iteration order (same insertion order -> same set as the uncached walk)
        cache = self.__dict__.setdefault("_input_drivers", {})
        found = {}                     # ordered set: ties in the callers' max/sort resolve the same way every run
        for n in dict.fromkeys(path_insts):
            drivers = cache.get(n)
            if drivers is None:
                drivers = []
                inst = self.inst_by_name.get(n)
                if inst is not None:
                    ncache = self.__dict__.setdefault("_net_drivers", {})
                    for it in inst.getITerms():
                        if not it.isInputSignal() or it.getNet() is None:
                            continue
                        net = it.getNet()
                        key = net.getName()
                        dl = ncache.get(key)
                        if dl is None:          # one walk per net (clock/reset nets have thousands of pins)
                            dl = ncache[key] = [sta_name(d.getInst().getName()) for d in net.getITerms()
                                                if d.isOutputSignal()]
                        drivers.extend(dl)
                cache[n] = drivers
            for m in drivers:
                if m in active:
                    found[m] = None
        return list(found)

    def _fanin_moved(self, bad, active):
        """Moved instances that can affect the given endpoints: anywhere in their full fan-in cone,
        plus side loads (moved sinks of nets driven inside the cone, which change driver delay)."""
        S = self.S
        ins = getattr(S, "_ins", None)
        if ins is None:
            ins = collections.defaultdict(list)
            for k in range(len(S.arc_d)):
                ins[S.arc_to[k]].append(S.arc_from[k])
            S._ins = ins
        found = {}                     # ordered set (deterministic tie order)
        seen = set()
        stack = [S.name2v[e] for e in bad if e in S.name2v]
        seen.update(stack)
        while stack:
            v = stack.pop()
            n = S.vinst[v]
            if n in active:
                found[n] = None
            preds = list(ins.get(v, ()))
            if S.drv[v] >= 0:
                d = S.drv[v]
                preds.append(d)
                for w in S.sinks.get(d, ()):        # side loads on the same net
                    m = S.vinst[w]
                    if m in active:
                        found[m] = None
            for u in preds:
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        return list(found)

    def _out_vertices(self, n):
        S = self.S
        if not hasattr(S, "inst_out"):
            S.inst_out = collections.defaultdict(list)
            for v in np.unique(S.arc_to):
                if S.vinst[v] is not None:
                    S.inst_out[S.vinst[v]].append(v)
        return S.inst_out.get(n, [])

    # ------------------------------------------------------------------------------------------
    # Debug: evaluate the LP at the anchor (current masters, OpenSTA arrivals)
    # ------------------------------------------------------------------------------------------
    def anchor_point(self, LP):
        S = self.S
        y = np.zeros(LP["A"].shape[1])
        for n in S.cand:
            y[S.xoff[n]] = 1.0
        return y

    def check_anchor(self, LP, show=10):
        y = self.anchor_point(LP)
        r = LP["A"] @ y - LP["b"]
        bad = np.nonzero(r > 1e-6)[0]
        out = dict(n_rows=len(r), n_violated=len(bad), n_arc_rows=LP["n_arc_rows"],
                   max_viol=float(r.max()) if len(r) else 0.0)
        rows = []
        A = LP["A"].tocsr()
        for i in bad[np.argsort(-r[bad])][:show]:
            cols = A.indices[A.indptr[i]:A.indptr[i + 1]]
            rows.append((int(i), float(r[i]), [int(c) for c in cols[:6]]))
        out["worst"] = rows
        return out

    # ------------------------------------------------------------------------------------------
    # Model evaluation at a discrete move set (for diagnostics / prediction)
    # ------------------------------------------------------------------------------------------
    def _arc_terms_raw(self):
        """Per-snapshot flat list of the arc model terms in build_lp's / model_arc_delays' loop order:
        for each arc a: own (xi, dd) if arc_own[a]; load (xi, arc_dC[a]*dc) if arc_dC[a] != 0; slew
        (xi, arc_dS[a]*ds) if arc_dS[a] != 0. Returns (term arc, kind 0/1/2, x index, raw value)."""
        S = self.S
        T = S.__dict__.get("_terms_raw")
        if T is not None:
            return T
        fl = libmod._fastlut
        if (fl is not None and hasattr(fl, "terms_raw_flat") and "_own_flat" in S.__dict__
                and "arc_own" not in S.__dict__ and not os.environ.get("SLP_TERMS_SLOW")):
            c64 = lambda x, t: np.ascontiguousarray(x, dtype=t)
            st_, en_, oxi, odd = S._own_flat
            ba, bk, bx, bv = fl.terms_raw_flat(st_, en_, oxi, odd, c64(S.arc_dC, np.float64),
                                               c64(S.arc_dS, np.float64), c64(S.arc_to, np.int64),
                                               c64(S.arc_from, np.int64), c64(S.arc_frf, np.int64),
                                               c64(S.drv, np.int64), S.load_terms, S.slew_terms)
            T = S._terms_raw = (np.frombuffer(ba, dtype=np.int64).copy(), np.frombuffer(bk, dtype=np.int8).copy(),
                                np.frombuffer(bx, dtype=np.int64).copy(), np.frombuffer(bv, dtype=np.float64).copy())
            return T
        if (fl is not None and hasattr(fl, "terms_raw") and isinstance(S.arc_own, list)
                and not os.environ.get("SLP_TERMS_SLOW")):
            c64 = lambda x, t: np.ascontiguousarray(x, dtype=t)
            ba, bk, bx, bv = fl.terms_raw(S.arc_own, c64(S.arc_dC, np.float64), c64(S.arc_dS, np.float64),
                                          c64(S.arc_to, np.int64), c64(S.arc_from, np.int64),
                                          c64(S.arc_frf, np.int64), c64(S.drv, np.int64), S.load_terms, S.slew_terms)
            T = S._terms_raw = (np.frombuffer(ba, dtype=np.int64).copy(), np.frombuffer(bk, dtype=np.int8).copy(),
                                np.frombuffer(bx, dtype=np.int64).copy(), np.frombuffer(bv, dtype=np.float64).copy())
            return T
        ta, tk, tx, tv = [], [], [], []
        for a in range(len(S.arc_d)):
            v = S.arc_to[a]
            own = S.arc_own[a]
            if own:
                for xi, dd in own:
                    ta.append(a); tk.append(0); tx.append(xi); tv.append(dd)
            if S.arc_dC[a] != 0.0:
                for xi, dc in S.load_terms.get(v, ()):
                    ta.append(a); tk.append(1); tx.append(xi); tv.append(S.arc_dC[a] * dc)
            if S.arc_dS[a] != 0.0:
                u = S.arc_from[a]
                du = S.drv[u] if S.drv[u] >= 0 else u
                for xi, ds in S.slew_terms.get((du, S.arc_frf[a]), ()):
                    ta.append(a); tk.append(2); tx.append(xi); tv.append(S.arc_dS[a] * ds)
        T = S._terms_raw = (np.array(ta, dtype=np.int64), np.array(tk, dtype=np.int8), np.array(tx, dtype=np.int64),
                            np.array(tv, dtype=np.float64))
        return T

    def model_arc_delays(self, moves, gamma=0.0):
        """Linear-model arc delays with `moves` applied. Vectorized: the per-arc terms are flattened once per snapshot
        in the loop's order and accumulated with np.add.at (unbuffered, in index order) -> same doubles."""
        if os.environ.get("SLP_MAD_SLOW"):
            return self._model_arc_delays_py(moves, gamma)
        S = self.S
        cache = S.__dict__.setdefault("_mad_terms", {})
        T = cache.get(gamma)
        if T is None:
            ra, rk, rx, rv = self._arc_terms_raw()
            tv = np.where((rk == 0) & (rv > 0), rv * (1 + gamma), rv)     # own: dd*(1+gamma) if dd > 0 else dd
            T = cache[gamma] = (ra, rx, tv)
        ta, tx, tv = T
        selm = np.zeros(S.nx, dtype=bool)
        for n, old, new, _ in moves:
            selm[S.xoff[n] + S.cand[n].index(new)] = True
        d = S.arc_d.copy()
        m = selm[tx] if len(tx) else np.zeros(0, dtype=bool)
        np.add.at(d, ta[m], tv[m])
        return d

    def _model_arc_delays_py(self, moves, gamma=0.0):
        S = self.S
        sel = set()
        for n, old, new, _ in moves:
            sel.add(S.xoff[n] + S.cand[n].index(new))
        d = S.arc_d.copy()
        for a in range(len(d)):
            v = S.arc_to[a]
            own = S.arc_own[a]
            if own:
                for xi, dd in own:
                    if xi in sel:
                        d[a] += dd * (1 + gamma) if dd > 0 else dd
            if S.arc_dC[a] != 0.0:
                for xi, dc in S.load_terms.get(v, ()):
                    if xi in sel:
                        d[a] += S.arc_dC[a] * dc
            if S.arc_dS[a] != 0.0:
                u = S.arc_from[a]
                du = S.drv[u] if S.drv[u] >= 0 else u
                for xi, ds in S.slew_terms.get((du, S.arc_frf[a]), ()):
                    if xi in sel:
                        d[a] += S.arc_dS[a] * ds
        return d

    def predict_arrivals(self, moves, gamma=0.0):
        return self._propagate(self.S, arc_delay=self.model_arc_delays(moves, gamma))

    def model_arc_delays_frac(self, xvec, gamma=0.0):
        """Model arc delays at a (possibly fractional) assignment vector x[:nx], same algebra as the LP."""
        S = self.S
        d = S.arc_d.copy()
        for a in range(len(d)):
            v = S.arc_to[a]
            own = S.arc_own[a]
            if own:
                for xi, dd in own:
                    d[a] += xvec[xi] * (dd * (1 + gamma) if dd > 0 else dd * (1 - gamma))
            if S.arc_dC[a] != 0.0:
                for xi, dc in S.load_terms.get(v, ()):
                    c = S.arc_dC[a] * dc
                    d[a] += xvec[xi] * (c * (1 + gamma) if c > 0 else c * (1 - gamma))
            if S.arc_dS[a] != 0.0:
                u = S.arc_from[a]
                du = S.drv[u] if S.drv[u] >= 0 else u
                for xi, ds in S.slew_terms.get((du, S.arc_frf[a]), ()):
                    c = S.arc_dS[a] * ds
                    d[a] += xvec[xi] * (c * (1 + gamma) if c > 0 else c * (1 - gamma))
        return d

    # ------------------------------------------------------------------------------------------
    # Ablation: quad-gradient Top-K (DAC'26-style first-order selection) on the same model
    # ------------------------------------------------------------------------------------------
    def _topo(self):
        S = self.S
        if getattr(S, "topo", None) is not None:
            return S.topo
        V = len(S.g.pin_names)
        indeg = np.zeros(V, dtype=np.int64)
        outs = collections.defaultdict(list)
        for v in range(V):
            if S.drv[v] >= 0:
                indeg[v] += 1
                outs[S.drv[v]].append(v)
        for k in range(len(S.arc_d)):
            indeg[S.arc_to[k]] += 1
            outs[S.arc_from[k]].append(S.arc_to[k])
        order, stack, deg = [], [v for v in range(V) if indeg[v] == 0], indeg.copy()
        while stack:
            v = stack.pop()
            order.append(v)
            for w in outs.get(v, ()):
                deg[w] -= 1
                if deg[w] == 0:
                    stack.append(w)
        S.topo = order
        return order

    def tns_arc_gradient(self, eps=0.01):
        """d(sum of endpoint violations)/d(arc delay), AveSmooth: split over fan-in arcs within eps of max."""
        S = self.S
        V = len(S.g.pin_names)
        ins = getattr(S, "_ins_arcs", None)
        if ins is None:
            ins = collections.defaultdict(list)
            for k in range(len(S.arc_d)):
                ins[S.arc_to[k]].append(k)
            S._ins_arcs = ins
        g = np.zeros((V, 2))
        for v, rat in S.ep:
            best = None
            for rf in (0, 1):
                if np.isfinite(rat[rf]) and np.isfinite(S.arrm[v, rf]):
                    sl = rat[rf] - S.arrm[v, rf]
                    if best is None or sl < best[0]:
                        best = (sl, rf)
            if best is not None and best[0] < 0:
                g[v, best[1]] += 1.0
        garc = np.zeros(len(S.arc_d))
        for v in reversed(self._topo()):
            if not g[v].any():
                continue
            if S.drv[v] >= 0:
                g[S.drv[v]] += g[v]
                continue
            for trf in (0, 1):
                if g[v, trf] == 0:
                    continue
                cand = [(S.arrm[S.arc_from[k], S.arc_frf[k]] + S.arc_d[k], k) for k in ins.get(v, ())
                        if S.arc_trf[k] == trf and np.isfinite(S.arrm[S.arc_from[k], S.arc_frf[k]])]
                if not cand:
                    continue
                mx = max(c[0] for c in cand)
                crit = [k for val, k in cand if val >= mx - eps * abs(mx)]
                w = g[v, trf] / len(crit)
                for k in crit:
                    garc[k] += w
                    g[S.arc_from[k], S.arc_frf[k]] += w
        return garc

    def g_iteration(self, K):
        """Top-K quad-gradient timing step, then the same exact certification as t_iteration."""
        o = self.o
        S = self.snapshot()
        self.build_model()
        garc = self.tns_arc_gradient()
        score = np.zeros(S.nx)                     # first-order change of TNS-sum (ps) per candidate
        for a in np.nonzero(garc > 0)[0]:
            ga = garc[a]
            for xi, dd in (S.arc_own[a] or ()):
                score[xi] += ga * dd
            if S.arc_dC[a] != 0.0:
                for xi, dc in S.load_terms.get(S.arc_to[a], ()):
                    score[xi] += ga * S.arc_dC[a] * dc
            if S.arc_dS[a] != 0.0:
                u = S.arc_from[a]
                du = S.drv[u] if S.drv[u] >= 0 else u
                for xi, ds in S.slew_terms.get((du, S.arc_frf[a]), ()):
                    score[xi] += ga * S.arc_dS[a] * ds
        for v, rat in S.ep:                        # capture flip-flops: setup change moves the endpoint slack
            best_rf = None
            for rf in (0, 1):
                if np.isfinite(rat[rf]) and np.isfinite(S.arrm[v, rf]):
                    sl = rat[rf] - S.arrm[v, rf]
                    if best_rf is None or sl < best_rf[0]:
                        best_rf = (sl, rf)
            if best_rf is not None and best_rf[0] < 0:
                for xi, ds in S.setup_terms.get((v, best_rf[1]), ()):
                    score[xi] += ds
        # first-order TNS gradients see no near-critical paths: a candidate that slows its own arcs
        # (to unload a critical driver) can create a new critical path -> optionally excluded
        slow = {}
        for a in range(len(S.arc_d)):
            for xi, dd in (S.arc_own[a] or ()):
                if dd > 0.0:
                    slow[xi] = True
        moves = []
        for n, cands in S.cand.items():
            off = S.xoff[n]
            best = None
            for k in range(1, len(cands)):
                xi = off + k
                if xi in S.invalid:
                    continue
                if getattr(o, "g_speedup_only", False) and slow.get(xi, False):
                    continue
                gain = -score[xi] - o.mu * (S.leak[xi] - S.leak[off])     # ps of TNS saved minus leakage cost
                if gain > 0 and (best is None or gain > best[0]):
                    best = (gain, k)
            if best is not None:
                moves.append((n, cands[0], cands[best[1]], best[0]))
        moves.sort(key=lambda m: -m[3])
        moves = moves[:K]
        # reuse T certification: fake an LP dict with the move list
        self.move_dd = collections.defaultdict(float)
        sel = {S.xoff[m[0]] + S.cand[m[0]].index(m[2]): m[0] for m in moves}
        for a in range(len(S.arc_d)):
            for xi, dd in (S.arc_own[a] or ()):
                n = sel.get(xi)
                if n is not None and dd > self.move_dd[n]:
                    self.move_dd[n] = dd
        for terms in S.setup_terms.values():
            for xi, dd in terms:
                n = sel.get(xi)
                if n is not None and dd > self.move_dd[n]:
                    self.move_dd[n] = dd
        self.move_ds = collections.defaultdict(float)
        for key, terms in S.slew_terms.items():
            for xi, ds in terms:
                n = sel.get(xi)
                if n is not None and ds > self.move_ds[n]:
                    self.move_ds[n] = ds
        return self._certify_t(moves, dict(dump_s=round(S.dump_seconds, 2), model_s=round(S.model_seconds, 2),
                                           n_grad_arcs=int((garc > 0).sum()), K=K))

    # ------------------------------------------------------------------------------------------
    # Model-level pre-repair (no OpenSTA calls): make a rounded move set model-feasible
    # ------------------------------------------------------------------------------------------
    def _propagate_pred(self, S, d):
        """Arrival propagation with predecessors; the exact C port (fastprop.c) when built, else the Python loop."""
        if _fastprop is None or os.environ.get("SLP_PROP_SLOW"):
            return self._propagate_pred_py(S, d)
        V = len(S.g.pin_names)
        c = getattr(S, "_prop_c", None)
        if c is None:
            at = np.asarray(S.arc_to, dtype=np.int64)
            order = np.argsort(at, kind="stable").astype(np.int64)          # per target in ascending arc order
            ptr = np.zeros(V + 1, dtype=np.int64)
            np.add.at(ptr, at + 1, 1)
            c = S._prop_c = dict(
                topo=np.asarray(self._topo(), dtype=np.int64), drv=np.asarray(S.drv, dtype=np.int64),
                wdel=np.ascontiguousarray(S.wdel, dtype=np.float64), ptr=np.cumsum(ptr), ins=order,
                afrom=np.asarray(S.arc_from, dtype=np.int64), afrf=np.asarray(S.arc_frf, dtype=np.int64),
                atrf=np.asarray(S.arc_trf, dtype=np.int64), src=np.ascontiguousarray(S.src_arr, dtype=np.float64),
                unc=np.ascontiguousarray(~np.isfinite(S.slk), dtype=np.uint8))
        arr = np.empty((V, 2))
        pv = np.empty((V, 2), dtype=np.int64)
        prf = np.empty((V, 2), dtype=np.int64)
        _fastprop.prop(c["topo"], c["drv"], c["wdel"], c["ptr"], c["ins"], c["afrom"], c["afrf"], c["atrf"],
                       np.ascontiguousarray(d, dtype=np.float64), c["src"], c["unc"], arr, pv, prf)
        return arr, _PredView(pv, prf)

    def _propagate_pred_py(self, S, d):
        """Like _propagate, also returning the predecessor (vertex, rf) that set each arrival."""
        V = len(S.g.pin_names)
        ins = getattr(S, "_ins_arcs", None)
        if ins is None:
            ins = collections.defaultdict(list)
            for k in range(len(S.arc_d)):
                ins[S.arc_to[k]].append(k)
            S._ins_arcs = ins
        arr = np.full((V, 2), -np.inf)
        src = ~np.isnan(S.src_arr)
        arr[src] = S.src_arr[src]
        pred = {}
        unc = ~np.isfinite(S.slk)
        for v in self._topo():
            if S.drv[v] >= 0:
                for rf in (0, 1):
                    val = arr[S.drv[v], rf] + S.wdel[v, rf]
                    if val > arr[v, rf]:
                        arr[v, rf] = val
                        pred[(v, rf)] = (S.drv[v], rf)
            for k in ins.get(v, ()):
                val = arr[S.arc_from[k], S.arc_frf[k]] + d[k]
                trf = S.arc_trf[k]
                if val > arr[v, trf]:
                    arr[v, trf] = val
                    pred[(v, trf)] = (S.arc_from[k], S.arc_frf[k])
            if not src[v].any():
                arr[v][unc[v]] = -np.inf
        return arr, pred

    def model_prerepair(self, moves, max_rounds=40, tol=0.0):
        S = self.S
        active = {m[0]: m for m in moves}
        bounds = []
        for v, rat in S.ep:
            for rf in (0, 1):
                if np.isfinite(rat[rf]) and np.isfinite(S.arrm[v, rf]):
                    bounds.append((v, rf, max(rat[rf], S.arrm[v, rf])))
        dropped = 0
        for rnd in range(max_rounds):
            d = self.model_arc_delays(list(active.values()))
            arr, pred = self._propagate_pred(S, d)
            sel = {S.xoff[n] + S.cand[n].index(m[2]) for n, m in active.items()}
            def dset(v, rf):
                return sum(ds for xi, ds in S.setup_terms.get((v, rf), ()) if xi in sel)
            bad = [(v, rf, arr[v, rf] + dset(v, rf) - bd) for v, rf, bd in bounds if arr[v, rf] + dset(v, rf) > bd + tol]
            if not bad:
                break
            revert = set()
            for v, rf, excess in bad:
                node, path = (v, rf), []
                for _ in range(200):
                    n = S.vinst[node[0]]
                    if n is not None:
                        path.append(n)
                    node = pred.get(node)
                    if node is None:
                        break
                on = [n for n in path if n in active]
                if not on:
                    side = self._side_input_moved(path, active)
                    on = list(side)
                # remove the largest contributors until their predicted delay covers the excess
                on.sort(key=lambda n: -(self.move_dd.get(n, 0.0) + 0.3 * self.move_ds.get(n, 0.0)))
                acc = 0.0
                for n in on:
                    revert.add(n)
                    acc += self.move_dd.get(n, 0.0) + 0.3 * self.move_ds.get(n, 0.0)
                    if acc >= 1.2 * excess:
                        break
            if not revert:
                break
            for n in revert:
                del active[n]
            dropped += len(revert)
        self.last_prerepair = dropped
        return list(active.values())
