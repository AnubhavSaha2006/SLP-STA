# Total-power model for candidate masters (ICCAD'25 setting: objective = OpenSTA total power).
#
# OpenSTA (Power::findInternalPower) computes the internal power of an instance as a weighted sum of
# Liberty energy tables:
#   input pin p :  sum_g  E_g(slew_p) * duty_g * dens_p
#                  duty_g = P(d f_out / d p) if the 'when' names an output whose function contains p,
#                           else P(when); 1 if no 'when'
#   output pin q:  dens_q * sum_g  w_g * avg_rf E_g(slew_from(rf'), load_q)
#                  w_g = dens_from * duty_g / sum_{g' same pg pin} dens_from' * duty_g'
#                  duty_g = P(d f_q / d from) if f_q contains from, else P(when), else 0.5
# The weights depend only on pin activities and on the cell function, which every candidate shares,
# so evaluating the same expression with a candidate's tables at the instance's slews and loads
# predicts that candidate's internal power. Duties are exact probabilities under the
# input-independence assumption OpenSTA itself makes (truth-table enumeration instead of BDDs).
#
# Per candidate m of instance i the model returns, in nW:
#   P_int(i, m) + P_leak(i, m)                        own power (leakage calibrated to OpenSTA)
#   + 0.5 V^2 dens(net) dC_pin                        switching power of the fan-in nets
#   + dP_int(driver)/dC * dC_pin                      fan-in drivers' internal power (load change)
# and, separately, dP_int(sink)/d slew_in per sink pin, which the sizer combines with its own
# output-slew model to charge the fan-out cells' internal power change.

import collections
import os
import re

import numpy as np

import liberty as libmod

VDD = 0.7
FJ = 1e-15                     # Liberty energy unit (V * mA * ps)

_TCL = r"""
proc rs_dump_power { fname } {
  set fh [open $fname w]
  set corner [sta::cmd_corner]
  foreach inst [get_cells *] {
    puts $fh "I [get_full_name $inst] [sta::instance_power $inst $corner]"
    foreach pin [get_pins -of_objects $inst] {
      puts $fh "P [get_full_name $pin] [get_property $pin activity] [get_property $pin slew_max_rise] [get_property $pin slew_max_fall]"
    }
  }
  close $fh
}
"""


_TCL_PW = r"""
proc rs_dump_inst_power { fname } {
  set fh [open $fname w]
  set corner [sta::cmd_corner]
  foreach inst [get_cells *] {
    puts $fh "I [get_full_name $inst] [sta::instance_power $inst $corner]"
  }
  close $fh
}
"""


def dump_inst_power(design, path):
    """Per-instance power only (internal switching leakage total, W). Pin activities depend only on the logic
    functions, which sizing never changes, so they are read once per run (dump) and reused."""
    try:
        import _rsgraph               # C++ port (rsgraph.cpp): same values
        fast = hasattr(_rsgraph, "inst_power") and not os.environ.get("SLP_GRAPH_TCL")
    except ImportError:
        fast = False
    global LAST_TOTAL_W
    LAST_TOTAL_W = None
    if fast and hasattr(_rsgraph, "power_incr") and not os.environ.get("SLP_POWER_ALL_OFF") \
            and not os.environ.get("SLP_POWER_INCR_OFF"):
        LAST_TOTAL_W = _rsgraph.power_incr(path)[1]   # power_all with the exact per-instance cache (t_powerincr)
    elif fast and hasattr(_rsgraph, "power_all") and not os.environ.get("SLP_POWER_ALL_OFF"):
        _, LAST_TOTAL_W = _rsgraph.power_all(path)     # same per-instance file + exact design total (W)
    elif fast:
        _rsgraph.inst_power(path)
    else:
        design.evalTclString(_TCL_PW)
        design.evalTclString("rs_dump_inst_power %s" % path)
    inst_pw = {}
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if t and t[0] == "I":
                inst_pw[t[1]] = tuple(float(x) for x in t[2:6])
    return inst_pw


def dump(design, path):
    global LAST_TOTAL_W
    LAST_TOTAL_W = None
    try:
        import _rsgraph
    except ImportError:
        _rsgraph = None
    if _rsgraph is not None and hasattr(_rsgraph, "power_incr") and not os.environ.get("SLP_GRAPH_TCL") \
            and not os.environ.get("SLP_POWER_INCR_OFF"):
        LAST_TOTAL_W = _rsgraph.power_incr(path, 0, 1)[1]    # C++: same I/P lines (P without slews: unused)
    else:
        design.evalTclString(_TCL)
        design.evalTclString("rs_dump_power %s" % path)
    inst_pw, act, slew = {}, {}, {}

    def num(x):
        try:
            v = float(x)
        except ValueError:
            return None
        return v if abs(v) < 1e19 else None
    with open(path) as fh:
        for line in fh:
            t = line.split()
            if t[0] == "I":
                inst_pw[t[1]] = tuple(float(x) for x in t[2:6])        # internal switching leakage total (W)
            elif t[0] == "P" and len(t) >= 4:
                act[t[1]] = (float(t[2]), float(t[3]))                # density (1/s), duty
                if len(t) >= 7:
                    slew[t[1]] = (num(t[5]), num(t[6]))               # ps
    return inst_pw, act, slew


# ----------------------------------------------------------------------------------------------
# Boolean expressions (Liberty syntax) -> truth tables
# ----------------------------------------------------------------------------------------------
_TOK = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_\[\]\.]*|[01]|[!'*&+|^()])")


class _Parser:
    def __init__(self, s):
        self.t = [m for m in _TOK.findall(s) if m.strip()]
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        self.i += 1
        return self.t[self.i - 1]

    def orx(self):
        a = self.xor()
        while self.peek() in ("+", "|"):
            self.take()
            b = self.xor()
            a = ("or", a, b)
        return a

    def xor(self):
        a = self.andx()
        while self.peek() == "^":
            self.take()
            a = ("xor", a, self.andx())
        return a

    def andx(self):
        a = self.unary()
        while True:
            p = self.peek()
            if p in ("*", "&"):
                self.take()
                a = ("and", a, self.unary())
            elif p is not None and (p == "(" or p == "!" or re.match(r"[A-Za-z_]", p)):
                a = ("and", a, self.unary())          # juxtaposition = AND
            else:
                return a

    def unary(self):
        if self.peek() == "!":
            self.take()
            return ("not", self.unary())
        a = self.prim()
        while self.peek() == "'":
            self.take()
            a = ("not", a)
        return a

    def prim(self):
        p = self.take()
        if p == "(":
            a = self.orx()
            self.take()
            return a
        if p in ("0", "1"):
            return ("const", p == "1")
        return ("var", p)


def _vars(e, out):
    if e[0] == "var":
        out.add(e[1])
    elif e[0] in ("and", "or", "xor"):
        _vars(e[1], out)
        _vars(e[2], out)
    elif e[0] == "not":
        _vars(e[1], out)
    return out


def _eval(e, env):
    k = e[0]
    if k == "var":
        return env[e[1]]
    if k == "const":
        return np.full(env["__n"], e[1])
    if k == "not":
        return ~_eval(e[1], env)
    a, b = _eval(e[1], env), _eval(e[2], env)
    return a & b if k == "and" else (a | b if k == "or" else a ^ b)


BOOL_MEMO = not os.environ.get("SLP_BOOL_SLOW")    # re-read by refresh_flags() (tests toggle it)


def refresh_flags():
    global BOOL_MEMO
    BOOL_MEMO = not os.environ.get("SLP_BOOL_SLOW")


class BoolFn:
    """Truth table of an expression over its variables (sorted)."""
    _cache = {}

    @classmethod
    def get(cls, s):
        f = cls._cache.get(s)
        if f is None:
            f = cls._cache[s] = cls(s)
        return f

    def __init__(self, s):
        e = _Parser(s).orx()
        self.vars = sorted(_vars(e, set()))
        k = len(self.vars)
        n = 1 << k
        idx = np.arange(n)
        self.bits = np.array([(idx >> j) & 1 for j in range(k)], dtype=bool).T.reshape(n, k)
        env = {v: self.bits[:, j] for j, v in enumerate(self.vars)}
        env["__n"] = n
        self.tt = _eval(e, env)

    def has(self, v):
        return v in self.vars

    def _w(self, duty):
        u = np.array([duty(v) for v in self.vars]) if self.vars else np.zeros(0)
        return np.prod(np.where(self.bits, u, 1.0 - u), axis=1) if self.vars else np.ones(1)

    def _key(self, duty):
        """Exact memo key: the input duties' bit patterns (same inputs -> same floating-point result)."""
        if not BOOL_MEMO:
            return None
        return np.array([duty(v) for v in self.vars], dtype=np.float64).tobytes()

    def prob(self, duty):
        k = self._key(duty)
        if k is not None:
            memo = self.__dict__.setdefault("_pmemo", {})
            r = memo.get(k)
            if r is None:
                r = memo[k] = self._prob(duty)
            return r
        return self._prob(duty)

    def _prob(self, duty):
        return float(self._w(duty)[self.tt].sum())

    def diff_prob(self, v, duty):
        """P(f|v=1 xor f|v=0): probability that input v is sensitized."""
        k = self._key(duty) if v in self.vars else None
        if k is not None:
            memo = self.__dict__.setdefault("_dmemo", {})
            r = memo.get((v, k))
            if r is None:
                r = memo[(v, k)] = self._diff_prob(v, duty)
            return r
        return self._diff_prob(v, duty)

    def _diff_prob(self, v, duty):
        if v not in self.vars:
            return 0.0
        j = self.vars.index(v)
        n = len(self.tt)
        idx = np.arange(n)
        hi = self.tt[idx | (1 << j)]
        lo = self.tt[idx & ~(1 << j)]
        return float(self._w(duty)[hi ^ lo].sum())


_OUT_PORT = {}
LAST_TOTAL_W = None
_POS_UNATE = {}


def _out_port_in(when, cell):
    """First output port of the cell named in a 'when' expression (OpenSTA findExprOutPort). Memoized:
    a pure function of the expression and the cell."""
    key = (cell.name, when)
    if key not in _OUT_PORT:
        _OUT_PORT[key] = _out_port_in_raw(when, cell)
    return _OUT_PORT[key]


def _out_port_in_raw(when, cell):
    for v in BoolFn.get(when).vars:
        p = cell.pins.get(v)
        if p is not None and p.get("dir") == "output":
            return v
    return None


def _pos_unate(cell, frm, to):
    key = (cell.name, frm, to)
    if key not in _POS_UNATE:
        _POS_UNATE[key] = _pos_unate_raw(cell, frm, to)
    return _POS_UNATE[key]


def _pos_unate_raw(cell, frm, to):
    for a in cell.arcs:
        if a.related == frm and a.to == to and a.ttype not in ("setup_rising", "hold_rising", "setup_falling",
                                                                "hold_falling", "min_pulse_width",
                                                                "recovery_rising", "removal_rising"):
            return (a.sense or "non_unate") in ("positive_unate", "non_unate")
    return True


def _energy(tables, slew_rf, load):
    """Average of the non-inf rise/fall energies. slew_rf = (rise slew, fall slew) ps. Uses the exact C port
    (fastlut.energy) when available; falls back to the Python loop below."""
    if libmod._fastlut is not None:
        sr, sf = slew_rf
        r = libmod._fastlut.energy(libmod.table_handle(tables.get("rise_power")),
                                   libmod.table_handle(tables.get("fall_power")),
                                   float("nan") if sr is None else sr, float("nan") if sf is None else sf, load)
        if r is not None:
            return r
    return _energy_py(tables, slew_rf, load)


def _energy_py(tables, slew_rf, load):
    e, n = 0.0, 0
    for rf, name in ((0, "rise_power"), (1, "fall_power")):
        t = tables.get(name)
        s = slew_rf[rf]
        if t is None or s is None or not np.isfinite(s):
            continue
        e += libmod.lut(t, s, load)[0]
        n += 1
    return e / n if n else 0.0


def internal_power(cell, pin_ctx, duty_cache=None):
    """OpenSTA-replica internal power (W) of one instance if it used `cell`.

    pin_ctx: pin -> dict(dens, duty, slew=(r, f) ps, load fF [outputs])."""
    dc = {} if duty_cache is None else duty_cache

    def duty_of(v):
        c = pin_ctx.get(v)
        return c["duty"] if c is not None else 0.5

    def P(expr):
        k = ("p", expr)
        if k not in dc:
            dc[k] = BoolFn.get(expr).prob(duty_of)
        return dc[k]

    def D(func, v):
        k = ("d", func, v)
        if k not in dc:
            dc[k] = BoolFn.get(func).diff_prob(v, duty_of)
        return dc[k]

    total = 0.0
    for pin, groups in cell.ipower.items():
        ctx = pin_ctx.get(pin)
        pi = cell.pins.get(pin, {})
        if ctx is None:
            continue
        if pi.get("dir") == "output":
            func = pi.get("func")
            load = ctx.get("load", 0.0)

            def in_duty(g):
                if g.related is None:
                    return 0.0
                if func and BoolFn.get(func).has(g.related):
                    return D(func, g.related)
                if g.when:
                    return P(g.when)
                return 0.5
            pg_sum = collections.defaultdict(float)
            for g in groups:
                if g.related is not None and g.related in pin_ctx:
                    pg_sum[g.pg] += pin_ctx[g.related]["dens"] * in_duty(g)
            for g in groups:
                if g.related is None or g.related not in pin_ctx:
                    continue
                fr = pin_ctx[g.related]
                pos = _pos_unate(cell, g.related, pin)
                sl = fr["slew"] if pos else (fr["slew"][1], fr["slew"][0])
                e = _energy(g.tables, sl, load)
                ssum = pg_sum.get(g.pg, 0.0)
                w = fr["dens"] * in_duty(g) / ssum if ssum else 0.0
                total += w * e * ctx["dens"]
        else:
            for g in groups:
                e = _energy(g.tables, ctx["slew"], 0.0)
                duty = 1.0
                if g.when:
                    op = _out_port_in(g.when, cell)
                    f = cell.pins[op].get("func") if op else None
                    if f and BoolFn.get(f).has(pin):
                        duty = D(f, pin)
                    else:
                        duty = P(g.when)
                total += e * duty * ctx["dens"]
    return total * FJ


# ----------------------------------------------------------------------------------------------
# Compiled form of internal_power (same result, bit for bit): the per-cell structure (groups, table handles,
# duty expressions, unateness) is resolved once per (cell, set of instance pins); a call then only evaluates.
# ----------------------------------------------------------------------------------------------
_COMPILED = {}


def _compile(cell, keys):
    """keys: the pins present in the instance context. Returns [(kind, pin, terms)] in cell.ipower order."""
    out = []
    for pin, groups in cell.ipower.items():
        if pin not in keys:
            continue
        pi = cell.pins.get(pin, {})
        hr = lambda g: libmod.table_handle(g.tables.get("rise_power"))
        hf = lambda g: libmod.table_handle(g.tables.get("fall_power"))
        if pi.get("dir") == "output":
            func = pi.get("func")
            fn = BoolFn.get(func) if func else None
            terms = []
            for g in groups:
                if g.related is None:
                    dk = ("c", 0.0)
                elif fn is not None and fn.has(g.related):
                    dk = ("d", func, g.related)
                elif g.when:
                    dk = ("p", g.when)
                else:
                    dk = ("c", 0.5)
                rel_in = g.related is not None and g.related in keys
                pos = _pos_unate(cell, g.related, pin) if rel_in else True
                terms.append((g.related, g.pg, dk, rel_in, pos, hr(g), hf(g), g))
            out.append(("o", pin, terms))
        else:
            terms = []
            for g in groups:
                dk = ("c", 1.0)
                if g.when:
                    op = _out_port_in(g.when, cell)
                    f = cell.pins[op].get("func") if op else None
                    if f and BoolFn.get(f).has(pin):
                        dk = ("d", f, pin)
                    else:
                        dk = ("p", g.when)
                terms.append((dk, libmod.table_handle(g.tables.get("rise_power")),
                              libmod.table_handle(g.tables.get("fall_power")), g))
            out.append(("i", pin, terms))
    return out


def internal_power_fast(cell, pin_ctx, duty_cache=None):
    """Same value as internal_power(cell, pin_ctx, duty_cache), same floating-point operations in the same order."""
    dc = {} if duty_cache is None else duty_cache
    key = (cell.name, frozenset(pin_ctx))
    comp = _COMPILED.get(key)
    if comp is None:
        comp = _COMPILED[key] = _compile(cell, pin_ctx)

    def duty_of(v):
        c = pin_ctx.get(v)
        return c["duty"] if c is not None else 0.5

    def duty(dk):
        k = dk[0]
        if k == "c":
            return dk[1]
        if k == "p":
            ck = ("p", dk[1])
            if ck not in dc:
                dc[ck] = BoolFn.get(dk[1]).prob(duty_of)
            return dc[ck]
        ck = ("d", dk[1], dk[2])
        if ck not in dc:
            dc[ck] = BoolFn.get(dk[1]).diff_prob(dk[2], duty_of)
        return dc[ck]
    fl = libmod._fastlut
    nan = float("nan")
    total = 0.0
    for kind, pin, terms in comp:
        ctx = pin_ctx[pin]
        if kind == "o":
            load = ctx.get("load", 0.0)
            pg_sum = collections.defaultdict(float)
            for related, pg, dk, rel_in, pos, hr, hf, g in terms:
                if rel_in:
                    pg_sum[pg] += pin_ctx[related]["dens"] * duty(dk)
            for related, pg, dk, rel_in, pos, hr, hf, g in terms:
                if not rel_in:
                    continue
                fr = pin_ctx[related]
                sl = fr["slew"] if pos else (fr["slew"][1], fr["slew"][0])
                e = None
                if fl is not None:
                    sr, sf = sl
                    e = fl.energy(hr, hf, nan if sr is None else sr, nan if sf is None else sf, load)
                if e is None:
                    e = _energy_py(g.tables, sl, load)
                ssum = pg_sum.get(pg, 0.0)
                w = fr["dens"] * duty(dk) / ssum if ssum else 0.0
                total += w * e * ctx["dens"]
        else:
            for dk, hr, hf, g in terms:
                sl = ctx["slew"]
                e = None
                if fl is not None:
                    sr, sf = sl
                    e = fl.energy(hr, hf, nan if sr is None else sr, nan if sf is None else sf, 0.0)
                if e is None:
                    e = _energy_py(g.tables, sl, 0.0)
                total += e * duty(dk) * ctx["dens"]
    return total * FJ


# ----------------------------------------------------------------------------------------------
# internal_power_fast in C (fastlut.ipower): a plan per (cell, pin set) + per-instance context arrays and duty
# vectors (the same duty() values, from the same per-instance duty cache). Same value as internal_power_fast;
# None -> the caller uses internal_power_fast (a table lookup needs the numpy path).
# ----------------------------------------------------------------------------------------------
_PLANS = {}


def _plan(cell, keys):
    key = (cell.name, keys)
    p = _PLANS.get(key)
    if p is not None:
        return p
    comp = _COMPILED.get(key)
    if comp is None:
        comp = _COMPILED[key] = _compile(cell, keys)
    slot = {pin: i for i, pin in enumerate(sorted(keys))}
    T, dks, dkid = [], [], {}

    def did(dk):
        i = dkid.get(dk)
        if i is None:
            i = dkid[dk] = len(dks)
            dks.append(dk)
        return i
    for kind, pin, terms in comp:
        if kind == "o":
            pgid, body = {}, []
            for related, pg, dk, rel_in, pos, hr, hf, g in terms:
                if not rel_in:
                    continue
                if pg not in pgid:
                    pgid[pg] = len(pgid)
                body += [slot[related], pgid[pg], 1 if pos else 0, hr, hf, did(dk)]
            T += [0, slot[pin], len(body) // 6, len(pgid)] + body
        else:
            body = []
            for dk, hr, hf, g in terms:
                body += [hr, hf, did(dk)]
            T += [1, slot[pin], len(body) // 3, 0] + body
    p = _PLANS[key] = (np.array(T, dtype=np.int64), dks, slot)
    return p


def ctx_arrays(pin_ctx):
    """(dens, slew rise, slew fall, load) per slot (sorted pin names; NaN = None slew)."""
    keys = sorted(pin_ctx)
    nan = float("nan")
    dens = np.array([pin_ctx[k]["dens"] for k in keys], dtype=np.float64)
    sr = np.array([nan if pin_ctx[k]["slew"][0] is None else pin_ctx[k]["slew"][0] for k in keys], dtype=np.float64)
    sf = np.array([nan if pin_ctx[k]["slew"][1] is None else pin_ctx[k]["slew"][1] for k in keys], dtype=np.float64)
    ld = np.array([pin_ctx[k].get("load", 0.0) for k in keys], dtype=np.float64)
    return frozenset(pin_ctx), dens, sr, sf, ld


def internal_power_c(cell, pin_ctx, duty_cache, arrs, load_pin=None, slew_pin=None):
    """internal_power_fast(cell, ctx', duty_cache) where ctx' = pin_ctx with load_pin's load + 1 fF or slew_pin's
    slews + 1 ps (the sizer's d_load / d_slew contexts); None if the C path cannot evaluate it."""
    fl = libmod._fastlut
    if fl is None or not hasattr(fl, "ipower"):
        return None
    keys, dens, sr, sf, ld = arrs
    T, dks, slot = _plan(cell, keys)
    dv = _duty_vec(cell, pin_ctx, duty_cache, dks)
    return fl.ipower(T, dv, dens, sr, sf, ld, slot[load_pin] if load_pin is not None else -1, 1.0,
                     slot[slew_pin] if slew_pin is not None else -1, 1.0)


def _duty_vec(cell, pin_ctx, dc, dks):
    """Duty values of a plan's terms for one instance: exactly internal_power_fast's duty(), cached in dc."""
    dv = dc.get(("plan", cell.name))
    if dv is None:
        def duty_of(v):
            c = pin_ctx.get(v)
            return c["duty"] if c is not None else 0.5
        vals = []
        for dk in dks:
            k = dk[0]
            if k == "c":
                vals.append(dk[1])
                continue
            if k == "p":
                ck = ("p", dk[1])
                if ck not in dc:
                    dc[ck] = BoolFn.get(dk[1]).prob(duty_of)
                vals.append(dc[ck])
                continue
            ck = ("d", dk[1], dk[2])
            if ck not in dc:
                dc[ck] = BoolFn.get(dk[1]).diff_prob(dk[2], duty_of)
            vals.append(dc[ck])
        dv = dc[("plan", cell.name)] = np.array(vals, dtype=np.float64)
    return dv

