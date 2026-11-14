# Slack-budgeted spatial decomposition of the sizing LP (BTP contribution, opt-in: SLP_PART=K).
#
# The LP of one SLP-STA iteration couples every cell through arrival-time variables. We cut the placement into K
# regions (balanced grid on cell coordinates) and give every region its own LP:
#   * columns: the region's cell-choice variables x and the arrival offsets of its pins (+ its endpoint/DRV slacks);
#   * rows: arc rows owned by their target pin's region, endpoint/guard/DRV rows by their slack variable's region;
#   * boundary arrivals: an arrival offset a_u of region g used by a row of region k != g is fixed to a budget d_u in
#     region k (moved to the right-hand side) and bounded a_u <= d_u in region g, so the union of the K solutions is
#     feasible for the full LP's arrival rows (the cut only adds constraints).
#       P stage: d_u = beta * max(slack_u, 0)  (the region upstream may use beta of the slack, downstream assumes it)
#       T stage: d_u = 0                       (no region may delay a pin another region depends on)
#   * boundary cells are frozen for the iteration: a cell whose move appears in a row of another region (its input
#     cap loads a driver there, or its output slew reaches a sink there) keeps its master, so the regions interact only
#     through arrival times, which the budgets cover. The grid is shifted by half a region on alternate iterations
#     (rotating cuts), so frozen cells are free in the next iteration.
#   * T stage, boundary pricing: a region cannot see the failing endpoints of paths that leave it, so every boundary
#     arrival a_u gets the objective weight w_u = number of failing endpoints whose critical path runs through u
#     (one unit per failing endpoint, split evenly over critical predecessors, propagated backwards along edges with
#     slack(u) <= slack(v) + eps). Reducing a_u then earns what it would earn in the full LP (first-order).
# The K LPs are independent and are solved in parallel (forked workers, HiGHS each, row generation as in the full LP).
import os
import time

import numpy as np
import scipy.sparse as sp

try:
    import highspy
except ImportError:
    highspy = None


def regions_of_insts(block, k, phase=0):
    """Instance name -> region id: kx x ky grid on cell-coordinate quantiles (balanced cell counts); phase 1 shifts
    every cut by half a region (rotating cuts)."""
    ky = 2 if k >= 4 else 1
    kx = max(1, k // ky)
    names, xs, ys = [], [], []
    from slp_sizer import sta_name          # LP keys use OpenSTA names (ODB escapes [ ] /)
    for i in block.getInsts():
        x, y = i.getLocation()
        names.append(sta_name(i.getName()))
        xs.append(x)
        ys.append(y)
    xs, ys = np.array(xs, float), np.array(ys, float)
    sh = 0.5 / kx if phase else 0.0
    xq = np.quantile(xs, np.linspace(0, 1, kx + 1)[1:-1] - sh) if kx > 1 else np.zeros(0)
    gx = np.searchsorted(xq, xs, side="right")
    reg = np.zeros(len(names), dtype=np.int64)
    for c in range(kx):
        m = gx == c
        if ky > 1 and m.any():
            yq = np.quantile(ys[m], 0.25 if phase else 0.5)
            reg[m] = c * ky + (ys[m] > yq)
        else:
            reg[m] = c * ky
    return dict(zip(names, reg.tolist()))


def critical_flow(sizer, eps=0.5):
    """w[v]: failing-endpoint flow through vertex v along critical edges (see header). eps in ps."""
    S = sizer.S
    V = len(S.g.pin_names)
    s = np.where(np.isfinite(S.slk), S.slk, np.inf).min(axis=1)
    ins = getattr(S, "_ins", None)
    if ins is None:
        import collections
        ins = collections.defaultdict(list)
        for k in range(len(S.arc_d)):
            ins[S.arc_to[k]].append(S.arc_from[k])
        S._ins = ins
    w = np.zeros(V)
    for (v, rat) in S.ep:
        if s[v] < 0:
            w[v] += 1.0
    for v in reversed(sizer._topo()):
        if w[v] == 0.0:
            continue
        preds = list(ins.get(v, ()))
        if S.drv[v] >= 0:
            preds.append(S.drv[v])
        crit = [u for u in preds if s[u] <= s[v] + eps]
        if crit:
            share = w[v] / len(crit)
            for u in crit:
                w[u] += share
    return w


def highs_rowgen(c, lb, ub, A, b, Aeq, beq, active, time_limit, max_rounds=30):
    """min c x s.t. Aeq x = beq, A x <= b (row generation from `active`), lb <= x <= ub. Returns (x, status str)."""
    inf = highspy.kHighsInf
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(time_limit))
    idx = np.nonzero(active)[0]
    M = sp.vstack([Aeq, A[idx]]).tocsc()
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = A.shape[1], M.shape[0]
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = c, lb, ub
    lp.row_lower_ = np.concatenate([beq, np.full(len(idx), -inf)])
    lp.row_upper_ = np.concatenate([beq, b[idx]])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = M.indptr, M.indices, M.data
    h.passModel(lp)
    x, rounds = None, 0
    while True:
        rounds += 1
        h.run()
        sol = h.getSolution()
        x = np.array(sol.col_value) if sol.value_valid else None
        if x is None:
            break
        new = np.nonzero(((A @ x - b) > 1e-6) & ~active)[0]
        if len(new) == 0 or rounds >= max_rounds:
            break
        active[new] = True
        sub = A[new].tocsr()
        h.addRows(len(new), np.full(len(new), -inf), b[new], sub.nnz,
                  sub.indptr[:-1].astype(np.int32), sub.indices.astype(np.int32), sub.data)
    st = h.getModelStatus()
    ok = x is not None and st in (highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kTimeLimit,
                                  highspy.HighsModelStatus.kInterrupt)
    return (x if ok else None), str(st), rounds, int(active.sum())


def solve_partitioned(sizer, LP, A, b, Aeq, lb, ub, active0, K, fork_map, time_limit):
    """Solve LP as K slack-budgeted region LPs in parallel. Returns (x_full or None, info dict)."""
    t0 = time.time()
    S = sizer.S
    mode = LP.get("mode", "T")
    beta = float(os.environ.get("SLP_PART_BETA", "0.5"))
    phase = sizer.__dict__.setdefault("_part_calls", 0) % 2
    sizer._part_calls += 1
    ireg = regions_of_insts(sizer.block, K, phase)

    def vreg(pin):
        v = S.name2v.get(pin)
        if v is None:
            return 0
        n = S.vinst[v]
        if n is None:                         # port: region of the cell it drives or is driven by
            d = S.drv[v]
            if d >= 0 and S.vinst[d] is not None:
                n = S.vinst[d]
            else:
                for w in S.sinks.get(v, ()):
                    if S.vinst[w] is not None:
                        n = S.vinst[w]
                        break
        return ireg.get(n, 0) if n is not None else 0

    ck = LP["ckeys"]
    nvar = len(ck)
    A = A.tocsr()
    Aeq = Aeq.tocsr()
    if os.environ.get("SLP_PART_SLOW"):
        ctype, creg, rreg, eqreg, cross, delta = _setup_py(sizer, LP, A, Aeq, ireg, vreg, mode, beta)
    else:
        ctype, creg, rreg, eqreg, cross, delta = _setup_np(sizer, LP, A, Aeq, ireg, vreg, mode, beta)
    rows_of_col = A.tocsc()
    cbonus = np.zeros(nvar)
    if mode != "P" and os.environ.get("SLP_PART_PRICE", "1") != "0":
        w = critical_flow(sizer)
        for j in np.nonzero(cross)[0]:
            v = S.name2v.get(ck[j][1])
            if v is not None and w[v] > 0:
                cbonus[j] = 0.5 * w[v]            # rise and fall columns share the vertex's flow
    ub2 = ub.copy()
    ub2[cross] = np.minimum(ub2[cross], delta[cross])
    # boundary cells: freeze them (SLP_PART_FREEZE=1), or (default) keep them free and give every row the worst-case
    # delay increase other regions' cells can cause in it (per cell the largest positive coefficient of its candidates)
    frozen = 0
    freeze = os.environ.get("SLP_PART_FREEZE", "0") == "1"
    cell_of = np.full(nvar, -1, dtype=np.int64)
    for ci, (n, cands) in enumerate(S.cand.items()):
        cell_of[S.xoff[n]:S.xoff[n] + len(cands)] = ci
    for n, cands in (S.cand.items() if freeze else ()):
        off = S.xoff[n]
        js = range(off + 1, off + len(cands))
        if any(len(rr) and (rreg[rr] != creg[j]).any()
               for j in js for rr in (rows_of_col.indices[rows_of_col.indptr[j]:rows_of_col.indptr[j + 1]],)):
            for j in js:
                ub2[j] = 0.0
            frozen += 1
    arc = np.array([k[0] == "arc" for k in LP["rkeys"]], dtype=bool)
    jobs = []
    for k in range(K):
        cols = np.nonzero((creg == k) | (creg == -1))[0]
        rows = np.nonzero(rreg == k)[0]
        erows = np.nonzero(eqreg == k)[0]
        if len(cols) == 0:
            continue
        sub = A[rows]
        bnd = np.nonzero(cross & (creg != k) & (creg != -1))[0]
        rhs = b[rows] - (sub[:, bnd] @ delta[bnd] if len(bnd) else 0.0)
        if not freeze:
            nl = np.nonzero((ctype == 0) & (creg != k))[0]
            if len(nl):
                s2 = sub[:, nl].tocoo()
                pos = s2.data > 0
                if pos.any():
                    rr, cc, vv = s2.row[pos], cell_of[nl[s2.col[pos]]], s2.data[pos]
                    o_ = np.lexsort((cc, rr))
                    rr, cc, vv = rr[o_], cc[o_], vv[o_]
                    first = np.ones(len(rr), dtype=bool)
                    first[1:] = (rr[1:] != rr[:-1]) | (cc[1:] != cc[:-1])
                    starts = np.nonzero(first)[0]
                    mx = np.maximum.reduceat(vv, starts)
                    worst = np.zeros(len(rows))
                    np.add.at(worst, rr[starts], mx)
                    rhs = rhs - worst
        jobs.append(dict(k=k, cols=cols, Asub=sub[:, cols].tocsr(), b=rhs, Aeq=Aeq[erows][:, cols].tocsr(),
                         beq=np.asarray(LP["beq"], float)[erows], c=(np.asarray(LP["c"], float) + cbonus)[cols],
                         lb=lb[cols], ub=ub2[cols], active=active0[rows].copy()))
    t_build = time.time() - t0

    def work(js):
        out = []
        for jb in js:
            ts = time.time()
            x, st, rounds, nrows = highs_rowgen(jb["c"], jb["lb"], jb["ub"], jb["Asub"], jb["b"], jb["Aeq"], jb["beq"],
                                                jb["active"], time_limit)
            out.append((jb["k"], x, st, rounds, nrows, time.time() - ts, jb["Asub"].shape))
        return out
    ts = time.time()
    res = [r for part in fork_map(work, [[jb] for jb in jobs]) for r in part]
    if any(r[1] is None for r in res) and delta.any():
        # a budget was too generous for some region: re-solve all regions with zero budgets (always consistent)
        for jb in jobs:
            bnd = np.nonzero(cross & (creg != jb["k"]) & (creg != -1))[0]
            cols = jb["cols"]
            jb["ub"] = np.where(cross[cols], np.minimum(ub[cols], 0.0), jb["ub"])
            rows = np.nonzero(rreg == jb["k"])[0]
            jb["b"] = b[rows].copy()
            jb["active"] = active0[rows].copy()
        delta[:] = 0.0
        res = [r for part in fork_map(work, [[jb] for jb in jobs]) for r in part]
    t_solve = time.time() - ts
    if os.environ.get("SLP_PART_DEBUG"):
        rk = LP["rkeys"]
        for r_, jb in zip(sorted(res, key=lambda r: r[0]), sorted(jobs, key=lambda j: j["k"])):
            if r_[1] is not None:
                continue
            cols = jb["cols"]
            y = np.zeros(len(cols))
            pos = {c_: i for i, c_ in enumerate(cols)}
            for n, cands in S.cand.items():
                i0 = pos.get(S.xoff[n])
                if i0 is not None:
                    y[i0] = 1.0
            viol = jb["Asub"] @ y - jb["b"]
            rows = np.nonzero(rreg == jb["k"])[0]
            bad = np.argsort(-viol)[:3]
            print("PARTDBG region %d: max row viol %.4g at %s; lb>ub %d; y outside bounds %d; eq viol %.3g" % (
                jb["k"], viol.max(), [(rk[rows[i]], round(float(viol[i]), 4)) for i in bad],
                int((jb["lb"] > jb["ub"]).sum()), int(((y < jb["lb"] - 1e-9) | (y > jb["ub"] + 1e-9)).sum()),
                float(np.abs(jb["Aeq"] @ y - jb["beq"]).max()) if jb["Aeq"].shape[0] else 0.0), flush=True)
    x_full = np.zeros(nvar)
    ok = True
    for (k, x, st, rounds, nrows, secs, shp), jb in zip(sorted(res, key=lambda r: r[0]), sorted(jobs, key=lambda j: j["k"])):
        if x is None:
            ok = False
            continue
        loc = creg[jb["cols"]] == k
        x_full[jb["cols"][loc]] = x[loc]
    info = dict(part_k=K, part_build_s=round(t_build, 1), part_solve_s=round(t_solve, 1), part_cross=int(cross.sum()), part_priced=int((cbonus > 0).sum()), part_frozen=frozen, part_phase=phase,
                part_sub=[(int(r[0]), r[6], round(r[5], 1), r[2]) for r in sorted(res, key=lambda r: r[0])])
    return (x_full if ok else None), info


def _setup_py(sizer, LP, A, Aeq, ireg, vreg, mode, beta):
    """Region bookkeeping, original Python loops (reference for _setup_np)."""
    S = sizer.S
    ck = LP["ckeys"]
    nvar = len(ck)
    ctype = np.zeros(nvar, dtype=np.int8)     # 0 x, 1 arrival, 2 endpoint slack t, 3 W (global), 4 DRV slack
    creg = np.zeros(nvar, dtype=np.int64)
    pin_reg = {}
    for j, key in enumerate(ck):
        kind = key[0]
        if kind == "x":
            creg[j] = ireg.get(key[1], 0)
        elif kind in ("a", "t", "sig"):
            p = key[1]
            r = pin_reg.get(p)
            if r is None:
                r = pin_reg[p] = vreg(p)
            creg[j] = r
            ctype[j] = {"a": 1, "t": 2, "sig": 4}[kind]
        elif kind == "W":
            ctype[j] = 3
            creg[j] = -1
    # row ownership: slack variable (t / sig) if present, else the target arrival (coefficient -1), else any arrival
    nr = A.shape[0]
    rreg = np.zeros(nr, dtype=np.int64)
    ip, ix, iv = A.indptr, A.indices, A.data
    for r in range(nr):
        cols = ix[ip[r]:ip[r + 1]]
        vals = iv[ip[r]:ip[r + 1]]
        ty = ctype[cols]
        m = (ty == 2) | (ty == 4)
        if m.any():
            rreg[r] = creg[cols[m][0]]
            continue
        m = (ty == 1) & (vals == -1.0)
        if m.any():
            rreg[r] = creg[cols[m][0]]
            continue
        m = ty == 1
        if m.any():
            rreg[r] = creg[cols[m][-1]]
            continue
        m = ty == 0
        rreg[r] = creg[cols[m][0]] if m.any() else 0
    eqreg = np.array([creg[Aeq.indices[Aeq.indptr[i]]] if Aeq.indptr[i + 1] > Aeq.indptr[i] else 0
                      for i in range(Aeq.shape[0])], dtype=np.int64)
    # boundary arrivals: used by a row of another region
    rows_of_col = A.tocsc()
    cross = np.zeros(nvar, dtype=bool)
    for j in np.nonzero(ctype == 1)[0]:
        rr = rows_of_col.indices[rows_of_col.indptr[j]:rows_of_col.indptr[j + 1]]
        if len(rr) and (rreg[rr] != creg[j]).any():
            cross[j] = True
    delta = np.zeros(nvar)
    if mode == "P":
        for j in np.nonzero(cross)[0]:
            _, p, rf = ck[j]
            v = S.name2v.get(p)
            s = S.slk[v, rf] if v is not None else 0.0
            pm = float(getattr(sizer.o, "p_margin", 0.0))
            delta[j] = beta * max(float(s) - pm, 0.0) if np.isfinite(s) else 0.0
    return ctype, creg, rreg, eqreg, cross, delta


def _first_in_rows(mask, ip, nnz, last=False):
    """Per CSR row: position of the first (last) nonzero where mask holds, or -1."""
    nr = len(ip) - 1
    out = np.full(nr, -1, dtype=np.int64)
    ne = np.nonzero(ip[1:] > ip[:-1])[0]
    if nnz == 0 or len(ne) == 0:
        return out
    pos = np.arange(nnz, dtype=np.int64)
    if last:
        v = np.where(mask, pos, -1)
        r = np.maximum.reduceat(v, ip[:-1][ne])
        out[ne] = r
    else:
        v = np.where(mask, pos, nnz)
        r = np.minimum.reduceat(v, ip[:-1][ne])
        out[ne] = np.where(r < nnz, r, -1)
    return out


def _setup_np(sizer, LP, A, Aeq, ireg, vreg, mode, beta):
    """Same arrays as _setup_py, vectorized (column layout from build_lp: x | arrivals | t | W | sigma)."""
    S = sizer.S
    ck = LP["ckeys"]
    nvar = len(ck)
    nx = LP["nx"]
    ctype = np.zeros(nvar, dtype=np.int8)
    creg = np.zeros(nvar, dtype=np.int64)
    for n, cands in S.cand.items():
        creg[S.xoff[n]:S.xoff[n] + len(cands)] = ireg.get(n, 0)
    V = len(S.g.pin_names)
    PN = S.g.pin_names
    vr = np.array([vreg(PN[v]) for v in range(V)], dtype=np.int64) if V else np.zeros(0, dtype=np.int64)
    av = LP["avar"]
    vv, rr_ = np.nonzero(av >= 0)
    acol = av[vv, rr_]
    ctype[acol] = 1
    creg[acol] = vr[vv]
    t0, nt = LP["tvar0"], LP["nt"]
    for j, v in enumerate(LP["ep_used"]):
        ctype[t0 + j] = 2
        creg[t0 + j] = vr[v]
    if LP["wvar"] >= 0:
        ctype[LP["wvar"]] = 3
        creg[LP["wvar"]] = -1
    for j in range(LP["wvar"] + 1 if LP["wvar"] >= 0 else t0 + nt, nvar):
        key = ck[j]
        if key is not None and key[0] == "sig":
            ctype[j] = 4
            creg[j] = vreg(key[1])
    ip, ix, iv = A.indptr, A.indices, A.data
    nnz = len(ix)
    ty = ctype[ix]
    f1 = _first_in_rows((ty == 2) | (ty == 4), ip, nnz)
    f2 = _first_in_rows((ty == 1) & (iv == -1.0), ip, nnz)
    l3 = _first_in_rows(ty == 1, ip, nnz, last=True)
    f4 = _first_in_rows(ty == 0, ip, nnz)
    pick = np.where(f1 >= 0, f1, np.where(f2 >= 0, f2, np.where(l3 >= 0, l3, f4)))
    rreg = np.where(pick >= 0, creg[ix[np.maximum(pick, 0)]], 0).astype(np.int64)
    ne = Aeq.indptr[1:] > Aeq.indptr[:-1]
    eqreg = np.zeros(Aeq.shape[0], dtype=np.int64)
    eqreg[ne] = creg[Aeq.indices[Aeq.indptr[:-1][ne]]]
    Cc = A.tocsc()
    colof = np.repeat(np.arange(nvar, dtype=np.int64), np.diff(Cc.indptr))
    mism = rreg[Cc.indices] != creg[colof]
    cross = np.zeros(nvar, dtype=bool)
    cross[np.unique(colof[mism])] = True
    cross &= ctype == 1
    delta = np.zeros(nvar)
    if mode == "P":
        cols = np.nonzero(cross)[0]
        colv = np.full(nvar, -1, dtype=np.int64)
        colrf = np.zeros(nvar, dtype=np.int64)
        colv[acol], colrf[acol] = vv, rr_
        s = S.slk[colv[cols], colrf[cols]]
        pm = float(getattr(sizer.o, "p_margin", 0.0))
        x = s - pm
        delta[cols] = np.where(np.isfinite(s), beta * np.where(x < 0, 0.0, x), 0.0)
    return ctype, creg, rreg, eqreg, cross, delta
