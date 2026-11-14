# Pluggable LP backends for slp_sizer._solve_highs, plus an LP dump for offline solver studies.
#
#   SLP_LP_BACKEND = highs (default, unchanged: highspy.Highs) | pdlp (HiGHS' CPU PDLP) | cuopt (NVIDIA cuOpt)
#                    | cupdlpx (GPU PDLP of cuPDLPx in a worker subprocess run by SLP_GPU_PY; tolerance via
#                      SLP_HIGHS_OPTS='{"pdlp_tol": 1e-6}')
#   SLP_HIGHS_OPTS = JSON dict of extra solver options, e.g. '{"pdlp_d_gap_tol": 1e-7}'
#   SLP_LP_DUMP    = directory: every LP solved is written as lpNNN_<mode>.npz (matrix, bounds, solution,
#                    rounding data) for lp_bench.py
#
# A backend only has to provide the part of the highspy.Highs interface that _solve_highs uses:
# setOptionValue, passModel(HighsLp), run, getModelStatus, getSolution, addRows, getInfo.
# cuOpt needs Python >= 3.12 while OpenROAD embeds 3.10, so CuoptBackend talks to a persistent worker process
# (cuopt_worker.py, run by SLP_CUOPT_PY) through files in SLP_CUOPT_TMP.
import json
import os
import os.path as osp
import subprocess

import numpy as np
import scipy.sparse as sp

try:
    import highspy
except ImportError:
    highspy = None


def env_options():
    s = os.environ.get("SLP_HIGHS_OPTS")
    return json.loads(s) if s else {}


def make(name):
    if name in (None, "", "highs"):
        return highspy.Highs()
    if name == "pdlp":
        h = highspy.Highs()
        h.setOptionValue("solver", "pdlp")
        return h
    if name == "cuopt":
        return CuoptBackend()
    if name == "cupdlpx":
        return CupdlpxBackend()
    if name == "remote_gpu":
        return RemoteGpuBackend()
    raise ValueError("unknown LP backend %r" % name)


_N_DUMP = [0]


def dump(out_dir, sizer, LP, A, b, Aeq, lb, ub, active, x, status, seconds, rounds):
    """Write one LP (full row set + the rows active at the end of row generation), its solution and what the
    rounding step needs (candidate groups, speed-up flags, thresholds)."""
    os.makedirs(out_dir, exist_ok=True)
    S, o = sizer.S, sizer.o
    info = sizer.eq.info
    names = list(S.cand)
    off = np.array([S.xoff[n] for n in names], dtype=np.int64)
    ncand = np.array([len(S.cand[n]) for n in names], dtype=np.int64)
    fast = np.zeros(LP["nx"], dtype=bool)
    for n in names:
        c = S.cand[n]
        for k in range(1, len(c)):
            a, b0 = info[c[k]], info[c[0]]
            fast[S.xoff[n] + k] = a["vt_rank"] < b0["vt_rank"] or a["drive"] > b0["drive"]
    A, Aeq = A.tocsr(), Aeq.tocsr()
    _N_DUMP[0] += 1
    f = osp.join(out_dir, "lp%03d_%s.npz" % (_N_DUMP[0], LP.get("mode", "x")))
    np.savez_compressed(
        f, c=np.asarray(LP["c"], float), lb=lb, ub=ub, b=b, beq=np.asarray(LP["beq"], float),
        A_data=A.data, A_indices=A.indices, A_indptr=A.indptr, A_shape=np.array(A.shape),
        Aeq_data=Aeq.data, Aeq_indices=Aeq.indices, Aeq_indptr=Aeq.indptr, Aeq_shape=np.array(Aeq.shape),
        active=active, n_arc_rows=LP["n_arc_rows"], nx=LP["nx"],
        x=x if x is not None else np.zeros(0), status=str(status), seconds=seconds, rounds=rounds,
        off=off, ncand=ncand, fast=fast, names=np.array(names),
        round_threshold=o.round_threshold, round_fast=getattr(o, "round_fast", o.round_threshold),
        rowgen_tau=getattr(o, "rowgen_tau", 0.0), rowgen_lambda=getattr(o, "rowgen_lambda", 0.0))
    return f


def round_decisions(x, off, ncand, fast, thr, thr_fast):
    """slp_sizer.round_moves without the bookkeeping: {group index: chosen candidate k}."""
    out = {}
    for g in range(len(off)):
        xs = x[off[g]:off[g] + ncand[g]]
        ks = [k for k in range(1, ncand[g]) if xs[k] > 1e-6]
        if not ks:
            continue
        k = max(ks, key=lambda j: xs[j])
        t = thr_fast if fast[off[g] + k] else thr
        if xs[k] > t:
            out[g] = k
    return out


# ----------------------------------------------------------------------------------------------
# cuOpt (GPU) through a worker process
# ----------------------------------------------------------------------------------------------
class _Sol:
    def __init__(self, x):
        self.col_value = list(x) if x is not None else []
        self.value_valid = x is not None


class _Info:
    def __init__(self, obj):
        self.objective_function_value = obj


class _Worker:
    procs = {}

    @classmethod
    def get(cls, script="cuopt_worker.py", py_env="SLP_CUOPT_PY"):
        p = cls.procs.get(script)
        if p is None or p.poll() is not None:
            py = os.environ.get(py_env, "python3.12")
            p = cls.procs[script] = subprocess.Popen([py, "-u", osp.join(osp.dirname(osp.abspath(__file__)), script)],
                                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            ready = p.stdout.readline().strip()
            if ready != "ready":
                raise RuntimeError("%s did not start: %r" % (script, ready))
        return p


class CuoptBackend:
    """Mimics the subset of highspy.Highs used by _solve_highs. Row generation re-solves the grown LP with the
    previous primal (and duals padded with 0 for the new rows) as PDLP warm start."""

    worker = ("cuopt_worker.py", "SLP_CUOPT_PY")

    def __init__(self):
        self.opts = {}
        self.tmp = os.environ.get("SLP_CUOPT_TMP", "/tmp/slp_cuopt")
        os.makedirs(self.tmp, exist_ok=True)
        self.x = self.y = None
        self.status = None
        self.obj = None

    def setOptionValue(self, k, v):
        self.opts[k] = v

    def passModel(self, lp):
        M = sp.csc_matrix((np.asarray(lp.a_matrix_.value_), np.asarray(lp.a_matrix_.index_),
                           np.asarray(lp.a_matrix_.start_)), shape=(lp.num_row_, lp.num_col_))
        self.M = M.tocsr()
        self.c = np.asarray(lp.col_cost_, float)
        self.lb, self.ub = np.asarray(lp.col_lower_, float), np.asarray(lp.col_upper_, float)
        self.rl, self.ru = np.asarray(lp.row_lower_, float), np.asarray(lp.row_upper_, float)

    def addRows(self, n, lower, upper, nnz, starts, index, value):
        starts = np.append(np.asarray(starts, np.int64), nnz)
        R = sp.csr_matrix((np.asarray(value), np.asarray(index), starts), shape=(n, self.M.shape[1]))
        self.M = sp.vstack([self.M, R]).tocsr()
        self.rl = np.concatenate([self.rl, lower])
        self.ru = np.concatenate([self.ru, upper])

    def run(self):
        inf = 1e30
        f = osp.join(self.tmp, "lp_%d.npz" % os.getpid())
        warm = {}
        if self.x is not None:
            warm = dict(x0=self.x, y0=np.concatenate([self.y, np.zeros(self.M.shape[0] - len(self.y))])
                        if self.y is not None else np.zeros(self.M.shape[0]))
        np.savez(f, data=self.M.data, indices=self.M.indices, indptr=self.M.indptr,
                 c=self.c, lb=np.clip(self.lb, -inf, inf), ub=np.clip(self.ub, -inf, inf),
                 rl=np.clip(self.rl, -inf, inf), ru=np.clip(self.ru, -inf, inf),
                 opts=json.dumps(self.opts), **warm)
        w = _Worker.get(*self.worker)
        w.stdin.write(f + "\n")
        w.stdin.flush()
        r = json.loads(w.stdout.readline())
        if r.get("error"):
            raise RuntimeError("%s: %s" % (self.worker[0], r["error"]))
        out = np.load(r["out"])
        self.x = out["x"] if out["x"].size else None
        self.y = out["y"] if out["y"].size else None
        self.status, self.obj = r["status"], r.get("obj")
        self.solver_seconds = r.get("seconds")

    def getModelStatus(self):
        if self.status in ("Optimal", "PrimalFeasible"):
            return highspy.HighsModelStatus.kOptimal
        if self.status == "TimeLimit":
            return highspy.HighsModelStatus.kTimeLimit
        return highspy.HighsModelStatus.kNotset

    def getSolution(self):
        return _Sol(self.x)

    def getInfo(self):
        return _Info(self.obj)


class CupdlpxBackend(CuoptBackend):
    """The same worker-process protocol, solved by cuPDLPx (GPU PDLP) in cupdlpx_worker.py under SLP_GPU_PY."""
    worker = ("cupdlpx_worker.py", "SLP_GPU_PY")


class RemoteGpuBackend(CuoptBackend):
    """LP solved on a remote GPU: the LP file goes to SLP_GPU_QUEUE (a folder a relay on the host copies to the
    cluster's GPU LP server, gpu_server.py) and the solution comes back as <name>.x.npy / .y.npy + <name>.done.
    SLP_GPU_WARM=1: the first solve of an LP starts PDLP from the previous LP's solution of the same stage, matched
    column by column through the stable column names (set_keys); unmatched columns start at 0, all within bounds."""

    _n = [0]
    _prev = {}                     # stage -> {column name: value} of the last solved LP

    def set_keys(self, ckeys, mode):
        self.ckeys, self.mode = ckeys, mode

    def run(self):
        if self.x is None and os.environ.get("SLP_GPU_WARM") and getattr(self, "ckeys", None) is not None:
            prev = RemoteGpuBackend._prev.get(self.mode)
            if prev:
                x0 = np.array([prev.get(k, 0.0) for k in self.ckeys], dtype=float)
                self.x = np.clip(x0, self.lb, self.ub)
                self.y = None
                self._warm_hits = sum(1 for k in self.ckeys if k in prev)
        self._run_remote()
        if getattr(self, "ckeys", None) is not None and self.x is not None and len(self.x) == len(self.ckeys):
            RemoteGpuBackend._prev[self.mode] = dict(zip(self.ckeys, self.x.tolist()))

    def _run_remote(self):
        import time as _t
        inf = 1e30
        q = os.environ.get("SLP_GPU_QUEUE", os.path.join(os.environ.get("SLP_RUNS", "runs"), "gpu_queue"))
        os.makedirs(q, exist_ok=True)
        RemoteGpuBackend._n[0] += 1
        name = "lp_%d_%03d" % (os.getpid(), RemoteGpuBackend._n[0])
        base = osp.join(q, name)
        warm = {}
        if self.x is not None:
            warm = dict(x0=self.x)
            if self.y is not None:
                warm["y0"] = np.concatenate([self.y, np.zeros(self.M.shape[0] - len(self.y))])
        np.savez(base + ".npz", data=self.M.data, indices=self.M.indices, indptr=self.M.indptr,
                 c=self.c, lb=np.clip(self.lb, -inf, inf), ub=np.clip(self.ub, -inf, inf),
                 rl=np.clip(self.rl, -inf, inf), ru=np.clip(self.ru, -inf, inf),
                 opts=json.dumps(self.opts), **warm)
        open(base + ".ready", "w").close()
        t0 = _t.time()
        while not osp.exists(base + ".done"):
            if _t.time() - t0 > float(os.environ.get("SLP_GPU_WAIT", "3600")):
                raise RuntimeError("remote GPU: no answer for " + name)
            _t.sleep(0.1)
        r = json.load(open(base + ".done"))
        if r.get("error"):
            raise RuntimeError("remote GPU: " + r["error"])
        self.x = np.load(base + ".x.npy")
        self.y = np.load(base + ".y.npy")
        self.x = self.x if self.x.size else None
        self.y = self.y if self.y.size else None
        self.status, self.obj = r["status"], r.get("obj")
        self.solver_seconds = r.get("seconds")
        with open(osp.join(q, "solves.log"), "a") as fh:     # GPU solve vs round trip, per LP
            fh.write("%s gpu_s %.3f iters %s round_trip_s %.3f status %s warm_cols %s\n" % (
                name, r.get("seconds", 0), r.get("iters"), _t.time() - t0, r.get("status"),
                getattr(self, "_warm_hits", 0)))
        for ext in (".x.npy", ".y.npy", ".done"):
            try:
                os.remove(base + ext)
            except OSError:
                pass
