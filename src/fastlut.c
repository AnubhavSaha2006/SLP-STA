/* Exact C port of liberty.lut (fast path) and iccad_power._energy.
 *
 * Bit-identical to the Python code: same bisect_left search, same arithmetic in the same order and the same
 * parenthesization (Python evaluates left to right), IEEE-754 doubles on x86-64 SSE2.  Build WITHOUT fast-math and
 * with -ffp-contract=off so the compiler never fuses a*b+c into an FMA or reorders operations.
 * Cases the Python fast path hands to numpy (NaN inputs, single-point slew index of a 2-D table) return None here,
 * and the caller falls back to the original numpy code.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int n1, n2;
    double *i1, *i2, *v; /* v is n1 x n2, row-major */
} Table;

static Table *tables = NULL;
static int n_tables = 0, cap_tables = 0;

static int bisect_left(const double *a, int n, double x) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (a[mid] < x)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* returns 0 on success, 1 if the caller must fall back to numpy */
static int lut_eval(const Table *t, double s, double c, double *val, double *ds, double *dc) {
    int a0, a1;
    double ta;
    if (!(s == s) || !(c == c))
        return 1;
    if (t->n1 == 1) {
        a0 = 0; a1 = 0; ta = 0.0;
    } else {
        int j = bisect_left(t->i1, t->n1, s) - 1;
        if (j < 0) j = 0;
        if (j > t->n1 - 2) j = t->n1 - 2;
        a0 = j; a1 = j + 1;
        ta = (s - t->i1[j]) / (t->i1[j + 1] - t->i1[j]);
    }
    if (t->n2 == 1) {
        double y0 = t->v[a0], y1 = t->v[a1];
        *val = y0 + ta * (y1 - y0);
        *ds = (a1 != a0) ? (y1 - y0) / (t->i1[a1] - t->i1[a0]) : 0.0;
        *dc = 0.0;
        return 0;
    }
    if (a1 == a0)
        return 1;
    {
        int n2 = t->n2;
        int j = bisect_left(t->i2, n2, c) - 1;
        int b0, b1;
        double tb, v00, v01, v10, v11;
        if (j < 0) j = 0;
        if (j > n2 - 2) j = n2 - 2;
        b0 = j; b1 = j + 1;
        tb = (c - t->i2[j]) / (t->i2[j + 1] - t->i2[j]);
        v00 = t->v[a0 * n2 + b0]; v01 = t->v[a0 * n2 + b1];
        v10 = t->v[a1 * n2 + b0]; v11 = t->v[a1 * n2 + b1];
        /* Python: (1 - ta) * (1 - tb) * v00 + (1 - ta) * tb * v01 + ta * (1 - tb) * v10 + ta * tb * v11 */
        *val = ((((1.0 - ta) * (1.0 - tb)) * v00 + ((1.0 - ta) * tb) * v01) + (ta * (1.0 - tb)) * v10) + (ta * tb) * v11;
        *ds = ((1.0 - tb) * (v10 - v00) + tb * (v11 - v01)) / (t->i1[a1] - t->i1[a0]);
        *dc = ((1.0 - ta) * (v01 - v00) + ta * (v11 - v10)) / (t->i2[b1] - t->i2[b0]);
    }
    return 0;
}

static double *to_doubles(PyObject *seq, int *n) {
    PyObject *f = PySequence_Fast(seq, "expected a sequence");
    double *out;
    Py_ssize_t i, m;
    if (!f) return NULL;
    m = PySequence_Fast_GET_SIZE(f);
    out = (double *)malloc(sizeof(double) * (m > 0 ? m : 1));
    for (i = 0; i < m; i++)
        out[i] = PyFloat_AsDouble(PySequence_Fast_GET_ITEM(f, i));
    Py_DECREF(f);
    *n = (int)m;
    return out;
}

/* register(i1, i2, rows) -> handle */
static PyObject *py_register(PyObject *self, PyObject *args) {
    PyObject *i1, *i2, *rows, *rf;
    Table t;
    int r, k, n;
    if (!PyArg_ParseTuple(args, "OOO", &i1, &i2, &rows)) return NULL;
    t.i1 = to_doubles(i1, &t.n1);
    t.i2 = to_doubles(i2, &t.n2);
    if (!t.i1 || !t.i2) return NULL;
    t.v = (double *)malloc(sizeof(double) * t.n1 * t.n2);
    rf = PySequence_Fast(rows, "rows");
    if (!rf) return NULL;
    for (r = 0; r < t.n1; r++) {
        double *row = to_doubles(PySequence_Fast_GET_ITEM(rf, r), &n);
        for (k = 0; k < t.n2; k++) t.v[r * t.n2 + k] = row[k];
        free(row);
    }
    Py_DECREF(rf);
    if (n_tables == cap_tables) {
        cap_tables = cap_tables ? 2 * cap_tables : 1024;
        tables = (Table *)realloc(tables, sizeof(Table) * cap_tables);
    }
    tables[n_tables] = t;
    return PyLong_FromLong(n_tables++);
}

/* lut(handle, s, c) -> (val, ds, dc) or None (fall back to numpy) */
static PyObject *py_lut(PyObject *self, PyObject *args) {
    int h;
    double s, c, val, ds, dc;
    if (!PyArg_ParseTuple(args, "idd", &h, &s, &c)) return NULL;
    if (lut_eval(&tables[h], s, c, &val, &ds, &dc)) Py_RETURN_NONE;
    return Py_BuildValue("(ddd)", val, ds, dc);
}

/* energy(h_rise, h_fall, s_rise, s_fall, load) -> average of the non-inf rise/fall energies (iccad_power._energy).
 * handle -1 = table missing; non-finite slew = skipped (Python: None or not finite).  None -> fall back. */
static PyObject *py_energy(PyObject *self, PyObject *args) {
    int hr, hf, n = 0;
    double sr, sf, load, e = 0.0, val, ds, dc;
    if (!PyArg_ParseTuple(args, "iiddd", &hr, &hf, &sr, &sf, &load)) return NULL;
    if (hr >= 0 && isfinite(sr)) {
        if (lut_eval(&tables[hr], sr, load, &val, &ds, &dc)) Py_RETURN_NONE;
        e += val; n++;
    }
    if (hf >= 0 && isfinite(sf)) {
        if (lut_eval(&tables[hf], sf, load, &val, &ds, &dc)) Py_RETURN_NONE;
        e += val; n++;
    }
    return PyFloat_FromDouble(n ? e / n : 0.0);
}

/* Batch evaluation of the timing-model lookups of every arc (SLPSizer.build_model's arc_eval), same lut_eval as above.
 * arcs_eval(a_inst, a_sig, a_trf, a_sin, a_cl, inst_cur, has_cand, cand_ptr, cand_m, c_ptr, E, NS, ent_h,
 *            st, out6, has_s0, cflag, cdk, csk, miss) -> number of missing (master, signature) memo entries
 * E[m*NS+sig]: entry index, -1 = no matching library arc, -2 = unknown (reported in miss as m,sig; marked -3).
 * ent_h[e*4 + {0,1,2,3}] = table handles cell_rise, cell_fall, rise_transition, fall_transition (-1 = absent).
 * st[a]: 0 = arc contributes nothing, 1 = ok, 2 = needs the Python/numpy path, 3 = memo entry missing. */
static int getbuf(PyObject *o, Py_buffer *b, int w) {
    return PyObject_GetBuffer(o, b, w ? (PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) : PyBUF_C_CONTIGUOUS);
}

static PyObject *py_arcs_eval(PyObject *self, PyObject *args) {
    PyObject *o[20];
    Py_buffer b[20];
    long long NS;
    int i, nb = 20, wfrom = 13;     /* buffers 13.. are outputs (writable); E (10) is written too */
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOLOOOOOOOO", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7],
                          &o[8], &o[9], &o[10], &NS, &o[11], &o[12], &o[13], &o[14], &o[15], &o[16], &o[17], &o[18]))
        return NULL;
    o[19] = NULL;
    nb = 19;
    for (i = 0; i < nb; i++) {
        if (getbuf(o[i], &b[i], i >= wfrom - 1 || i == 10) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    {
        const long long *a_inst = (const long long *)b[0].buf, *a_sig = (const long long *)b[1].buf;
        const long long *a_trf = (const long long *)b[2].buf;
        const double *a_sin = (const double *)b[3].buf, *a_cl = (const double *)b[4].buf;
        const long long *inst_cur = (const long long *)b[5].buf;
        const unsigned char *has_cand = (const unsigned char *)b[6].buf;
        const long long *cand_ptr = (const long long *)b[7].buf, *cand_m = (const long long *)b[8].buf;
        const long long *c_ptr = (const long long *)b[9].buf;
        int *E = (int *)b[10].buf;
        const long long *ent_h = (const long long *)b[11].buf;
        signed char *st = (signed char *)b[12].buf;
        double *out6 = (double *)b[13].buf;
        unsigned char *has_s0 = (unsigned char *)b[14].buf;
        unsigned char *cflag = (unsigned char *)b[15].buf;
        double *cdk = (double *)b[16].buf, *csk = (double *)b[17].buf;
        long long *miss = (long long *)b[18].buf;
        Py_ssize_t na = b[0].len / (Py_ssize_t)sizeof(long long);
        Py_ssize_t maxmiss = b[18].len / (Py_ssize_t)(2 * sizeof(long long));
        long long nmiss = 0;
        Py_ssize_t a;
        for (a = 0; a < na; a++) {
            long long in = a_inst[a], sig = a_sig[a], trf = a_trf[a];
            double sin = a_sin[a], cl = a_cl[a], v, ds, dc;
            int e, status = 1;
            long long hd, hs;
            st[a] = 0;
            has_s0[a] = 0;
            if (in < 0) continue;
            e = E[inst_cur[in] * NS + sig];
            if (e <= -2) {
                if (e == -2 && nmiss < maxmiss) {
                    miss[2 * nmiss] = inst_cur[in]; miss[2 * nmiss + 1] = sig; nmiss++;
                    E[inst_cur[in] * NS + sig] = -3;
                }
                status = 3;
            } else if (e == -1) {
                continue;
            } else {
                hd = ent_h[e * 4 + (trf ? 1 : 0)];
                hs = ent_h[e * 4 + 2 + (trf ? 1 : 0)];
                if (hd < 0) continue;
                if (lut_eval(&tables[hd], sin, cl, &v, &ds, &dc)) { st[a] = 2; continue; }
                out6[a * 6] = v; out6[a * 6 + 1] = ds; out6[a * 6 + 2] = dc;
                if (hs >= 0) {
                    if (lut_eval(&tables[hs], sin, cl, &v, &ds, &dc)) { st[a] = 2; continue; }
                    out6[a * 6 + 3] = v; out6[a * 6 + 4] = ds; out6[a * 6 + 5] = dc;
                    has_s0[a] = 1;
                }
            }
            if (has_cand[in]) {
                long long p, c = c_ptr[a];
                for (p = cand_ptr[in]; p < cand_ptr[in + 1]; p++, c++) {
                    long long m = cand_m[p];
                    int ek = E[m * NS + sig];
                    cflag[c] = 0;
                    if (ek <= -2) {
                        if (ek == -2 && nmiss < maxmiss) {
                            miss[2 * nmiss] = m; miss[2 * nmiss + 1] = sig; nmiss++;
                            E[m * NS + sig] = -3;
                        }
                        status = 3;
                        continue;
                    }
                    if (ek == -1 || status == 3) continue;
                    hd = ent_h[ek * 4 + (trf ? 1 : 0)];
                    hs = ent_h[ek * 4 + 2 + (trf ? 1 : 0)];
                    if (hd < 0) continue;
                    if (lut_eval(&tables[hd], sin, cl, &v, &ds, &dc)) { status = 2; break; }
                    cdk[c] = v;
                    cflag[c] = 1;
                    if (hs >= 0) {
                        if (lut_eval(&tables[hs], sin, cl, &v, &ds, &dc)) { status = 2; break; }
                        csk[c * 3] = v; csk[c * 3 + 1] = ds; csk[c * 3 + 2] = dc;
                        cflag[c] |= 2;
                    }
                }
            }
            st[a] = (signed char)status;
        }
        for (i = 0; i < nb; i++) PyBuffer_Release(&b[i]);
        return PyLong_FromLongLong(nmiss);
    }
}


/* Exact C evaluation of iccad_power.internal_power_fast for one (cell, pin set) plan.
 * ipower(T, duty, dens, sr, sf, load, ovl_slot, ov_load, ovs_slot, ov_slew) -> W, or None if a lookup needs Python.
 * T (int64): per entry [kind (0 output, 1 input), slot, nterms, npg] then per term
 *   output: [rel_slot, pg_id, pos, hr, hf, duty_idx]   input: [hr, hf, duty_idx]
 * dens/sr/sf/load (double, per slot; NaN slew = None). ovl_slot >= 0: that slot's load + ov_load; ovs_slot >= 0:
 * that slot's slews + ov_slew (the d_load / d_slew contexts). Same operations in the same order as the Python code. */
static int energy_c(int hr, int hf, double sr, double sf, double load, double *out) {
    int n = 0;
    double e = 0.0, val, ds, dc;
    if (hr >= 0 && isfinite(sr)) {
        if (lut_eval(&tables[hr], sr, load, &val, &ds, &dc)) return 1;
        e += val; n++;
    }
    if (hf >= 0 && isfinite(sf)) {
        if (lut_eval(&tables[hf], sf, load, &val, &ds, &dc)) return 1;
        e += val; n++;
    }
    *out = n ? e / n : 0.0;
    return 0;
}


/* the ipower evaluation itself: 0 = ok (*out set), 1 = needs the Python path */
static int eval_plan(const long long *T, Py_ssize_t nT, const double *duty, const double *dens, const double *sr,
                     const double *sf, const double *ld, long long ovl_slot, double ovl, long long ovs_slot,
                     double ovs, double *out) {
    double total = 0.0, pg_sum[64];
    Py_ssize_t p = 0;
    int fail = 0;
#define SR(x) ((x) == ovs_slot ? sr[x] + ovs : sr[x])
#define SF(x) ((x) == ovs_slot ? sf[x] + ovs : sf[x])
#define LD(x) ((x) == ovl_slot ? ld[x] + ovl : ld[x])
    while (p < nT && !fail) {
        long long kind = T[p], slot = T[p + 1], nt = T[p + 2], npg = T[p + 3], t;
        p += 4;
        if (kind == 0) {
            double load = LD(slot);
            const long long *q;
            if (npg > 64) { fail = 1; break; }
            for (t = 0; t < npg; t++) pg_sum[t] = 0.0;
            for (t = 0, q = T + p; t < nt; t++, q += 6)
                pg_sum[q[1]] += dens[q[0]] * duty[q[5]];
            for (t = 0, q = T + p; t < nt; t++, q += 6) {
                long long r = q[0];
                double a = SR(r), c = SF(r), e, w, ssum;
                if (!q[2]) { double tmp = a; a = c; c = tmp; }
                if (energy_c((int)q[3], (int)q[4], a, c, load, &e)) { fail = 1; break; }
                ssum = pg_sum[q[1]];
                w = ssum != 0.0 ? dens[r] * duty[q[5]] / ssum : 0.0;
                total += w * e * dens[slot];
            }
            p += 6 * nt;
        } else {
            const long long *q;
            for (t = 0, q = T + p; t < nt; t++, q += 3) {
                double e;
                if (energy_c((int)q[0], (int)q[1], SR(slot), SF(slot), 0.0, &e)) { fail = 1; break; }
                total += e * duty[q[2]] * dens[slot];
            }
            p += 3 * nt;
        }
    }
#undef SR
#undef SF
#undef LD
    *out = total * 1e-15;
    return fail;
}

static PyObject *py_ipower(PyObject *self, PyObject *args) {
    PyObject *o[6];
    Py_buffer b[6];
    long long ovl_slot, ovs_slot;
    double ovl, ovs;
    int i, fail = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOLdLd", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &ovl_slot, &ovl, &ovs_slot, &ovs))
        return NULL;
    for (i = 0; i < 6; i++) {
        if (getbuf(o[i], &b[i], 0) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    const long long *T = (const long long *)b[0].buf;
    Py_ssize_t nT = b[0].len / (Py_ssize_t)sizeof(long long);
    double res;
    fail = eval_plan(T, nT, (const double *)b[1].buf, (const double *)b[2].buf, (const double *)b[3].buf,
                     (const double *)b[4].buf, (const double *)b[5].buf, ovl_slot, ovl, ovs_slot, ovs, &res);
    for (i = 0; i < 6; i++) PyBuffer_Release(&b[i]);
    if (fail) Py_RETURN_NONE;
    return PyFloat_FromDouble(res);
}


/* merge_cand(cand_arcs, at, atrf, xo, r, d0, cp, cf, cdk, sk0, sk2, arc_own, invalid, temp, first, out_slew_dC)
 * The candidate-arc loop of SLPSizer._merge_arcs_fused, building the same Python objects in the same order:
 * arc_own[a] = [(xo + k, r[a] * (cdk[c] - d0[a])) ...] (k > 0, flag bit 0), invalid.add(xo + k) (no bit 0),
 * temp[(v, trf)][k] = max(temp[..].get(k, -1e9), sk0[c]) and first[(v, trf)] = a on first insertion (bit 1),
 * out_slew_dC[(v, trf)] = max(out_slew_dC.get(.., 0.0), sk2[c]) for k == 0 (bit 1). Python max(x, y) keeps x
 * unless y > x; the same rule here. xo[i] is the x offset of cand_arcs[i]'s instance. */
static PyObject *pmax(PyObject *cur, double y) {      /* new reference: max(cur, y) as Python does it */
    double x = PyFloat_AsDouble(cur);
    if (y > x) return PyFloat_FromDouble(y);
    Py_INCREF(cur);
    return cur;
}

static PyObject *py_merge_cand(PyObject *self, PyObject *args) {
    PyObject *o[11], *arc_own, *invalid, *temp, *first, *osd;
    Py_buffer b[11];
    int i, ok = 1;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOOO", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8],
                          &o[9], &o[10], &arc_own, &invalid, &temp, &first, &osd))
        return NULL;
    for (i = 0; i < 11; i++) {
        if (getbuf(o[i], &b[i], 0) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    const long long *ca = (const long long *)b[0].buf, *at = (const long long *)b[1].buf;
    const long long *atrf = (const long long *)b[2].buf, *xo = (const long long *)b[3].buf;
    const double *r = (const double *)b[4].buf, *d0 = (const double *)b[5].buf;
    const long long *cp = (const long long *)b[6].buf, *cf = (const long long *)b[7].buf;
    const double *cdk = (const double *)b[8].buf, *sk0 = (const double *)b[9].buf, *sk2 = (const double *)b[10].buf;
    Py_ssize_t n = b[0].len / (Py_ssize_t)sizeof(long long), t;
    for (t = 0; t < n && ok; t++) {
        long long a = ca[t], v = at[a], trf = atrf[a], x0 = xo[t], c;
        double ra = r[a], da = d0[a];
        PyObject *own = PyList_New(0), *key = NULL, *prev = NULL;
        if (!own) { ok = 0; break; }
        for (c = cp[a]; c < cp[a + 1]; c++) {
            long long k = c - cp[a], f = cf[c];
            if (!(f & 1)) {
                PyObject *xi = PyLong_FromLongLong(x0 + k);
                if (!xi || PySet_Add(invalid, xi) < 0) { Py_XDECREF(xi); ok = 0; break; }
                Py_DECREF(xi);
                continue;
            }
            if (k > 0) {
                PyObject *tp = Py_BuildValue("(Ld)", x0 + k, ra * (cdk[c] - da));
                if (!tp || PyList_Append(own, tp) < 0) { Py_XDECREF(tp); ok = 0; break; }
                Py_DECREF(tp);
            }
            if (f & 2) {
                if (!key) key = Py_BuildValue("(LL)", v, trf);
                if (!key) { ok = 0; break; }
                if (!prev) {
                    prev = PyDict_GetItemWithError(temp, key);           /* borrowed */
                    if (!prev) {
                        if (PyErr_Occurred()) { ok = 0; break; }
                        PyObject *dnew = PyDict_New(), *aa = PyLong_FromLongLong(a);
                        if (!dnew || !aa || PyDict_SetItem(temp, key, dnew) < 0 || PyDict_SetItem(first, key, aa) < 0) {
                            Py_XDECREF(dnew); Py_XDECREF(aa); ok = 0; break;
                        }
                        Py_DECREF(aa);
                        prev = dnew;
                        Py_DECREF(dnew);                                  /* temp holds it */
                    }
                }
                PyObject *kk = PyLong_FromLongLong(k), *cur = PyDict_GetItemWithError(prev, kk), *nv;
                if (!kk) { ok = 0; break; }
                if (cur) nv = pmax(cur, sk0[c]);
                else {
                    PyObject *m0 = PyFloat_FromDouble(-1e9);
                    nv = m0 ? pmax(m0, sk0[c]) : NULL;
                    Py_XDECREF(m0);
                }
                if (!nv || PyDict_SetItem(prev, kk, nv) < 0) { Py_XDECREF(nv); Py_DECREF(kk); ok = 0; break; }
                Py_DECREF(nv);
                Py_DECREF(kk);
                if (k == 0) {
                    PyObject *cur2 = PyDict_GetItemWithError(osd, key), *nv2;
                    if (cur2) nv2 = pmax(cur2, sk2[c]);
                    else {
                        PyObject *z = PyFloat_FromDouble(0.0);
                        nv2 = z ? pmax(z, sk2[c]) : NULL;
                        Py_XDECREF(z);
                    }
                    if (!nv2 || PyDict_SetItem(osd, key, nv2) < 0) { Py_XDECREF(nv2); ok = 0; break; }
                    Py_DECREF(nv2);
                }
            }
        }
        Py_XDECREF(key);
        if (ok && PyList_SetItem(arc_own, (Py_ssize_t)a, own) < 0) ok = 0;   /* steals own */
        else if (!ok) Py_DECREF(own);
    }
    for (i = 0; i < 11; i++) PyBuffer_Release(&b[i]);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}


/* terms_raw(arc_own, arc_dC, arc_dS, arc_to, arc_from, arc_frf, drv, load_terms, slew_terms)
 * SLPSizer._arc_terms_raw in C: for each arc a in order: own terms (xi, dd); load terms (xi, arc_dC[a] * dc) of
 * load_terms[arc_to[a]] if arc_dC[a] != 0; slew terms (xi, arc_dS[a] * ds) of slew_terms[(du, arc_frf[a])] with
 * du = drv[u] if drv[u] >= 0 else u, u = arc_from[a], if arc_dS[a] != 0. Returns bytes (ta int64, tk int8,
 * tx int64, tv double), the same values in the same order. */
typedef struct { long long *a, *x; signed char *k; double *v; Py_ssize_t n, cap; } TermBuf;
static int tb_push(TermBuf *t, long long a, int k, long long x, double v) {
    if (t->n == t->cap) {
        Py_ssize_t c = t->cap ? 2 * t->cap : 1 << 16;
        long long *na = realloc(t->a, c * sizeof(long long)), *nx;
        if (!na) return -1; t->a = na;
        nx = realloc(t->x, c * sizeof(long long)); if (!nx) return -1; t->x = nx;
        signed char *nk = realloc(t->k, c); if (!nk) return -1; t->k = nk;
        double *nv = realloc(t->v, c * sizeof(double)); if (!nv) return -1; t->v = nv;
        t->cap = c;
    }
    t->a[t->n] = a; t->k[t->n] = (signed char)k; t->x[t->n] = x; t->v[t->n] = v; t->n++;
    return 0;
}
static int push_pairs(TermBuf *t, PyObject *seq, long long a, int k, double mul, int use_mul) {
    PyObject *it = PyObject_GetIter(seq), *item;
    if (!it) return -1;
    while ((item = PyIter_Next(it))) {
        PyObject *x = PySequence_GetItem(item, 0), *y = PySequence_GetItem(item, 1);
        long long xi = x ? PyLong_AsLongLong(x) : -1;
        double val = y ? PyFloat_AsDouble(y) : 0.0;
        Py_XDECREF(x); Py_XDECREF(y); Py_DECREF(item);
        if (PyErr_Occurred()) { Py_DECREF(it); return -1; }
        if (tb_push(t, a, k, xi, use_mul ? mul * val : val) < 0) { Py_DECREF(it); PyErr_NoMemory(); return -1; }
    }
    Py_DECREF(it);
    return PyErr_Occurred() ? -1 : 0;
}
static PyObject *py_terms_raw(PyObject *self, PyObject *args) {
    PyObject *own, *o[6], *lt, *st;
    Py_buffer b[6];
    int i, ok = 1;
    TermBuf t = {0};
    if (!PyArg_ParseTuple(args, "OOOOOOOOO", &own, &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &lt, &st)) return NULL;
    for (i = 0; i < 6; i++) {
        if (getbuf(o[i], &b[i], 0) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    const double *dC = (const double *)b[0].buf, *dS = (const double *)b[1].buf;
    const long long *ato = (const long long *)b[2].buf, *afrom = (const long long *)b[3].buf;
    const long long *afrf = (const long long *)b[4].buf, *drv = (const long long *)b[5].buf;
    Py_ssize_t na = PyList_GET_SIZE(own), a;
    for (a = 0; a < na && ok; a++) {
        PyObject *ow = PyList_GET_ITEM(own, a);                      /* borrowed */
        int truthy = PyObject_IsTrue(ow);
        if (truthy < 0) { ok = 0; break; }
        if (truthy && push_pairs(&t, ow, a, 0, 0.0, 0) < 0) { ok = 0; break; }
        if (dC[a] != 0.0) {
            PyObject *key = PyLong_FromLongLong(ato[a]), *lst = key ? PyDict_GetItemWithError(lt, key) : NULL;
            Py_XDECREF(key);
            if (!lst && PyErr_Occurred()) { ok = 0; break; }
            if (lst && push_pairs(&t, lst, a, 1, dC[a], 1) < 0) { ok = 0; break; }
        }
        if (dS[a] != 0.0) {
            long long u = afrom[a], du = drv[u] >= 0 ? drv[u] : u;
            PyObject *key = Py_BuildValue("(LL)", du, afrf[a]), *lst = key ? PyDict_GetItemWithError(st, key) : NULL;
            Py_XDECREF(key);
            if (!lst && PyErr_Occurred()) { ok = 0; break; }
            if (lst && push_pairs(&t, lst, a, 2, dS[a], 1) < 0) { ok = 0; break; }
        }
    }
    for (i = 0; i < 6; i++) PyBuffer_Release(&b[i]);
    PyObject *res = NULL;
    if (ok)
        res = Py_BuildValue("(y#y#y#y#)", (const char *)t.a, (Py_ssize_t)(t.n * sizeof(long long)), (const char *)t.k,
                            (Py_ssize_t)t.n, (const char *)t.x, (Py_ssize_t)(t.n * sizeof(long long)), (const char *)t.v,
                            (Py_ssize_t)(t.n * sizeof(double)));
    free(t.a); free(t.x); free(t.k); free(t.v);
    return res;
}



/* ---------------------------------------------------------------------------------------------------------------
 * Power model assembly (SLPSizer._power_model) in C: the same values in the same order.
 * reg_plan(int64 plan) / reg_duty(double duties) -> id: plans and duty vectors are registered once and reused.
 * pw_assemble(... see slp_sizer._power_model_c) computes base / ratio / dP/dC / dP/ds / fan-out / candidate costs.
 * Independent internal-power evaluations run in parallel (OpenMP); every sum is formed serially in Python's order.
 * ------------------------------------------------------------------------------------------------------------- */
typedef struct { long long *p; Py_ssize_t n; } PlanRec;
typedef struct { double *d; Py_ssize_t n; } DutyRec;
static PlanRec *g_plans = NULL; static Py_ssize_t g_nplans = 0, g_cplans = 0;
static DutyRec *g_duties = NULL; static Py_ssize_t g_nduties = 0, g_cduties = 0;

static PyObject *py_reg_plan(PyObject *self, PyObject *args) {
    PyObject *o; Py_buffer b;
    if (!PyArg_ParseTuple(args, "O", &o)) return NULL;
    if (getbuf(o, &b, 0) < 0) return NULL;
    if (g_nplans == g_cplans) {
        Py_ssize_t c = g_cplans ? 2 * g_cplans : 1024;
        PlanRec *np_ = realloc(g_plans, c * sizeof(PlanRec));
        if (!np_) { PyBuffer_Release(&b); return PyErr_NoMemory(); }
        g_plans = np_; g_cplans = c;
    }
    Py_ssize_t n = b.len / (Py_ssize_t)sizeof(long long);
    long long *cp = malloc((n > 0 ? n : 1) * sizeof(long long));
    if (!cp) { PyBuffer_Release(&b); return PyErr_NoMemory(); }
    memcpy(cp, b.buf, n * sizeof(long long));
    PyBuffer_Release(&b);
    g_plans[g_nplans].p = cp; g_plans[g_nplans].n = n;
    return PyLong_FromSsize_t(g_nplans++);
}

static PyObject *py_reg_duty(PyObject *self, PyObject *args) {
    PyObject *o; Py_buffer b;
    if (!PyArg_ParseTuple(args, "O", &o)) return NULL;
    if (getbuf(o, &b, 0) < 0) return NULL;
    if (g_nduties == g_cduties) {
        Py_ssize_t c = g_cduties ? 2 * g_cduties : 4096;
        DutyRec *nd = realloc(g_duties, c * sizeof(DutyRec));
        if (!nd) { PyBuffer_Release(&b); return PyErr_NoMemory(); }
        g_duties = nd; g_cduties = c;
    }
    Py_ssize_t n = b.len / (Py_ssize_t)sizeof(double);
    double *cp = malloc((n > 0 ? n : 1) * sizeof(double));
    if (!cp) { PyBuffer_Release(&b); return PyErr_NoMemory(); }
    memcpy(cp, b.buf, n * sizeof(double));
    PyBuffer_Release(&b);
    g_duties[g_nduties].d = cp; g_duties[g_nduties].n = n;
    return PyLong_FromSsize_t(g_nduties++);
}

typedef struct {
    const long long *i_ptr, *i_curplan, *i_curduty, *i_pinptr, *i_pinv, *i_curm;
    const double *i_psint, *i_psleak, *i_curleak;
    const long long *v_inst, *v_slot, *v_drv, *v_pinid;
    const double *v_densact;
    double *s_dens, *s_sr, *s_sf, *s_ld;
    const double *cap; const unsigned char *isin; long long NP;
    double *base, *ratio;
} PwCtx;

static int pw_eval(const PwCtx *c, long long i, long long plan, long long duty, long long ovl, long long ovs, double *out) {
    long long off = c->i_ptr[i];
    return eval_plan(g_plans[plan].p, g_plans[plan].n, g_duties[duty].d, c->s_dens + off, c->s_sr + off, c->s_sf + off,
                     c->s_ld + off, ovl, 1.0, ovs, 1.0, out);
}

static PyObject *py_pw_assemble(PyObject *self, PyObject *args) {
    enum { NB = 32 };
    PyObject *o[NB], *slew_terms, *sinks;
    Py_buffer b[NB];
    double vdd2;
    long long NP;
    int i, nb = 31;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOOOOOOOOOOOOOOOOOOLdOO",
                          &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8], &o[9], &o[10], &o[11],
                          &o[12], &o[13], &o[14], &o[15], &o[16], &o[17], &o[18], &o[19], &o[20], &o[21], &o[22],
                          &o[23], &o[24], &o[25], &o[26], &o[27], &o[28], &o[29], &o[30], &NP, &vdd2, &slew_terms,
                          &sinks))
        return NULL;
    for (i = 0; i < nb; i++) {
        if (getbuf(o[i], &b[i], i >= 28) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    /* 0 i_ptr 1 i_slotv 2 i_curplan 3 i_curduty 4 i_psint 5 i_psleak 6 i_curleak 7 i_pinptr 8 i_pinv 9 i_curm
       10 v_inst 11 v_slot 12 v_drv 13 v_sr 14 v_sf 15 v_ld 16 v_densact 17 v_pinid 18 s_dens
       19 c_inst 20 c_ptr 21 k_plan 22 k_duty 23 k_leak 24 k_m 25 k_xi 26 cap 27 isin
       28 out (write) 29 done (write, uint8 per x) 30 scratch base+ratio (write, 2*I) */
    PwCtx c;
    long long I = b[2].len / (Py_ssize_t)sizeof(long long), V = b[10].len / (Py_ssize_t)sizeof(long long);
    long long NS = b[1].len / (Py_ssize_t)sizeof(long long), NC = b[19].len / (Py_ssize_t)sizeof(long long);
    long long NK = b[21].len / (Py_ssize_t)sizeof(long long);
    const long long *i_slotv = b[1].buf;
    const double *v_sr = b[13].buf, *v_sf = b[14].buf, *v_ld = b[15].buf;
    c.i_ptr = b[0].buf; c.i_curplan = b[2].buf; c.i_curduty = b[3].buf; c.i_psint = b[4].buf; c.i_psleak = b[5].buf;
    c.i_curleak = b[6].buf; c.i_pinptr = b[7].buf; c.i_pinv = b[8].buf; c.i_curm = b[9].buf;
    c.v_inst = b[10].buf; c.v_slot = b[11].buf; c.v_drv = b[12].buf; c.v_densact = b[16].buf; c.v_pinid = b[17].buf;
    c.s_dens = b[18].buf; c.cap = b[26].buf; c.isin = b[27].buf; c.NP = NP;
    const long long *c_inst = b[19].buf, *c_ptr = b[20].buf, *k_plan = b[21].buf, *k_duty = b[22].buf;
    const double *k_leak = b[23].buf; const long long *k_m = b[24].buf, *k_xi = b[25].buf;
    double *out = b[28].buf; unsigned char *done = b[29].buf; double *scratch = b[30].buf;
    c.base = scratch; c.ratio = scratch + I;
    int fail = 0;
    double *kval = malloc((NK > 0 ? NK : 1) * sizeof(double));
    double *dpdc = malloc((V > 0 ? V : 1) * sizeof(double)), *dpds = malloc((V > 0 ? V : 1) * sizeof(double));
    unsigned char *needc = calloc(V > 0 ? V : 1, 1), *needs = calloc(V > 0 ? V : 1, 1);
    c.s_sr = malloc((NS > 0 ? NS : 1) * sizeof(double)); c.s_sf = malloc((NS > 0 ? NS : 1) * sizeof(double));
    c.s_ld = malloc((NS > 0 ? NS : 1) * sizeof(double));
    double *fo = calloc(b[28].len / sizeof(double) > 0 ? b[28].len / sizeof(double) : 1, sizeof(double));
    if (!kval || !dpdc || !dpds || !needc || !needs || !c.s_sr || !c.s_sf || !c.s_ld || !fo) { fail = 2; goto done_; }
    /* per-slot context (same values as ctx_of: slews NaN when not finite, load of the vertex) */
    for (long long k2 = 0; k2 < NS; k2++) {
        long long v = i_slotv[k2];
        c.s_sr[k2] = v_sr[v]; c.s_sf[k2] = v_sf[v]; c.s_ld[k2] = v_ld[v];
    }
    /* base and ratio per instance */
    {
        int f = 0;
        #pragma omp parallel for schedule(dynamic, 256) reduction(|:f)
        for (long long ii = 0; ii < I; ii++) {
            double pm = 0.0;
            if (c.i_curplan[ii] >= 0) {
                if (pw_eval(&c, ii, c.i_curplan[ii], c.i_curduty[ii], -1, -1, &pm)) f = 1;
                c.base[ii] = pm;
            } else c.base[ii] = 0.0;
            double ps = c.i_psint[ii];
            c.ratio[ii] = (pm > 1e-15 && 0.5 <= ps / pm && ps / pm <= 2.0) ? ps / pm : 1.0;
        }
        if (f) { fail = 1; goto done_; }
    }
    /* which drivers (dP/dC) and sinks (dP/ds) are needed */
    for (long long cc = 0; cc < NC; cc++) {
        long long ii = c_inst[cc];
        if (c.i_curplan[ii] < 0) continue;
        if (c_ptr[cc + 1] - c_ptr[cc] < 2) continue;
        for (long long p = c.i_pinptr[ii]; p < c.i_pinptr[ii + 1]; p++) {
            long long v = c.i_pinv[p];
            if (c.v_drv[v] < 0 || !c.isin[c.i_curm[ii] * NP + c.v_pinid[v]]) continue;
            long long d = c.v_drv[v];
            if (c.v_inst[d] >= 0) needc[d] = 1;
        }
    }
    {
        Py_ssize_t pos = 0;
        PyObject *key, *val;
        while (PyDict_Next(slew_terms, &pos, &key, &val)) {
            long long q = PyLong_AsLongLong(PyTuple_GET_ITEM(key, 0));
            PyObject *qk = PyLong_FromLongLong(q), *sl = qk ? PyDict_GetItemWithError(sinks, qk) : NULL;
            Py_XDECREF(qk);
            if (!sl) { if (PyErr_Occurred()) { fail = 2; goto done_; } continue; }
            Py_ssize_t ns = PyList_GET_SIZE(sl), j;
            for (j = 0; j < ns; j++) {
                long long sv = PyLong_AsLongLong(PyList_GET_ITEM(sl, j));
                if (c.v_inst[sv] >= 0) needs[sv] = 1;
            }
        }
        if (PyErr_Occurred()) { fail = 2; goto done_; }
    }
    {
        int f = 0;
        #pragma omp parallel for schedule(dynamic, 1024) reduction(|:f)
        for (long long v = 0; v < V; v++) {
            if (needc[v]) {
                long long nd = c.v_inst[v];
                if (c.i_curplan[nd] < 0 || c.v_slot[v] < 0) dpdc[v] = 0.0;
                else {
                    double e;
                    if (pw_eval(&c, nd, c.i_curplan[nd], c.i_curduty[nd], c.v_slot[v], -1, &e)) f = 1;
                    dpdc[v] = c.ratio[nd] * (e - c.base[nd]);
                }
            }
            if (needs[v]) {
                long long ns_ = c.v_inst[v];
                if (c.i_curplan[ns_] < 0 || c.v_slot[v] < 0 || !isfinite(v_sr[v]) || !isfinite(v_sf[v])) dpds[v] = 0.0;
                else {
                    double e;
                    if (pw_eval(&c, ns_, c.i_curplan[ns_], c.i_curduty[ns_], -1, c.v_slot[v], &e)) f = 1;
                    dpds[v] = c.ratio[ns_] * (e - c.base[ns_]);
                }
            }
        }
        if (f) { fail = 1; goto done_; }
    }
    /* candidate internal powers (k > 0), in parallel */
    {
        int f = 0;
        #pragma omp parallel for schedule(dynamic, 64) reduction(|:f)
        for (long long cc = 0; cc < NC; cc++) {
            long long ii = c_inst[cc];
            if (c.i_curplan[ii] < 0) continue;
            for (long long kk = c_ptr[cc] + 1; kk < c_ptr[cc + 1]; kk++)
                if (pw_eval(&c, ii, k_plan[kk], k_duty[kk], -1, -1, &kval[kk])) f = 1;
        }
        if (f) { fail = 1; goto done_; }
    }
    /* fan-out: slew_terms in dict order, g = sequential sum over the sinks */
    {
        Py_ssize_t pos = 0;
        PyObject *key, *val;
        while (PyDict_Next(slew_terms, &pos, &key, &val)) {
            long long q = PyLong_AsLongLong(PyTuple_GET_ITEM(key, 0));
            PyObject *qk = PyLong_FromLongLong(q), *sl = qk ? PyDict_GetItemWithError(sinks, qk) : NULL;
            Py_XDECREF(qk);
            double g = 0.0;
            if (sl) {
                Py_ssize_t ns = PyList_GET_SIZE(sl), j;
                for (j = 0; j < ns; j++) {
                    long long sv = PyLong_AsLongLong(PyList_GET_ITEM(sl, j));
                    if (c.v_inst[sv] >= 0) g += dpds[sv];
                }
            }
            if (g == 0.0) continue;
            Py_ssize_t nt = PyList_GET_SIZE(val), j;
            for (j = 0; j < nt; j++) {
                PyObject *t = PyList_GET_ITEM(val, j);
                long long xi = PyLong_AsLongLong(PyTuple_GET_ITEM(t, 0));
                double dsl = PyFloat_AsDouble(PyTuple_GET_ITEM(t, 1));
                fo[xi] += 0.5 * g * dsl;
            }
        }
        if (PyErr_Occurred()) { fail = 2; goto done_; }
    }
    /* candidate costs */
    for (long long cc = 0; cc < NC; cc++) {
        long long ii = c_inst[cc];
        if (c.i_curplan[ii] < 0) continue;
        double r = c.ratio[ii], l_lib = c.i_curleak[ii], ps2 = c.i_psleak[ii];
        long long cm = c.i_curm[ii];
        for (long long kk = c_ptr[cc]; kk < c_ptr[cc + 1]; kk++) {
            long long k = kk - c_ptr[cc], xi = k_xi[kk];
            double p_int = r * (k == 0 ? c.base[ii] : kval[kk]);
            double p_leak = l_lib > 0 ? ps2 * (k_leak[kk] / l_lib) : ps2;
            double p_in = 0.0;
            if (k > 0) {
                for (long long p = c.i_pinptr[ii]; p < c.i_pinptr[ii + 1]; p++) {
                    long long v = c.i_pinv[p];
                    if (c.v_drv[v] < 0 || !c.isin[cm * NP + c.v_pinid[v]]) continue;
                    long long d = c.v_drv[v];
                    if (c.v_inst[d] < 0) continue;
                    double dcap = c.cap[k_m[kk] * NP + c.v_pinid[v]] - c.cap[cm * NP + c.v_pinid[v]];
                    if (dcap == 0.0) continue;
                    double dens = c.v_densact[d];
                    p_in += 0.5 * vdd2 * dens * dcap * 1e-15 + dpdc[d] * dcap;
                }
            }
            out[xi] = (p_int + p_leak + p_in + fo[xi]) * 1e9;
            done[xi] = 1;
        }
    }
done_:
    free(kval); free(dpdc); free(dpds); free(needc); free(needs); free(c.s_sr); free(c.s_sf); free(c.s_ld); free(fo);
    for (i = 0; i < nb; i++) PyBuffer_Release(&b[i]);
    if (fail == 2 && PyErr_Occurred()) return NULL;
    return PyLong_FromLong(fail);
}


/* merge_cand_flat: merge_cand with the own terms written to flat arrays instead of Python lists:
 * own_start[a] / own_end[a] (int64, -1 = arc without own list) into own_xi (int64) / own_dd (double), in arc order;
 * invalid / temp / first / out_slew_dC exactly as merge_cand. Returns the number of own terms written. */
static PyObject *py_merge_cand_flat(PyObject *self, PyObject *args) {
    PyObject *o[15], *invalid, *temp, *first, *osd;
    Py_buffer b[15];
    int i, ok = 1;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOOOOOO", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8],
                          &o[9], &o[10], &o[11], &o[12], &o[13], &o[14], &invalid, &temp, &first, &osd))
        return NULL;
    for (i = 0; i < 15; i++) {
        if (getbuf(o[i], &b[i], i >= 11) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    const long long *ca = (const long long *)b[0].buf, *at = (const long long *)b[1].buf;
    const long long *atrf = (const long long *)b[2].buf, *xo = (const long long *)b[3].buf;
    const double *r = (const double *)b[4].buf, *d0 = (const double *)b[5].buf;
    const long long *cp = (const long long *)b[6].buf, *cf = (const long long *)b[7].buf;
    const double *cdk = (const double *)b[8].buf, *sk0 = (const double *)b[9].buf, *sk2 = (const double *)b[10].buf;
    long long *ost = (long long *)b[11].buf, *oen = (long long *)b[12].buf, *oxi = (long long *)b[13].buf;
    double *odd = (double *)b[14].buf;
    Py_ssize_t n = b[0].len / (Py_ssize_t)sizeof(long long), t;
    long long w = 0;
    for (t = 0; t < n && ok; t++) {
        long long a = ca[t], v = at[a], trf = atrf[a], x0 = xo[t], c;
        double ra = r[a], da = d0[a];
        PyObject *key = NULL, *prev = NULL;
        ost[a] = w;
        for (c = cp[a]; c < cp[a + 1]; c++) {
            long long k = c - cp[a], f = cf[c];
            if (!(f & 1)) {
                PyObject *xi = PyLong_FromLongLong(x0 + k);
                if (!xi || PySet_Add(invalid, xi) < 0) { Py_XDECREF(xi); ok = 0; break; }
                Py_DECREF(xi);
                continue;
            }
            if (k > 0) { oxi[w] = x0 + k; odd[w] = ra * (cdk[c] - da); w++; }
            if (f & 2) {
                if (!key) key = Py_BuildValue("(LL)", v, trf);
                if (!key) { ok = 0; break; }
                if (!prev) {
                    prev = PyDict_GetItemWithError(temp, key);
                    if (!prev) {
                        if (PyErr_Occurred()) { ok = 0; break; }
                        PyObject *dnew = PyDict_New(), *aa = PyLong_FromLongLong(a);
                        if (!dnew || !aa || PyDict_SetItem(temp, key, dnew) < 0 || PyDict_SetItem(first, key, aa) < 0) {
                            Py_XDECREF(dnew); Py_XDECREF(aa); ok = 0; break;
                        }
                        Py_DECREF(aa);
                        prev = dnew;
                        Py_DECREF(dnew);
                    }
                }
                PyObject *kk = PyLong_FromLongLong(k), *cur = kk ? PyDict_GetItemWithError(prev, kk) : NULL, *nv;
                if (!kk) { ok = 0; break; }
                if (cur) nv = pmax(cur, sk0[c]);
                else {
                    PyObject *m0 = PyFloat_FromDouble(-1e9);
                    nv = m0 ? pmax(m0, sk0[c]) : NULL;
                    Py_XDECREF(m0);
                }
                if (!nv || PyDict_SetItem(prev, kk, nv) < 0) { Py_XDECREF(nv); Py_DECREF(kk); ok = 0; break; }
                Py_DECREF(nv);
                Py_DECREF(kk);
                if (k == 0) {
                    PyObject *cur2 = PyDict_GetItemWithError(osd, key), *nv2;
                    if (cur2) nv2 = pmax(cur2, sk2[c]);
                    else {
                        PyObject *z = PyFloat_FromDouble(0.0);
                        nv2 = z ? pmax(z, sk2[c]) : NULL;
                        Py_XDECREF(z);
                    }
                    if (!nv2 || PyDict_SetItem(osd, key, nv2) < 0) { Py_XDECREF(nv2); ok = 0; break; }
                    Py_DECREF(nv2);
                }
            }
        }
        Py_XDECREF(key);
        oen[a] = w;
    }
    for (i = 0; i < 15; i++) PyBuffer_Release(&b[i]);
    if (!ok) return NULL;
    return PyLong_FromLongLong(w);
}

/* terms_raw_flat: terms_raw with the own terms taken from the flat arrays (own_start/own_end/own_xi/own_dd) */
static PyObject *py_terms_raw_flat(PyObject *self, PyObject *args) {
    PyObject *o[10], *lt, *st;
    Py_buffer b[10];
    int i, ok = 1;
    TermBuf t = {0};
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOO", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8], &o[9],
                          &lt, &st))
        return NULL;
    for (i = 0; i < 10; i++) {
        if (getbuf(o[i], &b[i], 0) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    const long long *ost = b[0].buf, *oen = b[1].buf, *oxi = b[2].buf;
    const double *odd = b[3].buf, *dC = b[4].buf, *dS = b[5].buf;
    const long long *ato = b[6].buf, *afrom = b[7].buf, *afrf = b[8].buf, *drv = b[9].buf;
    Py_ssize_t na = b[4].len / (Py_ssize_t)sizeof(double), a;
    for (a = 0; a < na && ok; a++) {
        if (ost[a] >= 0)
            for (long long w = ost[a]; w < oen[a]; w++)
                if (tb_push(&t, a, 0, oxi[w], odd[w]) < 0) { PyErr_NoMemory(); ok = 0; break; }
        if (!ok) break;
        if (dC[a] != 0.0) {
            PyObject *key = PyLong_FromLongLong(ato[a]), *lst = key ? PyDict_GetItemWithError(lt, key) : NULL;
            Py_XDECREF(key);
            if (!lst && PyErr_Occurred()) { ok = 0; break; }
            if (lst && push_pairs(&t, lst, a, 1, dC[a], 1) < 0) { ok = 0; break; }
        }
        if (dS[a] != 0.0) {
            long long u = afrom[a], du = drv[u] >= 0 ? drv[u] : u;
            PyObject *key = Py_BuildValue("(LL)", du, afrf[a]), *lst = key ? PyDict_GetItemWithError(st, key) : NULL;
            Py_XDECREF(key);
            if (!lst && PyErr_Occurred()) { ok = 0; break; }
            if (lst && push_pairs(&t, lst, a, 2, dS[a], 1) < 0) { ok = 0; break; }
        }
    }
    for (i = 0; i < 10; i++) PyBuffer_Release(&b[i]);
    PyObject *res = NULL;
    if (ok)
        res = Py_BuildValue("(y#y#y#y#)", (const char *)t.a, (Py_ssize_t)(t.n * sizeof(long long)), (const char *)t.k,
                            (Py_ssize_t)t.n, (const char *)t.x, (Py_ssize_t)(t.n * sizeof(long long)), (const char *)t.v,
                            (Py_ssize_t)(t.n * sizeof(double)));
    free(t.a); free(t.x); free(t.k); free(t.v);
    return res;
}

static PyMethodDef methods[] = {
    {"arcs_eval", py_arcs_eval, METH_VARARGS, "batch timing-model lookups"},
    {"register", py_register, METH_VARARGS, "register a table"},
    {"lut", py_lut, METH_VARARGS, "bilinear lookup with partials"},
    {"energy", py_energy, METH_VARARGS, "average rise/fall energy"},
    {"ipower", py_ipower, METH_VARARGS, "internal_power_fast for a compiled plan"},
    {"merge_cand", py_merge_cand, METH_VARARGS, "_merge_arcs_fused candidate loop"},
    {"terms_raw", py_terms_raw, METH_VARARGS, "_arc_terms_raw flattening"},
    {"merge_cand_flat", py_merge_cand_flat, METH_VARARGS, "merge_cand with flat own terms"},
    {"terms_raw_flat", py_terms_raw_flat, METH_VARARGS, "terms_raw from flat own terms"},
    {"reg_plan", py_reg_plan, METH_VARARGS, "register a power plan"},
    {"reg_duty", py_reg_duty, METH_VARARGS, "register a duty vector"},
    {"pw_assemble", py_pw_assemble, METH_VARARGS, "power model assembly"},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_fastlut", NULL, -1, methods};

PyMODINIT_FUNC PyInit__fastlut(void) { return PyModule_Create(&mod); }
