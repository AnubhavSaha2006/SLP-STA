/* Exact C port of SLPSizer._propagate_pred (arrival propagation with predecessor tracking).
 *
 * Same visiting order (topological order given by the caller), same updates in the same order (net arc first, rise
 * then fall; then cell arcs in the caller's per-target order), same strict '>' comparisons, same IEEE-754 additions:
 * results are bit-identical to the Python loop.  Build WITHOUT fast-math (-ffp-contract=off).
 *
 * prop(topo, drv, wdel, ins_ptr, ins_arc, arc_from, arc_frf, arc_trf, d, src_arr, unc, arr_out, pv_out, prf_out)
 *   topo int64[n]; drv int64[V] (-1 none); wdel double[V*2]; ins_ptr int64[V+1]; ins_arc int64[...];
 *   arc_from int64[na]; arc_frf int64[na]; arc_trf int64[na]; d double[na]; src_arr double[V*2] (NaN = no source);
 *   unc uint8[V*2]; outputs: arr double[V*2], pv int64[V*2] (-1 = no predecessor), prf int64[V*2].
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>

static int get(PyObject *o, Py_buffer *b, int writable) {
    return PyObject_GetBuffer(o, b, writable ? (PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) : PyBUF_C_CONTIGUOUS);
}

static PyObject *py_prop(PyObject *self, PyObject *args) {
    PyObject *o[14];
    Py_buffer b[14];
    int i, ok = 1;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOO", &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8],
                          &o[9], &o[10], &o[11], &o[12], &o[13]))
        return NULL;
    for (i = 0; i < 14; i++) {
        if (get(o[i], &b[i], i >= 11) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    {
        const long long *topo = (const long long *)b[0].buf;
        Py_ssize_t n = b[0].len / (Py_ssize_t)sizeof(long long);
        const long long *drv = (const long long *)b[1].buf;
        Py_ssize_t V = b[1].len / (Py_ssize_t)sizeof(long long);
        const double *wdel = (const double *)b[2].buf;
        const long long *ins_ptr = (const long long *)b[3].buf;
        const long long *ins_arc = (const long long *)b[4].buf;
        const long long *afrom = (const long long *)b[5].buf;
        const long long *afrf = (const long long *)b[6].buf;
        const long long *atrf = (const long long *)b[7].buf;
        const double *d = (const double *)b[8].buf;
        const double *src = (const double *)b[9].buf;
        const unsigned char *unc = (const unsigned char *)b[10].buf;
        double *arr = (double *)b[11].buf;
        long long *pv = (long long *)b[12].buf;
        long long *prf = (long long *)b[13].buf;
        Py_ssize_t t, k;
        Py_BEGIN_ALLOW_THREADS
        for (k = 0; k < 2 * V; k++) {
            arr[k] = isnan(src[k]) ? -INFINITY : src[k];
            pv[k] = -1;
            prf[k] = -1;
        }
        for (t = 0; t < n; t++) {
            long long v = topo[t];
            long long dr = drv[v];
            int rf, has_src;
            if (dr >= 0) {
                for (rf = 0; rf < 2; rf++) {
                    double val = arr[dr * 2 + rf] + wdel[v * 2 + rf];
                    if (val > arr[v * 2 + rf]) {
                        arr[v * 2 + rf] = val;
                        pv[v * 2 + rf] = dr;
                        prf[v * 2 + rf] = rf;
                    }
                }
            }
            for (k = ins_ptr[v]; k < ins_ptr[v + 1]; k++) {
                long long a = ins_arc[k];
                long long u = afrom[a];
                long long fr = afrf[a], tr = atrf[a];
                double val = arr[u * 2 + fr] + d[a];
                if (val > arr[v * 2 + tr]) {
                    arr[v * 2 + tr] = val;
                    pv[v * 2 + tr] = u;
                    prf[v * 2 + tr] = fr;
                }
            }
            has_src = !isnan(src[v * 2]) || !isnan(src[v * 2 + 1]);
            if (!has_src) {
                for (rf = 0; rf < 2; rf++)
                    if (unc[v * 2 + rf]) arr[v * 2 + rf] = -INFINITY;
            }
        }
        Py_END_ALLOW_THREADS
    }
    for (i = 0; i < 14; i++) PyBuffer_Release(&b[i]);
    if (!ok) return NULL;
    Py_RETURN_NONE;
}


/* topo(drv, arc_from, arc_to, out) -> n: exactly SLPSizer._topo's order (Kahn with a LIFO stack; a vertex's
 * successors = its net sinks in ascending vertex order, then its cell-arc targets in arc order; the initial stack
 * holds the zero in-degree vertices in ascending order). out int64[V]; returns the number of vertices ordered. */
static PyObject *py_topo(PyObject *self, PyObject *args) {
    PyObject *o[4];
    Py_buffer b[4];
    int i;
    if (!PyArg_ParseTuple(args, "OOOO", &o[0], &o[1], &o[2], &o[3])) return NULL;
    for (i = 0; i < 4; i++) {
        if (get(o[i], &b[i], i == 3) < 0) {
            int j;
            for (j = 0; j < i; j++) PyBuffer_Release(&b[j]);
            return NULL;
        }
    }
    const long long *drv = (const long long *)b[0].buf;
    Py_ssize_t V = b[0].len / (Py_ssize_t)sizeof(long long);
    const long long *afrom = (const long long *)b[1].buf;
    const long long *ato = (const long long *)b[2].buf;
    Py_ssize_t na = b[1].len / (Py_ssize_t)sizeof(long long);
    long long *out = (long long *)b[3].buf;
    Py_ssize_t n = 0;
    long long *deg = calloc(V, sizeof(long long)), *ptr = calloc(V + 1, sizeof(long long)), *fill = NULL,
              *succ = NULL, *stack = NULL;
    int okm = deg && ptr;
    if (okm) {
        Py_ssize_t v, k, sp = 0;
        for (v = 0; v < V; v++)
            if (drv[v] >= 0) { deg[v]++; ptr[drv[v] + 1]++; }
        for (k = 0; k < na; k++) { deg[ato[k]]++; ptr[afrom[k] + 1]++; }
        for (v = 0; v < V; v++) ptr[v + 1] += ptr[v];
        fill = malloc((V > 0 ? V : 1) * sizeof(long long));
        succ = malloc((ptr[V] > 0 ? ptr[V] : 1) * sizeof(long long));
        stack = malloc((V > 0 ? V : 1) * sizeof(long long));
        okm = fill && succ && stack;
        if (okm) {
            for (v = 0; v < V; v++) fill[v] = ptr[v];
            for (v = 0; v < V; v++)
                if (drv[v] >= 0) succ[fill[drv[v]]++] = v;           /* net sinks first, ascending v */
            for (k = 0; k < na; k++) succ[fill[afrom[k]]++] = ato[k];  /* then cell arcs, arc order */
            for (v = 0; v < V; v++)
                if (deg[v] == 0) stack[sp++] = v;
            while (sp > 0) {
                long long u = stack[--sp];
                out[n++] = u;
                for (k = ptr[u]; k < ptr[u + 1]; k++) {
                    long long w = succ[k];
                    if (--deg[w] == 0) stack[sp++] = w;
                }
            }
        }
    }
    free(deg); free(ptr); free(fill); free(succ); free(stack);
    for (i = 0; i < 4; i++) PyBuffer_Release(&b[i]);
    if (!okm) return PyErr_NoMemory();
    return PyLong_FromSsize_t(n);
}

static PyMethodDef methods[] = {{"prop", py_prop, METH_VARARGS, "arrival propagation with predecessors"},
                                {"topo", py_topo, METH_VARARGS, "SLPSizer._topo order"},
                                {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_fastprop", NULL, -1, methods};
PyMODINIT_FUNC PyInit__fastprop(void) { return PyModule_Create(&mod); }
