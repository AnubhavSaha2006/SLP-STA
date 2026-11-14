// C++ port of SLPSizer.drv_all_nets (slew/cap limit excess per net, the evaluator's rules), calling the same
// OpenROAD / OpenSTA functions ord::Timing's Python methods use (getMaxSlewLimit, getPinSlew, getMaxCapLimit,
// getNetCap): same iterm order, same float values, the same double arithmetic as the Python loop, the same dict
// insertion order. Symbols come from the openroad executable.
#include <Python.h>
#include <cstring>
#include <string>
#include <algorithm>

#include "db_sta/dbNetwork.hh"
#include "db_sta/dbSta.hh"
#include "odb/db.h"
#include "sta/Corner.hh"
#include "sta/Graph.hh"
#include "sta/Liberty.hh"
#include "sta/MinMax.hh"
#include "sta/Sta.hh"
#include "sta/Units.hh"

using namespace sta;

static float max_slew_limit(dbNetwork *network, odb::dbMTerm *pin) {          // ord::Timing::getMaxSlewLimit
  Port *port = network->dbToSta(pin);
  LibertyPort *lib_port = network->libertyPort(port);
  LibertyLibrary *lib = network->defaultLibertyLibrary();
  float v = 0.0;
  bool exists = false;
  if (!pin->getSigType().isSupply()) {
    lib_port->slewLimit(MinMax::max(), v, exists);
    if (!exists) lib->defaultMaxSlew(v, exists);
  }
  return v;
}

static float max_cap_limit(dbNetwork *network, odb::dbMTerm *pin) {           // ord::Timing::getMaxCapLimit
  Port *port = network->dbToSta(pin);
  LibertyPort *lib_port = network->libertyPort(port);
  LibertyLibrary *lib = network->defaultLibertyLibrary();
  float v = 0.0;
  bool exists = false;
  if (!pin->getSigType().isSupply()) {
    lib_port->capacitanceLimit(MinMax::max(), v, exists);
    if (!exists) lib->defaultMaxCapacitance(v, exists);
  }
  return v;
}

static float pin_slew(dbSta *s, dbNetwork *network, odb::dbITerm *it) {      // ord::Timing::getPinSlew(it, Max)
  Pin *pin = network->dbToSta(it);
  Vertex *v1, *v2;
  s->graph()->pinVertices(pin, v1, v2);
  float slew = -INF;
  for (Vertex *v : {v1, v2}) {
    if (v == nullptr) continue;
    float sc = -INF;                                                          // slewAllCorners(v, max)
    for (Corner *c : *s->corners()) sc = std::max(sc, delayAsFloat(s->vertexSlew(v, RiseFall::rise(), c, MinMax::max())));
    slew = std::max(slew, sc);
  }
  return slew;
}

// drv_all(block address, corner index) -> {net name: (slew excess ns, cap excess fF)}
static PyObject *py_drv_all(PyObject *, PyObject *args) {
  unsigned long long baddr;
  int ci = 0;
  if (!PyArg_ParseTuple(args, "K|i", &baddr, &ci)) return NULL;
  odb::dbBlock *block = (odb::dbBlock *)baddr;
  dbSta *s = dynamic_cast<dbSta *>(Sta::sta());
  if (!s) { PyErr_SetString(PyExc_RuntimeError, "not a dbSta"); return NULL; }
  dbNetwork *network = s->getDbNetwork();
  s->ensureGraph();
  Corner *corner = (*s->corners()->corners().begin());
  if (ci > 0) corner = s->corners()->corners()[ci];
  PyObject *out = PyDict_New();
  for (odb::dbITerm *it : block->getITerms()) {
    odb::dbNet *net = it->getNet();                                            // rs_common.scored_pin
    if (net == nullptr) continue;
    odb::dbSigType st = net->getSigType();
    if (st == odb::dbSigType::POWER || st == odb::dbSigType::GROUND || st == odb::dbSigType::CLOCK) continue;
    if (it->getInst()->getMaster()->isBlock()) continue;
    std::string n = it->getName();
    auto ends = [&](const char *suf) { size_t l = strlen(suf); return n.size() >= l && n.compare(n.size() - l, l, suf) == 0; };
    if (ends("/SETN") || ends("/RESETN")) continue;
    odb::dbMTerm *mt = it->getMTerm();
    double lim = max_slew_limit(network, mt);
    double sl = pin_slew(s, network, it);
    double ds = lim < sl ? (sl - lim) * 1e9 : 0.0;
    double dc = 0.0;
    if (it->isOutputSignal()) {
      double clim = max_cap_limit(network, mt);
      float pin_cap, wire_cap;                                                // ord::Timing::getNetCap
      s->connectedCap(network->dbToSta(net), corner, MinMax::max(), pin_cap, wire_cap);
      double c = (float)(pin_cap + wire_cap);
      dc = clim < c ? (c - clim) * 1e15 : 0.0;
    }
    if (ds > 0 || dc > 0) {
      std::string nn = net->getName();
      PyObject *key = PyUnicode_FromString(nn.c_str());
      PyObject *o = PyDict_GetItem(out, key);                                 // borrowed
      double o0 = 0.0, o1 = 0.0;
      if (o) { o0 = PyFloat_AsDouble(PyTuple_GET_ITEM(o, 0)); o1 = PyFloat_AsDouble(PyTuple_GET_ITEM(o, 1)); }
      PyObject *t = Py_BuildValue("(dd)", o0 + ds, o1 + dc);
      PyDict_SetItem(out, key, t);
      Py_DECREF(t);
      Py_DECREF(key);
    }
  }
  return out;
}

static PyMethodDef methods[] = {{"drv_all", py_drv_all, METH_VARARGS, "drv_all_nets in C++"}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_rsdrv", NULL, -1, methods};
PyMODINIT_FUNC PyInit__rsdrv(void) { return PyModule_Create(&mod); }
