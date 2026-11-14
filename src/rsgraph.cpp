// C++ port of sta_graph's Tcl proc rs_dump_graph: same file format, same order, same values.
//
// Pin properties are produced exactly as `get_property` does (Property.cc + the PropertyValue Tcl typemap):
//   arrival = Sta::pinArrival(pin, rf, max), slack = Sta::pinSlack(pin, rf, max),
//   slew = max over the pin's vertices of Sta::vertexSlew(vertex, rf, max) (pinSlewProperty),
//   each printed with the time unit's asString(value, 6).
// Arc delays are delayAsFloat(Sta::arcDelay(edge, arc, dcalc_ap)) printed with %.17g (Tcl prints the same float as
// its shortest round-trip decimal; both parse back to the same double).
// Built against the OpenSTA headers of the OpenROAD build; symbols resolve from the openroad executable.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdio>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <cstdlib>
#include <chrono>

#include "sta/Corner.hh"
#include "sta/Delay.hh"
#include "sta/FuncExpr.hh"
#include "sta/Graph.hh"
#include "sta/Liberty.hh"
#include "sta/MinMax.hh"
#include "sta/Network.hh"
#include "sta/Sta.hh"
#include "sta/TimingArc.hh"
#include "sta/TimingRole.hh"
#include "sta/Transition.hh"
#include "sta/Units.hh"
#include "sta/PowerClass.hh"
#define private public                 // to reset Power::activities_valid_ (no public setter that keeps the values)
#define protected public               // power_incr reads Power::findActivity (the activity power() itself uses)
#include "power/Power.hh"
#undef protected
#undef private
#include "sta/ClkNetwork.hh"
#include "sta/PortDirection.hh"
#include "sta/GraphDelayCalc.hh"
#include "sta/InternalPower.hh"
#include "sta/LeakagePower.hh"
#include "sta/Search.hh"
#include "sta/Bdd.hh"
#include "sta/FuncExpr.hh"
#include "sta/DcalcAnalysisPt.hh"
#include <cudd.h>
#include <map>
#include <cstring>
#include <chrono>

using namespace sta;

static std::string tstr(const Unit *u, float v) {
  return std::string(u->asString(v, 6));
}

static std::string pin_slew(Sta *s, Graph *graph, const Pin *pin, const RiseFall *rf) {
  Vertex *vertex, *bidir;
  graph->pinVertices(pin, vertex, bidir);
  const MinMax *mm = MinMax::max();
  Slew slew = mm->initValue();
  if (vertex) {
    Slew vs = s->vertexSlew(vertex, rf, mm);
    if (delayGreater(vs, slew, mm, s)) slew = vs;
  }
  if (bidir) {
    Slew vs = s->vertexSlew(bidir, rf, mm);
    if (delayGreater(vs, slew, mm, s)) slew = vs;
  }
  return tstr(s->units()->timeUnit(), delayAsFloat(slew));
}

static PyObject *py_dump(PyObject *, PyObject *args) {
  const char *fname;
  if (!PyArg_ParseTuple(args, "s", &fname)) return NULL;
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  Graph *graph = s->ensureGraph();
  const Corner *corner = s->cmdCorner();
  const DcalcAnalysisPt *ap = corner->findDcalcAnalysisPt(MinMax::max());
  const Unit *tu = s->units()->timeUnit();
  FILE *fh = fopen(fname, "w");
  if (!fh) return PyErr_SetFromErrnoWithFilename(PyExc_OSError, fname);
  std::unordered_map<const Vertex *, long> vid;
  long n = 0;
  {
    VertexIterator vi(graph);
    while (vi.hasNext()) vid[vi.next()] = n++;
  }
  VertexIterator vi(graph);
  std::string line;
  char buf[64];
  while (vi.hasNext()) {
    Vertex *v = vi.next();
    const Pin *pin = v->pin();
    line = "V " + std::to_string(vid[v]) + " " + network->pathName(pin) + " " + (v->isBidirectDriver() ? "1" : "0");
    line += " " + tstr(tu, delayAsFloat(s->pinArrival(pin, RiseFall::rise(), MinMax::max())));
    line += " " + tstr(tu, delayAsFloat(s->pinArrival(pin, RiseFall::fall(), MinMax::max())));
    line += " " + tstr(tu, delayAsFloat(s->pinSlack(pin, RiseFall::rise(), MinMax::max())));
    line += " " + tstr(tu, delayAsFloat(s->pinSlack(pin, RiseFall::fall(), MinMax::max())));
    line += " " + pin_slew(s, graph, pin, RiseFall::rise());
    line += " " + pin_slew(s, graph, pin, RiseFall::fall());
    line += "\n";
    fputs(line.c_str(), fh);
    VertexOutEdgeIterator ei(v, graph);
    while (ei.hasNext()) {
      Edge *e = ei.next();
      Vertex *to = e->to(graph);
      std::string role = e->role()->to_string();
      if (s->isDisabledLoop(e) || s->isDisabledConstraint(e) || s->isDisabledConstant(e)) role = "disabled";
      std::string arcs;
      for (TimingArc *arc : e->timingArcSet()->arcs()) {
        float d = delayAsFloat(s->arcDelay(e, arc, ap));
        snprintf(buf, sizeof buf, "%.17g", (double)d);
        arcs += " ";
        arcs += arc->fromEdge()->asRiseFall()->name()[0];
        arcs += arc->toEdge()->asRiseFall()->name()[0];
        arcs += ":";
        arcs += buf;
      }
      std::string cond;
      FuncExpr *c = e->timingArcSet()->cond();
      if (c) {
        for (char ch : c->to_string())
          if (ch != ' ') cond += ch;
      }
      line = "E " + std::to_string(vid[v]) + " " + std::to_string(vid[to]) + " {" + role + "} " +
             to_string(e->sense()) + " |" + cond + "|" + arcs + "\n";
      fputs(line.c_str(), fh);
    }
  }
  fclose(fh);
  return PyLong_FromLong(n);
}

// Same graph as dump(), returned directly (no text file): values are the doubles sta_graph.load() would parse.
static double numv(const std::string &t) {          // sta_graph._num: float(text), 1e20 if not a number
  const char *c = t.c_str();
  char *end;
  double v = strtod(c, &end);
  return (end == c || *end != '\0') ? 1e20 : v;
}

static PyObject *bytes_of(const void *p, size_t n) { return PyBytes_FromStringAndSize((const char *)p, (Py_ssize_t)n); }

// interned Python strings (new references kept for the process lifetime; each list holds its own reference)
static std::unordered_map<std::string, PyObject *> g_pystr;
static PyObject *pystr(const char *t) {
  auto f = g_pystr.find(t);
  if (f != g_pystr.end()) return f->second;
  PyObject *o = PyUnicode_FromString(t);
  g_pystr.emplace(t, o);
  return o;
}

static PyObject *py_graph(PyObject *, PyObject *) {
  std::unordered_map<const TimingRole *, PyObject *> role_str;
  std::unordered_map<const TimingArcSet *, PyObject *> cond_str;
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  Graph *graph = s->ensureGraph();
  const Corner *corner = s->cmdCorner();
  const DcalcAnalysisPt *ap = corner->findDcalcAnalysisPt(MinMax::max());
  const Unit *tu = s->units()->timeUnit();
  std::unordered_map<const Vertex *, long long> vid;
  long long n = 0;
  {
    VertexIterator vi(graph);
    while (vi.hasNext()) vid[vi.next()] = n++;
  }
  std::vector<double> arr, slk, slew, adel;
  std::vector<unsigned char> bid;
  std::vector<long long> efrom, eto, aedge, afrf, atrf;
  PyObject *names = PyList_New(0), *roles = PyList_New(0), *senses = PyList_New(0), *conds = PyList_New(0);
  VertexIterator vi(graph);
  while (vi.hasNext()) {
    Vertex *v = vi.next();
    const Pin *pin = v->pin();
    PyObject *nm = PyUnicode_FromString(network->pathName(pin));
    PyList_Append(names, nm);
    Py_DECREF(nm);
    bid.push_back(v->isBidirectDriver() ? 1 : 0);
    arr.push_back(numv(tstr(tu, delayAsFloat(s->pinArrival(pin, RiseFall::rise(), MinMax::max())))));
    arr.push_back(numv(tstr(tu, delayAsFloat(s->pinArrival(pin, RiseFall::fall(), MinMax::max())))));
    slk.push_back(numv(tstr(tu, delayAsFloat(s->pinSlack(pin, RiseFall::rise(), MinMax::max())))));
    slk.push_back(numv(tstr(tu, delayAsFloat(s->pinSlack(pin, RiseFall::fall(), MinMax::max())))));
    slew.push_back(numv(pin_slew(s, graph, pin, RiseFall::rise())));
    slew.push_back(numv(pin_slew(s, graph, pin, RiseFall::fall())));
    VertexOutEdgeIterator ei(v, graph);
    while (ei.hasNext()) {
      Edge *e = ei.next();
      long long k = (long long)efrom.size();
      efrom.push_back(vid[v]);
      eto.push_back(vid[e->to(graph)]);
      // the same strings as before, one Python object per distinct string (role per TimingRole, cond text per arc set)
      bool dis = s->isDisabledLoop(e) || s->isDisabledConstraint(e) || s->isDisabledConstant(e);
      PyObject *o;
      if (dis) {
        o = pystr("disabled");
      } else {
        auto f = role_str.find(e->role());
        if (f == role_str.end()) f = role_str.emplace(e->role(), pystr(e->role()->to_string().c_str())).first;
        o = f->second;
      }
      PyList_Append(roles, o);
      PyList_Append(senses, pystr(to_string(e->sense())));
      auto fc = cond_str.find(e->timingArcSet());
      if (fc == cond_str.end()) {
        std::string cond;
        FuncExpr *c = e->timingArcSet()->cond();
        if (c) {
          for (char ch : c->to_string())
            if (ch != ' ') cond += ch;
        }
        fc = cond_str.emplace(e->timingArcSet(), pystr(cond.c_str())).first;
      }
      PyList_Append(conds, fc->second);
      for (TimingArc *arc : e->timingArcSet()->arcs()) {
        aedge.push_back(k);
        afrf.push_back(arc->fromEdge()->asRiseFall()->name()[0] == 'r' ? 0 : 1);
        atrf.push_back(arc->toEdge()->asRiseFall()->name()[0] == 'r' ? 0 : 1);
        adel.push_back((double)delayAsFloat(s->arcDelay(e, arc, ap)));
      }
    }
  }
  PyObject *d = PyDict_New();
  PyObject *items[][2] = {
      {PyUnicode_FromString("names"), names}, {PyUnicode_FromString("roles"), roles},
      {PyUnicode_FromString("senses"), senses}, {PyUnicode_FromString("conds"), conds},
      {PyUnicode_FromString("bidir"), bytes_of(bid.data(), bid.size())},
      {PyUnicode_FromString("arr"), bytes_of(arr.data(), arr.size() * 8)},
      {PyUnicode_FromString("slk"), bytes_of(slk.data(), slk.size() * 8)},
      {PyUnicode_FromString("slew"), bytes_of(slew.data(), slew.size() * 8)},
      {PyUnicode_FromString("e_from"), bytes_of(efrom.data(), efrom.size() * 8)},
      {PyUnicode_FromString("e_to"), bytes_of(eto.data(), eto.size() * 8)},
      {PyUnicode_FromString("a_edge"), bytes_of(aedge.data(), aedge.size() * 8)},
      {PyUnicode_FromString("a_frf"), bytes_of(afrf.data(), afrf.size() * 8)},
      {PyUnicode_FromString("a_trf"), bytes_of(atrf.data(), atrf.size() * 8)},
      {PyUnicode_FromString("a_delay"), bytes_of(adel.data(), adel.size() * 8)}};
  for (auto &kv : items) {
    PyDict_SetItem(d, kv[0], kv[1]);
    Py_DECREF(kv[0]);
    Py_DECREF(kv[1]);
  }
  return d;
}


// graph2(): the same result as graph(), faster. (1) The graph structure (vertex order, edges, their role / sense /
// condition strings, disabled flags, arc lists) is cached across calls: an edge is re-described only when its
// TimingArcSet changed (a swapped cell), the whole structure only when the vertex or edge sequence changed.
// (2) After one global delay calculation (Sta::findDelays()), slews and arc delays are read straight from the
// graph: Sta::vertexSlew / Sta::arcDelay only add a findDelays(vertex) that is then a no-op. Arrivals and slacks use
// the same Sta calls as graph(). Returns the same dict plus "structure_id" (changes whenever structure strings do).
struct G2Edge { Edge *e; const TimingArcSet *set; };
static std::vector<Vertex *> g2_verts;
static std::vector<G2Edge> g2_edges;
static std::vector<long long> g2_efrom, g2_eto, g2_aedge, g2_afrf, g2_atrf;
static std::vector<std::pair<Edge *, TimingArc *>> g2_arcs;
static PyObject *g2_names = nullptr, *g2_roles = nullptr, *g2_senses = nullptr, *g2_conds = nullptr;
static long long g2_struct_id = 0;

static void g2_describe(Sta *s, Edge *e, std::unordered_map<const TimingArcSet *, PyObject *> &cond_str,
                        PyObject **role, PyObject **sense, PyObject **cond) {
  bool dis = s->isDisabledLoop(e) || s->isDisabledConstraint(e) || s->isDisabledConstant(e);
  *role = dis ? pystr("disabled") : pystr(e->role()->to_string().c_str());
  *sense = pystr(to_string(e->sense()));
  auto fc = cond_str.find(e->timingArcSet());
  if (fc == cond_str.end()) {
    std::string c;
    FuncExpr *f = e->timingArcSet()->cond();
    if (f) {
      for (char ch : f->to_string())
        if (ch != ' ') c += ch;
    }
    fc = cond_str.emplace(e->timingArcSet(), pystr(c.c_str())).first;
  }
  *cond = fc->second;
}

static PyObject *py_graph2(PyObject *, PyObject *args) {
  int force = 0;
  if (!PyArg_ParseTuple(args, "|i", &force)) return NULL;
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  Graph *graph = s->ensureGraph();
  const Corner *corner = s->cmdCorner();
  const DcalcAnalysisPt *ap = corner->findDcalcAnalysisPt(MinMax::max());
  const Unit *tu = s->units()->timeUnit();
  s->findDelays();                                   // every delay and slew up to date: direct reads below
  // current structure
  std::vector<Vertex *> verts;
  std::vector<G2Edge> edges;
  verts.reserve(g2_verts.size());
  edges.reserve(g2_edges.size());
  {
    VertexIterator vi(graph);
    while (vi.hasNext()) {
      Vertex *v = vi.next();
      verts.push_back(v);
      VertexOutEdgeIterator ei(v, graph);
      while (ei.hasNext()) {
        Edge *e = ei.next();
        edges.push_back({e, e->timingArcSet()});
      }
    }
  }
  std::unordered_map<const TimingArcSet *, PyObject *> cond_str;
  bool same = !force && g2_names && verts == g2_verts && edges.size() == g2_edges.size();
  if (same)
    for (size_t k = 0; k < edges.size(); k++)
      if (edges[k].e != g2_edges[k].e) { same = false; break; }
  if (same) {                                        // only arc sets of swapped cells changed
    bool changed = false;
    for (size_t k = 0; k < edges.size(); k++) {
      if (edges[k].set == g2_edges[k].set) continue;
      const TimingArcSet *old = g2_edges[k].set;
      if (old->arcs().size() != edges[k].set->arcs().size()) { same = false; break; }
      PyObject *role, *sense, *cond;
      g2_describe(s, edges[k].e, cond_str, &role, &sense, &cond);
      for (auto pr : {std::make_pair(g2_roles, role), std::make_pair(g2_senses, sense), std::make_pair(g2_conds, cond)}) {
        PyObject *cur = PyList_GET_ITEM(pr.first, (Py_ssize_t)k);
        if (PyUnicode_Compare(cur, pr.second) != 0) changed = true;
        Py_INCREF(pr.second);
        PyList_SetItem(pr.first, (Py_ssize_t)k, pr.second);   // steals the new reference
      }
      g2_edges[k].set = edges[k].set;
    }
    if (same) {
      // arc pointers of the changed sets (arc order inside a set is the set's own order, as in graph())
      size_t a = 0;
      for (size_t k = 0; k < edges.size(); k++)
        for (TimingArc *arc : edges[k].set->arcs()) {
          g2_arcs[a].second = arc;
          g2_afrf[a] = arc->fromEdge()->asRiseFall()->name()[0] == 'r' ? 0 : 1;
          g2_atrf[a] = arc->toEdge()->asRiseFall()->name()[0] == 'r' ? 0 : 1;
          a++;
        }
      if (changed) g2_struct_id++;
    }
  }
  if (!same) {                                       // full rebuild of the cached structure
    Py_XDECREF(g2_names); Py_XDECREF(g2_roles); Py_XDECREF(g2_senses); Py_XDECREF(g2_conds);
    g2_names = PyList_New(0); g2_roles = PyList_New(0); g2_senses = PyList_New(0); g2_conds = PyList_New(0);
    g2_efrom.clear(); g2_eto.clear(); g2_aedge.clear(); g2_afrf.clear(); g2_atrf.clear(); g2_arcs.clear();
    std::unordered_map<const Vertex *, long long> vid;
    for (size_t i = 0; i < verts.size(); i++) vid[verts[i]] = (long long)i;
    for (Vertex *v : verts) {
      PyObject *nm = PyUnicode_FromString(network->pathName(v->pin()));
      PyList_Append(g2_names, nm);
      Py_DECREF(nm);
    }
    for (size_t k = 0; k < edges.size(); k++) {
      Edge *e = edges[k].e;
      g2_efrom.push_back(vid[e->from(graph)]);
      g2_eto.push_back(vid[e->to(graph)]);
      PyObject *role, *sense, *cond;
      g2_describe(s, e, cond_str, &role, &sense, &cond);
      PyList_Append(g2_roles, role);
      PyList_Append(g2_senses, sense);
      PyList_Append(g2_conds, cond);
      for (TimingArc *arc : edges[k].set->arcs()) {
        g2_aedge.push_back((long long)k);
        g2_afrf.push_back(arc->fromEdge()->asRiseFall()->name()[0] == 'r' ? 0 : 1);
        g2_atrf.push_back(arc->toEdge()->asRiseFall()->name()[0] == 'r' ? 0 : 1);
        g2_arcs.push_back({e, arc});
      }
    }
    g2_verts = verts;
    g2_edges = edges;
    g2_struct_id++;
  }
  // values
  size_t V = verts.size();
  std::vector<double> arr(2 * V), slk(2 * V), slew(2 * V), adel(g2_arcs.size());
  std::vector<unsigned char> bid(V);
  const MinMax *mm = MinMax::max();
  for (size_t i = 0; i < V; i++) {
    Vertex *v = verts[i];
    const Pin *pin = v->pin();
    bid[i] = v->isBidirectDriver() ? 1 : 0;
    arr[2 * i] = numv(tstr(tu, delayAsFloat(s->pinArrival(pin, RiseFall::rise(), mm))));
    arr[2 * i + 1] = numv(tstr(tu, delayAsFloat(s->pinArrival(pin, RiseFall::fall(), mm))));
    slk[2 * i] = numv(tstr(tu, delayAsFloat(s->pinSlack(pin, RiseFall::rise(), mm))));
    slk[2 * i + 1] = numv(tstr(tu, delayAsFloat(s->pinSlack(pin, RiseFall::fall(), mm))));
    Vertex *vx, *bx;
    graph->pinVertices(pin, vx, bx);
    int r = 0;
    for (const RiseFall *rf : {RiseFall::rise(), RiseFall::fall()}) {   // = pin_slew(), read directly
      Slew best = mm->initValue();
      for (Vertex *w : {vx, bx}) {
        if (!w) continue;
        Slew vs = mm->initValue();                                       // Sta::vertexSlew(w, rf, max)
        for (const DcalcAnalysisPt *dap : s->corners()->dcalcAnalysisPts()) {
          Slew sl = graph->slew(w, rf, dap->index());
          if (delayGreater(sl, vs, mm, s)) vs = sl;
        }
        if (delayGreater(vs, best, mm, s)) best = vs;
      }
      slew[2 * i + r] = numv(tstr(tu, delayAsFloat(best)));
      r++;
    }
  }
  for (size_t a = 0; a < g2_arcs.size(); a++)
    adel[a] = (double)delayAsFloat(graph->arcDelay(g2_arcs[a].first, g2_arcs[a].second, ap->index()));
  auto copy = [](PyObject *l) { return PyList_GetSlice(l, 0, PyList_GET_SIZE(l)); };
  PyObject *d = PyDict_New();
  PyObject *items[][2] = {
      {PyUnicode_FromString("names"), copy(g2_names)},
      {PyUnicode_FromString("roles"), copy(g2_roles)},
      {PyUnicode_FromString("senses"), copy(g2_senses)},
      {PyUnicode_FromString("conds"), copy(g2_conds)},
      {PyUnicode_FromString("bidir"), bytes_of(bid.data(), bid.size())},
      {PyUnicode_FromString("arr"), bytes_of(arr.data(), arr.size() * 8)},
      {PyUnicode_FromString("slk"), bytes_of(slk.data(), slk.size() * 8)},
      {PyUnicode_FromString("slew"), bytes_of(slew.data(), slew.size() * 8)},
      {PyUnicode_FromString("e_from"), bytes_of(g2_efrom.data(), g2_efrom.size() * 8)},
      {PyUnicode_FromString("e_to"), bytes_of(g2_eto.data(), g2_eto.size() * 8)},
      {PyUnicode_FromString("a_edge"), bytes_of(g2_aedge.data(), g2_aedge.size() * 8)},
      {PyUnicode_FromString("a_frf"), bytes_of(g2_afrf.data(), g2_afrf.size() * 8)},
      {PyUnicode_FromString("a_trf"), bytes_of(g2_atrf.data(), g2_atrf.size() * 8)},
      {PyUnicode_FromString("a_delay"), bytes_of(adel.data(), adel.size() * 8)},
      {PyUnicode_FromString("structure_id"), PyLong_FromLongLong(g2_struct_id)}};
  for (auto &kv : items) {
    PyDict_SetItem(d, kv[0], kv[1]);
    Py_DECREF(kv[0]);
    Py_DECREF(kv[1]);
  }
  return d;
}

// C++ port of iccad_power's Tcl proc rs_dump_inst_power: "I <name> internal switching leakage total" per top-level
// instance (Sta::power(inst, cmd_corner), floats printed with %.17g = the doubles Tcl's FloatSeq typemap produces).
static PyObject *py_inst_power(PyObject *, PyObject *args) {
  const char *fname;
  if (!PyArg_ParseTuple(args, "s", &fname)) return NULL;
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  const Corner *corner = s->cmdCorner();
  FILE *fh = fopen(fname, "w");
  if (!fh) return PyErr_SetFromErrnoWithFilename(PyExc_OSError, fname);
  InstanceChildIterator *it = network->childIterator(network->topInstance());
  long n = 0;
  while (it->hasNext()) {
    Instance *inst = it->next();
    // Sta::power(inst) = powerPreamble() + Power::power(inst); the preamble changes nothing after its first call,
    // so it runs once (first instance) instead of once per instance
    PowerResult p = n == 0 ? s->power(inst, corner) : s->power()->power(inst, corner);
    fprintf(fh, "I %s %.17g %.17g %.17g %.17g\n", network->pathName(inst), (double)p.internal(), (double)p.switching(),
            (double)p.leakage(), (double)p.total());
    n++;
  }
  delete it;
  fclose(fh);
  return PyLong_FromLong(n);
}

// Worst (min over rise/fall) max-slack of the given pins, exactly Timing::getPinSlack = Sta::pinSlack(pin, rf, max)
// (float, returned as double). Pins are found by OpenSTA path name; the name -> Pin* map is built once (pins are
// kept across equivalent-cell swaps). Unknown names -> NaN.
static std::unordered_map<std::string, const Pin *> g_pins;

static void build_pin_map(Sta *s, Network *network) {
  g_pins.clear();
  InstanceChildIterator *it = network->childIterator(network->topInstance());
  while (it->hasNext()) {
    Instance *inst = it->next();
    InstancePinIterator *pi = network->pinIterator(inst);
    while (pi->hasNext()) {
      const Pin *p = pi->next();
      g_pins[network->pathName(p)] = p;
    }
    delete pi;
  }
  delete it;
  InstancePinIterator *pi = network->pinIterator(network->topInstance());
  while (pi->hasNext()) {
    const Pin *p = pi->next();
    g_pins[network->pathName(p)] = p;
  }
  delete pi;
}

static PyObject *py_pin_slacks(PyObject *, PyObject *args) {
  PyObject *names;
  if (!PyArg_ParseTuple(args, "O", &names)) return NULL;
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  PyObject *seq = PySequence_Fast(names, "expected a sequence of pin names");
  if (!seq) return NULL;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
  std::vector<double> out(n);
  if (g_pins.empty()) build_pin_map(s, network);
  for (Py_ssize_t i = 0; i < n; i++) {
    const char *nm = PyUnicode_AsUTF8(PySequence_Fast_GET_ITEM(seq, i));
    auto f = nm ? g_pins.find(nm) : g_pins.end();
    if (f == g_pins.end()) { out[i] = NAN; continue; }
    double r = (double)s->pinSlack(f->second, RiseFall::rise(), MinMax::max());
    double fl = (double)s->pinSlack(f->second, RiseFall::fall(), MinMax::max());
    out[i] = fl < r ? fl : r;                           // Python min(r, f)
  }
  Py_DECREF(seq);
  return bytes_of(out.data(), out.size() * sizeof(double));
}

// One power pass for both uses: the per-instance file of py_inst_power (same lines, top-level instances) AND the
// design total exactly as Power::power(corner, total, ...) forms it: leafInstanceIterator order, instances with a
// liberty cell only, PowerResult::incr (float sums), total() = internal + switching + leakage. Returns
// (number of instances written, total as double) -> the same double design_power's Tcl result parses to.
static PyObject *py_power_all(PyObject *, PyObject *args) {
  const char *fname;
  if (!PyArg_ParseTuple(args, "s", &fname)) return NULL;
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  const Corner *corner = s->cmdCorner();
  std::unordered_map<const Instance *, PowerResult> pw;
  PowerResult total;
  bool first = true;
  LeafInstanceIterator *li = network->leafInstanceIterator();
  while (li->hasNext()) {
    Instance *inst = li->next();
    PowerResult p = first ? s->power(inst, corner) : s->power()->power(inst, corner);   // preamble once
    first = false;
    pw[inst] = p;
    if (network->libertyCell(inst)) total.incr(p);
  }
  delete li;
  FILE *fh = fopen(fname, "w");
  if (!fh) return PyErr_SetFromErrnoWithFilename(PyExc_OSError, fname);
  InstanceChildIterator *it = network->childIterator(network->topInstance());
  long n = 0;
  while (it->hasNext()) {
    Instance *inst = it->next();
    auto f = pw.find(inst);
    PowerResult p = f != pw.end() ? f->second : s->power()->power(inst, corner);
    fprintf(fh, "I %s %.17g %.17g %.17g %.17g\n", network->pathName(inst), (double)p.internal(), (double)p.switching(),
            (double)p.leakage(), (double)p.total());
    n++;
  }
  delete it;
  fclose(fh);
  return Py_BuildValue("(ld)", n, (double)total.total());
}

// Mark OpenSTA's switching activities stale: the next power query re-propagates them with the current cells, as a
// fresh process does (sizing changes cells; OpenSTA itself only re-propagates after set_power_activity commands).
static PyObject *py_invalidate_activities(PyObject *, PyObject *) {
  Sta *s = Sta::sta();
  s->power()->activities_valid_ = false;
  Py_RETURN_NONE;
}


// Exact incremental power: Power::power(inst, cell, corner) reads only (a) the instance's liberty cell, (b) for each
// of its pins the activity findActivity(pin) (density, duty, origin), the slews getSlew(pinLoadVertex(pin), rise and
// fall) and, for outputs, graph_delay_calc_->loadCap(pin, max dcalc ap), and (c) for sequential cells the internal
// (state) activities seq_activity_map_, which change only when ensureActivities re-propagates. (b) is all that the
// internal / switching / leakage terms and the when-condition BDD duties (evalActivity, evalDiffDuty) read for
// non-internal ports. So an instance whose fingerprint (a)+(b) is bitwise unchanged since its last evaluation, and
// (for sequential cells) with no re-propagation since, has a bitwise identical PowerResult: it is taken from the
// cache, every other instance is recomputed. The total is then summed exactly as Power::power(corner, total, ...)
// and py_power_all do (leaf order, liberty cells only, PowerResult::incr).

// ---- exact replica of sta::Power::power(inst, cell, corner) with cached BDDs ----------------------------------------
// OpenSTA's evalActivity / evalDiffDuty rebuild the BDD of a `when` / function expression (and its boolean
// differences) in the CUDD manager on every call (~0.25 ms per instance on ASAP7 cells with many conditional
// leakage groups). The BDD of an expression is canonical for its variable numbering (ports numbered in order of
// first appearance after clearVarMap, as Bdd::ensureNode does), so here it is built once per expression with
// OpenSTA's own Bdd object, flattened (node -> port, else/then child with complement bit), and evaluated with the
// same recursion and the same float/double expressions as Power::evalBddDuty / evalBddActivity. The rest is
// Power.cc's code (findInternalPower, findInputInternalPower, findOutputInternalPower, findInputDuty,
// findSwitchingPower, findLeakagePower) with only those calls replaced. Anything unexpected -> ok = false and the
// caller uses Power::power itself.
struct FlatBdd {
  std::vector<const LibertyPort *> port;     // variable port of node i (internal nodes)
  std::vector<int> e, t;                     // children: node index * 2 + complement bit
  std::vector<char> konst;                   // node i is the constant one
  int root = 0;                              // node index * 2 + complement bit
};
struct ExprCache {
  bool ok = false;
  FlatBdd f;
  std::vector<std::pair<const LibertyPort *, FlatBdd>> diffs;  // Bdd::portVarMap order (std::map by pointer)
};
static std::unordered_map<const FuncExpr *, ExprCache> g_expr;
static bool g_par = false;      // parallel phase: g_expr is read-only (a missing expression -> declined)

static int flat_add(DdManager *mgr, DdNode *node, FlatBdd &f, std::unordered_map<DdNode *, int> &idx, Bdd &bdd,
                    bool &ok) {
  DdNode *reg = Cudd_Regular(node);
  int c = Cudd_IsComplement(node) ? 1 : 0;
  auto it = idx.find(reg);
  if (it != idx.end()) return it->second * 2 + c;
  int i = (int)f.port.size();
  idx[reg] = i;
  f.port.push_back(nullptr);
  f.e.push_back(0);
  f.t.push_back(0);
  f.konst.push_back(0);
  if (Cudd_IsConstant(reg)) {
    if (reg != Cudd_ReadOne(mgr)) ok = false;   // evalBddDuty: only one / logic zero (= complemented one)
    f.konst[i] = 1;
  } else {
    unsigned int index = Cudd_NodeReadIndex(reg);
    int var_index = Cudd_ReadPerm(mgr, index);
    const LibertyPort *port = bdd.varIndexPort(var_index);
    if (!port) ok = false;
    f.port[i] = port;
    int e = flat_add(mgr, Cudd_E(reg), f, idx, bdd, ok);
    int t = flat_add(mgr, Cudd_T(reg), f, idx, bdd, ok);
    f.e[i] = e;
    f.t[i] = t;
  }
  return i * 2 + c;
}

static ExprCache *expr_cache(Power *pw, const FuncExpr *expr) {
  auto it = g_expr.find(expr);
  if (it != g_expr.end()) return it->second.ok ? &it->second : nullptr;
  if (g_par) return nullptr;
  ExprCache &c = g_expr[expr];
  Bdd &bdd = pw->bdd_;
  DdManager *mgr = bdd.cuddMgr();
  DdNode *root = bdd.funcBdd(expr);
  if (root) {
    bool ok = true;
    std::unordered_map<DdNode *, int> idx;
    c.f.root = flat_add(mgr, root, c.f, idx, bdd, ok);
    for (const auto &pv : bdd.portVarMap()) {
      DdNode *diff = Cudd_bddBooleanDiff(mgr, root, Cudd_NodeReadIndex(pv.second));
      Cudd_Ref(diff);
      FlatBdd fd;
      std::unordered_map<DdNode *, int> idx2;
      fd.root = flat_add(mgr, diff, fd, idx2, bdd, ok);
      c.diffs.emplace_back(pv.first, std::move(fd));
      Cudd_RecursiveDeref(mgr, diff);
    }
    Cudd_RecursiveDeref(mgr, root);
    c.ok = ok;
  }
  bdd.clearVarMap();
  return c.ok ? &c : nullptr;
}

// Per-instance context: pin + activity of each port looked up once (findLinkPin / findActivity are pure lookups,
// so the cached values are the ones Power would read again), and a memo for the BDD evaluation.
struct PortAct {
  const LibertyPort *port;
  const Pin *pin;
  PwrActivity act;
};
struct InstCtx {
  Power *pw;
  const Instance *inst;
  std::vector<PortAct> pa;
  std::vector<float> memo;      // per regular node: value of the uncomplemented reference
  std::vector<char> done;
  const PortAct &get(const LibertyPort *port) {
    for (const PortAct &x : pa)
      if (x.port == port) return x;
    const Pin *pin = pw->findLinkPin(inst, port);
    PortAct x{port, pin, pin ? pw->findActivity(pin) : PwrActivity()};
    pa.push_back(x);
    return pa.back();
  }
};

// Power::evalBddDuty on the flattened BDD, memoised per node: the recursion is a pure function of (node, inst), so
// each node's value is computed once with the same expressions. Reference value: constant -> comp ? 0 : 1;
// internal (sequential) port -> its seq duty (complement ignored, as evalBddDuty returns early); no pin -> 0;
// else d = duty0 * (1.0 - var_duty) + duty1 * var_duty (double, rounded to float), complemented: 1.0 - d.
static float flat_val(InstCtx &cx, const FlatBdd &f, int ref, float *memo, char *done) {
  int i = ref >> 1;
  bool comp = ref & 1;
  if (f.konst[i]) return comp ? 0.0 : 1.0;
  const LibertyPort *port = f.port[i];
  if (port->direction()->isInternal()) {
    float duty0 = flat_val(cx, f, f.e[i], memo, done);   // (evaluated, unused: same as evalBddDuty)
    float duty1 = flat_val(cx, f, f.t[i], memo, done);
    (void)duty0;
    (void)duty1;
    return cx.pw->findSeqActivity(cx.inst, const_cast<LibertyPort *>(port)).duty();
  }
  if (!done[i]) {
    float duty0 = flat_val(cx, f, f.e[i], memo, done);
    float duty1 = flat_val(cx, f, f.t[i], memo, done);
    const PortAct &x = cx.get(port);
    if (x.pin) {
      float var_duty = x.act.duty();
      float duty = duty0 * (1.0 - var_duty) + duty1 * var_duty;
      memo[i] = duty;
      done[i] = 1;
    } else {
      memo[i] = 0.0;
      done[i] = 2;                                         // no pin: 0.0 for both references
    }
  }
  if (done[i] == 2) return 0.0;
  float duty = memo[i];
  if (comp) duty = 1.0 - duty;
  return duty;
}

static float flat_duty(InstCtx &cx, const FlatBdd &f) {
  size_t n = f.port.size();
  if (cx.memo.size() < n) {
    cx.memo.resize(n);
    cx.done.resize(n);
  }
  std::fill(cx.done.begin(), cx.done.begin() + n, 0);
  return flat_val(cx, f, f.root, cx.memo.data(), cx.done.data());
}

// Power::evalActivity(expr, inst)
static PwrActivity rep_evalActivity(InstCtx &cx, FuncExpr *expr, bool &ok) {
  Power *pw = cx.pw;
  LibertyPort *func_port = expr->port();
  if (func_port && func_port->direction()->isInternal()) return pw->findSeqActivity(cx.inst, func_port);
  ExprCache *c = expr_cache(pw, expr);
  if (!c) {
    ok = false;
    return PwrActivity();
  }
  float duty = flat_duty(cx, c->f);
  float density = 0.0;
  for (const auto &pd : c->diffs) {
    const PortAct &x = cx.get(pd.first);
    if (x.pin) {
      PwrActivity var_activity = x.act;
      float diff_duty = flat_duty(cx, pd.second);
      float var_density = var_activity.density() * diff_duty;
      density += var_density;
    }
  }
  return PwrActivity(density, duty, PwrActivityOrigin::propagated);
}

// Power::evalDiffDuty(expr, from_port, inst)
static float rep_evalDiffDuty(InstCtx &cx, FuncExpr *expr, LibertyPort *from_port, bool &ok) {
  ExprCache *c = expr_cache(cx.pw, expr);
  if (c)
    for (const auto &pd : c->diffs)
      if (pd.first == from_port) return flat_duty(cx, pd.second);
  ok = false;
  return 0.0;
}

static bool rep_isPositiveUnate(const LibertyCell *cell, const LibertyPort *from, const LibertyPort *to) {
  const TimingArcSetSeq &arc_sets = cell->timingArcSets(from, to);
  if (!arc_sets.empty()) {
    TimingSense sense = arc_sets[0]->sense();
    return sense == TimingSense::positive_unate || sense == TimingSense::non_unate;
  }
  return true;
}

static float rep_findInputDuty(InstCtx &cx, FuncExpr *func, InternalPower *pwr, bool &ok) {
  Power *pw = cx.pw;
  const Instance *inst = cx.inst;
  Network *network = pw->network();
  const LibertyPort *from_corner_port = pwr->relatedPort();
  if (from_corner_port) {
    LibertyPort *from_port = pw->findLinkPort(network->libertyCell(inst), from_corner_port);
    const Pin *from_pin = network->findPin(inst, from_port);
    if (from_pin) {
      FuncExpr *when = pwr->when();
      if (func && func->hasPort(from_port)) {
        float duty = rep_evalDiffDuty(cx, func, from_port, ok);
        return duty;
      } else if (when)
        return rep_evalActivity(cx, when, ok).duty();
      return 0.5;
    }
  }
  return 0.0;
}

static void rep_findInputInternalPower(InstCtx &cx, const Pin *pin, LibertyPort *port, LibertyCell *cell, PwrActivity &activity, float load_cap, const Corner *corner,
                                       PowerResult &result, bool &ok) {
  Power *pw = cx.pw;
  const MinMax *min_max = MinMax::max();
  LibertyCell *corner_cell = cell->cornerCell(corner, min_max);
  const LibertyPort *corner_port = port->cornerPort(corner, min_max);
  if (corner_cell && corner_port) {
    const InternalPowerSeq &internal_pwrs = corner_cell->internalPowers(corner_port);
    if (!internal_pwrs.empty()) {
      const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
      const Pvt *pvt = dcalc_ap->operatingConditions();
      Vertex *vertex = pw->graph()->pinLoadVertex(pin);
      float internal = 0.0;
      for (InternalPower *pwr : internal_pwrs) {
        float energy = 0.0;
        int rf_count = 0;
        for (const RiseFall *rf : RiseFall::range()) {
          float slew = pw->getSlew(vertex, rf, corner);
          if (!delayInf(slew)) {
            float table_energy = pwr->power(rf, pvt, slew, load_cap);
            energy += table_energy;
            rf_count++;
          }
        }
        if (rf_count) energy /= rf_count;
        float duty = 1.0;
        FuncExpr *when = pwr->when();
        if (when) {
          const LibertyPort *out_corner_port = pw->findExprOutPort(when);
          if (out_corner_port) {
            LibertyPort *out_port = pw->findLinkPort(cell, out_corner_port);
            if (out_port) {
              FuncExpr *func = out_port->function();
              if (func && func->hasPort(port))
                duty = rep_evalDiffDuty(cx, func, port, ok);
              else
                duty = rep_evalActivity(cx, when, ok).duty();
            }
          } else
            duty = rep_evalActivity(cx, when, ok).duty();
        }
        float port_internal = energy * duty * activity.density();
        internal += port_internal;
      }
      result.incrInternal(internal);
    }
  }
}

static void rep_findOutputInternalPower(InstCtx &cx, const LibertyPort *to_port, LibertyCell *cell, PwrActivity &to_activity, float load_cap,
                                        const Corner *corner, PowerResult &result, bool &ok) {
  Power *pw = cx.pw;
  const Instance *inst = cx.inst;
  const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
  const Pvt *pvt = dcalc_ap->operatingConditions();
  LibertyCell *corner_cell = cell->cornerCell(dcalc_ap);
  const LibertyPort *to_corner_port = to_port->cornerPort(dcalc_ap);
  FuncExpr *func = to_port->function();

  std::map<const char *, float, StringLessIf> pg_duty_sum;
  for (InternalPower *pwr : corner_cell->internalPowers(to_corner_port)) {
    const LibertyPort *from_corner_port = pwr->relatedPort();
    if (from_corner_port) {
      const Pin *from_pin = pw->findLinkPin(inst, from_corner_port);
      float from_density = pw->findActivity(from_pin).density();
      float duty = rep_findInputDuty(cx, func, pwr, ok);
      const char *related_pg_pin = pwr->relatedPgPin();
      pg_duty_sum[related_pg_pin] += from_density * duty;
    }
  }
  float internal = 0.0;
  for (InternalPower *pwr : corner_cell->internalPowers(to_corner_port)) {
    const char *related_pg_pin = pwr->relatedPgPin();
    float duty = rep_findInputDuty(cx, func, pwr, ok);
    Vertex *from_vertex = nullptr;
    bool positive_unate = true;
    const LibertyPort *from_corner_port = pwr->relatedPort();
    const Pin *from_pin = nullptr;
    if (from_corner_port) {
      positive_unate = rep_isPositiveUnate(corner_cell, from_corner_port, to_corner_port);
      from_pin = pw->findLinkPin(inst, from_corner_port);
      if (from_pin) from_vertex = pw->graph()->pinLoadVertex(from_pin);
    }
    float energy = 0.0;
    int rf_count = 0;
    for (const RiseFall *to_rf : RiseFall::range()) {
      const RiseFall *from_rf = positive_unate ? to_rf : to_rf->opposite();
      float slew = from_vertex ? pw->getSlew(from_vertex, from_rf, corner) : 0.0;
      if (!delayInf(slew)) {
        float table_energy = pwr->power(to_rf, pvt, slew, load_cap);
        energy += table_energy;
        rf_count++;
      }
    }
    if (rf_count) energy /= rf_count;
    auto duty_sum_iter = pg_duty_sum.find(related_pg_pin);
    float weight = 0.0;
    if (duty_sum_iter != pg_duty_sum.end()) {
      float duty_sum = duty_sum_iter->second;
      if (duty_sum != 0.0 && from_pin) {
        float from_density = pw->findActivity(from_pin).density();
        weight = from_density * duty / duty_sum;
      }
    }
    float port_internal = weight * energy * to_activity.density();
    internal += port_internal;
  }
  result.incrInternal(internal);
}

// Power::power(inst, cell, corner); ok = false -> use Power::power instead
// lc: the output pins' GraphDelayCalc::loadCap values in pin order (precomputed: loadCap is not thread-safe), or null
static PowerResult rep_power(Power *pw, const Instance *inst, LibertyCell *cell, const Corner *corner, bool &ok,
                             const float *lc = nullptr) {
  PowerResult result;
  thread_local InstCtx cx;
  cx.pw = pw;
  cx.inst = inst;
  cx.pa.clear();
  Network *network = pw->network();
  GraphDelayCalc *gdc = pw->graphDelayCalc();
  const DcalcAnalysisPt *dcalc_ap = corner->findDcalcAnalysisPt(MinMax::max());
  // findInternalPower
  {
    int li = 0;
    InstancePinIterator *pin_iter = network->pinIterator(inst);
    while (pin_iter->hasNext()) {
      const Pin *to_pin = pin_iter->next();
      LibertyPort *to_port = network->libertyPort(to_pin);
      if (to_port) {
        float load_cap = to_port->direction()->isAnyOutput() ? (lc ? lc[li++] : gdc->loadCap(to_pin, dcalc_ap)) : 0.0;
        PwrActivity activity = pw->findActivity(to_pin);
        if (to_port->direction()->isAnyOutput())
          rep_findOutputInternalPower(cx, to_port, cell, activity, load_cap, corner, result, ok);
        if (to_port->direction()->isAnyInput())
          rep_findInputInternalPower(cx, to_pin, to_port, cell, activity, load_cap, corner, result, ok);
      }
    }
    delete pin_iter;
  }
  // findSwitchingPower
  {
    int li = 0;
    LibertyCell *corner_cell = cell->cornerCell(dcalc_ap);
    InstancePinIterator *pin_iter = network->pinIterator(inst);
    while (pin_iter->hasNext()) {
      const Pin *to_pin = pin_iter->next();
      const LibertyPort *to_port = network->libertyPort(to_pin);
      if (to_port) {
        float load_cap = to_port->direction()->isAnyOutput() ? (lc ? lc[li++] : gdc->loadCap(to_pin, dcalc_ap)) : 0.0;
        PwrActivity activity = pw->findActivity(to_pin);
        if (to_port->direction()->isAnyOutput()) {
          float volt = pw->portVoltage(corner_cell, to_port, dcalc_ap);
          float switching = .5 * load_cap * volt * volt * activity.density();
          result.incrSwitching(switching);
        }
      }
    }
    delete pin_iter;
  }
  // findLeakagePower
  {
    LibertyCell *corner_cell = cell->cornerCell(corner, MinMax::max());
    float cond_leakage = 0.0;
    bool found_cond = false;
    float uncond_leakage = 0.0;
    bool found_uncond = false;
    float cond_duty_sum = 0.0;
    for (LeakagePower *leak : *corner_cell->leakagePowers()) {
      FuncExpr *when = leak->when();
      if (when) {
        PwrActivity cond_activity = rep_evalActivity(cx, when, ok);
        float cond_duty = cond_activity.duty();
        cond_leakage += leak->power() * cond_duty;
        if (leak->power() > 0.0) cond_duty_sum += cond_duty;
        found_cond = true;
      } else {
        uncond_leakage += leak->power();
        found_uncond = true;
      }
    }
    float leakage = 0.0;
    float cell_leakage;
    bool cell_leakage_exists;
    cell->leakagePower(cell_leakage, cell_leakage_exists);
    if (cell_leakage_exists) {
      float duty = 1.0 - cond_duty_sum;
      cell_leakage *= duty;
    }
    if (found_cond)
      leakage = cond_leakage;
    else if (found_uncond)
      leakage = uncond_leakage;
    if (cell_leakage_exists) leakage += cell_leakage;
    result.incrLeakage(leakage);
  }
  return result;
}

static bool g_rep_off = getenv("RSG_PW_OSTA") != nullptr;
static long g_rep_fallback = 0;

// power of a leaf instance with a Liberty cell: the replica, or Power::power where the replica declines
static PowerResult inst_power(Sta *s, Power *pw, const Instance *inst, LibertyCell *cell, const Corner *corner) {
  if (!g_rep_off && !s->network()->isHierarchical(inst)) {
    bool ok = true;
    PowerResult r = rep_power(pw, inst, cell, corner, ok);
    if (ok) return r;
    g_rep_fallback++;
  }
  return pw->power(inst, corner);
}

// test: replica vs Power::power on every leaf instance (bitwise PowerResult); returns
// (instances, mismatches, declined, replica seconds, Power::power seconds)
static PyObject *py_power_replica_check(PyObject *, PyObject *) {
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  const Corner *corner = s->cmdCorner();
  Power *pw = s->power();
  long n = 0, bad = 0, declined = 0;
  double tr = 0, to = 0;
  bool first = true;
  LeafInstanceIterator *li = network->leafInstanceIterator();
  while (li->hasNext()) {
    Instance *inst = li->next();
    LibertyCell *cell = network->libertyCell(inst);
    if (first) {
      (void)s->power(inst, corner);
      pw->ensureActivities();
      first = false;
    }
    if (!cell) continue;
    auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    PowerResult r = rep_power(pw, inst, cell, corner, ok);
    auto t1 = std::chrono::steady_clock::now();
    PowerResult q = pw->power(inst, corner);
    auto t2 = std::chrono::steady_clock::now();
    tr += std::chrono::duration<double>(t1 - t0).count();
    to += std::chrono::duration<double>(t2 - t1).count();
    n++;
    if (!ok) declined++;
    else if (memcmp(&r, &q, sizeof(PowerResult)) != 0) {
      if (bad < 5)
        fprintf(stderr, "replica mismatch %s: %.9g %.9g %.9g vs %.9g %.9g %.9g\n", network->pathName(inst),
                r.internal(), r.switching(), r.leakage(), q.internal(), q.switching(), q.leakage());
      bad++;
    }
  }
  delete li;
  return Py_BuildValue("(lllddl)", n, bad, declined, tr, to, (long)g_expr.size());
}


// profiling only: seconds spent by the OpenSTA primitives Power::power calls, over every pin of every leaf instance
static PyObject *py_power_prims_prof(PyObject *, PyObject *) {
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  const Corner *corner = s->cmdCorner();
  Power *pw = s->power();
  GraphDelayCalc *gdc = s->graphDelayCalc();
  const DcalcAnalysisPt *ap = corner->findDcalcAnalysisPt(MinMax::max());
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  std::vector<std::pair<const Instance *, const Pin *>> pins;
  LeafInstanceIterator *li = network->leafInstanceIterator();
  while (li->hasNext()) {
    Instance *inst = li->next();
    if (!network->libertyCell(inst)) continue;
    InstancePinIterator *pi = network->pinIterator(inst);
    while (pi->hasNext()) pins.emplace_back(inst, pi->next());
    delete pi;
  }
  delete li;
  double t[8] = {0}, sink = 0;
  auto a = now();
  for (auto &ip : pins) { LibertyPort *pt = network->libertyPort(ip.second); if (pt) sink += (size_t)pw->findLinkPin(ip.first, pt); }
  auto b = now(); t[0] = sec(a, b);
  for (auto &ip : pins) sink += pw->findActivity(ip.second).density();
  auto c = now(); t[1] = sec(b, c);
  for (auto &ip : pins) { LibertyPort *pt = network->libertyPort(ip.second); if (pt && pt->direction()->isAnyOutput()) sink += gdc->loadCap(ip.second, ap); }
  auto d = now(); t[2] = sec(c, d);
  for (auto &ip : pins) { Vertex *v = s->graph()->pinLoadVertex(ip.second); if (v) sink += pw->getSlew(v, RiseFall::rise(), corner) + pw->getSlew(v, RiseFall::fall(), corner); }
  auto e = now(); t[3] = sec(d, e);
  for (auto &ip : pins) { LibertyPort *pt = network->libertyPort(ip.second); if (pt) sink += (size_t)network->libertyCell(ip.first)->findLibertyPort(pt->name()); }
  auto f = now(); t[4] = sec(e, f);
  for (auto &ip : pins) sink += (size_t)network->libertyPort(ip.second);
  auto g = now(); t[5] = sec(f, g);
  long nexpr = 0, nnode = 0;
  for (auto &ec : g_expr) { nexpr++; nnode += ec.second.f.port.size(); for (auto &d2 : ec.second.diffs) nnode += d2.second.port.size(); }
  return Py_BuildValue("(ldddddddl)", (long)pins.size(), t[0], t[1], t[2], t[3], t[4], t[5], sink, nnode);
}

struct PwEntry {
  const LibertyCell *cell = nullptr;
  std::vector<float> fp;
  PowerResult p;
};
static std::unordered_map<const Instance *, PwEntry> g_pw;
static long g_pw_hits = 0, g_pw_miss = 0;

static void pw_fingerprint(Power *pw, Network *nw, Graph *g, ClkNetwork *cn, GraphDelayCalc *gdc,
                           const DcalcAnalysisPt *ap, const Instance *inst, std::vector<float> &fp) {
  fp.clear();
  InstancePinIterator *pi = nw->pinIterator(inst);
  while (pi->hasNext()) {
    const Pin *pin = pi->next();
    const LibertyPort *port = nw->libertyPort(pin);
    if (!port) { fp.push_back(-1.0f); continue; }
    PwrActivity a = pw->findActivity(pin);
    fp.push_back(a.density());
    fp.push_back(a.duty());
    fp.push_back((float)(int)a.origin());
    Vertex *v = g->pinLoadVertex(pin);
    for (const RiseFall *rf : RiseFall::range()) {          // exactly Power::getSlew
      if (!v) fp.push_back(0.0f);
      else if (cn->isIdealClock(pin)) fp.push_back(cn->idealClkSlew(pin, rf, MinMax::max()));
      else fp.push_back(delayAsFloat(g->slew(v, rf, ap->index())));
    }
    if (port->direction()->isAnyOutput()) fp.push_back(gdc->loadCap(pin, ap));
  }
  delete pi;
}

// power_incr(fname or None, check=0, acts=0) -> (n written, total W, hits, misses, mismatches). check=1 also
// recomputes every cached instance and counts results that differ bitwise (test only). acts=1 also writes, after
// each instance line, iccad_power's rs_dump_power pin lines "P <pin> <density> <duty> <origin>" with the strings
// Tcl's get_property activity produces (%.5e, %.3f; Sta::activity = Power::findActivity after the preamble).

// Power of the cache misses. Serial when few (or RSG_PW_THREADS=1 / RSG_PW_OSTA): inst_power in order. Else:
// output load caps and the first miss of each not yet seen cell (builds its expression BDDs) serially, the rest
// with the replica on RSG_PW_THREADS threads (default 8; the replica only reads OpenSTA state, the expression cache
// is read-only then), anything it declines serially afterwards. Each result is the same PowerResult; the caller
// sums in leaf order.
struct Miss {
  const Instance *inst;
  LibertyCell *cell;
  PwEntry *e;
};
static std::unordered_set<const LibertyCell *> g_cell_seen;
static void power_misses(Sta *s, Power *pw, const Corner *corner, std::vector<Miss> &mis) {
  static const int nthr = getenv("RSG_PW_THREADS") ? atoi(getenv("RSG_PW_THREADS")) : 8;
  Network *network = s->network();
  size_t n = mis.size();
  if (g_rep_off || nthr <= 1 || n < 256) {
    for (Miss &m : mis) {
      m.e->p = inst_power(s, pw, m.inst, m.cell, corner);
      g_cell_seen.insert(m.cell);
    }
    return;
  }
  GraphDelayCalc *gdc = s->graphDelayCalc();
  const DcalcAnalysisPt *ap = corner->findDcalcAnalysisPt(MinMax::max());
  std::vector<float> lcs;
  std::vector<size_t> off(n + 1);
  std::vector<char> st(n, 0);
  for (size_t k = 0; k < n; k++) {
    off[k] = lcs.size();
    const Instance *inst = mis[k].inst;
    if (network->isHierarchical(inst)) continue;
    InstancePinIterator *pi = network->pinIterator(inst);
    while (pi->hasNext()) {
      const Pin *pin = pi->next();
      LibertyPort *port = network->libertyPort(pin);
      if (port && port->direction()->isAnyOutput()) lcs.push_back(gdc->loadCap(pin, ap));
    }
    delete pi;
  }
  off[n] = lcs.size();
  for (size_t k = 0; k < n; k++) {
    if (network->isHierarchical(mis[k].inst) || !g_cell_seen.count(mis[k].cell)) {
      mis[k].e->p = inst_power(s, pw, mis[k].inst, mis[k].cell, corner);
      g_cell_seen.insert(mis[k].cell);
      st[k] = 1;
    }
  }
  g_par = true;
#pragma omp parallel for schedule(dynamic, 64) num_threads(nthr)
  for (long k = 0; k < (long)n; k++) {
    if (st[k]) continue;
    bool ok = true;
    PowerResult r = rep_power(pw, mis[k].inst, mis[k].cell, corner, ok, lcs.data() + off[k]);
    if (ok) {
      mis[k].e->p = r;
      st[k] = 1;
    }
  }
  g_par = false;
  for (size_t k = 0; k < n; k++)
    if (!st[k]) mis[k].e->p = inst_power(s, pw, mis[k].inst, mis[k].cell, corner);
}

static PyObject *py_power_incr(PyObject *, PyObject *args) {
  PyObject *fobj;
  int check = 0, acts = 0;
  if (!PyArg_ParseTuple(args, "O|ii", &fobj, &check, &acts)) return NULL;
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  const Corner *corner = s->cmdCorner();
  Power *pw = s->power();
  bool reprop = !pw->activities_valid_;                    // ensureActivities below re-propagates everything
  static const bool prof = getenv("RSG_PWPROF") != nullptr;  // profiling only: phase times to stderr
  auto pnow = [] { return std::chrono::steady_clock::now(); };
  auto psec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  auto pt0 = pnow(), pt1 = pt0, pt2 = pt0;
  if (prof) { s->findDelays(); pt1 = pnow(); }
  Graph *g = nullptr;
  ClkNetwork *cn = s->clkNetwork();
  GraphDelayCalc *gdc = s->graphDelayCalc();
  const DcalcAnalysisPt *ap = corner->findDcalcAnalysisPt(MinMax::max());
  std::vector<float> fp;
  PowerResult total;
  long hits = 0, miss = 0, bad = 0;
  bool first = true;
  std::vector<PwEntry *> order;
  std::vector<Miss> mis;
  LeafInstanceIterator *li = network->leafInstanceIterator();
  while (li->hasNext()) {
    Instance *inst = li->next();
    LibertyCell *cell = network->libertyCell(inst);
    if (first) {                                            // the preamble (timing, clock network, activities) once
      PowerResult p0 = s->power(inst, corner);
      (void)p0;
      first = false;
      pw->ensureActivities();                              // (Power::power does it at the first Liberty instance)
      if (prof) pt2 = pnow();
      g = s->graph();
      cn = s->clkNetwork();
    }
    if (!cell) continue;
    pw_fingerprint(pw, network, g, cn, gdc, ap, inst, fp);
    PwEntry &e = g_pw[inst];
    order.push_back(&e);
    bool ok = e.cell == cell && !(reprop && cell->hasSequentials()) && e.fp.size() == fp.size() &&
              (fp.empty() || memcmp(e.fp.data(), fp.data(), fp.size() * sizeof(float)) == 0);
    if (ok) {
      hits++;
      if (check) {
        PowerResult q = pw->power(inst, corner);
        if (memcmp(&q, &e.p, sizeof(PowerResult)) != 0) bad++;
      }
    } else {
      miss++;
      e.cell = cell;
      e.fp.swap(fp);
      mis.push_back({inst, cell, &e});
    }
  }
  delete li;
  power_misses(s, pw, corner, mis);
  for (PwEntry *e : order) total.incr(e->p);              // leaf order, as before
  if (prof) {
    auto pt3 = pnow();
    fprintf(stderr, "PWPROF findDelays %.3f preamble(clk+act, reprop %d) %.3f loop %.3f hits %ld miss %ld\n",
            psec(pt0, pt1), (int)reprop, psec(pt1, pt2), psec(pt2, pt3), hits, miss);
  }
  g_pw_hits += hits;
  g_pw_miss += miss;
  long n = 0;
  if (fobj != Py_None) {
    const char *fname = PyUnicode_AsUTF8(fobj);
    if (!fname) return NULL;
    FILE *fh = fopen(fname, "w");
    if (!fh) return PyErr_SetFromErrnoWithFilename(PyExc_OSError, fname);
    InstanceChildIterator *it = network->childIterator(network->topInstance());
    while (it->hasNext()) {
      Instance *inst = it->next();
      auto f = g_pw.find(inst);
      PowerResult p = (f != g_pw.end() && f->second.cell == network->libertyCell(inst)) ? f->second.p
                                                                                         : pw->power(inst, corner);
      fprintf(fh, "I %s %.17g %.17g %.17g %.17g\n", network->pathName(inst), (double)p.internal(),
              (double)p.switching(), (double)p.leakage(), (double)p.total());
      if (acts) {
        InstancePinIterator *pi = network->pinIterator(inst);
        while (pi->hasNext()) {
          const Pin *pin = pi->next();
          PwrActivity a = pw->findActivity(pin);
          fprintf(fh, "P %s %.5e %.3f %s\n", network->pathName(pin), a.density(), a.duty(), a.originName());
        }
        delete pi;
      }
      n++;
    }
    delete it;
    fclose(fh);
  }
  return Py_BuildValue("(ldlll)", n, (double)total.total(), hits, miss, bad);
}

static PyObject *py_power_incr_clear(PyObject *, PyObject *) {
  g_pw.clear();
  Py_RETURN_NONE;
}


// profiling only: seconds spent in each part of py_graph's per-vertex work
#include <chrono>
static PyObject *py_graph_prof(PyObject *, PyObject *) {
  Sta *s = Sta::sta();
  Network *network = s->ensureLibLinked();
  Graph *graph = s->ensureGraph();
  const Corner *corner = s->cmdCorner();
  const DcalcAnalysisPt *ap = corner->findDcalcAnalysisPt(MinMax::max());
  const Unit *tu = s->units()->timeUnit();
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
  double t[8] = {0};
  double sink = 0;
  auto t0 = now();
  { VertexIterator vi(graph); while (vi.hasNext()) { Vertex *v = vi.next(); sink += strlen(network->pathName(v->pin())); } }
  auto t1 = now(); t[0] = sec(t0, t1);
  { VertexIterator vi(graph); while (vi.hasNext()) { Vertex *v = vi.next(); const Pin *pin = v->pin();
      sink += delayAsFloat(s->pinArrival(pin, RiseFall::rise(), MinMax::max())) + delayAsFloat(s->pinArrival(pin, RiseFall::fall(), MinMax::max())); } }
  auto t2 = now(); t[1] = sec(t1, t2);
  { VertexIterator vi(graph); while (vi.hasNext()) { Vertex *v = vi.next(); const Pin *pin = v->pin();
      sink += delayAsFloat(s->pinSlack(pin, RiseFall::rise(), MinMax::max())) + delayAsFloat(s->pinSlack(pin, RiseFall::fall(), MinMax::max())); } }
  auto t3 = now(); t[2] = sec(t2, t3);
  { VertexIterator vi(graph); while (vi.hasNext()) { Vertex *v = vi.next(); const Pin *pin = v->pin();
      sink += pin_slew(s, graph, pin, RiseFall::rise()).size() + pin_slew(s, graph, pin, RiseFall::fall()).size(); } }
  auto t4 = now(); t[3] = sec(t3, t4);
  { VertexIterator vi(graph); while (vi.hasNext()) { Vertex *v = vi.next(); VertexOutEdgeIterator ei(v, graph);
      while (ei.hasNext()) { Edge *e = ei.next();
        sink += (s->isDisabledLoop(e) || s->isDisabledConstraint(e) || s->isDisabledConstant(e)) ? 1 : 0;
        std::string role = e->role()->to_string(); sink += role.size();
        FuncExpr *c = e->timingArcSet()->cond(); if (c) sink += c->to_string().size(); } } }
  auto t5 = now(); t[4] = sec(t4, t5);
  { VertexIterator vi(graph); while (vi.hasNext()) { Vertex *v = vi.next(); VertexOutEdgeIterator ei(v, graph);
      while (ei.hasNext()) { Edge *e = ei.next(); for (TimingArc *arc : e->timingArcSet()->arcs()) sink += delayAsFloat(s->arcDelay(e, arc, ap)); } } }
  auto t6 = now(); t[5] = sec(t5, t6);
  { VertexIterator vi(graph); while (vi.hasNext()) { Vertex *v = vi.next(); sink += numv(tstr(tu, 1.2345e-10f)) * 4; } }
  auto t7 = now(); t[6] = sec(t6, t7);
  return Py_BuildValue("(ddddddd d)", t[0], t[1], t[2], t[3], t[4], t[5], t[6], sink);
}

static PyMethodDef methods[] = {{"graph2", py_graph2, METH_VARARGS, "graph() with a cached structure and direct reads"},
                                {"graph_prof", py_graph_prof, METH_NOARGS, "profiling"},
                                {"power_incr", py_power_incr, METH_VARARGS, "power_all with an exact per-instance cache"},
                                {"power_prims_prof", py_power_prims_prof, METH_NOARGS, "profiling"},
                                {"power_replica_check", py_power_replica_check, METH_NOARGS, "test: cached-BDD power replica vs Power::power"},
                                {"power_incr_clear", py_power_incr_clear, METH_NOARGS, "drop the power cache"},
                                {"dump", py_dump, METH_VARARGS, "dump the OpenSTA timing graph (rs_dump_graph format)"},
                                {"invalidate_activities", py_invalidate_activities, METH_NOARGS, "re-propagate activities"},
                                {"power_all", py_power_all, METH_VARARGS, "per-instance power file + exact design total"},
                                {"pin_slacks", py_pin_slacks, METH_VARARGS, "min(rise, fall) max slack of pins"},
                                {"inst_power", py_inst_power, METH_VARARGS, "per-instance power (rs_dump_inst_power format)"},
                                {"graph", py_graph, METH_NOARGS, "timing graph as arrays (same values as load(dump()))"},
                                {NULL, NULL, 0, NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_rsgraph", NULL, -1, methods};
PyMODINIT_FUNC PyInit__rsgraph(void) { return PyModule_Create(&mod); }
