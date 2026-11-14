// Calls OpenROAD's own incremental parasitics update (rsz::Resizer) from Python running inside the openroad
// process: mark nets invalid (parasiticsInvalid) then re-estimate only those (updateParasitics), with the same
// Resizer::estimateWireParasitic used by `estimate_parasitics -placement`. Symbols are exported by the openroad
// executable; nothing is rebuilt.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <cstdint>
namespace odb { class dbNet; }
namespace rsz { class Resizer { public: void updateParasitics(bool save_guides); void parasiticsInvalid(const odb::dbNet* net); }; }
namespace ord { rsz::Resizer* getResizer(); }

static PyObject* py_update(PyObject*, PyObject*) {
  ord::getResizer()->updateParasitics(false);
  Py_RETURN_NONE;
}
// invalidate(list of int addresses of odb::dbNet)
static PyObject* py_invalidate(PyObject*, PyObject* args) {
  PyObject* lst;
  if (!PyArg_ParseTuple(args, "O", &lst)) return nullptr;
  PyObject* f = PySequence_Fast(lst, "list");
  if (!f) return nullptr;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(f);
  rsz::Resizer* r = ord::getResizer();
  for (Py_ssize_t i = 0; i < n; i++) {
    uintptr_t p = (uintptr_t)PyLong_AsUnsignedLongLong(PySequence_Fast_GET_ITEM(f, i));
    r->parasiticsInvalid(reinterpret_cast<const odb::dbNet*>(p));
  }
  Py_DECREF(f);
  Py_RETURN_NONE;
}
static PyMethodDef methods[] = {{"update", py_update, METH_NOARGS, "incremental parasitics update"},
                                {"invalidate", py_invalidate, METH_VARARGS, "mark dbNets invalid"},
                                {nullptr, nullptr, 0, nullptr}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_rszinc", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__rszinc(void) { return PyModule_Create(&mod); }
