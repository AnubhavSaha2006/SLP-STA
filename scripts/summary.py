"""Print the result of one run: baseline -> final TNS / power (organizers' evaluator), verification, time.
Usage: python3 scripts/summary.py <design> [tag]"""
import json
import re
import os
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
RUNS = os.environ.get("SLP_RUNS", osp.join(ROOT, "runs"))
d = sys.argv[1]
tag = sys.argv[2] if len(sys.argv) > 2 else "final"
out = osp.join(RUNS, d, "slp_" + tag)
ev = json.load(open(osp.join(out, "eval.json")))
b = ev["baseline"]
tns = 100 * (abs(ev["tns_ps"]) - abs(b["tns_ps"])) / abs(b["tns_ps"])
pw = 100 * (ev["power_w"] - b["power_w"]) / b["power_w"]
print("=" * 72)
print("%s  (organizers' evaluation script)" % d)
print("  TNS   %12.1f ps -> %12.1f ps   (%+.2f%%)" % (b["tns_ps"], ev["tns_ps"], tns))
print("  WNS   %12.1f ps -> %12.1f ps" % (b["wns_ps"], ev["wns_ps"]))
print("  power %12.6f W  -> %12.6f W    (%+.2f%%)" % (b["power_w"], ev["power_w"], pw))
vr = osp.join(out, "verify_report.json")
if osp.exists(vr):
    r = json.load(open(vr))
    print("  independent check: VALID=%s (ECO errors %d, netlist mismatches %d, placement legal %s)" % (
        r["VALID"], r["n_eco_errors"], r["n_netlist_mismatch"], r["check_placement_ok"]))
tb = osp.join(out, "time_breakdown.json")
if osp.exists(tb):
    # same definition as "Time ours" in the report: clock-tree synthesis + sizer (incl. the official evaluation)
    t = json.load(open(tb))["total_s"]
    cl = osp.join(RUNS, d, "cts.log")
    if d != "ariane" and osp.exists(cl):
        m = re.search(r"CTS DONE: ([\d.]+) s", open(cl).read())
        t += float(m.group(1)) if m else 0.0
    print("  time: %.0f s" % t)
print("  outputs: %s/%s.sol.def, %s.sol.changelist" % (out, d, d))
print("=" * 72)
