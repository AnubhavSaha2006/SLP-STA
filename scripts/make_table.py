"""Results table of a set of runs (organizers' evaluator), optionally compared with the reference results shipped
in results/reference/ (same TNS, power and changelist?).
Usage: python3 scripts/make_table.py [tag]"""
import json
import os
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
RUNS = os.environ.get("SLP_RUNS", osp.join(ROOT, "runs"))
REF = osp.join(ROOT, "results", "reference")
tag = sys.argv[1] if len(sys.argv) > 1 else "final"
D = ["ac97_top", "aes", "aes_cipher_top", "des", "pci_bridge32", "ariane"]


def pct(a, b):
    return 100 * (abs(a) - abs(b)) / abs(b)


print("| design | TNS baseline -> final (ps) | TNS | power baseline -> final (W) | power | sizer s | valid | same as reference |")
print("|---|---|---|---|---|---|---|---|")
for d in D:
    out = osp.join(RUNS, d, "slp_" + tag)
    if not osp.exists(osp.join(out, "eval.json")):
        print("| %s | not run | | | | | | |" % d)
        continue
    ev = json.load(open(osp.join(out, "eval.json")))
    b = ev["baseline"]
    tb = osp.join(out, "time_breakdown.json")
    t = json.load(open(tb))["total_s"] if osp.exists(tb) else float("nan")
    vr = osp.join(out, "verify_report.json")
    valid = json.load(open(vr))["VALID"] if osp.exists(vr) else "?"
    same = "-"
    r = osp.join(REF, d)
    if osp.exists(osp.join(r, "eval.json")):
        er = json.load(open(osp.join(r, "eval.json")))
        cl = sorted(open(osp.join(out, d + ".sol.changelist")).read().split("\n"))
        clr = sorted(open(osp.join(r, d + ".sol.changelist")).read().split("\n"))
        same = "yes" if (er["tns_ps"], er["power_w"], clr) == (ev["tns_ps"], ev["power_w"], cl) else "NO"
    print("| %s | %.1f -> %.1f | %+.2f%% | %.6f -> %.6f | %+.2f%% | %.0f | %s | %s |" % (
        d, b["tns_ps"], ev["tns_ps"], pct(ev["tns_ps"], b["tns_ps"]), b["power_w"], ev["power_w"],
        100 * (ev["power_w"] - b["power_w"]) / b["power_w"], t, valid, same))
