# Clock tree synthesis as a pre-step (Pan et al. DAC'26, Fig. 2), then legalization, DEF out, official eval.
import sys, os, os.path as osp, time
import iccad_common as icc
from rs_common import tns_wns
d = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else "cts"
bufs = sys.argv[3] if len(sys.argv) > 3 else "BUFx4_ASAP7_75t_SL BUFx8_ASAP7_75t_SL BUFx12f_ASAP7_75t_SL BUFx16f_ASAP7_75t_SL"
tech, design = icc.load_iccad(d)
e = design.evalTclString
t0 = time.time()
QUIET = bool(os.environ.get("CTS_QUIET"))     # skip the logging-only TNS/power reports (same DEF and changelist)
if not QUIET:
    print("before: TNS %.1f ps power %.6f W" % (tns_wns(design)[0] * 1000, float(e("lindex [sta::design_power [sta::cmd_corner]] 3"))))
e("set_wire_rc -clock -layer M3")
extra = os.environ.get("CTS_EXTRA", "-sink_clustering_enable") + " -dont_use_dummy_load"
e("clock_tree_synthesis -buf_list {%s} -root_buf %s %s" % (bufs, bufs.split()[-1], extra))
if os.environ.get("CTS_REPAIR"):
    e("estimate_parasitics -placement"); e("repair_clock_nets")
e("set_propagated_clock [all_clocks]")
print("legalized:", icc.legalize(design))
if not QUIET:
    e("estimate_parasitics -placement")
    print("after CTS: TNS %.1f ps power %.6f W (%.0fs)" % (tns_wns(design)[0] * 1000, float(e("lindex [sta::design_power [sta::cmd_corner]] 3")), time.time() - t0))
out = osp.join(icc.RUNS, d, tag); os.makedirs(out, exist_ok=True)
df = osp.join(out, d + ".sol.def"); e("write_def %s" % df)
# ECO changelist (contest format): the clock tree as insert_buffer commands, deepest level first,
# so every command buffers load pins that are still on the original clock net at that moment.
blk = design.getBlock()
orig = {l.strip().split()[1] for l in open(osp.join(icc.IC_TC, d, d + ".def")) if l.startswith("- ") and len(l.split()) > 2}
new_insts = [i for i in blk.getInsts() if i.getName() not in orig]
# clock buffers (clkbuf*) and CTS latency-balancing delay buffers (delaybuf*, also BUF masters)
bad = [i.getName() for i in new_insts if not (i.getName().startswith(("clkbuf", "delaybuf"))
                                             and i.getMaster().getName().startswith("BUF"))]
assert not bad, "non-buffer cells inserted: %s" % bad[:5]
def out_net(i):
    return next(it.getNet() for it in i.getITerms() if it.isOutputSignal())
def in_net(i):
    return next(it.getNet() for it in i.getITerms() if it.isInputSignal())
drv = {out_net(i).getName(): i for i in new_insts}
def depth(i):
    k, n = 0, in_net(i).getName()
    while n in drv:
        k += 1; n = in_net(drv[n]).getName()
    return k
cmds = []
for i in sorted(new_insts, key=lambda i: -depth(i)):
    loads = ["%s/%s" % (it.getInst().getName(), it.getMTerm().getName()) for it in out_net(i).getITerms() if it.isInputSignal()]
    cmds.append("insert_buffer {%s} %s %s %s" % (" ".join(loads), i.getMaster().getName(), i.getName(), out_net(i).getName()))
open(osp.join(out, d + ".sol.changelist"), "w").write("\n".join(cmds) + "\n")
print("CHANGELIST: %d insert_buffer commands" % len(cmds))
print("CTS DONE: %.2f s (CTS + legalization + DEF + changelist, excluding design load and evaluation)" % (time.time() - t0))
ev = icc.official_eval(d, df, osp.join(out, "eval.log"))
print("SKEW:", e("report_clock_skew -digits 1").split("setup skew")[0].split()[-1] if "setup skew" in e("report_clock_skew -digits 1") else "?")
print("OFFICIAL:", {k: ev.get(k) for k in ("tns_ps", "wns_ps", "power_w")}, "clock group:", ev.get("sequential"))
sys.stdout.flush(); os._exit(0)
