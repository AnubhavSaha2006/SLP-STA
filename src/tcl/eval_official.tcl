# Official ICCAD'25 Problem C evaluation (the organizers' eval_def.tcl), parameterised by env vars:
# ICCAD_DATA (unpacked contest package), DESIGN, DEF
set root $::env(ICCAD_DATA)
set design $::env(DESIGN)
set def $::env(DEF)
foreach libFile [glob "$root/ASAP7/LIB/*nldm*.lib"] { read_liberty $libFile }
read_lef $root/ASAP7/techlef/asap7_tech_1x_201209.lef
foreach lef [glob "$root/ASAP7/LEF/*.lef"] { read_lef $lef }
read_def $def
read_sdc $root/ICCAD25_testcases/$design/$design.sdc
source $root/ASAP7/setRC.tcl
estimate_parasitics -placement
report_tns -digits 3
report_wns -digits 3
report_power -digits 6
