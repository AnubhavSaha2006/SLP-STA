# SLP-STA: LP-based gate sizing and Vt assignment for ICCAD'25 CAD Contest Problem C

B.Tech Project (BTP-I), Department of Computer Science and Engineering, IIT Guwahati, 2026. Author: Anubhav Saha.

Given a placed ASAP7 design, the flow picks a new cell size / threshold-voltage flavour (and a clock tree)
so that the total negative slack (TNS) and the total power both go down, while the result stays legal under
the contest's rules. Every timing and power number is the organizers' own OpenROAD evaluation script run on
the output DEF.

The sizer repeats one loop on the real timing graph: export it from OpenSTA, build a linear model of how every
candidate cell swap changes arc delays, slews and power, solve one LP (HiGHS) for the best set of swaps, round
it, check the swaps with exact OpenSTA timing, apply the good ones, and legalize. A **T stage** minimizes TNS,
then a **P stage** minimizes power while keeping the timing it reached.

## Results (reference run, `results/reference/`)

One design at a time on an idle Intel i7-12700 (CPU only). Time = CTS + sizer, seconds.

| design | cells | TNS | power | time (s) |
|---|---|---|---|---|
| ac97_top | 7.8K | -59.3% | -60.6% | 32 |
| aes | 4.4K | -76.4% | -7.2% | 33 |
| aes_cipher_top | 11.6K | -83.4% | -0.5% | 264 |
| des | 2.3K | -15.7% | -2.3% | 43 |
| pci_bridge32 | 12.1K | -96.0% | -62.9% | 75 |
| ariane | 105.7K | -96.5% | -4.7% | 439 |

All six results pass the independent check (`src/iccad_verify.py`): the changelist replays on the original
netlist without errors, the netlist matches the output DEF, and the placement is legal.

## Repository layout

```
docker/Dockerfile      the environment (OpenROAD of the MLCAD'25 contest, pinned, + Python packages)
src/                   the flow
  run_slp.py             driver: T stage then P stage, legalization, outputs, evaluation
  slp_sizer.py           snapshot of the timing graph, linear model, LP build / solve / rounding, certification
  lp_partition.py        P-stage LP split into regions solved in parallel
  lp_backend.py          LP solver back-ends (HiGHS; optional GPU PDLP back-end, not needed)
  iccad_power.py         power model (internal / switching / leakage from the Liberty tables)
  liberty.py sta_graph.py rs_common.py   Liberty parsing, OpenSTA graph export, common helpers
  iccad_common.py        contest I/O: load design, legalize, write DEF + changelist, official evaluation
  iccad_cts.py           clock-tree synthesis with OpenROAD (the common starting point)
  iccad_verify.py        independent validity check of a result
  profile_lp.py          runs the sizer with the contest settings and a time breakdown
  *.c *.cpp              compiled speed-ups (identical results): OpenSTA graph / power access, LUT kernels
  build_ext.sh           builds the five modules
  tcl/eval_official.tcl  the organizers' evaluation script, parameterized by design
config/baselines.json  the organizers' evaluation of every original input (the 0% point)
scripts/               run_design.sh, run_list.sh, run_all.sh, make_table.py, summary.py, setup_data.sh, docker_run.sh
results/reference/     our results: evaluation, time breakdown and changelist for each design
```

## Requirements

Linux x86-64 with Docker, about 25 GB of free disk (the image is about 13 GB), 16 GB RAM, 8 or more cores recommended. No GPU needed.

## How to run

**1. Build the Docker image** (once, about one hour; it compiles OpenROAD):

```bash
docker build -t slp-sta-sizer -f docker/Dockerfile docker
```

**2. Get the contest data.** The ICCAD 2025 CAD Contest Problem C package (about 1 GB: ASAP7 libraries,
the six testcases and the organizers' evaluation script) belongs to the contest and is not redistributed here.
Download the "Test Cases" of Problem C from the contest page
<https://www.iccad-contest.org/2025/Problems.html> and pass the downloaded zip (or the unpacked folder) to:

```bash
bash scripts/setup_data.sh /path/to/the/download
```

It finds `ASAP7/`, `ICCAD25_testcases/` and `openRoad_eval_script/` inside (also in nested zips), copies them to
`data/` and lists the six designs.

**3. Build the compiled modules** (inside the image, a few seconds):

```bash
bash scripts/docker_run.sh bash src/build_ext.sh
```

**4. Run one design** (aes: about 1.5 minutes including evaluation):

```bash
bash scripts/docker_run.sh bash scripts/run_design.sh aes
```

Expected end of the output:

```
aes  (organizers' evaluation script)
  TNS        -6834.0 ps ->      -1611.3 ps   (-76.42%)
  power     0.037419 W  ->     0.034734 W    (-7.18%)
  independent check: VALID=True (ECO errors 0, netlist mismatches 0, placement legal True)
```

The output DEF and changelist are in `runs/aes/slp_final/`; the log with the per-iteration progress and the
time breakdown is `runs/aes/final.log`.

**5. Run all six designs** and compare with the reference results (about 16 minutes):

```bash
bash scripts/docker_run.sh bash scripts/run_all.sh
```

The last column of the printed table says whether TNS, power and the changelist are identical to
`results/reference/`. Run times depend on the machine; the results do not.

**6. Run a chosen list of designs** one after the other, with a results table for just those designs:

```bash
bash scripts/docker_run.sh bash scripts/run_list.sh des aes ac97_top
bash scripts/docker_run.sh bash scripts/run_list.sh -t mytag pci_bridge32 ariane   # results under a new tag
bash scripts/docker_run.sh bash scripts/run_list.sh all                            # same as step 5
```

Valid design names: `aes`, `des`, `ac97_top`, `aes_cipher_top`, `pci_bridge32`, `ariane`. An unknown name stops
the script before anything runs; a design that fails is reported and the others still run.

## Notes

- Settings: all runs use the same fixed settings, set in `scripts/run_design.sh` (environment variables read by
  `src/slp_sizer.py` / `src/run_slp.py`). ariane starts from the original placement without CTS (its SDC uses an
  ideal clock), as in the contest.
- Determinism: the flow is deterministic; the multi-threaded and C/C++ parts were checked to give bit-identical
  results to the plain Python versions (same TNS, power and changelist).
- Paths can be changed with `ICCAD_DATA` (contest package), `SLP_RUNS` (outputs) and `OPENROAD` (binary).
- If NumPy 2 is installed in the image, scipy 1.8 fails to import: keep `numpy==1.24.4` as in the Dockerfile.

## Demo on a prepared machine

When the image is built and `data/` is set up, a full run of one design is a single command (also over ssh; no
display needed):

```bash
bash scripts/docker_run.sh bash scripts/run_design.sh aes        # ~70 s: CTS, sizer, evaluation, check
```

For a long run over ssh, keep it running after a disconnect:
`nohup bash scripts/docker_run.sh bash scripts/run_all.sh > all.log 2>&1 &` and follow it with `tail -f all.log`.

## Citation

The problem and benchmarks: Y.-C. Lu, R. Liang, W.-H. Liu, H. Ren, "2025 ICCAD CAD Contest Problem C: Incremental
Placement Optimization Beyond Detailed Placement: Simultaneous Gate Sizing, Buffering, and Cell Relocation,"
ICCAD 2025.

## License

GPL-3.0 (see `LICENSE`). The power evaluation in `src/rsgraph.cpp` follows OpenSTA's `Power.cc`, which is
GPL-3.0; OpenROAD / OpenSTA themselves are not included and are built inside the Docker image. The contest data
is not part of this repository.
