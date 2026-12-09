#!/usr/bin/env python3
"""Generate concrete Aurora PBS batch scripts with baked-in parameters.

The old workflow required env vars on qsub:

    NNODES=4 CASE=lid3d qsub batch/aurora_bench.sh

This generator bakes every parameter into the script itself so submission is
just:

    qsub batch/generated/lid2d_2048_2nodes.sh

No env vars, no CLI forwarding, no -- after qsub.

Stages
------
Each script can include any combination of three stages (in order):

  compiling    build bench (+ validate) exes with MPI+SYCL
  validating   run correctness checks (priority: external/muphfasa/tests/regression/*
               over this repo's benchmarks/*/validate when both exist). Multi-node,
               under the same mpiexec + GPU binding as performance. The copied
               validate inputs run unmodified unless --validate-max-step /
               --validate-override are given (then they are rewritten via
               apply_override, like the performance stage rewrites inputs.bench)
  performance  run bench.cpp for MLUPS and log via perf.py

Pick stages with --stages. Default is all three. Examples:

    # Full pipeline (compile + validate + perf) — default
    python3 batch/generate.py --case lid2d --nodes 2 --size 2048

    # Perf only (assumes already built)
    python3 batch/generate.py --case lid2d --nodes 4 --size 4096 --stages performance

    # Just compile
    python3 batch/generate.py --case lid3d --nodes 4 --stages compiling

    # Compile + validate, skip perf
    python3 batch/generate.py --case lid2d --nodes 2 --stages compiling validating

    # Validate at a larger grid / higher Re: the validating stage runs multi-node
    # (mpiexec -n $((NNODES*PPN)) --ppn $PPN + GPU binding, like performance) and
    # rewrites the copied validate inputs in the flare validate dir
    # (grid.ncells/lbm.lattice_type from --size/--lattice, plus these overrides)
    python3 batch/generate.py --case lid2d --nodes 2 --size 2048 --stages validating \
        --validate-override units.Re=1000 --validate-max-step 20000

    # Explicit all
    python3 batch/generate.py --case lid2d --nodes 2 --stages compiling validating performance

    # Restart the performance stage from a checkpoint (e.g. one written by an
    # earlier --save-checkpoint run). Warmup/timed steps are counted from the
    # checkpoint's step, not from 0. The checkpoint must match --size.
    python3 batch/generate.py --case tgv3d --nodes 4 --size 1024 --stages performance \\
        --restart /flare/proj/$USER/muphfasa-benchmarking-runs/tgv3d_1024_4nodes_123/chk0000550

Usage (other):
    python3 batch/generate.py --case lid2d --nodes 2 4 --size 2048 --lattice D2Q9
    python3 batch/generate.py --case lid2d --nodes 2 4 --sizes 2048 4096
    python3 batch/generate.py --case lid3d --nodes 4 --size 256 --lattice D3Q19
    python3 batch/generate.py --case lid2d --nodes 2 4 --sizes 2048 4096 --no-product  # zipped
    python3 batch/generate.py --case lid2d --nodes 2 --queue prod --walltime 00:30:00 --project ABC123
"""

import argparse
import itertools
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

CASE_DIM = {
    "tgv2d": 2, "lid2d": 2, "shear2d": 2,
    "tgv3d": 3, "lid3d": 3, "beltrami3d": 3,
    "couette2d": 2, "couette3d": 3,
    "poiseuille2d": 2, "poiseuille3d": 3,
    "uniform2d": 2, "uniform3d": 3,
}
CASE_LATTICE = {
    "tgv2d": "D2Q9", "lid2d": "D2Q9", "shear2d": "D2Q9",
    "tgv3d": "D3Q19", "lid3d": "D3Q19", "beltrami3d": "D3Q19",
    "couette2d": "D2Q9", "couette3d": "D3Q19",
    "poiseuille2d": "D2Q9", "poiseuille3d": "D3Q19",
    "uniform2d": "D2Q9", "uniform3d": "D3Q19",
}

# Validate location per case: (primary, secondary)
# Primary is external/muphfasa/tests/regression/* when it exists (canonical);
# secondary is this repo's benchmarks/*/validate for custom checks (tgv3d,
# beltrami3d). User trusts upstream for lid2d etc., so external wins.
VALIDATE_MAP = {
    "tgv2d":        ("external/muphfasa/tests/regression/tgv2d",          None),
    "shear2d":      ("benchmarks/shear2d/validate",                         None),
    "tgv3d":        ("benchmarks/tgv3d/validate",                           None),
    "lid2d":        ("external/muphfasa/tests/regression/lid2d",            None),
    "lid3d":        ("benchmarks/lid3d/validate",                           None),
    "beltrami3d":   ("benchmarks/beltrami3d/validate",                       None),
    "couette2d":    ("external/muphfasa/tests/regression/couette",           None),
    "couette3d":    ("external/muphfasa/tests/regression/couette",           None),
    "poiseuille2d": ("external/muphfasa/tests/regression/poiseuille",        None),
    "poiseuille3d": ("external/muphfasa/tests/regression/poiseuille",        None),
    "uniform2d":    ("external/muphfasa/tests/regression/uniform_force",    None),
    "uniform3d":    ("external/muphfasa/tests/regression/uniform_force",    None),
}

ALL_STAGES = ["compiling", "validating", "performance"]

# Build options baked into scripts (must match exe naming via AMReX).
BUILD_COMP = "intel"
BUILD_USE_MPI = "TRUE"
BUILD_USE_SYCL = "TRUE"

DEFAULT_WALLTIME = "00:30:00"
DEFAULT_WARMUP = {2: 100, 3: 50}
DEFAULT_STEPS  = {2: 2000, 3: 500}

HEADER_TMPL = """#!/bin/bash -l
#PBS -l select={nodes}
#PBS -l walltime={walltime}
#PBS -l filesystems={filesystems}
#PBS -q {queue}
#PBS -A {project}
#PBS -N {job_name}
# Generated by batch/generate.py — do not hand-edit (re-generate instead).
#   case={case} size={size} lattice={lattice} nodes={nodes} ppn={ppn} dim={dim} stages={stages_str} warmup={warmup} steps={steps} save_checkpoint={save_checkpoint} restart={restart}
# Submit with: qsub {out_rel}

set -e
cd ${{PBS_O_WORKDIR:-$(dirname $0)/../..}}
REPO_ROOT=$PWD

# Baked-in parameters (no env vars needed)
CASE="{case}"
SIZE="{size}"
LATTICE="{lattice}"
NNODES={nodes}
PPN={ppn}
DIM={dim}
NCELLS="{ncells}"
STAGES="{stages_str}"
WARMUP={warmup}
STEPS={steps}
SAVE_CHECKPOINT={save_checkpoint}
RESTART="{restart}"
BUILD_OPTS="DIM={dim} USE_MPI={build_use_mpi} USE_SYCL={build_use_sycl} COMP={build_comp}"
FLARE_ROOT="{flare_root}"

echo "Aurora bench: case=$CASE size=$SIZE lattice=$LATTICE nodes=$NNODES ppn=$PPN dim=$DIM ncells=$NCELLS stages=$STAGES warmup=$WARMUP steps=$STEPS save_checkpoint=$SAVE_CHECKPOINT restart=${{RESTART:-none}}"
echo "Job: $PBS_JOBID on $(hostname) at $(date)"
echo "Repo: $REPO_ROOT  Flare: $FLARE_ROOT  PWD: $PWD"

if command -v module &>/dev/null; then
  module use /soft/modulefiles || true
  module load cmake || true
fi

export MPICH_GPU_SUPPORT_ENABLED=1
export FI_CXI_ATS=0
export ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE
export OMP_NUM_THREADS=1
export HTTP_PROXY=http://proxy.alcf.anl.gov:3128
export HTTPS_PROXY=http://proxy.alcf.anl.gov:3128
export http_proxy=http://proxy.alcf.anl.gov:3128
export https_proxy=http://proxy.alcf.anl.gov:3128

"""

# Shared by the validating and performance stages, emitted once per script before the
# stage blocks. These go in verbatim (not .format'd), so shell ${VAR} uses single braces.
APPLY_OVERRIDE_SNIPPET = """# Rewrite a key in an inputs file: drop its stock line(s), re-add at the end, so the
# file alone reproduces the run (no command-line overrides).
apply_override() {
  local file="$1"; shift
  local key="$1"; shift
  sed -i -E "/^[[:space:]]*${key//./[.]}[[:space:]]*=/d" "$file"
  echo "$key = $*" >> "$file"
}
"""

# GPU binding per https://docs.alcf.anl.gov/aurora/running-jobs-aurora/#binding-mpi-ranks-to-gpus
# Each Aurora node has 6 PVC GPUs x 2 tiles = 12 tiles. PPN=12 is "explicit scaling"
# (1 rank/tile) via gpu_tile_compact.sh; PPN=6 is "implicit" (1 rank/GPU) via
# gpu_dev_compact.sh. The wrapper sets ZE_AFFINITY_MASK per rank (requires
# ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE, the Aurora default). The --cpu-bind list
# below reserves cores 0 and 52 for the OS (Mar 2025+) and gives each rank
# compact cores on its socket. Shared by the validating and performance stages.
SELECT_LAUNCH_VARS = """
if [ "$PPN" -eq 12 ]; then
  CPU_BIND="--cpu-bind=list:1-8:9-16:17-24:25-32:33-40:41-48:53-60:61-68:69-76:77-84:85-92:93-100"
  GPU_WRAPPER="gpu_tile_compact.sh"
elif [ "$PPN" -eq 6 ]; then
  CPU_BIND="--cpu-bind=list:1-16:17-32:33-48:53-68:69-84:85-100"
  GPU_WRAPPER="gpu_dev_compact.sh"
else
  # Generic fallback: let MPICH place ranks, but still bind via wrapper
  CPU_BIND="--cpu-bind=depth --depth=8"
  GPU_WRAPPER="gpu_tile_compact.sh"
fi
"""

LAUNCH_COMMON = ("# ── Shared launch helpers (used by the validating and performance stages) ──\n"
                 + APPLY_OVERRIDE_SNIPPET + SELECT_LAUNCH_VARS)

# These blocks go through .format(validate_compile=...) / .format(validate_run=...)
# so shell ${VAR} must be written as ${{VAR}} to survive Python formatting.
COMPILING_BLOCK = """
# ── Stage: compiling ──────────────────────────────────────────────────
echo "=== COMPILING $CASE (DIM=$DIM) ==="
if [ -d "benchmarks/$CASE" ]; then
  make -C benchmarks/$CASE $BUILD_OPTS clean || true
  make -C benchmarks/$CASE -j6 $BUILD_OPTS
  BENCH_EXE_NAME=$(make -C benchmarks/$CASE $BUILD_OPTS print-executable 2>/dev/null | sed -n 's/^executable is \\(.*\\)$/\\1/p')
  echo "Built benchmarks/$CASE/$BENCH_EXE_NAME"
else
  echo "No bench for $CASE (validate-only) — skipping bench build"
fi
{validate_compile}
echo "Compile stage done."
"""

VALIDATE_COMPILE_SNIPPET = """if [ -d "{validate_dir}" ]; then
  make -C {validate_dir} DIM=$DIM USE_MPI=TRUE USE_SYCL=TRUE COMP=intel clean 2>/dev/null || make -C {validate_dir} DIM=$DIM clean 2>/dev/null || true
  make -C {validate_dir} -j6 DIM=$DIM USE_MPI=TRUE USE_SYCL=TRUE COMP=intel || make -C {validate_dir} -j6 DIM=$DIM
  echo "Built {validate_dir}/test_*.ex"
fi"""

VALIDATING_BLOCK = """
# ── Stage: validating ─────────────────────────────────────────────────
echo "=== VALIDATING $CASE ==="
{validate_run}
echo "Validate stage done."
"""

VALIDATE_RUN_KNOWN = """if [ -d "{validate_dir}" ]; then
  echo "Running validate from {validate_dir} (upstream regression)"
  VALIDATE_EXE=$(ls {validate_dir}/test_*.ex {validate_dir}/*.ex 2>/dev/null | head -1)
  if [ -z "$VALIDATE_EXE" ]; then
    echo "ERROR: no validate exe in {validate_dir} — did compiling stage run?"; exit 1
  fi
  echo "Validate exe: $VALIDATE_EXE"
  # Pick inputs file: 3D cases use inputs3d when present
  VALIDATE_INPUTS="{validate_dir}/inputs"
  VALIDATE_INPUTS_NAME="inputs"
  if [ "$DIM" -eq 3 ] && [ -f "{validate_dir}/inputs3d" ]; then
    VALIDATE_INPUTS="{validate_dir}/inputs3d"
    VALIDATE_INPUTS_NAME="inputs3d"
  fi
  echo "Validate inputs: $VALIDATE_INPUTS"
  # Stage validate to flare (log + any plotfiles live on Lustre)
  VALIDATE_FLARE_DIR="$FLARE_ROOT/${{CASE}}_${{SIZE}}_validate_${{PBS_JOBID%%.*}}"
  # When not under PBS (local --dry-run) PBS_JOBID is empty — fall back to repo-local dir
  if [ -z "${{PBS_JOBID}}" ]; then
    VALIDATE_FLARE_DIR="$REPO_ROOT/validate_${{CASE}}_${{SIZE}}"
  fi
  mkdir -p "$VALIDATE_FLARE_DIR"
  # Copy exe + inputs to flare run dir
  cp "$VALIDATE_EXE" "$VALIDATE_FLARE_DIR"/
  cp "$VALIDATE_INPUTS" "$VALIDATE_FLARE_DIR"/ 2>/dev/null || cp -r "$VALIDATE_INPUTS" "$VALIDATE_FLARE_DIR"/ 2>/dev/null || true
  echo "Validate flare dir: $VALIDATE_FLARE_DIR (pwd before: $PWD)"
  VALIDATE_EXE_NAME=$(basename "$VALIDATE_EXE")
  # Same launch as the performance stage: all nodes/ranks, GPU binding from $PPN
  VALIDATE_CMD="mpiexec -n $((NNODES*PPN)) --ppn $PPN $CPU_BIND $GPU_WRAPPER ./$VALIDATE_EXE_NAME $VALIDATE_INPUTS_NAME"
{validate_settings}
  VALIDATE_LOG="validate_${{CASE}}_${{SIZE}}.log"
{validate_log_header}
  (cd "$VALIDATE_FLARE_DIR" && $VALIDATE_CMD 2>&1 | tee -a "$VALIDATE_LOG")
  echo "Validate log: $VALIDATE_FLARE_DIR/validate_${{CASE}}_${{SIZE}}.log"
else
  echo "No validate directory for $CASE at {validate_dir} — skipping"
fi"""

VALIDATE_RUN_NONE = """echo "No validate available for $CASE — skipping (no benchmarks/$CASE/validate nor external fallback)" """

# Performance block is appended verbatim (not .format'd), so shell vars use single braces.
PERFORMANCE_BLOCK = """
# ── Stage: performance ────────────────────────────────────────────────
echo "=== PERFORMANCE $CASE size=$SIZE lattice=$LATTICE nodes=$NNODES ==="
if [ ! -d "benchmarks/$CASE" ]; then
  echo "No bench for $CASE (validate-only case) — skipping performance stage"
else
EXE_NAME=$(make -C benchmarks/$CASE $BUILD_OPTS print-executable 2>/dev/null | sed -n 's/^executable is \\(.*\\)$/\\1/p')
if [ -z "$EXE_NAME" ]; then echo "ERROR: could not determine bench exe name (make print-executable failed)"; exit 1; fi
BENCH_EXE="benchmarks/$CASE/$EXE_NAME"
echo "Resolved bench exe: $BENCH_EXE (from make print-executable)"

# Fallback build if compiling stage was not included and exe is missing
if [ ! -x "$BENCH_EXE" ]; then
  echo "bench exe $BENCH_EXE not found — building on compute node (prefer compiling stage)"
  make -C benchmarks/$CASE -j6 $BUILD_OPTS
fi
if [ ! -x "$BENCH_EXE" ]; then echo "ERROR: bench exe $BENCH_EXE missing after build; found:"; ls -l benchmarks/$CASE/*.ex 2>&1 || echo "(no *.ex in benchmarks/$CASE)"; exit 1; fi
INPUTS="benchmarks/$CASE/inputs.bench"
echo "Inputs: $INPUTS  ncells=$NCELLS  warmup=$WARMUP steps=$STEPS restart=${RESTART:-none}"

# Stage to flare: copy exe + inputs to Lustre and run there
RUN_DIR="$FLARE_ROOT/${CASE}_${SIZE}_${NNODES}nodes_${PBS_JOBID%%.*}"
if [ -z "$PBS_JOBID" ]; then
  # Not under PBS (local test) — keep run dir under repo so the snippet is still runnable
  RUN_DIR="$REPO_ROOT/run_${CASE}_${SIZE}_${NNODES}"
fi
mkdir -p "$RUN_DIR"
cp "$BENCH_EXE" "$RUN_DIR"/
cp "$INPUTS" "$RUN_DIR"/
echo "Staged to flare: $RUN_DIR"
echo "  PWD before cd: $PWD  (REPO_ROOT=$REPO_ROOT)"
ls -lh "$RUN_DIR"/ | sed 's/^/  staged: /'
echo "  df $RUN_DIR:"; df -h "$RUN_DIR" 2>&1 | sed 's/^/  /' || true
cd "$RUN_DIR"
echo "  PWD after cd: $PWD"

# Record this run's settings in the run directory's copy of the inputs file: each
# key is dropped from the stock inputs.bench and re-added at the end, so
# `./$EXE_NAME inputs.bench` alone reproduces the run (no command-line overrides).
# apply_override() is defined once in the shared launch helpers above.
{
  echo ""
  echo "# ── Run settings written by the batch script (job ${PBS_JOBID:-local}) ──"
} >> inputs.bench
apply_override inputs.bench grid.ncells "$NCELLS"
apply_override inputs.bench lbm.lattice_type "$LATTICE"
apply_override inputs.bench amr.plot_int -1
apply_override inputs.bench bench.warmup "$WARMUP"
apply_override inputs.bench bench.steps "$STEPS"
apply_override inputs.bench bench.save_checkpoint "$SAVE_CHECKPOINT"
if [ -n "$RESTART" ]; then
  if [ ! -f "$RESTART/Header" ]; then echo "ERROR: restart checkpoint $RESTART not found (no Header file)"; exit 1; fi
  apply_override inputs.bench amr.restart "$RESTART"
  echo "# restart: sim.max_step above is unused; bench runs bench.warmup + bench.steps steps after the checkpoint" >> inputs.bench
else
  apply_override inputs.bench sim.max_step $((WARMUP+STEPS))
fi
echo "  run inputs (stock inputs.bench + run settings): $RUN_DIR/inputs.bench"


RUN_CMD=(mpiexec -n $((NNODES * PPN)) --ppn $PPN $CPU_BIND $GPU_WRAPPER ./$EXE_NAME inputs.bench)
{
  echo "# Command: $(printf '%q ' "${RUN_CMD[@]}")"
  echo "# cwd: $RUN_DIR"
  echo "# case=$CASE size=$SIZE lattice=$LATTICE nodes=$NNODES ppn=$PPN ncells=$NCELLS warmup=$WARMUP steps=$STEPS save_checkpoint=$SAVE_CHECKPOINT restart=${RESTART:-none}"
} | tee run.log
"${RUN_CMD[@]}" 2>&1 | tee -a run.log

grep BENCH_RESULT run.log || echo "No BENCH_RESULT found"

if [ "$SAVE_CHECKPOINT" -eq 1 ]; then
  echo "Checkpoint requested: listing checkpoint output in $RUN_DIR"
  ls -lhd chk* 2>&1 | sed 's/^/  chk: /' || echo "  (no chk* found — checkpoint write may have failed)"
  du -sh chk* 2>&1 | sed 's/^/  chk size: /' || true
fi

source $HOME/pyvenv_lbm/bin/activate
python3 "$REPO_ROOT/perf.py" log --test "$CASE" --lattice "$LATTICE" --ncells "$NCELLS" --nprocs $((NNODES * PPN)) --nnodes $NNODES --ppn $PPN --inputs "$RUN_DIR/inputs.bench" --log "$RUN_DIR/run.log" --steps $STEPS --warmup $WARMUP --compiler intel || echo "WARNING: perf.py log failed (exit $?)"
echo "Performance stage done: $RUN_DIR/run.log (also in repo .cache/perf.db; history.jsonl only when muphfasa is on main)"
fi
"""


def resolve_validate_dir(case: str) -> str | None:
    primary, secondary = VALIDATE_MAP.get(case, (None, None))
    if primary and (REPO_ROOT / primary).is_dir():
        return primary
    if secondary and (REPO_ROOT / secondary).is_dir():
        return secondary
    return primary or secondary


def parse_validate_overrides(raw) -> list:
    """--validate-override KEY=VALUE strings -> [(key, value), ...], rejecting bad keys."""
    out = []
    for item in raw:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--validate-override expects KEY=VALUE, got {item!r}")
        if any(c.isspace() for c in key):
            raise SystemExit(f"--validate-override key {key!r} must not contain whitespace/newlines "
                             f"(got {item!r})")
        out.append((key, value))
    return out


def validate_settings_lines(validate_max_step, validate_overrides) -> list:
    """Shell lines that rewrite the copied validate inputs in the flare validate dir.

    Empty when no overrides are requested (the copied inputs then run unmodified).
    Otherwise: grid.ncells/lbm.lattice_type from the baked-in --size/--lattice, then
    sim.max_step (--validate-max-step) and each --validate-override, all via the shared
    apply_override() — the same mechanism the performance stage uses on inputs.bench.
    The settings header comment is appended so the flare dir alone reproduces the run.
    """
    if validate_max_step is None and not validate_overrides:
        return []
    target = '"$VALIDATE_FLARE_DIR/$VALIDATE_INPUTS_NAME"'
    lines = [
        '  # Run settings (--size/--lattice plus --validate-max-step/--validate-override) are',
        '  # written into the copied validate inputs, so the flare dir alone reproduces the run:',
        '  if [ -f "$VALIDATE_FLARE_DIR/$VALIDATE_INPUTS_NAME" ]; then',
        '    {',
        '      echo ""',
        '      echo "# ── Run settings written by the batch script (job ${PBS_JOBID:-local}) ──"',
        '    } >> "$VALIDATE_FLARE_DIR/$VALIDATE_INPUTS_NAME"',
        f'    apply_override {target} grid.ncells "$NCELLS"',
        f'    apply_override {target} lbm.lattice_type "$LATTICE"',
    ]
    if validate_max_step is not None:
        lines.append(f'    apply_override {target} sim.max_step {int(validate_max_step)}')
    for key, value in validate_overrides:
        lines.append(f'    apply_override {target} {key} "{value}"')
    lines += [
        '  else',
        '    echo "WARNING: copied validate inputs $VALIDATE_FLARE_DIR/$VALIDATE_INPUTS_NAME is not a regular file — overrides not applied"',
        '  fi',
    ]
    return lines


def validate_log_header_lines(with_settings, validate_max_step, validate_overrides) -> list:
    """Shell lines writing the '# Command:' header of the validate log.

    Without overrides: the single-line header noting the inputs run unmodified. With
    overrides: the same multi-line '# Command:' + settings style as the performance stage.
    """
    if not with_settings:
        return [
            '  # The copied inputs file is run unmodified, so command + inputs fully describe the run',
            '  echo "# Command: $VALIDATE_CMD   (cwd: $VALIDATE_FLARE_DIR)" | tee "$VALIDATE_FLARE_DIR/$VALIDATE_LOG"',
        ]
    vms = str(validate_max_step) if validate_max_step is not None else "none"
    vo = " ".join(f"{k}={v}" for k, v in validate_overrides) or "none"
    return [
        '  {',
        '    echo "# Command: $VALIDATE_CMD"',
        '    echo "# cwd: $VALIDATE_FLARE_DIR"',
        f'    echo "# case=$CASE size=$SIZE lattice=$LATTICE nodes=$NNODES ppn=$PPN ncells=$NCELLS '
        f'validate_max_step={vms} validate_overrides={vo}"',
        '  } | tee "$VALIDATE_FLARE_DIR/$VALIDATE_LOG"',
    ]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", "--cases", dest="cases", nargs="+", required=True,
                   choices=list(CASE_DIM.keys()), help="benchmark case(s)")
    p.add_argument("--nodes", nargs="+", type=int, required=True, help="node count(s), e.g. --nodes 2 4")
    p.add_argument("--size", type=int, default=None, help="N per side (alias for --sizes with one value)")
    p.add_argument("--sizes", nargs="+", type=int, default=None, help="N per side, e.g. --sizes 2048 4096")
    p.add_argument("--lattice", type=str, default=None, help="lattice, e.g. D2Q9 (default per case)")
    p.add_argument("--ppn", type=int, default=12, help="ranks per node (default 12 = 6 GPUs x 2 tiles)")
    p.add_argument("--queue", type=str, default=None, help="PBS queue (default: auto from nodes — debug 1-2, debug-scaling 2-256, prod 256+)")
    p.add_argument("--walltime", type=str, default=DEFAULT_WALLTIME,
                   help="PBS walltime, [[HH:]MM:]SS (default %(default)s); checked against the queue's limits")
    p.add_argument("--project", type=str, default=None, help="ALCF project allocation (default: muphfasa on Aurora, catalyst on Sunspot)")
    p.add_argument("--sunspot", action="store_true", default=False, help="target Sunspot (sets defaults: queue=workq, project=catalyst, filesystems=home:tegu, FLARE_ROOT on /lus/flare/projects/catalyst)")
    p.add_argument("--stages", nargs="+", choices=ALL_STAGES, default=ALL_STAGES,
                   help="which stages to include (default: all three; pick any subset in any order)")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps (default per dim: 2D=100, 3D=50)")
    p.add_argument("--steps", type=int, default=None, help="timed steps (default per dim: 2D=2000, 3D=500)")
    p.add_argument("--flare-root", type=str, default=None, help="flare run root (default /flare/<project>/$USER/muphfasa-benchmarking-runs)")
    p.add_argument("--save-checkpoint", action="store_true", default=False, help="save final checkpoint (chk<max_step>) after benchmark for analysis / load-balancing")
    p.add_argument("--restart", type=str, default=None, metavar="CHK_DIR",
                   help="restart the performance stage from this checkpoint directory (amr.restart; e.g. one "
                        "written by --save-checkpoint). --warmup/--steps then count from the checkpoint's step, so "
                        "the run advances warmup+steps steps beyond it. Must match the domain size (--size). "
                        "Resolved to an absolute path; it is checked on the compute node at run time.")
    p.add_argument("--validate-max-step", type=int, default=None, metavar="N",
                   help="validating stage: override sim.max_step with N in the copied validate inputs "
                        "(default: leave the inputs file's sim.max_step alone)")
    p.add_argument("--validate-override", action="append", default=[], metavar="KEY=VALUE",
                   help="validating stage: override a setting in the copied validate inputs, e.g. "
                        "units.Re=1000 (repeatable; keys must not contain whitespace). Applied after "
                        "grid.ncells/lbm.lattice_type/sim.max_step. With --validate-max-step or any "
                        "--validate-override the copied inputs are rewritten via apply_override; "
                        "without them they run unmodified")
    p.add_argument("--outdir", type=Path, default=REPO_ROOT / "batch" / "generated",
                   help="output directory (default batch/generated/)")
    p.add_argument("--product", action=argparse.BooleanOptionalAction, default=True,
                   help="cartesian product of --cases x --nodes x --sizes (default true); --no-product zips them")
    p.add_argument("--dry-run", action="store_true", help="print paths without writing")
    p.add_argument("--no-queue-check", action="store_true",
                   help="skip the check of nodes / walltime against the Aurora queue limits (QUEUE_LIMITS)")
    p.add_argument("--no-submit-hint", action="store_true",
                   help="do not print the qsub command(s) at the end (used by run_scaling.py, which prints one for the whole sweep)")
    return p.parse_args()


# ── Aurora queue definitions ────────────────────────────────────────────────
# From https://docs.alcf.anl.gov/aurora/running-jobs-aurora/#queues (copied 2026-11-16).
# Edit here when ALCF changes them; generate.py and run_scaling.py both check against this table.
#   nodes / walltime: (min, max) accepted by the queue (walltime in seconds)
#   routes: a routing queue; the real limits are those of the sub-queue the node count falls in
#   one_job: at most 1 job running/accruing/queued per user (so sweeps must be submitted one at a time)
_MIN, _HR, _DAY = 60, 3600, 86400
QUEUE_LIMITS = {
    "debug":         {"nodes": (1, 2),       "walltime": (5 * _MIN, 1 * _HR),  "one_job": True,
                      "note": "64 nodes, non-exclusive"},
    "debug-scaling": {"nodes": (2, 256),     "walltime": (5 * _MIN, 1 * _HR),  "one_job": True},
    "prod":          {"nodes": (256, 10624), "walltime": (5 * _MIN, 24 * _HR),
                      "routes": ("small", "medium", "large")},
    "capacity":      {"nodes": (1, 16),      "walltime": (5 * _MIN, 7 * _DAY),
                      "note": "max 512 nodes across all jobs; max 5 jobs queued or running, 2 running per user"},
    "visualization": {"nodes": (1, 32),      "walltime": (5 * _MIN, 8 * _HR),
                      "note": "by request only; non-exclusive nodes"},
    # sub-queues of prod (also accepted directly with --queue)
    "small":  {"nodes": (256, 1024),   "walltime": (5 * _MIN, 12 * _HR)},
    "medium": {"nodes": (1025, 1999),  "walltime": (5 * _MIN, 18 * _HR)},
    "large":  {"nodes": (2000, 10624), "walltime": (5 * _MIN, 24 * _HR)},
    "backfill-small":  {"nodes": (256, 1024),   "walltime": (5 * _MIN, 12 * _HR),
                        "note": "low priority, negative project balance"},
    "backfill-medium": {"nodes": (1025, 1999),  "walltime": (5 * _MIN, 18 * _HR),
                        "note": "low priority, negative project balance"},
    "backfill-large":  {"nodes": (2000, 10624), "walltime": (5 * _MIN, 24 * _HR),
                        "note": "low priority, negative project balance; max node count may be lower in practice"},
}
# Queues offered as alternatives when a request does not fit (no by-request / low-priority ones).
_SUGGEST_QUEUES = ("debug", "debug-scaling", "prod", "capacity")


def auto_queue(nodes: int) -> str:
    if nodes <= 2:
        return "debug"
    if nodes <= 256:
        return "debug-scaling"
    return "prod"


def parse_walltime(value) -> int:
    """PBS walltime ([[HH:]MM:]SS, or plain seconds) -> seconds. Raises ValueError if malformed."""
    parts = str(value).strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        raise ValueError(f"walltime {value!r} is not [[HH:]MM:]SS")
    sec = 0
    for p in parts:
        sec = sec * 60 + int(p)
    return sec


def fmt_walltime(seconds: int) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}"


def _limits_for(queue: str, nodes: int):
    """(nodes range, walltime range, routed-to sub-queue or None) for queue at this node count.

    A routing queue (prod) accepts its own node range, but its walltime cap is the sub-queue's."""
    spec = QUEUE_LIMITS[queue]
    walltime, routed = spec["walltime"], None
    for sub in spec.get("routes", ()):
        lo, hi = QUEUE_LIMITS[sub]["nodes"]
        if lo <= nodes <= hi:
            walltime, routed = QUEUE_LIMITS[sub]["walltime"], sub
    return spec["nodes"], walltime, routed


def _fit_problems(queue: str, nodes: int, seconds: int) -> list:
    (n_lo, n_hi), (w_lo, w_hi), routed = _limits_for(queue, nodes)
    out = []
    if not n_lo <= nodes <= n_hi:
        out.append(f"{nodes} node(s) is outside the queue's {n_lo}-{n_hi} nodes")
    if seconds < w_lo:
        out.append(f"walltime {fmt_walltime(seconds)} is below the {fmt_walltime(w_lo)} minimum")
    elif seconds > w_hi:
        via = f" for {nodes} nodes (prod routes to '{routed}')" if routed else ""
        out.append(f"walltime {fmt_walltime(seconds)} is above the {fmt_walltime(w_hi)} maximum{via}")
    return out


def queue_violations(queue: str, nodes: int, walltime) -> list:
    """Ways a request (nodes, PBS walltime) breaks the queue's definition; [] if it fits.

    Queues not in QUEUE_LIMITS are not checked. Each message names the queue; when something is
    violated the last message lists the standard queues that would accept the request."""
    if queue not in QUEUE_LIMITS:
        return []
    try:
        seconds = parse_walltime(walltime)
    except ValueError as e:
        return [f"queue '{queue}': {e}"]
    problems = _fit_problems(queue, nodes, seconds)
    if not problems:
        return []
    (n_lo, n_hi), (w_lo, w_hi), _ = _limits_for(queue, nodes)
    msgs = [f"queue '{queue}' (nodes {n_lo}-{n_hi}, walltime {fmt_walltime(w_lo)}-{fmt_walltime(w_hi)}): {p}"
            for p in problems]
    alts = [q for q in _SUGGEST_QUEUES if q != queue and not _fit_problems(q, nodes, seconds)]
    if alts:
        msgs.append(f"queues that accept {nodes} node(s) for {fmt_walltime(seconds)}: " + ", ".join(alts))
    else:
        msgs.append(f"no standard Aurora queue accepts {nodes} node(s) for {fmt_walltime(seconds)}; "
                    "reduce the node count or the walltime")
    return msgs


def validate_queue_requests(requests, walltime):
    """Exit with every violation found. requests: [(queue, nodes, label), ...] (label for messages)."""
    errors, unknown, seen = [], set(), set()
    for queue, nodes, label in requests:
        if (queue, nodes) in seen:
            continue
        seen.add((queue, nodes))
        if queue not in QUEUE_LIMITS:
            unknown.add(queue)
            continue
        for msg in queue_violations(queue, nodes, walltime):
            errors.append(f"  {label}: {msg}")
    if unknown:
        print(f"note: queue(s) {', '.join(sorted(unknown))} are not in QUEUE_LIMITS; nodes/walltime not checked",
              file=sys.stderr)
    if errors:
        raise SystemExit("queue limits violated (https://docs.alcf.anl.gov/aurora/running-jobs-aurora/#queues; "
                         "pass --no-queue-check to skip):\n" + "\n".join(errors))


def queue_notes(queues, n_jobs: int) -> list:
    """Reminders about per-user job limits for a sweep of n_jobs submitted to these queues."""
    notes = []
    for q in dict.fromkeys(queues):
        spec = QUEUE_LIMITS.get(q, {})
        if spec.get("one_job") and n_jobs > 1:
            notes.append(f"queue '{q}' allows 1 job running/accruing/queued per user: submit one at a time "
                         "(the loop below waits for each job)")
        if q == "capacity" and n_jobs > 5:
            notes.append("queue 'capacity' allows 5 jobs queued or running (2 running) per user: "
                         "submit one at a time (the loop below waits for each job)")
    return notes


def name_tail(stages_sorted, save_checkpoint, restart) -> str:
    """Suffix shared by every generated script of one invocation."""
    return ("_" + "_".join(stages_sorted)
            + ("_ckpt" if save_checkpoint else "")
            + ("_restart" if restart else ""))


def script_name(case, size, lattice, nodes, tail) -> str:
    return f"{case}_{size}_{lattice}_{nodes}nodes{tail}.sh"


def submit_hint(records, tail, outdir_rel="batch/generated") -> str:
    """Shell snippet that submits every generated script one after another.

    records: [(case, size, lattice, nodes), ...] in submission order. Each job is
    submitted with `qsub -W block=true`, which does not return until that job
    finishes, so the loop runs the sweep sequentially. When the records form a
    full cartesian product over (case, size, lattice, nodes) the script list is
    written with bash brace expansion (e.g. ..._{1,2,4,8}nodes_performance.sh);
    otherwise (e.g. weak scaling, where size and nodes grow together) the files
    are listed explicitly.
    """
    records = list(dict.fromkeys(records))
    paths = [f"{outdir_rel}/{script_name(*r, tail)}" for r in records]
    if len(records) == 1:
        return f"qsub {paths[0]}"

    uniq = [list(dict.fromkeys(col)) for col in zip(*records)]
    full_product = (math.prod(len(u) for u in uniq) == len(records)
                    and set(records) == set(itertools.product(*uniq)))
    if full_product:
        case, size, lattice, nodes = (
            "{" + ",".join(map(str, u)) + "}" if len(u) > 1 else str(u[0]) for u in uniq)
        file_list = f"{outdir_rel}/{script_name(case, size, lattice, nodes, tail)}"
    else:
        file_list = " \\\n    ".join(paths)
    return (f"for f in {file_list}; do\n"
            f'  echo "[$(date)] submitting $f"\n'
            f'  qsub -W block=true "$f"\n'
            f'  echo "[$(date)] finished $f"\n'
            f"done\n"
            f'echo "sweep done"')


def main():
    args = parse_args()

    seen = set()
    stages = []
    for s in args.stages:
        if s not in seen:
            seen.add(s)
            stages.append(s)
    if not stages:
        raise SystemExit("--stages requires at least one of: " + ", ".join(ALL_STAGES))
    order = {s: i for i, s in enumerate(ALL_STAGES)}
    stages_sorted = sorted(stages, key=lambda s: order[s])

    if args.sizes is not None:
        sizes = args.sizes
    elif args.size is not None:
        sizes = [args.size]
    else:
        sizes = [None]

    cases = args.cases
    nodes_list = args.nodes

    restart = ""
    if args.restart:
        restart = os.path.abspath(os.path.expanduser(args.restart))
        if "performance" not in stages_sorted:
            print("warning: --restart only applies to the performance stage, which is not selected; ignoring it",
                  file=sys.stderr)
            restart = ""
        elif len(set(sizes)) > 1:
            print(f"warning: --restart with several sizes {sizes}: a checkpoint has one fixed domain size, so "
                  "every run whose size differs from the checkpoint will abort at startup", file=sys.stderr)

    validate_max_step = args.validate_max_step
    validate_overrides = parse_validate_overrides(args.validate_override)
    if (validate_max_step is not None or validate_overrides) and "validating" not in stages_sorted:
        print("warning: --validate-max-step/--validate-override only apply to the validating stage, "
              "which is not selected; ignoring them", file=sys.stderr)
        validate_max_step = None
        validate_overrides = []

    if args.product:
        combos = list(itertools.product(cases, nodes_list, sizes))
    else:
        max_len = max(len(cases), len(nodes_list), len(sizes))
        def broadcast(lst):
            if len(lst) == 1:
                return lst * max_len
            if len(lst) != max_len:
                raise SystemExit(f"--no-product requires equal lengths or singletons, got cases={cases} nodes={nodes_list} sizes={sizes}")
            return lst
        combos = list(zip(broadcast(cases), broadcast(nodes_list), broadcast(sizes)))

    is_sunspot = args.sunspot
    if not is_sunspot and not args.no_queue_check:
        # check every request before writing anything, so a bad sweep leaves no partial output
        validate_queue_requests(
            [(args.queue or auto_queue(nodes), nodes, f"{case} size={size} nodes={nodes}")
             for case, nodes, size in combos],
            args.walltime)

    args.outdir.mkdir(parents=True, exist_ok=True)
    written = []
    records = []
    queues_used = []

    default_project = "catalyst" if is_sunspot else "muphfasa"
    effective_project = args.project or default_project
    default_filesystems = "home:tegu" if is_sunspot else "flare"

    for case, nodes, size in combos:
        if is_sunspot:
            queue = args.queue or "workq"
        else:
            queue = args.queue or auto_queue(nodes)
        dim = CASE_DIM[case]
        lattice = args.lattice or CASE_LATTICE[case]
        if size is None:
            size = 64
        ncells = f"{size} {size}" if dim == 2 else f"{size} {size} {size}"
        validate_dir = resolve_validate_dir(case)

        # Per-dim timing defaults (overridable via --warmup/--steps)
        warmup = args.warmup if args.warmup is not None else DEFAULT_WARMUP[dim]
        steps  = args.steps  if args.steps  is not None else DEFAULT_STEPS[dim]
        save_checkpoint = 1 if args.save_checkpoint else 0

        if args.flare_root:
            flare_root = args.flare_root
        elif is_sunspot:
            flare_root = "/lus/flare/projects/catalyst/world_shared/$USER/muphfasa-benchmarking-runs"
        else:
            flare_root = f"/flare/{effective_project}/$USER/muphfasa-benchmarking-runs"

        stages_str = " ".join(stages_sorted)
        tail = name_tail(stages_sorted, save_checkpoint, restart)
        fname = script_name(case, size, lattice, nodes, tail)
        job_name = fname[:-len(".sh")]
        out_path = args.outdir / fname
        out_rel = os.path.relpath(out_path, REPO_ROOT)

        blocks = []

        # Shared launch helpers (apply_override + PPN -> CPU_BIND/GPU_WRAPPER), emitted
        # once per script before the stage blocks that launch anything
        if "validating" in stages_sorted or "performance" in stages_sorted:
            blocks.append(LAUNCH_COMMON)

        if "compiling" in stages_sorted:
            if validate_dir and (REPO_ROOT / validate_dir).is_dir():
                vcomp = VALIDATE_COMPILE_SNIPPET.format(validate_dir=validate_dir)
            else:
                vcomp = ""
            blocks.append(COMPILING_BLOCK.format(validate_compile=vcomp))

        if "validating" in stages_sorted:
            if validate_dir:
                with_settings = validate_max_step is not None or bool(validate_overrides)
                vrun = VALIDATE_RUN_KNOWN.format(
                    validate_dir=validate_dir,
                    validate_settings="\n".join(validate_settings_lines(validate_max_step, validate_overrides)),
                    validate_log_header="\n".join(
                        validate_log_header_lines(with_settings, validate_max_step, validate_overrides)),
                )
            else:
                vrun = VALIDATE_RUN_NONE
            blocks.append(VALIDATING_BLOCK.format(validate_run=vrun))

        if "performance" in stages_sorted:
            blocks.append(PERFORMANCE_BLOCK)

        header = HEADER_TMPL.format(
            nodes=nodes, walltime=args.walltime, queue=queue, project=effective_project,
            filesystems=default_filesystems,
            job_name=job_name, case=case, size=size, lattice=lattice, ppn=args.ppn,
            dim=dim, ncells=ncells, stages_str=stages_str, out_rel=out_rel,
            warmup=warmup, steps=steps, save_checkpoint=save_checkpoint, restart=restart,
            build_use_mpi=BUILD_USE_MPI, build_use_sycl=BUILD_USE_SYCL, build_comp=BUILD_COMP,
            flare_root=flare_root,
        )
        content = header + "".join(blocks)
        if not content.endswith("\n"):
            content += "\n"

        records.append((case, size, lattice, nodes))
        queues_used.append(queue)
        if args.dry_run:
            print(f"[dry-run] would write {out_rel} stages={stages_str}")
            continue
        out_path.write_text(content)
        out_path.chmod(0o755)
        written.append(out_rel)
        print(f"Wrote {out_rel}  (case={case} size={size} nodes={nodes} lattice={lattice} stages={stages_str} warmup={warmup} steps={steps} save_checkpoint={save_checkpoint} restart={restart or 'none'})")

    if records and not args.no_submit_hint:
        outdir_rel = os.path.relpath(args.outdir, REPO_ROOT)
        print()
        for note in queue_notes(queues_used, len(records)):
            print(f"note: {note}")
        print("Submit with (one at a time; each qsub blocks until its job finishes):" if len(records) > 1
              else "Submit with:")
        print(submit_hint(records, tail, outdir_rel))

if __name__ == "__main__":
    main()
