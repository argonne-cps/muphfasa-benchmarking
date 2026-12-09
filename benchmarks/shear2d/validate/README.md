# Shear2d validation — 2-D shear wave, exact decay, init.strategy=relax test

Doubly-periodic 2-D shear wave, D2Q9. In lattice units (dx=dt=1, cell centers x=i+0.5, y=j+0.5), one wavelength per domain, k=2*pi/N with N=ncells[0]:

  * IC:   `u_x=0, u_y=u0*sin(k*x), rho=1`
  * exact: `u_y(x,t)=u0*sin(k*x)*exp(-nu*k^2*t), u_x=0, rho=1, nu=(tau-0.5)/3`

Because `(u·∇)u = 0` for this mode, rho=1 is already the exact pressure field, so there is no density/acoustic mismatch. The signal that discriminates `init.strategy=relax` from `equilibrium` is the nonequilibrium stress: the exact solution needs `Pi_neq = -2*rho*nu*S` with `S_xy=0.5*du_y/dx`, while a pure `feq` start has `Pi_neq=0` and must build it up over the first ~tau steps (a visible early-time velocity error/transient). `relax` (fixed velocity, density/neq settle) should pre-set this and reduce the early velocity error. This mirrors `external/muphfasa/tests/regression/init_relax_tgv/` but with an exact all-time solution.

## What is checked

`main.cpp` runs both strategies in one process (`init.strategy = equilibrium`, then `init.strategy = relax` via a `ParmParse` override before constructing `InputParser`/`makeSimulation`/`initialize`, as in `init_relax_tgv`). Each run advances `test.nsteps` steps and, every `test.sample_int` steps, compares the solver's `rho`/`vel` against the analytic solution in lattice units (`shear::calcAnalytic` at `sim->time()`). The comparison uses `sim->updateMacroscopic(step, /*phys=*/false)` so the fields are in lattice units (the default is `phys=true`).

For each sample it computes `err_rho_max = max|rho - rho_exact|`, `err_u_max = max|u - u_exact|` (over all components), `l2_rho`/`l2_u` norms, and the velocity amplitude `amp = max|u_y|` vs `amp_exact = u0*exp(-nu*k^2*t)`. Results are written to `shear_diagnostics.csv` and printed per sample. After both runs it reports:

- t=0 rho error (equilibrium, relax, ratio)
- peak rho error and ratio
- peak u error and ratio
- early-window peak u error (first 100 steps) and ratio
- `RESULT u_peak_ratio=... rho_peak_ratio=... mass_eq=... mass_relax=...`

Exit code is nonzero on failure. Gates (with `test.*` params read in `main`, like `init_relax_tgv`):

- `time() == 0` and `startStep() == 0` after `initialize()` for both
- mass conserved: `|sum rho - N^2|/N^2 < test.mass_tol` (default 1e-12) for both
- relax t=0 velocity pinned: `max|u - u_exact| < test.u0_tol` (default 1e-12)
- relax / equilibrium peak `max|u - u_exact|` over window `< test.u_peak_ratio` (default 0.8)

`test.rho_peak_ratio` (default 1.0) is informational only — rho is exact for this mode, so the ratio should be ~1/small for both and is not gated.

## Build and run

```sh
make                               # builds test_shear2d.gnu.ex (DIM=2)
./test_shear2d.gnu.ex inputs
# or quick local smoke:
./test_shear2d.gnu.ex inputs.small
```

Each sampled step prints `t  err_rho_max  err_u_max  l2_rho  l2_u  amp  amp_exact`; at the end the summary and `RESULT ...` plus PASS/FAIL are printed. `shear_diagnostics.csv` is written in the run directory.

### CSV columns

`shear_diagnostics.csv` header: `strategy,step,t_lat,err_rho_max,err_u_max,l2_rho,l2_u,amp,amp_exact` — one row per sampled step per strategy (equilibrium then relax).

## Expected result

- Relax peak u error < equilibrium peak u error; `u_peak_ratio` < 0.8 (early-window ratio is even smaller, reflecting the nonequilibrium stress transient).
- Rho errors are small for both (no acoustic mismatch); `rho_peak_ratio` ~1.

## Aurora usage

The driver runs both strategies in one process so one job gives the A/B comparison. In Aurora batch scripts use the validating stage:

```sh
python3 batch/generate.py --case shear2d --nodes 1 --size 64 --stages validating
# or via the scaling wrapper:
python3 run_scaling.py --case shear2d --sizes 64 --nodes 1 --stages validating --dry-run
qsub batch/generated/shear2d_64_D2Q9_1nodes_validating.sh
```

The validating stage builds `benchmarks/shear2d/validate` (DIM=2) and launches `test_shear2d.gnu.ex` multi-node under the same `mpiexec -n $((NNODES*PPN)) --ppn $PPN` + GPU binding as the performance stage; its inputs can be rewritten like the perf stage via `--validate-max-step` / `--validate-override` if desired. See `batch/generate.py` and `benchmarks/README.md` for the shared launch details.

For local multi-node validation with a larger grid or different Re, e.g.:

```sh
python3 batch/generate.py --case shear2d --nodes 2 --size 128 --stages validating --validate-override units.Re=20 --validate-max-step 600 --dry-run
```
