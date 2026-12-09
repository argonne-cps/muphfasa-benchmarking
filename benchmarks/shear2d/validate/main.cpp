// main.cpp — Regression test: iterative (fixed-velocity) initialization on a
// 2-D shear wave.
//
// Doubly-periodic 2-D shear wave, D2Q9. In lattice units (dx=dt=1, cell
// centers x=i+0.5, y=j+0.5), one wavelength per domain, k=2*pi/N with N=ncells[0]:
//   IC:   u_x=0, u_y=u0*sin(k*x), rho=1
//   exact NS solution for all t: u_y(x,t)=u0*sin(k*x)*exp(-nu*k^2*t), u_x=0, rho=1,
//   nu=(tau-0.5)/3.
// Because (u.grad)u=0 for this mode, rho=1 is already the exact pressure field,
// so there is no density/acoustic mismatch. The signal that discriminates
// init.strategy=relax from equilibrium is the nonequilibrium stress: the exact
// solution needs Pi_neq=-2*rho*nu*S with S_xy=0.5*du_y/dx, while a pure feq start
// has Pi_neq=0 and must build it up over the first ~tau steps (a visible early-time
// velocity error/transient). relax (fixed velocity, density/neq settle) should
// pre-set this and reduce the early velocity error. This mirrors
// external/muphfasa/tests/regression/init_relax_tgv/ but with an exact all-time solution.
//
// The same program runs both strategies back to back (ParmParse override of
// init.strategy), advances test.nsteps steps each and compares velocity and
// density against the exact solution every test.sample_int steps, in lattice
// units. It checks (exit code != 0 on failure):
//   - after initialize(): time() == 0, startStep() == 0, mass conserved
//   - the relaxed start's velocity error at t=0 is < test.u0_tol
//   - the relaxed start's velocity error is smaller than the equilibrium
//     start's over the window (test.u_peak_ratio, a ratio of peaks)
// Prints a machine-readable RESULT line and writes shear_diagnostics.csv.

#include "IO/InputParser.H"
#include "Simulation/ISimulation.H"
#include "Simulation/SimulationFactory.H"
#include "ShearWaveAnalytic.H"

#include <AMReX.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using namespace muphfasa;

namespace {

using Real = amrex::Real;

struct Sample {
    int  step = 0;
    Real t_lat = 0;
    Real err_rho_max = 0;
    Real err_u_max = 0;
    Real l2_rho = 0;
    Real l2_u = 0;
    Real amp = 0;
    Real amp_exact = 0;
};

struct RunResult {
    std::vector<Sample> samples;
    Real mass_rel_err = 0;      // |sum rho - N^2| / N^2 right after initialize()
    bool time_zero = false;     // time() == 0 && startStep() == 0 right after initialize()
    Real peak_rho = 0, peak_u = 0, peak_u_early = 0;
};

Real maxAbsDiff(const amrex::MultiFab& a, const amrex::MultiFab& b)
{
    amrex::MultiFab d(a.boxArray(), a.DistributionMap(), a.nComp(), 0);
    amrex::MultiFab::Copy(d, a, 0, 0, a.nComp(), 0);
    amrex::MultiFab::Subtract(d, b, 0, 0, a.nComp(), 0);
    Real m = 0;
    for (int c = 0; c < d.nComp(); ++c) { m = std::max(m, d.norminf(c, 0)); }
    return m;
}

Real l2Diff(const amrex::MultiFab& a, const amrex::MultiFab& b)
{
    amrex::MultiFab d(a.boxArray(), a.DistributionMap(), a.nComp(), 0);
    amrex::MultiFab::Copy(d, a, 0, 0, a.nComp(), 0);
    amrex::MultiFab::Subtract(d, b, 0, 0, a.nComp(), 0);
    amrex::Real l2 = d.norm2(0, 2);

    return l2;
}

RunResult runStrategy(const std::string& strategy, int nsteps, int sample_int, std::ofstream& csv)
{
    {
        amrex::ParmParse pp("init");
        pp.add("strategy", strategy);
    }
    InputParser params;
    std::unique_ptr<ISimulation> sim = makeSimulation(params);
    amrex::Print() << "\n=== init.strategy = " << strategy << " ===\n";
    sim->initialize();

    const auto ncells = params.ncells();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ncells[0] == ncells[1],
        "test_shear: domain must be square (one wavelength per side)");
    const int N = ncells[0];
    const Real k = shear::waveNumber(N);
    const Real u0 = sim->units().toLatticeVelocity(params.refVelocity());
    const Real nu = (sim->units().relaxationTime() - Real(0.5)) * shear::kCs2;

    RunResult res;
    res.time_zero = (sim->time() == Real(0)) && (sim->startStep() == 0);
    {
        const Real mass = sim->rho().sum(0);
        const Real n2 = Real(N) * Real(N);
        res.mass_rel_err = std::abs(mass - n2) / n2;
    }

    amrex::MultiFab a_rho(sim->rho().boxArray(), sim->rho().DistributionMap(), 1, 0);
    amrex::MultiFab a_vel(sim->vel().boxArray(), sim->vel().DistributionMap(), AMREX_SPACEDIM, 0);

    // Early window for reporting: first 100 steps (or nsteps if smaller).
    const int early_limit = std::min(nsteps, 100);

    auto measure = [&](int step) {
        sim->updateMacroscopic(step, /*phys=*/false);
        shear::calcAnalytic(a_rho, a_vel, k, u0, nu, sim->time());
        Sample s;
        s.step = step;
        s.t_lat = sim->time();
        s.err_rho_max = maxAbsDiff(sim->rho(), a_rho);
        s.err_u_max = maxAbsDiff(sim->vel(), a_vel);
        s.l2_rho = l2Diff(sim->rho(), a_rho);
        s.l2_u = l2Diff(sim->vel(), a_vel);
        // amp = max |u_y| (component 1)
        if (sim->vel().nComp() > 1) {
            s.amp = sim->vel().norm0(1, 0, false);
        } else {
            s.amp = Real(0);
        }
        s.amp_exact = u0 * std::exp(-nu * k * k * sim->time());
        res.samples.push_back(s);
        res.peak_rho = std::max(res.peak_rho, s.err_rho_max);
        res.peak_u = std::max(res.peak_u, s.err_u_max);
        if (step <= early_limit) {
            res.peak_u_early = std::max(res.peak_u_early, s.err_u_max);
        }
        amrex::Print() << "  [" << strategy << "] step=" << step << " t=" << sim->time()
                       << " err_rho_max=" << s.err_rho_max
                       << " err_u_max=" << s.err_u_max
                       << " l2_rho=" << s.l2_rho << " l2_u=" << s.l2_u
                       << " amp=" << s.amp << " amp_exact=" << s.amp_exact << "\n";
        csv << strategy << "," << s.step << "," << s.t_lat << ","
            << s.err_rho_max << "," << s.err_u_max << ","
            << s.l2_rho << "," << s.l2_u << ","
            << s.amp << "," << s.amp_exact << "\n";
        csv.flush();
    };

    measure(0);
    for (int step = 1; step <= nsteps; ++step) {
        sim->advance();
        if (step % sample_int == 0) { measure(step); }
    }
    return res;
}

bool report(const char* name, bool ok, const std::string& detail)
{
    amrex::Print() << (ok ? "PASS  " : "FAIL  ") << name << ": " << detail << "\n";
    return ok;
}

std::string fmt(const char* f, double a = 0, double b = 0, double c = 0)
{
    char buf[400];
    std::snprintf(buf, sizeof(buf), f, a, b, c);
    return buf;
}

} // namespace

int main(int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    int status = 0;
    {
        int nsteps = 600, sample_int = 10;
        Real u_peak_ratio = Real(0.8), rho_peak_ratio = Real(1.0);
        Real mass_tol = Real(1e-12), u0_tol = Real(1e-12);
        {
            amrex::ParmParse pp("test");
            pp.query("nsteps", nsteps);
            pp.query("sample_int", sample_int);
            pp.query("rho_peak_ratio", rho_peak_ratio);
            pp.query("u_peak_ratio", u_peak_ratio);
            pp.query("mass_tol", mass_tol);
            pp.query("u0_tol", u0_tol);
        }

        std::ofstream csv("shear_diagnostics.csv", std::ios::out);
        csv << "strategy,step,t_lat,err_rho_max,err_u_max,l2_rho,l2_u,amp,amp_exact\n";

        const RunResult eq = runStrategy("equilibrium", nsteps, sample_int, csv);
        const RunResult rx = runStrategy("relax", nsteps, sample_int, csv);

        csv.close();

        const Real rho0_eq = eq.samples.front().err_rho_max;
        const Real rho0_rx = rx.samples.front().err_rho_max;
        const Real rho0_r = (rho0_eq == Real(0) ? (rho0_rx == Real(0) ? Real(1) : Real(1e30)) : rho0_rx / rho0_eq);
        const Real rho_pk_r = (eq.peak_rho == Real(0) ? (rx.peak_rho == Real(0) ? Real(1) : Real(1e30)) : rx.peak_rho / eq.peak_rho);
        const Real u_pk_r = (eq.peak_u == Real(0) ? (rx.peak_u == Real(0) ? Real(1) : Real(1e30)) : rx.peak_u / eq.peak_u);
        const Real u_early_r = (eq.peak_u_early == Real(0) ? (rx.peak_u_early == Real(0) ? Real(1) : Real(1e30)) : rx.peak_u_early / eq.peak_u_early);

        amrex::Print() << "\n--- shear wave validation (init relax A/B) ---\n"
                       << "t=0 rho error:   equilibrium " << rho0_eq
                       << "  relax " << rho0_rx << "  ratio " << rho0_r << "\n"
                       << "peak rho error:  equilibrium " << eq.peak_rho << "  relax " << rx.peak_rho
                       << "  ratio " << rho_pk_r << "\n"
                       << "peak u error:    equilibrium " << eq.peak_u << "  relax " << rx.peak_u
                       << "  ratio " << u_pk_r << "\n"
                       << "early-window peak u error (step <= " << std::min(nsteps,100) << "):  equilibrium " << eq.peak_u_early
                       << "  relax " << rx.peak_u_early << "  ratio " << u_early_r << "\n"
                       << "RESULT u_peak_ratio=" << u_pk_r << " rho_peak_ratio=" << rho_pk_r
                       << " mass_eq=" << eq.mass_rel_err << " mass_relax=" << rx.mass_rel_err << "\n";

        bool ok = true;
        ok &= report("time/start step untouched", eq.time_zero && rx.time_zero,
                     "time() == 0 and startStep() == 0 after initialize() for both strategies");
        ok &= report("mass conserved", eq.mass_rel_err < mass_tol && rx.mass_rel_err < mass_tol,
                     fmt("relative mass error eq %.2e relax %.2e (tol %.1e)", eq.mass_rel_err, rx.mass_rel_err, mass_tol));
        ok &= report("initial velocity pinned", rx.samples.front().err_u_max < u0_tol,
                     fmt("relax max|u - u_exact| at t=0 = %.3e (tol %.1e)", rx.samples.front().err_u_max, u0_tol));
        ok &= report("velocity over the window", u_pk_r < u_peak_ratio,
                     fmt("relax/equilibrium peak max|u-u_exact| = %.3e (limit %.2e)", u_pk_r, u_peak_ratio));
        // Informational rho ratio (not gating): rho is exact for this mode.
        amrex::Print() << (rho_pk_r < rho_peak_ratio ? "PASS  " : "INFO  ")
                       << "density over the window: relax/equilibrium peak max|rho-rho_exact| = "
                       << rho_pk_r << " (limit " << rho_peak_ratio << " informational)\n";
        amrex::Print() << (ok ? "shear2d PASSED\n" : "shear2d FAILED\n");
        status = ok ? 0 : 1;
    }
    amrex::Finalize();
    return status;
}
