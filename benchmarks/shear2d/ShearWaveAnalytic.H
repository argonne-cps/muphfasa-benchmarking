// ShearWaveAnalytic.H — Shared analytic solution for the 2-D shear wave.
//
// Doubly-periodic domain, one wavelength per side (k=2*pi/N, N cells per
// side). Exact solution of the 2-D incompressible Navier-Stokes equations
// in lattice units (dx=dt=1), with cell centers at x=i+0.5, y=j+0.5:
//
//   u_x(x,y,t) = 0
//   u_y(x,y,t) = u0 * sin(k*x) * exp(-nu*k^2*t)
//   rho(x,y,t) = 1
//
// with nu = (tau-0.5)/3, cs2 = 1/3.
// Used by both InitData.cpp (t=0 initial condition) and validate/main.cpp
// (comparison against the solver's output at any later time).

#ifndef MUPHFASA_SHEARWAVE_ANALYTIC_H
#define MUPHFASA_SHEARWAVE_ANALYTIC_H

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <cmath>

namespace muphfasa { namespace shear {

constexpr amrex::Real kPi  = amrex::Real(3.14159265358979323846);
constexpr amrex::Real kCs2 = amrex::Real(1.0) / amrex::Real(3.0);

// One wavelength per N-cell domain.
inline amrex::Real waveNumber(int N) noexcept
{
    return amrex::Real(2.0) * kPi / amrex::Real(N);
}

inline void initUV(amrex::Real x, amrex::Real k, amrex::Real u0,
                   amrex::Real& ux, amrex::Real& uy) noexcept
{
    ux = amrex::Real(0.0);
    uy = u0 * std::sin(k * x);
}

template <typename... Args>
inline amrex::Real initRho(Args&&...) noexcept
{
    return amrex::Real(1.0);
}

inline amrex::Real exactUy(amrex::Real x, amrex::Real k, amrex::Real u0,
                           amrex::Real nu, amrex::Real t) noexcept
{
    return u0 * std::sin(k * x) * std::exp(-nu * k * k * t);
}

// Fills analytic_rho/analytic_vel with the shear-wave solution at lattice time t.
inline void calcAnalytic(amrex::MultiFab& analytic_rho, amrex::MultiFab& analytic_vel,
                         amrex::Real k, amrex::Real u0, amrex::Real nu, amrex::Real t)
{
    for (amrex::MFIter mfi(analytic_rho); mfi.isValid(); ++mfi) {
        const amrex::Box& bx = mfi.validbox();
        amrex::Array4<amrex::Real> const& r = analytic_rho.array(mfi);
        amrex::Array4<amrex::Real> const& u = analytic_vel.array(mfi);

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int kc) {
            const amrex::Real x = amrex::Real(i) + amrex::Real(0.5);

            r(i, j, kc, 0) = amrex::Real(1.0);
            u(i, j, kc, 0) = amrex::Real(0.0);
            u(i, j, kc, 1) = shear::exactUy(x, k, u0, nu, t);
        });
    }
}

}} // namespace muphfasa::shear

#endif // MUPHFASA_SHEARWAVE_ANALYTIC_H
