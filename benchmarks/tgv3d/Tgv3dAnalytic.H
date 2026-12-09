// Tgv3dAnalytic.H — classic 3-D Taylor-Green vortex initial condition, plus
//
// Triply-periodic domain, one vortex wavelength per domain (k=2*pi/N, N
// cells per side). The t=0 field below is the classic 3-D TGV IC (Taylor &
// Green 1937; Brachet et al. 1983), w=0:
//
//   u(x,y,z,0) =  U0 * sin(k*x) * cos(k*y) * cos(k*z)
//   v(x,y,z,0) = -U0 * cos(k*x) * sin(k*y) * cos(k*z)
//   w(x,y,z,0) =  0
//
// IMPORTANT: unlike the 2-D TGV (benchmarks/tgv2d/TgvAnalytic.H) and the
// Beltrami flow (benchmarks/beltrami3d/BeltramiAnalytic.H), this IC is NOT
// an exact solution of 3-D Navier-Stokes for t>0. Both of those cases have
// vorticity parallel/perpendicular in a way that makes the nonlinear
// advection term (u.grad)u a pure gradient (absorbed into pressure), so a
// single Fourier mode with simple exponential viscous decay solves NS
// exactly for all t. The classic 3-D TGV has no such property: vortex
// stretching is nonzero (curl(u) is not aligned with u, and is not
// perpendicular to the domain like the 2-D case), so energy cascades into
// other modes -- this is precisely *why* 3-D TGV is the canonical DNS test
// case for transition to turbulence (Brachet et al. 1983), and no closed
// form exists for t>0.
//
// initUVW() below is only the leading-order/linearized (Stokes) viscous
// decay of the t=0 mode, exp(-2*nu*k^2*t) applied to the unchanged spatial
// pattern -- it ignores the nonlinear mode coupling entirely, and is only
// ever evaluated at t=0 (by ../InitData.cpp), where it's exact.
// It is NOT used for t>0 validation: validate/main.cpp instead checks
// the global kinetic-energy balance KE(0)-KE(T) = nu*integral(|curl(u)|^2)dt,
// an identity that holds exactly for incompressible Navier-Stokes at any
// Re/amplitude/duration despite the vortex stretching described above (see
// validate/README.md and the comment in validate/main.cpp).
//
// rho carries the t=0 pressure-consistent (second-order in U0) correction,
// analogous to the 2-D TGV's exactRho:
//
//   rho(x,y,z,0) = 1 + (U0^2/(16*cs^2)) *
//                      (cos(2*k*x) + cos(2*k*y)) * (cos(2*k*z) + 2)
//
// This is the zero-mean pressure that satisfies the pressure Poisson equation
// for the initial velocity field, laplacian(p) = -div((u.grad)u).  Starting
// with uniform rho instead leaves an unbalanced pressure gradient and launches
// an acoustic startup transient.  Like initUVW(), this is only the t=0 field;
// it is not an exact t>0 solution of the 3-D equations.
//
// Used by InitData.cpp (t=0)
// Lattice units dx=dt=1, cell centers at x=i+0.5 etc.

#ifndef MUPHFASA_TGV3D_ANALYTIC_H
#define MUPHFASA_TGV3D_ANALYTIC_H

#include <AMReX_REAL.H>
#include <cmath>

namespace muphfasa { namespace tgv3d {

constexpr amrex::Real kPi  = amrex::Real(3.14159265358979323846);
constexpr amrex::Real kCs2 = amrex::Real(1.0) / amrex::Real(3.0);

inline amrex::Real waveNumber(int N) noexcept {
    return amrex::Real(2.0) * kPi / amrex::Real(N);
}

inline void initUVW(amrex::Real x, amrex::Real y, amrex::Real z,
                     amrex::Real k, amrex::Real u0, amrex::Real& u, 
                     amrex::Real& v, amrex::Real& w) noexcept {
    u =  u0 * std::sin(k*x) * std::cos(k*y) * std::cos(k*z);
    v = -u0 * std::cos(k*x) * std::sin(k*y) * std::cos(k*z);
    w = amrex::Real(0.0);
}

inline amrex::Real initRho(amrex::Real x, amrex::Real y, amrex::Real z,
                           amrex::Real k, amrex::Real u0, amrex::Real nu, amrex::Real t) noexcept {
    amrex::ignore_unused(nu,t);
    const amrex::Real k2x = amrex::Real(2.0) * k * x;
    const amrex::Real k2y = amrex::Real(2.0) * k * y;
    const amrex::Real k2z = amrex::Real(2.0) * k * z;
    return amrex::Real(1.0) +
           (u0 * u0 / (amrex::Real(16.0) * kCs2)) *
           (std::cos(k2x) + std::cos(k2y)) * (std::cos(k2z) + amrex::Real(2.0));
}

}} // namespace muphfasa::tgv3d

#endif
