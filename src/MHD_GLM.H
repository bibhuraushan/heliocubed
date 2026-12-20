#pragma once

#include "Proto.H"

// Dedner et al. (2002) mixed GLM divergence cleaning.
//
//   dB/dt   + div(vB - Bv) + grad(psi) = 0
//   dpsi/dt + c_h^2 div(B)             = -(c_h^2/c_p^2) psi
//
// psi is carried as a separate cell-averaged scalar so that the eight
// component MHD state, its conversions and Proto are unchanged. The level
// integrator owns psi and binds the stage data here for StageLevel, which
// passes one patch at a time to the operator. The hyperbolic part is advanced
// with the MHD stages; the damping term is applied exactly after each step.
namespace HelioCubed
{
struct GLMStage
{
    double ch = 0;  // cleaning speed for the current step, cm/s
    // Stage <psi> with angular and radial ghost cells filled.
    Proto::MBLevelBoxData<double,1,Proto::HOST>* psi = nullptr;
    // d<psi>/dt on valid cells, written by the operator.
    Proto::MBLevelBoxData<double,1,Proto::HOST>* rhs = nullptr;
    // The evolved <psi> (valid cells), for output and checkpoints.
    Proto::MBLevelBoxData<double,1,Proto::HOST>* state = nullptr;
};

inline GLMStage& glmStage()
{
    static GLMStage stage;
    return stage;
}
}
