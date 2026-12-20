#pragma once

#include "Proto.H"
#include "Inputs_Parsing.H"
#include "MHD_GLM.H"
#include "MHD_StateConversion.H"
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace HelioCubed
{
// Preserve Proto's existing Euler/RK3/RK4 path. SSPRK2 evaluates the complete
// RHS twice, including sources and the reconciled panel flux at each stage.
// With GLM cleaning (divergence_cleaning 2 or 3) the same stages also carry
// the separate scalar psi.
template<template<typename,typename,Proto::MemType> class OPType,
         class MAP, typename T, Proto::MemType MEM = Proto::MEMTYPE_DEFAULT>
class MBLevelRK : public Proto::MBLevelRK4<OPType,MAP,T,Proto::NullBC,MEM>
{
    using Base = Proto::MBLevelRK4<OPType,MAP,T,Proto::NullBC,MEM>;
    using OP = typename Base::OP;
public:
    using Base::Base;
    using Base::advance;
    using Level = typename Base::LevelStateData;
    using ScalarLevel = typename Base::LevelScalarData;

    /// Bind the evolved cell-averaged psi (valid cells). Required for GLM.
    void setGLMState(ScalarLevel* a_psi)
    {
        static_assert(std::is_same<T,double>::value && MEM == Proto::HOST,
            "GLM cleaning is implemented for double precision host data");
        m_psi = a_psi;
        glmStage().state = a_psi;
    }

    /// Set c_h for the next step and return it. a_dtCFL is the timestep at
    /// CFL number one for the current state; c_h is then the largest speed
    /// whose cleaning waves satisfy the same condition. A positive glm_ch
    /// fixes the speed instead (required for convergence tests).
    T setGLMSpeed(T a_dtCFL)
    {
        T ch = ParseInputs::get_glm_ch();
        if (!(ch > 0))
        {
            defineGLM();
            ch = ParseInputs::get_glm_ch_factor()/(a_dtCFL*m_maxInverseWidthSum);
        }
        if (!std::isfinite(ch) || !(ch > 0))
            throw std::runtime_error("GLM cleaning speed is not positive and finite");
        glmStage().ch = ch;
        return ch;
    }

    void advance(Level& state, ScalarLevel& volume, T dt, T time, int order)
    {
        if (ParseInputs::uses_glm())
        {
            advanceGLM(state,volume,dt,time,order);
            return;
        }
        if (order != 2)
        {
            if (order != 1 && order != 3 && order != 4)
                throw std::invalid_argument("Unsupported temporal order");
            Base::advance(state,volume,dt,time,order);
            return;
        }
        if (!(dt > 0)) throw std::invalid_argument("RK2 requires a positive timestep");
        PROTO_ASSERT(this->m_stageInterp,
            "The MHD integrator requires a mutable interpolation operator");
        PR_TIMERS("HelioCubed::SSPRK2");
        if (!this->m_stageDefined)
        {
            this->m_stageState.define(state.layout(),OP::ghost());
            this->m_stageDefined = true;
        }
        for (int stage = 0; stage < 2; ++stage)
        {
            state.copyTo(this->m_stageState);
            if (stage == 1) this->m_stageState.increment(this->m_k1,dt);
            this->m_blockreg.clear();
            const T stageTime = time + stage*dt;
            OP::preStageLevel(this->m_stageState,this->m_k,volume,
                *this->m_stageInterp,this->m_blockreg,this->m_consSum,
                stageTime,dt,T(0.5),stage,true);
            OP::StageLevel(this->m_k,this->m_stageState,this->m_blockreg,
                this->m_consSum,stageTime,dt,T(0.5),stage);
            // The register stores time-integrated fluxes. Convert its
            // correction back to a rate before constructing the next stage.
            this->m_delta.setVal(0);
            this->m_blockreg.reflux(this->m_delta);
            this->m_k.increment(this->m_delta,T(2)/dt);
            if (stage == 0) this->m_k.copyTo(this->m_k1);
        }
        state.increment(this->m_k1,T(0.5)*dt);
        state.increment(this->m_k,T(0.5)*dt);
        ++this->m_counter;
    }

private:
    using PsiTerms = std::initializer_list<std::pair<const ScalarLevel*,T>>;

    ScalarLevel* m_psi = nullptr;
    bool m_glmDefined = false;
    ScalarLevel m_psiSource, m_psiStage;   // interpolation donor, stage psi
    ScalarLevel m_psiK, m_psiK1, m_psiK2, m_psiDelta;
    ScalarLevel m_inverseMinWidth;         // 1/min_d(dx_d) per cell
    T m_maxInverseWidthSum = 0;            // max over cells of sum_d 1/dx_d

    void defineGLM()
    {
        if (m_glmDefined) return;
        if (!m_psi) throw std::logic_error("GLM cleaning: psi is not bound to the integrator");
        const auto& layout = m_psi->layout();
        // Same halo as the interpolation operator's donor data.
        const Proto::Point ghost = interpolationSourceGhost(OP::ghost());
        m_psiSource.define(layout,ghost);
        m_psiStage.define(layout,ghost);
        for (auto* data : {&m_psiK,&m_psiK1,&m_psiK2,&m_psiDelta,&m_inverseMinWidth})
            data->define(layout,Proto::Point::Zeros());
        auto& ops = *OP::levelGeometry(layout).op;
        Proto::Reduction<T,Proto::Operation::Max,MEM> maxSum;
        maxSum.reset();
        for (auto index : layout)
        {
            Proto::BoxData<T,1,MEM> sum(layout[index]);
            ops[index].glmInverseWidths(m_inverseMinWidth[index],sum);
            sum.reduce(maxSum);
        }
        m_maxInverseWidthSum = maxSum.fetch();
        m_glmDefined = true;
    }

    // psi_stage = psi + dt*sum(c_j k_j) on valid cells, then the block
    // boundary interpolation, same-block exchange and radial ghost cells.
    void formPsiStage(PsiTerms a_terms, T a_dt)
    {
        PR_TIMERS("HelioCubed::GLM psi stage");
        const auto& layout = m_psi->layout();
        const bool check = std::getenv("HELIOCUBED_GLM_CHECK") != nullptr;
        const T fill = check ? std::numeric_limits<T>::quiet_NaN() : T(0);
        for (auto index : layout)
        {
            // Patch-wise setVal: the level version would exchange.
            m_psiSource[index].setVal(0);
            m_psiStage[index].setVal(fill);
            Proto::BoxData<T,1,MEM> value(layout[index]);
            (*m_psi)[index].copyTo(value);
            for (const auto& term : a_terms)
                value.increment((*term.first)[index],term.second*a_dt);
            value.copyTo(m_psiSource[index]);
        }
        m_psiSource.exchange();
        m_psiSource.copyTo(m_psiStage);
        this->m_stageInterp->apply(m_psiStage,m_psiSource);
        m_psiStage.exchange0();
        OP::fillPsiRadialBoundaries(m_psiStage);
        if (check)
        {
            // Every cell the operator reads (the state halo) must be filled.
            Proto::Reduction<T,Proto::Operation::Sum,MEM> bad;
            bad.reset();
            for (auto index : layout)
            {
                const Proto::Box needed = layout[index].grow(OP::ghost());
                Proto::BoxData<T,1,MEM> flag(needed);
                Proto::forallInPlace([] PROTO_LAMBDA(
                    Proto::Var<T,1,MEM>& a_flag, const Proto::Var<T,1,MEM>& a_psi)
                  { a_flag(0) = std::isfinite(a_psi(0)) ? T(0) : T(1); },
                  flag,m_psiStage[index]);
                flag.reduce(bad);
            }
            const T missing = bad.fetch();
            if (missing > 0)
                throw std::runtime_error("GLM psi stage has " + std::to_string(missing)
                    + " unfilled ghost cells");
        }
    }

    // One RK stage: rates of the stage state and stage psi.
    void glmStageRates(ScalarLevel& volume, T dt, T time,
                       T stageTime, T weight, int kstage, bool viscosity)
    {
        OP::preStageLevel(this->m_stageState,this->m_k,volume,
            *this->m_stageInterp,this->m_blockreg,this->m_consSum,
            stageTime,dt,weight,kstage,viscosity);
        OP::StageLevel(this->m_k,this->m_stageState,this->m_blockreg,
            this->m_consSum,time,dt,weight,kstage);
    }

    void dampPsi(T dt)
    {
        const T rate = ParseInputs::get_glm_alpha()*glmStage().ch*dt;
        if (!(rate > 0)) return;
        // Exact solution of dpsi/dt = -(alpha c_h/dx_local) psi over the step.
        for (auto index : m_psi->layout())
            Proto::forallInPlace([] PROTO_LAMBDA(
                Proto::Var<T,1,MEM>& a_psi, const Proto::Var<T,1,MEM>& a_inverse,
                T a_rate)
              { a_psi(0) *= std::exp(-a_rate*a_inverse(0)); },
              (*m_psi)[index],m_inverseMinWidth[index],rate);
    }

    static void zero(ScalarLevel& a_data)
    {
        for (auto index : a_data.layout()) a_data[index].setVal(0);
    }

    static void addTo(ScalarLevel& a_out, const ScalarLevel& a_in, T a_scale)
    {
        for (auto index : a_out.layout()) a_out[index].increment(a_in[index],a_scale);
    }

    void advanceGLM(Level& state, ScalarLevel& volume, T dt, T time, int order)
    {
        if (!(dt > 0)) throw std::invalid_argument("GLM cleaning requires a positive timestep");
        if (order != 2 && order != 3 && order != 4)
            throw std::invalid_argument("GLM cleaning requires temporal order 2, 3 or 4");
        PROTO_ASSERT(this->m_stageInterp,
            "The MHD integrator requires a mutable interpolation operator");
        PR_TIMERS("HelioCubed::GLM advance");
        defineGLM();
        if (!this->m_stageDefined)
        {
            this->m_stageState.define(state.layout(),OP::ghost());
            this->m_stageDefined = true;
        }
        auto& glm = glmStage();
        glm.psi = &m_psiStage;
        glm.rhs = &m_psiK;
        struct Unbind
        {
            ~Unbind() { glmStage().psi = nullptr; glmStage().rhs = nullptr; }
        } unbind;

        if (order == 2)
        {
            // HelioCubed's SSPRK2, as above, with psi in both stages.
            for (int stage = 0; stage < 2; ++stage)
            {
                state.copyTo(this->m_stageState);
                if (stage == 1) this->m_stageState.increment(this->m_k1,dt);
                if (stage == 0) formPsiStage({},dt);
                else formPsiStage({{&m_psiK1,T(1)}},dt);
                this->m_blockreg.clear();
                const T stageTime = time + stage*dt;
                glmStageRates(volume,dt,stageTime,stageTime,T(0.5),stage,true);
                this->m_delta.setVal(0);
                this->m_blockreg.reflux(this->m_delta);
                this->m_k.increment(this->m_delta,T(2)/dt);
                if (stage == 0)
                {
                    this->m_k.copyTo(this->m_k1);
                    for (auto index : m_psiK.layout())
                        m_psiK[index].copyTo(m_psiK1[index]);
                }
            }
            state.increment(this->m_k1,T(0.5)*dt);
            state.increment(this->m_k,T(0.5)*dt);
            addTo(*m_psi,m_psiK1,T(0.5)*dt);
            addTo(*m_psi,m_psiK,T(0.5)*dt);
        }
        else
        {
            // Proto's RK3/RK4 sequence (Proto_MBLevelRK4.H), with psi.
            const T sixth = T(1)/6, third = T(1)/3, twoThirds = T(2)/3, half = T(0.5);
            this->m_delta.setVal(0.);
            this->m_blockreg.clear();
            zero(m_psiDelta);
            auto accumulate = [&](T weight)
            {
                this->m_delta.increment(this->m_k,dt*weight);
                addTo(m_psiDelta,m_psiK,dt*weight);
            };

            // Euler step for the artificial viscosity; psi has none.
            state.copyTo(this->m_stageState);
            OP::preStageLevel(this->m_stageState,this->m_k,volume,
                *this->m_stageInterp,this->m_blockreg,this->m_consSum,
                time,dt,sixth,0,true);
            state.increment(this->m_k,dt);

            state.copyTo(this->m_stageState);
            formPsiStage({},dt);
            glmStageRates(volume,dt,time,time,sixth,0,false);
            accumulate(sixth);

            if (order == 4)
            {
                state.copyTo(this->m_stageState);
                this->m_stageState.increment(this->m_k,half*dt);
                formPsiStage({{&m_psiK,half}},dt);
                glmStageRates(volume,dt,time,time+half*dt,third,1,false);
                accumulate(third);

                state.copyTo(this->m_stageState);
                this->m_stageState.increment(this->m_k,half*dt);
                formPsiStage({{&m_psiK,half}},dt);
                glmStageRates(volume,dt,time,time+half*dt,third,2,false);
                accumulate(third);

                state.copyTo(this->m_stageState);
                this->m_stageState.increment(this->m_k,dt);
                formPsiStage({{&m_psiK,T(1)}},dt);
                glmStageRates(volume,dt,time,time+dt,sixth,3,false);
                accumulate(sixth);
            }
            else
            {
                this->m_k.copyTo(this->m_k1);
                for (auto index : m_psiK.layout()) m_psiK[index].copyTo(m_psiK1[index]);

                state.copyTo(this->m_stageState);
                this->m_stageState.increment(this->m_k1,half*dt);
                formPsiStage({{&m_psiK1,half}},dt);
                glmStageRates(volume,dt,time,time+half*dt,twoThirds,1,false);
                accumulate(twoThirds);
                this->m_k.copyTo(this->m_k2);
                for (auto index : m_psiK.layout()) m_psiK[index].copyTo(m_psiK2[index]);

                state.copyTo(this->m_stageState);
                this->m_stageState.increment(this->m_k1,-dt);
                this->m_stageState.increment(this->m_k2,T(2)*dt);
                formPsiStage({{&m_psiK1,T(-1)},{&m_psiK2,T(2)}},dt);
                glmStageRates(volume,dt,time,time+dt,sixth,2,false);
                accumulate(sixth);
            }
            this->m_blockreg.reflux(this->m_delta);
            state.increment(this->m_delta,1.0);
            addTo(*m_psi,m_psiDelta,T(1));
        }
        dampPsi(dt);
        ++this->m_counter;
    }
};
}
