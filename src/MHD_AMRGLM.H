#pragma once

#include <fstream>

namespace HelioCubed
{
// Dedner mixed GLM cleaning on the AMR hierarchy (divergence_cleaning 2 or 3).
// Every level carries <psi> beside its conserved state. The integrators move
// both through the same stages; the routines here supply what the state gets
// from prepare(), restrictTo() and prolong(). psi needs no flux register: its
// flux enters the magnetic flux, which the state registers reconcile, and its
// own rate c_h^2 <-J div(B)>/<J> is a source. One cleaning speed, set in
// timestep(), serves the hierarchy, and the damping follows each coarse step.

// Fill every ghost cell of psi that the operator reads, in the order used for
// the Cartesian state averages: coarse-fine interpolation from the prepared
// parent, same-level exchange, panel interpolation, then the radial boundary.
inline void CubedSphereAMR::preparePsi(GridLevel& grid,const ScalarLevel& psi,GridLevel* parent)
{
    if(!grid.glm) return;
    PR_TIMERS("HelioCubed::AMR::preparePsi");
    auto& glm=*grid.glm;
    amrSetValLocal(glm.donor,0);
    if(parent)
    {
        if(!glm.coarseSource)
        {
            const auto coarseLayout=grid.layout.coarsen(grid.ratio);
            Point ghost;
            for(int d=0;d<DIM;++d)
                ghost[d]=(glm.donor.ghost()[0][d]+grid.ratio[d]-1)/grid.ratio[d]+(grid.ratio[d]>1 ? 2 : 0);
            glm.coarseSource=std::make_unique<ScalarLevel>(coarseLayout,amrPatchGhosts(ghost));
            amrSetValLocal(*glm.coarseSource,std::numeric_limits<double>::quiet_NaN());
            glm.coarseCopy=std::make_unique<AMRTransferCopier<1,true>>(
                parent->glm->filled,*glm.coarseSource,true);
        }
        glm.coarseCopy->copy(parent->glm->filled,*glm.coarseSource);
        if(grid.fourthOrderGhosts.empty())
            for(auto index : grid.layout) grid.fourthOrderGhosts.emplace_back(grid.donor[index].box(),grid.ratio);
        unsigned local=0;
        for(auto index : grid.layout)
        {
            const auto interpolated=amrInterpolateFourthOrder<1>(
                (*glm.coarseSource)[index],grid.fourthOrderGhosts[local++]);
            const Box valid=grid.layout[index];
            for(auto p : glm.donor[index].box())
                if(!valid.containsPoint(p) && std::isfinite(interpolated(p)))
                    glm.donor[index](p)=interpolated(p);
        }
    }
    for(auto index : grid.layout)
        psi[index].copyTo(glm.donor[index],grid.layout[index],Point::Zeros());
    glm.donor.exchange();
    for(auto index : grid.layout) glm.donor[index].copyTo(glm.filled[index]);
    grid.interp.apply(glm.filled,glm.donor);
    glm.filled.exchange0();
    OP::fillPsiRadialBoundaries(glm.filled);
}

// Average fine psi onto the covered cells of its parent level.
inline void CubedSphereAMR::restrictPsi(unsigned l,const ScalarLevel& source,ScalarLevel& destination)
{
    auto& grid=level(l);
    if(!grid.glm) return;
    auto& glm=*grid.glm;
    if(!glm.restricted)
    {
        glm.restricted=std::make_unique<ScalarLevel>(grid.layout.coarsen(grid.ratio),Point::Zeros());
        glm.restrictionCopy=std::make_unique<AMRTransferCopier<1>>(*glm.restricted,destination);
    }
    for(auto index : grid.layout) (*glm.restricted)[index] |= glm.average(source[index]);
    glm.restrictionCopy->copy(*glm.restricted,destination);
}

// psi on a new fine level: the fourth-order interpolant of the prepared
// parent, whose child mean is the parent value. Where the full stencil is
// missing the parent value is copied.
inline void CubedSphereAMR::prolongPsi(GridLevel& target,GridLevel& parent,Point ratio)
{
    if(!target.glm) return;
    PR_TIMERS("HelioCubed::AMR::prolongPsi");
    const auto coarseLayout=target.layout.coarsen(ratio);
    ScalarLevel source(coarseLayout,amrPatchGhosts(Point::Ones(2)));
    amrSetValLocal(source,std::numeric_limits<double>::quiet_NaN());
    parent.glm->filled.copyToFullUnique(source);
    for(auto index : target.layout)
    {
        const auto interpolated=amrInterpolateFourthOrder<1>(source[index],target.layout[index],ratio);
        for(auto p : target.layout[index])
        {
            double value=interpolated(p);
            if(!std::isfinite(value))
            {
                Point q;
                for(int d=0;d<DIM;++d) q[d]=int(floor(double(p[d])/ratio[d]));
                value=source[index](q);
            }
            target.glm->psi[index](p)=std::isfinite(value) ? value : 0;
        }
    }
}

// Mixed GLM damping, exact over the coarse step: psi is multiplied by
// exp(-glm_alpha c_h dt/dx), with dx the smallest width of each cell.
inline void CubedSphereAMR::dampPsi(double dt)
{
    const double rate=ParseInputs::get_glm_alpha()*m_glmSpeed*dt;
    if(!(rate>0)) return;
    for(auto* grid : levels())
    {
        if(!grid->glm) continue;
        for(auto index : grid->layout) for(auto p : grid->layout[index])
            grid->glm->psi[index](p)*=std::exp(-rate*grid->glm->inverseMinWidth[index](p));
    }
}

// Restart: psi of each level from <prefix>_L<level>_psi.hdf5; a checkpoint
// written without GLM leaves psi at zero.
inline void CubedSphereAMR::readPsi(const std::string& prefix)
{
    if(!ParseInputs::uses_glm()) return;
    HDF5Handler h5;
    for(unsigned l=0;l<numLevels();++l)
    {
        const std::string name=prefix+"_L"+std::to_string(l)+"_psi";
        if(std::ifstream(name+".hdf5").good())
        {
            h5.readMBLevel(level(l).glm->psi,name);
            pout(0)<<"GLM psi restored from "<<name<<".hdf5"<<std::endl;
        }
        else pout(0)<<"GLM psi starts from zero on level "<<l<<": "<<name<<".hdf5 not found"<<std::endl;
    }
}
}
