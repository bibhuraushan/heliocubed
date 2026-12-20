#pragma once

#include "Proto.H"
#include "Inputs_Parsing.H"
#include "BoxOp_EulerCubedSphere.H"
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

// Projection (Poisson) divergence cleaning, divergence_cleaning 4 or 5
// (Brackbill & Barnes 1980; Toth 2000):
//
//   div(grad(phi)) = div(B),    B <- B - grad(phi).
//
// The source is the spatial operator's div(B) with its limiter or WENO
// weights switched off (computeDivB with a_linear): unlimited PLM faces at
// order two, fourth-order faces otherwise. The correction of a smooth field
// is then of the order of the scheme's truncation error, and the projection
// is linear in B. For the unlimited order-two and the standard fourth-order
// operators this is the div(B) of the Powell source and the output.
//
// grad and div are finite-volume (Gauss) operators on the mapped grid, with
// the face metrics of the MHD operator and four-point face values. They act
// on Cartesian components, which have one meaning on all six panels. Angular
// ghost cells across the panel seams come from the level's interpolation
// operator, as for the MHD state: the grid lines kink at a seam, so the
// cells of the adjacent panel are not the neighbours a difference needs.
// phi = 0 at both radial ends of the shell. The inner condition matters: the
// ghost cells of a prescribed inner boundary are not divergence-free against
// the interior, and that divergence appears in the first cells at every
// step. With phi = 0 its correction passes through the boundary face and
// stays in those cells. A zero normal gradient would spread it over the
// whole shell as a spurious large-scale field.
//
// div(grad) built this way is not symmetric at the seams. It is solved with
// a truncated generalized conjugate residual iteration (Orthomin), whose
// residual never grows.
//
// This div(grad) is close to, but not the same as, the operator's div(B) of
// the corrected state, which at fourth order also carries the scheme's
// averaging and state conversion. One projection therefore leaves a fraction
// of the divergence (about a tenth at fourth order). The cleaning repeats
// loosely solved projections, measuring div(B) with the operator each time,
// until its rms has fallen by poisson_tolerance. A projection that does not
// lower the rms is undone.
namespace HelioCubed
{
class PoissonCleaner
{
    using OP = BoxOp_EulerCubedSphere<double,
        Proto::MBMap_CubedSphereShell<Proto::HOST>,Proto::HOST>;
    template<unsigned C> using Level = Proto::MBLevelBoxData<double,C,Proto::HOST>;
    template<unsigned C> using Patch = Proto::BoxData<double,C,Proto::HOST>;

public:
    struct Report
    {
        double maxBefore = 0, rmsBefore = 0;   // the linear div(B) entering, G/cm
        double maxAfter = 0, rmsAfter = 0;     // and leaving
        int projections = 0;                   // projections kept
        int iterations = 0;                    // solver iterations over all of them
    };

    PoissonCleaner(const Proto::MBDisjointBoxLayout& a_layout,
                   Proto::MBInterpOp& a_interp)
        : m_layout(a_layout), m_interp(&a_interp)
    {
        static_assert(DIM == 3, "Poisson cleaning is three-dimensional");
        // Unlimited PLM faces at order two, fourth-order faces otherwise.
        const double outer = ParseInputs::get_spatial_order() == 2 ? 1.0/8.0 : 1.0/12.0;
        m_faceInner = 0.5 + outer;
        m_faceOuter = -outer;
        m_check = std::getenv("HELIOCUBED_POISSON_CHECK") != nullptr;
        // The magnetized tests copy the edge layer into both radial ghost
        // regions. The solar-wind inner boundary is prescribed, so the
        // correction vanishes in its ghost cells.
        m_innerVector = isConstantMagneticFieldTest(ParseInputs::get_init_condition_type())
            ? Radial::Copy : Radial::Zero;
        defineGeometry();
        defineStorage();
        if (m_check) selfTest();
    }

    /// Reduce div(B) of the magnetic field of a_JU (valid cells).
    Report clean(Level<NUMCOMPS>& a_JU, Level<1>& a_dVolr, double a_time)
    {
        PR_TIMERS("HelioCubed::PoissonCleaner::clean");
        Report report;
        divergence(report.maxBefore,report.rmsBefore,a_JU,a_dVolr,a_time);
        if (!std::isfinite(report.maxBefore))
            throw std::runtime_error("Poisson cleaning: div(B) is not finite");
        report.maxAfter = report.maxBefore;
        report.rmsAfter = report.rmsBefore;
        const double target = ParseInputs::get_poisson_tolerance()*report.rmsBefore;
        const int maxIterations = ParseInputs::get_poisson_max_iterations();
        while (report.rmsAfter > target && report.iterations < maxIterations)
        {
            // A phi = -J div(B), with A = -J div(grad). phi starts from
            // zero, so the right-hand side is the first residual.
            forValid([](double& r, double div, double J) { r = -J*div; },
                     m_residual,m_divB,m_jacobian);
            // Half of what is still needed, within the limits of what one
            // projection can deliver and of a useful step.
            const double tolerance = std::min(c_loosestSolve,
                std::max(c_tightestSolve,0.5*target/report.rmsAfter));
            report.iterations += solve(tolerance,maxIterations - report.iterations);
            save(a_JU);
            correct(a_JU);
            double largest, rms;
            divergence(largest,rms,a_JU,a_dVolr,a_time);
            if (!(rms < report.rmsAfter))
            {
                restore(a_JU);
                break;
            }
            report.maxAfter = largest;
            report.rmsAfter = rms;
            ++report.projections;
        }
        return report;
    }

private:
    enum class Radial { Odd, Copy, Zero };
    static constexpr int c_directions = 4;   // search directions kept by the solver
    // Bounds on the residual reduction asked of one solve. A much tighter
    // solve does not make its projection remove more of the operator's div(B).
    static constexpr double c_tightestSolve = 0.03, c_loosestSolve = 0.3;
    static constexpr int c_ghost = 2;        // layers the four-point faces read

    // Direct (i,j,k) access to one component of a patch; i runs fastest.
    struct View
    {
        double* data = nullptr;
        std::ptrdiff_t n0 = 0, n01 = 0;
        int low[DIM] = {0,0,0};
        template<unsigned C>
        View(Patch<C>& a_patch, unsigned a_comp = 0)
        {
            const Proto::Box box = a_patch.box();
            for (int d = 0; d < DIM; ++d) low[d] = box.low()[d];
            n0 = box.sizes()[0];
            n01 = n0*box.sizes()[1];
            data = a_patch.data(a_comp);
        }
        double& operator()(int i, int j, int k) const
        {
            return data[(i-low[0]) + n0*(j-low[1]) + n01*(k-low[2])];
        }
    };

    struct Geometry
    {
        Proto::Box valid;
        bool inner = false, outer = false;   // touches the radial ends of the shell
        std::array<Patch<DIM>,DIM> area;     // face area vector/dxi on valid.extrude(d)
    };

    Proto::MBDisjointBoxLayout m_layout;
    Proto::MBInterpOp* m_interp;
    double m_faceInner = 0.5, m_faceOuter = 0;
    bool m_check = false;
    Radial m_innerVector = Radial::Zero;
    std::vector<std::unique_ptr<Geometry>> m_geometry;   // layout iteration order
    Level<1> m_jacobian, m_inverseDiagonal;
    Level<NUMCOMPS> m_state;
    Level<1> m_divB, m_phi, m_residual;
    Level<DIM+1> m_saved;                                      // B and E before a projection
    Level<1> m_trial, m_trialImage;                           // z and A z
    std::array<Level<1>,c_directions> m_search, m_searchImage; // p_n and A p_n
    // Valid data to interpolate from (two donor layers beyond the ghosts)
    // and the ghosted copies the differences read.
    Level<1> m_scalarSource, m_scalar;
    Level<DIM> m_vectorSource, m_vector;

    // a_function(values...) at every valid cell of the given scalar levels.
    template<typename F, typename... Data>
    void forValid(F a_function, Data&... a_data)
    {
        for (auto index : m_layout)
        {
            const Proto::Box valid = m_layout[index];
            const View view[] = {View(a_data[index])...};
            for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
            for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
            for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
                call(a_function,view,i,j,k,std::index_sequence_for<Data...>{});
        }
    }

    template<typename F, std::size_t... N>
    static void call(F& a_function, const View* a_view, int i, int j, int k,
                     std::index_sequence<N...>)
    {
        a_function(a_view[N](i,j,k)...);
    }

    // Global sums over valid cells of a_first*a_second for each pair.
    template<std::size_t N>
    std::array<double,N> dot(std::array<std::pair<Level<1>*,Level<1>*>,N> a_pairs)
    {
        std::array<double,N> sum{};
        for (std::size_t n = 0; n < N; ++n)
        {
            double local = 0;
            forValid([&local](double a, double b) { local += a*b; },
                     *a_pairs[n].first,*a_pairs[n].second);
            sum[n] = local;
        }
#ifdef PR_MPI
        std::array<double,N> local = sum;
        MPI_Allreduce(local.data(),sum.data(),int(N),MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
#endif
        return sum;
    }

    void defineGeometry()
    {
        auto& ops = *OP::levelGeometry(m_layout).op;
        m_jacobian.define(m_layout,Proto::Point::Zeros());
        m_inverseDiagonal.define(m_layout,Proto::Point::Zeros());
        for (auto index : m_layout)
        {
            auto geometry = std::make_unique<Geometry>();
            auto& op = ops[index];
            const Proto::Box valid = m_layout[index];
            const unsigned block = m_layout.block(index);
            const Proto::Box domain = m_layout.getBlock(block).domain().box();
            const auto dx = op.dx();
            geometry->valid = valid;
            geometry->inner = valid.low()[0] == domain.low()[0];
            geometry->outer = valid.high()[0] == domain.high()[0];

            Patch<1> radius(valid), volume(valid);
            Patch<DIM> dr(valid), radialArea(valid);
            op.radialMetrics(radius,dr,radialArea,volume,valid);
            auto det = Proto::CubedSphereShell::detA<double,Proto::HOST>(valid,dx[1],0);
            auto& jacobian = m_jacobian[index];
            Proto::forallInPlace([] PROTO_LAMBDA(
                Proto::Var<double,1,Proto::HOST>& a_J,
                const Proto::Var<double,1,Proto::HOST>& a_det,
                const Proto::Var<double,1,Proto::HOST>& a_volume)
              { a_J(0) = a_det(0)*a_volume(0); },jacobian,det,volume);

            auto& diagonal = m_inverseDiagonal[index];
            diagonal.setVal(0);
            for (int d = 0; d < DIM; ++d)
            {
                // The face metrics of computeDivB at second order: rows of
                // adj(A) averaged over the face times the radial factor.
                const Proto::Box faces = valid.extrude(d);
                Patch<1> faceRadius(faces), faceVolume(faces);
                Patch<DIM> faceDr(faces), faceRadialArea(faces);
                op.radialMetrics(faceRadius,faceDr,faceRadialArea,faceVolume,faces);
                auto normal = Proto::CubedSphereShell::adjA<double,Proto::HOST>(
                    faces,dx[1],block,d);
                auto& area = geometry->area[d];
                area.define(faces);
                const double scale = 1.0/dx[d];
                Proto::forallInPlace([] PROTO_LAMBDA(
                    Proto::Var<double,DIM,Proto::HOST>& a_area,
                    const Proto::Var<double,DIM,Proto::HOST>& a_normal,
                    const Proto::Var<double,DIM,Proto::HOST>& a_radial,
                    int a_d, double a_scale)
                  {
                      for (int c = 0; c < DIM; ++c)
                          a_area(c) = a_normal(c)*a_radial(a_d)*a_scale;
                  },area,normal,faceRadialArea,d,scale);

                // Jacobi scaling: the diagonal of -J div(grad) up to a
                // constant factor, sum over faces of |area|^2/(4 J).
                View sum(diagonal), J(jacobian);
                const View S[DIM] = {View(area,0),View(area,1),View(area,2)};
                const int e[DIM] = {d == 0, d == 1, d == 2};
                for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
                for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
                for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
                    for (int c = 0; c < DIM; ++c)
                    {
                        const double low = S[c](i,j,k);
                        const double high = S[c](i+e[0],j+e[1],k+e[2]);
                        sum(i,j,k) += (low*low + high*high)/(4.0*J(i,j,k));
                    }
            }
            m_geometry.push_back(std::move(geometry));
        }
        forValid([](double& diagonal) { diagonal = 1.0/diagonal; },m_inverseDiagonal);
    }

    void defineStorage()
    {
        const Proto::Point none = Proto::Point::Zeros();
        const Proto::Point ghost = Proto::Point::Ones(c_ghost);
        // Fourth-order seam interpolation needs two angular donor layers
        // beyond its output.
        const Proto::Point source = ghost + Proto::Point(0,2,2);
        m_state.define(m_layout,OP::ghost());
        m_saved.define(m_layout,none);
        for (auto* data : {&m_divB,&m_phi,&m_residual,&m_trial,&m_trialImage})
            data->define(m_layout,none);
        for (int n = 0; n < c_directions; ++n)
        {
            m_search[n].define(m_layout,none);
            m_searchImage[n].define(m_layout,none);
            for (auto index : m_layout)
            {
                m_search[n][index].setVal(0);
                m_searchImage[n][index].setVal(0);
            }
        }
        m_scalarSource.define(m_layout,source);
        m_scalar.define(m_layout,ghost);
        m_vectorSource.define(m_layout,source);
        m_vector.define(m_layout,ghost);
        // Patch-wise: the level setVal would exchange.
        for (auto index : m_layout)
        {
            m_scalarSource[index].setVal(0);
            m_scalar[index].setVal(0);
            m_vectorSource[index].setVal(0);
            m_vector[index].setVal(0);
        }
    }

    // a_source holds the field on valid cells. a_ghosted receives it with
    // its ghost layers: same-block neighbours, interpolated panel seams and
    // the radial ends of the shell.
    template<unsigned C>
    void fillGhosts(Level<C>& a_ghosted, Level<C>& a_source,
                    Radial a_inner, Radial a_outer)
    {
        PR_TIMERS("HelioCubed::PoissonCleaner::fillGhosts");
        if (m_check)
            for (auto index : m_layout)
            {
                // A ghost cell that nothing fills stays NaN.
                Patch<C> valid(m_layout[index]);
                a_source[index].copyTo(valid);
                a_source[index].setVal(std::numeric_limits<double>::quiet_NaN());
                valid.copyTo(a_source[index]);
            }
        a_source.exchange();
        // The exchange filled the same-block halo of the source; the
        // interpolation changes only points outside the block.
        for (auto index : m_layout) a_source[index].copyTo(a_ghosted[index]);
        m_interp->apply(a_ghosted,a_source);
        std::size_t patch = 0;
        for (auto index : m_layout)
        {
            const Geometry& geometry = *m_geometry[patch++];
            if (!geometry.inner && !geometry.outer) continue;
            const Proto::Box box = a_ghosted[index].box();
            const int low = geometry.valid.low()[0], high = geometry.valid.high()[0];
            for (unsigned c = 0; c < C; ++c)
            {
                const View v(a_ghosted[index],c);
                for (int k = box.low()[2]; k <= box.high()[2]; ++k)
                for (int j = box.low()[1]; j <= box.high()[1]; ++j)
                for (int layer = 1; layer <= c_ghost; ++layer)
                {
                    if (geometry.inner)
                        v(low-layer,j,k) = radialGhost(a_inner,v(low,j,k),v(low+layer-1,j,k));
                    if (geometry.outer)
                        v(high+layer,j,k) = radialGhost(a_outer,v(high,j,k),v(high-layer+1,j,k));
                }
            }
        }
    }

    static double radialGhost(Radial a_type, double a_edge, double a_mirror)
    {
        switch (a_type)
        {
            case Radial::Odd: return -a_mirror;
            case Radial::Copy: return a_edge;
            default: return 0.0;
        }
    }

    double face(double a, double b, double c, double d) const
    {
        return m_faceInner*(b + c) + m_faceOuter*(a + d);
    }

    // grad(phi) on valid cells from ghosted phi. The cell value is
    // subtracted from each face value, so a constant has no gradient
    // whether or not the discrete cell is closed.
    void gradient(Patch<DIM>& a_out, Patch<1>& a_phi, Patch<1>& a_jacobian,
                  const Geometry& a_geometry)
    {
        const Proto::Box valid = a_geometry.valid;
        const View phi(a_phi), J(a_jacobian);
        const View out[DIM] = {View(a_out,0),View(a_out,1),View(a_out,2)};
        for (int d = 0; d < DIM; ++d)
        {
            auto& area = const_cast<Patch<DIM>&>(a_geometry.area[d]);
            const View S[DIM] = {View(area,0),View(area,1),View(area,2)};
            const int e0 = d == 0, e1 = d == 1, e2 = d == 2;
            for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
            for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
            for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
            {
                const double below2 = phi(i-2*e0,j-2*e1,k-2*e2);
                const double below = phi(i-e0,j-e1,k-e2);
                const double here = phi(i,j,k);
                const double above = phi(i+e0,j+e1,k+e2);
                const double above2 = phi(i+2*e0,j+2*e1,k+2*e2);
                const double low = face(below2,below,here,above) - here;
                const double high = face(below,here,above,above2) - here;
                for (int c = 0; c < DIM; ++c)
                {
                    const double increment = S[c](i+e0,j+e1,k+e2)*high - S[c](i,j,k)*low;
                    if (d == 0) out[c](i,j,k) = increment;
                    else out[c](i,j,k) += increment;
                    if (d == DIM-1) out[c](i,j,k) /= J(i,j,k);
                }
            }
        }
    }

    // -J div(v) on valid cells from a ghosted Cartesian vector.
    void negativeWeightedDivergence(Patch<1>& a_out, Patch<DIM>& a_vector,
                                    const Geometry& a_geometry)
    {
        const Proto::Box valid = a_geometry.valid;
        const View out(a_out);
        const View v[DIM] = {View(a_vector,0),View(a_vector,1),View(a_vector,2)};
        for (int d = 0; d < DIM; ++d)
        {
            auto& area = const_cast<Patch<DIM>&>(a_geometry.area[d]);
            const View S[DIM] = {View(area,0),View(area,1),View(area,2)};
            const int e0 = d == 0, e1 = d == 1, e2 = d == 2;
            for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
            for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
            for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
            {
                double flux = 0;
                for (int c = 0; c < DIM; ++c)
                {
                    const double below2 = v[c](i-2*e0,j-2*e1,k-2*e2);
                    const double below = v[c](i-e0,j-e1,k-e2);
                    const double here = v[c](i,j,k);
                    const double above = v[c](i+e0,j+e1,k+e2);
                    const double above2 = v[c](i+2*e0,j+2*e1,k+2*e2);
                    flux += S[c](i+e0,j+e1,k+e2)*face(below,here,above,above2)
                          - S[c](i,j,k)*face(below2,below,here,above);
                }
                if (d == 0) out(i,j,k) = -flux;
                else out(i,j,k) -= flux;
            }
        }
    }

    // grad(phi) on valid cells of m_vectorSource, for phi on the valid
    // cells of m_scalarSource.
    void gradient()
    {
        fillGhosts(m_scalar,m_scalarSource,Radial::Odd,Radial::Odd);
        std::size_t patch = 0;
        for (auto index : m_layout)
            gradient(m_vectorSource[index],m_scalar[index],m_jacobian[index],
                     *m_geometry[patch++]);
    }

    // a_out = A a_in = -J div(grad(a_in)) on valid cells. The correction
    // -grad(phi) has the radial ghost cells the MHD state's boundary
    // conditions would give it.
    void apply(Level<1>& a_out, Level<1>& a_in)
    {
        PR_TIMERS("HelioCubed::PoissonCleaner::apply");
        for (auto index : m_layout) a_in[index].copyTo(m_scalarSource[index]);
        gradient();
        fillGhosts(m_vector,m_vectorSource,m_innerVector,Radial::Copy);
        std::size_t patch = 0;
        for (auto index : m_layout)
            negativeWeightedDivergence(a_out[index],m_vector[index],*m_geometry[patch++]);
    }

    // The operator's linear div(B) on valid cells of m_divB, with its
    // largest magnitude and volume-weighted rms.
    void divergence(double& a_max, double& a_rms, Level<NUMCOMPS>& a_JU,
                    Level<1>& a_dVolr, double a_time)
    {
        PR_TIMERS("HelioCubed::PoissonCleaner::divergence");
        a_JU.copyTo(m_state);
        OP::prepareState(m_state,*m_interp,a_dVolr,a_time);
        auto& ops = *OP::levelGeometry(m_layout).op;
        for (auto index : m_layout)
            ops[index].computeDivB(m_divB[index],m_state[index],false,true);
        double largest = 0, sums[2] = {0,0};
        forValid([&](double div, double J)
          {
              largest = std::max(largest,std::abs(div));
              if (!std::isfinite(div)) largest = std::numeric_limits<double>::infinity();
              sums[0] += J*div*div;
              sums[1] += J;
          },m_divB,m_jacobian);
#ifdef PR_MPI
        double local[2] = {sums[0],sums[1]}, localMax = largest;
        MPI_Allreduce(local,sums,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
        MPI_Allreduce(&localMax,&largest,1,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#endif
        a_max = largest;
        a_rms = std::sqrt(sums[0]/sums[1]);
    }

    // Right-preconditioned Orthomin from phi = 0, with the right-hand side
    // in m_residual. Each step minimizes the residual along a new direction
    // made conjugate, in A^T A, to the last few. Stops when the residual has
    // fallen by a_tolerance and returns the iterations used.
    int solve(double a_tolerance, int a_maxIterations)
    {
        PR_TIMERS("HelioCubed::PoissonCleaner::solve");
        forValid([](double& phi) { phi = 0; },m_phi);
        const double initial = dot<1>({{{&m_residual,&m_residual}}})[0];
        const double target = a_tolerance*a_tolerance*initial;
        double current = initial;
        std::array<double,c_directions> norm{};   // <A p_n,A p_n>; 0 marks an empty slot
        int iterations = 0;
        while (iterations < a_maxIterations && current > target)
        {
            // The new direction replaces the oldest one.
            const int slot = iterations % c_directions;
            norm[slot] = 0;
            forValid([](double& z, double r, double inverse) { z = r*inverse; },
                     m_trial,m_residual,m_inverseDiagonal);
            apply(m_trialImage,m_trial);
            std::array<std::pair<Level<1>*,Level<1>*>,c_directions> pairs;
            for (int n = 0; n < c_directions; ++n) pairs[n] = {&m_trialImage,&m_searchImage[n]};
            const auto overlap = dot<c_directions>(pairs);
            for (int n = 0; n < c_directions; ++n)
            {
                if (!(norm[n] > 0)) continue;
                const double beta = overlap[n]/norm[n];
                forValid([beta](double& z, double& w, double p, double q)
                  { z -= beta*p; w -= beta*q; },
                  m_trial,m_trialImage,m_search[n],m_searchImage[n]);
            }
            auto& p = m_search[slot];
            auto& q = m_searchImage[slot];
            forValid([](double& p, double& q, double z, double w) { p = z; q = w; },
                     p,q,m_trial,m_trialImage);
            const auto sums = dot<2>({{{&q,&q},{&m_residual,&q}}});
            if (!(sums[0] > 0) || !std::isfinite(sums[0])) break;
            norm[slot] = sums[0];
            const double alpha = sums[1]/sums[0];
            forValid([alpha](double& phi, double& r, double p, double q)
              { phi += alpha*p; r -= alpha*q; },m_phi,m_residual,p,q);
            ++iterations;
            current = dot<1>({{{&m_residual,&m_residual}}})[0];
        }
        return iterations;
    }

    void save(Level<NUMCOMPS>& a_JU) { transfer(a_JU,true); }
    void restore(Level<NUMCOMPS>& a_JU) { transfer(a_JU,false); }

    // Copy B and E on valid cells to m_saved, or back.
    void transfer(Level<NUMCOMPS>& a_JU, bool a_save)
    {
        const unsigned comps[DIM+1] = {iBX,iBX+1,iBX+2,iE};
        for (auto index : m_layout)
        {
            const Proto::Box valid = m_layout[index];
            for (unsigned n = 0; n < DIM+1; ++n)
            {
                const View state(a_JU[index],comps[n]), saved(m_saved[index],n);
                for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
                for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
                for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
                    if (a_save) saved(i,j,k) = state(i,j,k);
                    else state(i,j,k) = saved(i,j,k);
            }
        }
    }

    // B <- B - grad(phi) in the mapped conserved state, with the energy
    // change that leaves the thermal pressure as it was.
    void correct(Level<NUMCOMPS>& a_JU)
    {
        for (auto index : m_layout) m_phi[index].copyTo(m_scalarSource[index]);
        gradient();
        const bool keepPressure = ParseInputs::get_poisson_conserve_energy() == 0;
        // The magnetized tests store B and the energy as perturbations
        // about a uniform field along x.
        const int type = ParseInputs::get_init_condition_type();
        const double background = isConstantMagneticFieldTest(type)
            ? testProblemBackgroundBx(type) : 0.0;
        for (auto index : m_layout)
        {
            const Proto::Box valid = m_layout[index];
            auto& state = a_JU[index];
            auto& grad = m_vectorSource[index];
            const View J(m_jacobian[index]), energy(state,iE);
            const View B[DIM] = {View(state,iBX),View(state,iBX+1),View(state,iBX+2)};
            const View g[DIM] = {View(grad,0),View(grad,1),View(grad,2)};
            for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
            for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
            for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
            {
                const double jacobian = J(i,j,k);
                double change = 0;
                for (int c = 0; c < DIM; ++c)
                {
                    const double before = B[c](i,j,k)/jacobian;
                    const double after = before - g[c](i,j,k);
                    B[c](i,j,k) = jacobian*after;
                    change += (after*after - before*before)/(8.0*M_PI);
                    if (c == 0) change += background*(after - before)/(4.0*M_PI);
                }
                if (keepPressure) energy(i,j,k) += jacobian*change;
            }
        }
    }

    // HELIOCUBED_POISSON_CHECK: the gradient of a linear function, away
    // from the radial ends whose boundary conditions it does not satisfy.
    // The NaN fill of fillGhosts exposes any ghost cell left unfilled.
    void selfTest()
    {
        auto& ops = *OP::levelGeometry(m_layout).op;
        const double slope[DIM] = {1.0,-2.0,3.0};
        const double length = ParseInputs::get_outer_radius();
        for (auto index : m_layout)
        {
            const Proto::Box valid = m_layout[index];
            Patch<1> radius(valid), volume(valid);
            Patch<DIM> dr(valid), radialArea(valid);
            ops[index].radialMetrics(radius,dr,radialArea,volume,valid);
            auto position = Proto::forall_p<double,DIM,Proto::HOST>(f_cubedSphereMap3,
                valid,radius,ops[index].dx(),0.5,0.5,m_layout.block(index));
            const View phi(m_scalarSource[index]);
            const View X[DIM] = {View(position,0),View(position,1),View(position,2)};
            for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
            for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
            for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
                phi(i,j,k) = (slope[0]*X[0](i,j,k) + slope[1]*X[1](i,j,k)
                            + slope[2]*X[2](i,j,k))/length;
        }
        gradient();
        // Largest error over cells next to a panel seam and over the rest.
        double error[2] = {0,0};
        for (auto index : m_layout)
        {
            const Proto::Box valid = m_layout[index];
            const Proto::Box domain = m_layout.getBlock(m_layout.block(index)).domain().box();
            for (int k = valid.low()[2]; k <= valid.high()[2]; ++k)
            for (int j = valid.low()[1]; j <= valid.high()[1]; ++j)
            for (int i = valid.low()[0]; i <= valid.high()[0]; ++i)
            {
                if (i < domain.low()[0] + c_ghost || i > domain.high()[0] - c_ghost) continue;
                const bool seam = j < domain.low()[1] + c_ghost || j > domain.high()[1] - c_ghost
                               || k < domain.low()[2] + c_ghost || k > domain.high()[2] - c_ghost;
                double difference = 0;
                for (int c = 0; c < DIM; ++c)
                {
                    const double g = View(m_vectorSource[index],c)(i,j,k)*length;
                    difference = std::isfinite(g) ? std::max(difference,std::abs(g - slope[c]))
                        : std::numeric_limits<double>::infinity();
                }
                error[seam] = std::max(error[seam],difference);
            }
        }
#ifdef PR_MPI
        double local[2] = {error[0],error[1]};
        MPI_Allreduce(local,error,2,MPI_DOUBLE,MPI_MAX,MPI_COMM_WORLD);
#endif
        pout(0) << "Poisson cleaning check: gradient of (1,-2,3).x has largest error "
                << error[0] << " inside the panels and " << error[1]
                << " next to the seams" << std::endl;
    }
};
}
