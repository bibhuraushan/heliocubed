template<typename T, typename MAP, MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::BertaPowellMagneticAverages(
    BoxData<T,DIM,MEM>& a_BAvg,
    const State& a_USph,
    uint a_block) const
{
  // Magnetic test states contain perturbations; reconstructed primitives
  // contain the full field. Include the background in the smooth source too,
  // so switching to the troubled-face flux cannot introduce a background jump.
  const Box pointBox = a_USph.box().grow(1);
  State backgroundState(pointBox);
  backgroundState.setVal(0.0);
  addTestProblemBackgroundB(backgroundState,a_block);
  auto backgroundPoint = forall<T,DIM,MEM>([] PROTO_LAMBDA(
      Var<T,DIM,MEM>& a_B,
      const Var<T,NUMCOMPS,MEM>& a_W)
    {
      for (int d = 0; d < DIM; ++d) a_B(d) = a_W(iBX+d);
    },backgroundState);
  a_BAvg = (1.0*Shift(Point::Zeros())
      + (1.0/24.0)*Stencil<T>::Laplacian())(backgroundPoint,a_USph.box());
  forallInPlace([] PROTO_LAMBDA(
      Var<T,DIM,MEM>& a_B,
      const Var<T,NUMCOMPS,MEM>& a_U)
    {
      for (int d = 0; d < DIM; ++d) a_B(d) += a_U(iBX+d);
    },a_BAvg,a_USph);
}

template<
    typename T,
    typename MAP,
    MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::DivBPowell1(
                        BoxData<T,1,MEM>& a_minusJDivB,
                        const Scalar& a_Bnormal,
                        const BoxData<T,1,MEM>& a_deta,
                        const BoxData<T,1,MEM>& a_adjDrDir,
                        int a_dir,
                        const Scalar* a_BnormalPoint,
                        const Scalar* a_thetaFluxFace) const
{
  // The transverse covariance is required for fourth-order div(B) on the
  // curved grid. A face point multiplied by an averaged metric is only second order.
  auto Bfluxdir = faceProduct(a_deta,a_Bnormal,a_dir);
  if (a_thetaFluxFace && a_BnormalPoint)
    forallInPlace([ ] PROTO_LAMBDA
      (Var<T,1,MEM>& a_flux,
       const Var<T,1,MEM>& a_theta,
       const Var<T,1,MEM>& a_det,
       const Var<T,1,MEM>& a_Bnormal)
      {
        // Retain the existing local flux near troubled faces; use the same
        // point-to-average switch as Berta's physical flux.
        if (a_theta(0) <= T(0.5)) a_flux(0) = a_det(0)*a_Bnormal(0);
      },Bfluxdir,*a_thetaFluxFace,a_deta,*a_BnormalPoint);

  BoxData<T,1,MEM> Bfluxprod = faceProduct(Bfluxdir,a_adjDrDir,a_dir);
  PROTO_ASSERT(Bfluxprod.box().containsBox(a_minusJDivB.box().extrude(a_dir)),
      "Powell magnetic face product does not cover the requested divergence");

  BoxData<T,1,MEM> BrhsIncr;
  T BdxInv = -1.0/(this->dx()[a_dir]);
  BrhsIncr = Stencil<T>::FluxDivergence(a_dir)(Bfluxprod,BdxInv);

  forallInPlace([ ] PROTO_LAMBDA
    (Var<T,1,MEM>& a_rhs,
      const Var<T,1,MEM>& a_rhsIncr)
    {  
      a_rhs(0) += a_rhsIncr(0);
    },a_minusJDivB,BrhsIncr);
}

template<
    typename T,
    typename MAP,
    MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::DivBPowell2(
                        State& a_Rhs,
                        const BoxData<T,1,MEM>& a_minusJDivB,
                        const State& a_W,
                        const BoxData<T,DIM,MEM,DIM>& a_A_matrix0,
                        bool a_cellAverages) const
{
  PR_TIME("BoxOp_EulerCubedSphere::DivBPowell2()");
  if (ParseInputs::get_spatial_order() == 2)
  {
    forallInPlace([] PROTO_LAMBDA(
        Var<T,NUMCOMPS,MEM>& rhs,const Var<T,1,MEM>& minusDiv,
        const Var<T,NUMCOMPS,MEM>& w,const Var<T,DIM,MEM,DIM>& A)
    {
      T v[DIM]={},b[DIM]={},vb=0;
      for (int i=0;i<DIM;++i)
      {
        for (int j=0;j<DIM;++j) {v[i]+=A(i,j)*w(iVX+j);b[i]+=A(i,j)*w(iBX+j);}
        rhs(iMOMX+i)+=minusDiv(0)*b[i]/(4*M_PI);
        rhs(iBX+i)+=minusDiv(0)*v[i];
        vb+=v[i]*b[i];
      }
      rhs(iE)+=minusDiv(0)*vb/(4*M_PI);
    },a_Rhs,a_minusJDivB,a_W,a_A_matrix0);
    return;
  }
  const Box sourceBox = a_Rhs.box().grow(1);
  const Box pointBox = a_Rhs.box().grow(2);
  PROTO_ASSERT(a_minusJDivB.box().containsBox(sourceBox),
      "Powell source product requires one divergence ghost layer");
  PROTO_ASSERT(a_A_matrix0.box().containsBox(pointBox),
      "Powell source coefficient lacks pointwise basis coverage");

  // The standard operator supplies <W>; Berta already supplies point values.
  // Convert the complete coefficient at points, including V dot B, then
  // average it. Multiplying a point basis by <W> would be only second order.
  State deconvolved;
  const State* WPoint = &a_W;
  if (a_cellAverages)
  {
    PROTO_ASSERT(a_W.box().containsBox(pointBox.grow(1)),
        "Powell primitive deconvolution lacks stencil coverage");
    deconvolved = (1.0*Shift(Point::Zeros())
        - (1.0/24.0)*Stencil<T>::Laplacian())(a_W,pointBox);
    WPoint = &deconvolved;
  }
  else
  {
    PROTO_ASSERT(a_W.box().containsBox(pointBox),
        "Powell point primitives lack stencil coverage");
  }

  State coefficientPoint = forallOverwrite<T,NUMCOMPS,MEM>([] PROTO_LAMBDA(
      Var<T,NUMCOMPS,MEM>& a_coefficient,
      const Var<T,NUMCOMPS,MEM>& a_w,
      const Var<T,DIM,MEM,DIM>& a_A)
    {
      T velocity[DIM] = {}, magnetic[DIM] = {};
      for (int i = 0; i < DIM; ++i)
      for (int j = 0; j < DIM; ++j)
      {
        velocity[i] += a_A(i,j)*a_w(iVX+j);
        magnetic[i] += a_A(i,j)*a_w(iBX+j);
      }
      a_coefficient(iRHO) = 0;
      a_coefficient(iE) = 0;
      for (int i = 0; i < DIM; ++i)
      {
        a_coefficient(iMOMX+i) = magnetic[i]/(4.0*M_PI);
        a_coefficient(iBX+i) = velocity[i];
        a_coefficient(iE) += velocity[i]*magnetic[i]/(4.0*M_PI);
      }
    },pointBox,*WPoint,a_A_matrix0);
  State coefficientAvg = (1.0*Shift(Point::Zeros())
      + (1.0/24.0)*Stencil<T>::Laplacian())(coefficientPoint,sourceBox);

  // <S K> = <S><K> + sum_d delta_d(S) delta_d(K)/12 + O(h^4),
  // with S = -J div(B). Only the source needs the additional one-cell halo.
  for (int comp = 1; comp < NUMCOMPS; ++comp)
  {
    auto coefficient = slice(coefficientAvg,comp);
    auto source = cellProduct(a_minusJDivB,coefficient);
    PROTO_ASSERT(source.box().containsBox(a_Rhs.box()),
        "Powell source product does not cover the requested RHS");
    auto rhs = slice(a_Rhs,comp);
    rhs += source;
  }
}

template<
    typename T,
    typename MAP,
    MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::computeDivB(
                        BoxData<T,1,MEM>& a_divB,
                        const State& a_USph,
                        bool a_cartesianPrimitives,
                        bool a_linear) const
{
  PR_TIME("BoxOp_EulerCubedSphere::computeDivB()");

  const int block = this->block();
  const T dxiPerp = this->dx()[1];
  Box bxRad = a_USph.box().grow(Point::Basis(0,2));
  BoxData<T,DIM,MEM> Dr(bxRad);
  BoxData<T,1,MEM> radius(bxRad);
  BoxData<T,DIM,MEM> adjDr(bxRad);
  BoxData<T,1,MEM> dVolr(bxRad);
  radialMetrics(radius,Dr,adjDr,dVolr,bxRad);

  BoxData<T,1,MEM> minusJDivB(a_divB.box());
  minusJDivB.setVal(0.0);

  if (ParseInputs::get_spatial_order() == 2)
  {
    State native,converted;
    const bool magneticTest=isConstantMagneticFieldTest(ParseInputs::get_init_condition_type());
    if(!a_cartesianPrimitives)
    {
      sphToPrim_2O(native,a_USph,block,!magneticTest);
      auto basis=pointwiseSphericalBasis(native.box(),block,-1);
      HelioCubed::nativePrimitivesToCartesian(converted,native,basis);
    }
    const State& w=a_cartesianPrimitives ? a_USph : converted;
    for (int dir=0;dir<DIM;++dir)
    {
      const Box faces=a_divB.box().extrude(dir);
      auto normal=CubedSphereShell::adjA<T,MEM>(faces,dxiPerp,block,dir);
      auto area=slice(adjDr,dir);
      if (a_linear)
      {
        // The mean of the unlimited PLM states, (-1,5,5,-1)/8, without the
        // limiter or the positivity fallback of the complete state.
        const Stencil<T> unlimited = T(0.625)*Shift::Zeros() + T(0.625)*Shift::Basis(dir,-1)
            - T(0.125)*Shift::Basis(dir,1) - T(0.125)*Shift::Basis(dir,-2);
        const T b0=magneticTest
            ? testProblemBackgroundBx(ParseInputs::get_init_condition_type()) : T(0);
        BoxData<T,DIM,MEM> magnetic(w.box());
        forallInPlace([] PROTO_LAMBDA(Var<T,DIM,MEM>& b,
            const Var<T,NUMCOMPS,MEM>& w,T b0)
        {for(int j=0;j<DIM;++j)b(j)=w(iBX+j);b(0)+=b0;},magnetic,w,b0);
        BoxData<T,DIM,MEM> faceB=unlimited(magnetic,faces);
        auto flux=forallOverwrite<T,1,MEM>([] PROTO_LAMBDA(
            Var<T,1,MEM>& f,const Var<T,DIM,MEM>& b,const Var<T,DIM,MEM>& normal,
            const Var<T,1,MEM>& area)
        {f(0)=0;for(int j=0;j<DIM;++j)f(0)+=b(j)*normal(j)*area(0);},faceB,normal,area);
        minusJDivB+=Stencil<T>::FluxDivergence(dir)(flux,-T(1)/this->dx()[dir]);
        continue;
      }
      State left,right;
      reconstructPLM(left,right,w,faces,dir);
      if (magneticTest)
      {
        const T b0=testProblemBackgroundBx(ParseInputs::get_init_condition_type());
        forallInPlace([] PROTO_LAMBDA(Var<T,NUMCOMPS,MEM>& l,
            Var<T,NUMCOMPS,MEM>& r,T b0)
        {l(iBX)+=b0;r(iBX)+=b0;},left,right,b0);
      }
      auto flux=forallOverwrite<T,1,MEM>([] PROTO_LAMBDA(
          Var<T,1,MEM>& f,const Var<T,NUMCOMPS,MEM>& l,
          const Var<T,NUMCOMPS,MEM>& r,const Var<T,DIM,MEM>& normal,
          const Var<T,1,MEM>& area)
      {f(0)=0;for(int j=0;j<DIM;++j)f(0)+=T(0.5)*(l(iBX+j)+r(iBX+j))*normal(j)*area(0);},left,right,normal,area);
      minusJDivB+=Stencil<T>::FluxDivergence(dir)(flux,-T(1)/this->dx()[dir]);
    }
  }
  else if (ParseInputs::get_spatial_operator() == 2 && !a_linear)
  {
    const T eta_d = ParseInputs::get_Berta_eta_d();
    const int detector_type = ParseInputs::get_Berta_detector_type();
    const int fallback_type = ParseInputs::get_Berta_fallback_type();

    State WAvgForDetector;
    sphAvgToPrim(WAvgForDetector,a_USph,block);

    BoxData<T,1,MEM> thetaCell;
    if (detector_type == 1)
    {
      BertaComputeThetaDerivativeRatio(thetaCell,WAvgForDetector,eta_d);
    }
    else
    {
      BertaComputeThetaJameson(thetaCell,WAvgForDetector,eta_d);
    }

    State UPoint;
    BertaAverageToPoint(UPoint,a_USph,thetaCell);
    State WPoint;
    sphPointToPrim(WPoint,UPoint,block);

    const bool magneticTest =
        isConstantMagneticFieldTest(ParseInputs::get_init_condition_type());
    BoxData<T,DIM,MEM> magneticAvg;
    if (magneticTest) BertaPowellMagneticAverages(magneticAvg,a_USph,block);

    for (int dir = 0; dir < DIM; dir++)
    {
      State WFace_L;
      State WFace_R;
      BoxData<T,1,MEM> thetaFluxFace;
      BoxData<T,1,MEM> thetaReconFace;
      BertaReconstructWithFallback(
          WFace_L,WFace_R,thetaFluxFace,thetaReconFace,
          WPoint,thetaCell,dir,fallback_type);

      State WFace_C(WFace_L.box());
      WFace_L.copyTo(WFace_C);
      WFace_C += WFace_R;
      WFace_C *= 0.5;

      const Box bxface = minusJDivB.box().extrude(dir).grow(
          2*(Point::Ones()-Point::Basis(dir)));
      BoxData<T,1,MEM> deta =
          CubedSphereShell::detA<T,MEM>(bxface,dxiPerp,dir);
      BoxData<T,1,MEM> adjDrDir = slice(adjDr,dir);
      auto Bnormal = magneticTest ? slice(magneticAvg,dir) : slice(a_USph,iBX + dir);
      Scalar Bface = Stencil<T>::CellToFace(dir)(Bnormal);
      auto Bpoint = slice(WFace_C,iBX + dir);
      DivBPowell1(minusJDivB,Bface,deta,adjDrDir,dir,&Bpoint,&thetaFluxFace);
    }
  }
  else
  {
    State W;
    State WBar;
    sphToPrim(W,WBar,a_USph,block);

    int limiter = ParseInputs::get_limiter();
    if (limiter != 0 && limiter != 1 && limiter != 2) limiter = 1;

    for (int dir = 0; dir < DIM; dir++)
    {
      State WFace = Stencil<T>::CellToFace(dir)(W);
      Box bxface = WFace.box().grow(-2);
      if (limiter == 2) bxface = WFace.box();

      BoxData<T,1,MEM> deta =
          CubedSphereShell::detA<T,MEM>(bxface,dxiPerp,dir);
      BoxData<T,1,MEM> adjDrDir = slice(adjDr,dir);
      auto Bnormal = slice(WFace,iBX + dir);
      DivBPowell1(minusJDivB,Bnormal,deta,adjDrDir,dir);
    }
  }

  BoxData<T,1,MEM> detaCell =
      CubedSphereShell::detA<T,MEM>(a_divB.box(),dxiPerp,0);
  forallInPlace([ ] PROTO_LAMBDA
      (Var<T,1,MEM>& a_divB,
       const Var<T,1,MEM>& a_minusJDivB,
       const Var<T,1,MEM>& a_deta,
       const Var<T,1,MEM>& a_dVolr)
      {
        a_divB(0) = -a_minusJDivB(0)/(a_deta(0)*a_dVolr(0));
      },a_divB,minusJDivB,detaCell,dVolr);
}

// ====================================================================================
// GLM (Dedner) cleaning.
// ====================================================================================
template<typename T, typename MAP, MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::glmMagneticFlux(
    State& a_flux,
    const BoxData<T,1,MEM>& a_psiCells,
    const State& a_WFace_L,
    const State& a_WFace_R,
    const BoxData<T,1,MEM>& a_deta,
    const BoxData<T,1,MEM>& a_adjDrDir,
    const BoxData<T,DIM,MEM>& a_ntrow,
    const Box& a_faceBarBox,
    int a_dir) const
{
  PR_TIME("BoxOp_EulerCubedSphere::glmMagneticFlux()");
  // Fourth-order face average and second-order face value of psi, exactly as
  // W and WBar are carried to faces.
  BoxData<T,1,MEM> psi = Stencil<T>::CellToFace(a_dir)(a_psiCells);
  BoxData<T,1,MEM> psiBar =
      Stencil<T>::CellToFace(a_dir,Side::Lo,2)(a_psiCells,a_faceBarBox);

  T halfCh = T(0.5)*m_glmCh;
  int dir = a_dir;
  // GLM Riemann value psi* = psi - (c_h/2)(B_nR - B_nL). The left and right
  // states coincide unless the limiter or Roe repair separated them. The
  // normal component is detA*W(B_dir)/|adj(A) row|.
  forallInPlace([] PROTO_LAMBDA(
      Var<T,1,MEM>& a_psi,
      const Var<T,NUMCOMPS,MEM>& a_L,
      const Var<T,NUMCOMPS,MEM>& a_R,
      const Var<T,1,MEM>& a_det,
      const Var<T,DIM,MEM>& a_n,
      T a_halfCh,
      int a_d)
    {
      const T norm = sqrt(a_n(0)*a_n(0) + a_n(1)*a_n(1) + a_n(2)*a_n(2));
      a_psi(0) -= a_halfCh*(a_R(iBX+a_d) - a_L(iBX+a_d))*a_det(0)/norm;
    },psi,a_WFace_L,a_WFace_R,a_deta,a_ntrow,halfCh,dir);

  // psi I contributes psi*N_d to the Cartesian magnetic flux, the same
  // identity-tensor product as the pressure force in primToMappedFlux:
  // <adjDr psi> adj(A)_d + (1/12) sum_t D_t(adjDr psiBar) D_t(adj(A)_d).
  BoxData<T,1,MEM> radialPsiBar = psiBar*a_adjDrDir;
  BoxData<T,1,MEM> average = _faceProduct(a_adjDrDir,psi,a_adjDrDir,psiBar,a_dir);
  const Box required = a_flux.box();
  if (!average.box().containsBox(required))
    throw std::runtime_error("GLM psi face product does not cover the flux box");
  BoxData<T,DIM,MEM> force(required, T(0));
  for (int transverse = 0; transverse < DIM; ++transverse)
  {
    if (transverse == a_dir) continue;
    const Stencil<T> difference = 0.5*Shift::Basis(transverse,1)
        - 0.5*Shift::Basis(transverse,-1);
    BoxData<T,1,MEM> dpsi = difference(radialPsiBar);
    BoxData<T,DIM,MEM> dn = difference(a_ntrow);
    if (!dpsi.box().containsBox(required) || !dn.box().containsBox(required))
      throw std::runtime_error("GLM psi transverse correction does not cover the flux box");
    for (int component = 0; component < DIM; ++component)
    {
      auto output = slice(force,component);
      output.incrementProduct(dpsi,slice(dn,component),T(1.0/12.0));
    }
  }
  for (int component = 0; component < DIM; ++component)
  {
    auto output = slice(force,component);
    output.incrementProduct(average,slice(a_ntrow,component));
  }
  auto fluxB = slice<T,NUMCOMPS,DIM,MEM>(a_flux,iBX);
  fluxB += force;
}

template<typename T, typename MAP, MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::glmPsiRate(
    BoxData<T,1,MEM>& a_rate,
    const BoxData<T,1,MEM>& a_minusJDivB,
    const BoxData<T,1,MEM>& a_dVolr,
    T a_ch) const
{
  PR_TIME("BoxOp_EulerCubedSphere::glmPsiRate()");
  const Box valid = a_rate.box();
  const Box source = valid.grow(1);
  if (!a_minusJDivB.box().containsBox(source) || !a_dVolr.box().containsBox(source))
    throw std::runtime_error("GLM psi rate needs -J div(B) and dVolr on one ghost layer");
  // J = detA*dVolr is separable, so <J> is the product of the two averages.
  BoxData<T,1,MEM> detA = CubedSphereShell::detA<T,MEM>(source,this->dx()[1],0);
  BoxData<T,1,MEM> J(source), quotientBar(source);
  forallInPlace([] PROTO_LAMBDA(
      Var<T,1,MEM>& a_J,
      Var<T,1,MEM>& a_q,
      const Var<T,1,MEM>& a_numerator,
      const Var<T,1,MEM>& a_det,
      const Var<T,1,MEM>& a_volume)
    {
      a_J(0) = a_det(0)*a_volume(0);
      a_q(0) = a_numerator(0)/a_J(0);
    },J,quotientBar,a_minusJDivB,detA,a_dVolr);
  T ch2 = a_ch*a_ch;
  // <N/J> = (<N> - (1/12) sum_d D_d(qbar) D_d(<J>))/<J> + O(h^4).
  BoxData<T,1,MEM> correction(valid, T(0));
  for (int d = 0; d < DIM; ++d)
  {
    BoxData<T,1,MEM> dq = Stencil<T>::Derivative(1,d)(quotientBar);
    BoxData<T,1,MEM> dJ = Stencil<T>::Derivative(1,d)(J);
    correction.incrementProduct(dq,dJ);
  }
  forallInPlace([] PROTO_LAMBDA(
      Var<T,1,MEM>& a_out,
      const Var<T,1,MEM>& a_numerator,
      const Var<T,1,MEM>& a_correction,
      const Var<T,1,MEM>& a_J,
      T a_ch2)
    {
      a_out(0) = a_ch2*(a_numerator(0) - a_correction(0)/T(12))/a_J(0);
    },a_rate,a_minusJDivB,correction,J,ch2);
}

template<typename T, typename MAP, MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::glmInverseWidths(
    BoxData<T,1,MEM>& a_inverseMin,
    BoxData<T,1,MEM>& a_inverseSum) const
{
  const Box bx = this->box();
  const T dxiR = this->dx()[0];
  const T dxiPerp = this->dx()[1];
  const int block = this->block();
  BoxData<T,DIM,MEM> Dr(bx), adjDr(bx);
  BoxData<T,1,MEM> radius(bx), dVolr(bx);
  radialMetrics(radius,Dr,adjDr,dVolr,bx);
  a_inverseMin.setVal(0);
  a_inverseSum.setVal(0);
  for (int dir = 0; dir < DIM; ++dir)
  {
    BoxData<T,1,MEM> adjDrDir = slice(adjDr,dir);
    BoxData<T,1,MEM> deta = CubedSphereShell::detA<T,MEM>(bx,dxiPerp,dir);
    BoxData<T,DIM,MEM> ntrow = CubedSphereShell::adjA<T,MEM>(bx,dxiPerp,block,dir);
    BoxData<T,1,MEM> width(bx);
    // The same physical widths that dtInv uses for the CFL condition.
    forallInPlace(f_dx,width,ntrow,adjDrDir,deta,dVolr,Dr,dxiPerp,dxiR,dir);
    forallInPlace([] PROTO_LAMBDA(
        Var<T,1,MEM>& a_min,
        Var<T,1,MEM>& a_sum,
        const Var<T,1,MEM>& a_width)
      {
        const T inverse = T(1)/a_width(0);
        a_sum(0) += inverse;
        if (inverse > a_min(0)) a_min(0) = inverse;
      },a_inverseMin,a_inverseSum,width);
  }
}

template<typename T, typename MAP, MemType MEM>
inline void
BoxOp_EulerCubedSphere<T,MAP,MEM>::fillPsiRadialBoundaries(
    MBLevelBoxData<T,1,MEM>& a_psi)
{
  PR_TIMERS("BoxOp_EulerCubedSphere::fillPsiRadialBoundaries()");
  const auto& layout = a_psi.layout();
  const bool zeroInner = ParseInputs::get_glm_psi_inner_bc() == 1;
  for (auto index : layout)
  {
    const Box block = layout.getBlock(layout.block(index)).domain().box();
    auto& data = a_psi[index];
    const Box storage = data.box();
    for (int side = 0; side < 2; ++side)
    {
      const int edge = side == 0 ? block.low()[0] : block.high()[0];
      const int layers = side == 0 ? edge - storage.low()[0]
                                   : storage.high()[0] - edge;
      if (layers <= 0) continue;
      // The edge layer already holds its angular ghosts, so the copies also
      // fill the radial/angular corners.
      Point low = storage.low(), high = storage.high();
      low[0] = edge;
      high[0] = edge;
      const Box layer(low,high);
      BoxData<T,1,MEM> source(layer);
      data.copyTo(source);
      if (side == 0 && zeroInner) source.setVal(0);
      for (int i = 1; i <= layers; ++i)
        source.copyTo(data,layer,Point::Basis(0)*(side == 0 ? -i : i));
    }
  }
}
