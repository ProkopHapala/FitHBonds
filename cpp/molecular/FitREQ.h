/// === AUTO-DOC BEGIN ===
/// @file FitREQ.h
/// @brief Fitting non-covalent interaction parameters (R, E, Q, H) for molecular force fields
///        with electron-pair (epair) short-range corrections, using both variational optimization
///        and linear least-squares fitting of polynomial basis functions.
///
/// **Physical model.** Each atom type has a Quat4d REQH = (R, E, Q, H) parameter vector:
/// - **R** = van der Waals radius (sum gives pair equilibrium distance R0 = Ri + Rj)
/// - **E** = well depth (product gives pair well depth E0 = Ei * Ej)
/// - **Q** = partial charge (Coulomb interaction Q*Qj/r)
/// - **H** = H-bond / softness correction (product Hi*Hj modifies the Morse well shape)
///
/// The baseline pair energy is Morse + Coulomb: E = E0*[(1+H)*e² - 2e] + Qi*Qj*C/r,
/// where e = exp(-kMorse*(r-R0)). Electron pairs are virtual sites placed at distance
/// Lepairs from their host atom along the bond direction; they carry charge Qep and
/// interact with real atoms on the opposing fragment via Coulomb + short-range (SR) terms.
///
/// **Two classes of epair SR correction.** The sign of `epairBasisType` selects which:
/// - **> 0 (linear):** Polynomial basis φ_p(r) = f(r)^(p+2), p = 0..npow-1.
///   REQH components are *linear coefficients* — amenable to linear least-squares fitting
///   via streamed normal equations (A^T W A, A^T W b). Powers start at 2 for C1 continuity
///   at the cutoff Rc: both f(Rc) = 0 and f'(Rc) = 0, so the correction vanishes smoothly.
/// - **< 0 (nonlinear):** Width-dependent functions (Gaussian, exponential, fcLorentz).
///   REQH.x = width w, REQH.w = amplitude factor H (product with partner's w gives total H).
///   The width w is a *nonlinear* parameter — cannot be fitted by linear least squares.
///   These are the legacy getSR/getSR2 functions, preserved for backward compatibility
///   and variational optimization (gradient descent on w and H).
///
/// **Key design decision: REQH dual semantics.** The same Quat4d array carries different
/// physical meaning depending on epairBasisType. For linear basis, REQH = [c0, c1, c2, c3]
/// are polynomial coefficients. For nonlinear, REQH = [w, _, _, H] where w is the decay
/// width and H is the amplitude. This avoids separate parameter arrays but requires
/// the caller to know which mode is active. The branching happens in getEpairSR() and
/// in the derivative accumulation at each call site.
///
/// **imodel dispatch.** imodel selects the energy evaluation function:
/// - imodel=2: MorseQH2 (no epair SR, epairs only contribute Coulomb)
/// - imodel=5: MorseQ_SR (epair SR corrections via getEpairSR, used for GUI visualization)
/// - imodel=3,6: LJ variants with SR. The _SR suffix marks functions that handle epairs.
///
/// **Caveat: getEs(bDOFtoTypes=False).** When calling from Python with bDOFtoTypes=False,
/// typeREQs is used directly without syncing from the DOF array. This means Python code
/// must write to typeREQs (via setTypeToDOFs or direct array assignment) before calling
/// getEs, otherwise stale parameters are used. The GUI's evaluate() method does this.
///
/// **Caveat: H sign convention.** H = REQi.w * REQj.w is clamped to ≤ 0 (attractive only).
/// The factor sH = (H < 0 ? 1 : 0) gates the H-derivative, so if either partner has w=0,
/// the H correction vanishes entirely. For nonlinear epair basis, this means both the
/// epair type AND the atom type must have nonzero w for any SR correction to appear.
/// === AUTO-DOC END ===

#ifndef FitREQ_h
#define FitREQ_h

#include <vector>
#include "Vec3.h"
#include "quaternion.h"
//#include "NBFF.h"
#include "Atoms.h"
#include "MMFFparams.h"
#include "Forces.h"

#include "MMFFBuilderBase.h"
#include "functions.h"

#include "IO_utils.h"

//#include "MolecularDatabase.h"

//#define IF_DEBUG 1 
//#include "OptRandomWalk.h"

void savexyz(const char* fname, Atoms* A, Atoms* B, const char* comment=0, const char* mode="w" ){ 
    FILE* fout = fopen( fname, mode);
    if(fout==0){ printf("cannot open '%s' \n", fname ); exit(0);}
    int n=0;
    if(A)n+=A->natoms;
    if(B)n+=B->natoms;
    fprintf(fout,"%i\n", n);
    if(comment){ fprintf(fout,"%s\n", comment ); }else{ fprintf(fout, "comment\n", n); };
    if(A)A->atomsToXYZ(fout);
    if(B)B->atomsToXYZ(fout);
    fclose(fout);
}

/// Rigid transform: rotate around `unshift` then translate by `shift`.
/// Used to place fragment B at a given distance/angle relative to fragment A
/// when generating rigid-body scan samples.
void rigid_transform( Vec3d shift, Vec3d* unshift, Vec3d dir, Vec3d up, int n, Vec3d* pin, Vec3d* pout ){ 
    Mat3d M;
    M.c=dir;
    M.b=up;
    M.a.set_cross( dir, up );
    for(int i=0; i<n; i++){
        Vec3d p,p0=pin[i];
        if(unshift)p0.sub(*unshift);
        M.dot_to_T( p0, p );
        p.add(shift);
        pout[i]=p;
    }
}

/// Legacy exponential SR: E = H * exp(-r/w). Nonlinear in w — used when epairBasisType = -2.
/// This is the original epair short-range correction before the linear polynomial basis.
inline double getSR( double r, double Hij, double w, double& dEdH, double& dEdw ){
    double iw = 1.0/w;
    double u  = r*iw; 
    dEdH = exp( -u );
    dEdw = dEdH*u*iw * Hij;
    //dEdH = exp( -u*u );
    return Hij * dEdH;
    // if( r<w ){
    //     return Hij;
    // }else{
    //     return 0.0;
    // }
}

/// Legacy Gaussian SR: E = H * exp(-(r/w)²). Nonlinear in w — used when epairBasisType = -1.
/// This was the default epair correction before the linear polynomial basis was introduced.
inline double getSR2( double r, double Hij, double w, double& dEdH, double& dEdw ){
    //printf( "getSR2();" );
    double iw = 1.0/w;
    double u  = r*iw; 
    dEdH = exp( -u*u );
    dEdw = dEdH*2*u*u*iw * Hij;
    return Hij * dEdH;
}

struct AddedData{
    int    nep  =0;      // number of electron pairs
    Vec2i* bs   =0;      // bonds between electron pairs and host atoms  (host_atom_index, epair_index)
    Vec3d* dirs =0;      // directions of electron pairs
    int*   host = 0;       // [natoms]  Index of host atom for electron pairs (-1 for non-electron-pair atoms)
    Vec3d* dpos = 0;       // [nep] epair displacement δ from rigid anchor (flexible-epair relaxation); null => rigid

    // New members for H-bond optimization
    double  Emodel0     = NAN;     // Static model energy without H-bond corrections
    int     HBna        = 0;       // Number of atoms with significant H-bond corrections
    int     HBn0        = -1;      // Split point between fragment 1 and 2 in HB-filtered arrays
    int*    HBtoFit     = 0;       // [natom] for each old atom, the index of atom in the fitted array [HBna], -1 if not fitted
    int*    HBatomsInd  = 0;       // [HBna]  original index of this fitted atom 
    //int*    HBatomsHost = 0;       // [HBna]  Index of host atom for electron pairs (-1 for non-electron-pair atoms)
    //int*    HBatomsType = 0;       // [HBna]  Positions of H-bond corrected atoms
    //Vec3d*  HBatomsPos  = 0;       // [HBna]  Positions of H-bond corrected atoms
    //Quat4d* HBatomsREQs = 0;       // [HBna]  REQ parameters of H-bond corrected atoms
    //int*    host = 0;       // [natoms]  Index of host atom for electron pairs (-1 for non-electron-pair atoms)
    //int*    type = 0;       // [natoms]  Positions of H-bond corrected atoms
    Quat4d* REQs = 0;       // [natoms]  REQ parameters of H-bond corrected atoms

    //AddedData() = default;
    //AddedData(int natoms, int nhb) {    realloc(natoms, nhb);}

    void reallocHB(int natoms, int nhb) {
        //printf( "reallocHB(%i, %i) \n", natoms, nhb );
        HBna = nhb;
        // _realloc0( bs,   natoms, Vec2i{-1,-1} );
        // _realloc0( dirs, natoms, Vec3dNAN );
        if(nhb==0) return;
        _realloc0( HBtoFit, natoms, -1 );
        //_realloc0( host,    natoms, -1 );
        _realloc0( REQs,    natoms, Quat4dNAN );
        _realloc0( HBatomsInd, nhb, -1 );
        // _realloc0( HBatomsHost, nhb, -1 );
        // _realloc0( HBatomsType, nhb, -1 );
        // _realloc0( HBatomsREQs, nhb, Quat4dNAN );
        //_realloc0( HBatomsPos,  nhb, Vec3dNAN );
    }

    void deallocHB() {
        // _dealloc( bs   );
        // _dealloc( dirs );
        if(HBna==0) return;
        _dealloc( HBtoFit     );
        //_dealloc( host );
        _dealloc( REQs );
        _dealloc( HBatomsInd  );
        //_dealloc( HBatomsHost );
        //_dealloc( HBatomsType );
        //_dealloc( HBatomsPos  );
        //_dealloc( HBatomsREQs );

    }

    void fill_host(){
        // Debug: rebuild host from bs and print mapping
        //if(host){ for(int i=0;i<HBna;i++){ /*HBna may be 0; ignore*/ } }
        //if(bs==0 || host==0){ printf("AddedData::fill_host(): bs or host is null (bs=%p host=%p) nep=%d\n", (void*)bs, (void*)host, nep ); return; }
        //printf("AddedData::fill_host(): nep=%d\n", nep);
        for(int i=0; i<nep; i++){
            Vec2i b = bs[i];
            //printf("  bs[%d] host=%d epair=%d\n", i, b.x, b.y);
            host[b.y] = b.x;
        }
    }

    //~AddedData() {dealloc();}

};

// ================================
// ====   class    FitREQ       ====
// =================================

/// @class FitREQ
/// @brief Fitting non-covalent interaction parameters (REQH) for molecular force fields
///        with electron-pair corrections, supporting both variational and linear-least-squares optimization.
///
/// **Architecture.** The class maintains a global state machine: atom types are loaded once,
/// then training samples (rigid-body scan frames) are loaded as Atoms objects. Each sample
/// has two fragments (atoms[0..n0) and atoms[n0..natoms)) with cross-fragment pair interactions.
/// Electron pairs are virtual sites appended after real atoms; their host is tracked by
/// AddedData::host[i] ≥ 0.
///
/// **Two optimization pathways.**
/// - **Variational (gradient descent):** evalSample() computes E and dE/dREQH for all atoms,
///   accumulated into fREQs. The optimizer (damped velocity Verlet) moves DOFs along -fREQs.
///   Works for both linear and nonlinear basis types, since getEpairSR returns dE/dcoef
///   regardless of whether the coefficient is a linear polynomial weight or a nonlinear width.
/// - **Linear least-squares:** buildNormalEqs_Epair() streams the normal equations
///   A^T W A x = A^T W b without ever forming the design matrix A. Each sample contributes
///   a phi vector (basis evaluations at epair-atom distances) and a residual b = Eref - Ebase.
///   Only works for linear basis (epairBasisType > 0). The solution x gives optimal coefficients
///   that are then written back to typeREQs as the epair type's REQH components.
///
/// **DOF ↔ typeREQs bidirectional mapping.** DOFs are the free variables the optimizer moves;
/// typToREQ[ityp] maps each type to 4 DOF indices (or -1 if frozen). DOFsToTypes() pushes
/// DOF values into typeREQs; typesToDOFs() pulls typeREQs back into DOFs. The Python GUI
/// bypasses this by writing typeREQs directly (bDOFtoTypes=False), which is faster for
/// interactive parameter sweeping but means DOFs and typeREQs can diverge.
///
/// **Regularization.** Each DOF has a harmonic restoring potential (K0 at x0, Klo at xlo,
/// Khi at xhi) to keep parameters physical. This is added to the variational force, not
/// to the linear fit — the linear fit uses a diagonal Tikhonov prior instead.
class FitREQ { public:
    
    //NBFF* nbff;
    int nDOFs=0,ntype=0,nbatch=0;
    int imodel   =1;
    int iparallel=0;
    alignas(32) Quat4d*    typeREQs      =0; // [ntype] parameters for each type
    alignas(32) Quat4d*    typeREQsMin   =0; // [ntype] equlibirum value of parameters for regularization 
    alignas(32) Quat4d*    typeREQsMax   =0; // [ntype] equlibirum value of parameters for regularization 
    
    alignas(32) Quat4d*    typeREQs0     =0; // [ntype] equlibirum value of parameters for regularization
    alignas(32) Quat4d*    typeREQs0_low =0; // [ntype] equlibirum value of parameters for regularization (lower wall)
    alignas(32) Quat4d*    typeREQs0_high=0; // [ntype] equlibirum value of parameters for regularization (upper wall)

    alignas(32) Quat4d*    typeKreg      =0; // [ntype] regulatization stiffness
    alignas(32) Quat4d*    typeKreg_low  =0; // [ntype] regulatization stiffness (lower wall)
    alignas(32) Quat4d*    typeKreg_high =0; // [ntype] regulatization stiffness (upper wall)

    alignas(32) Quat4i*    typToREQ      =0; // [ntype] map each unique atom type to place in DOFs;
    // alignas(32)  Vec2i* DOFtoTyp; // Maps DOF index to (type_index, component)
    // alignas(32)  Vec3d* DOFregX;  // regularization positions (xmin,x0,xmax) for each DOF
    // alignas(32)  Vec3d* DOFregK;  // regularization stiffness (Kmin,K0,Kmax) for each DOF

    std::vector<Vec2i> DOFtoTyp;  // Maps DOF index to (type_index, component)
    std::vector<Vec3d> DOFregX;   // regularization positions (xmin,x0,xmax) for each DOF
    std::vector<Vec3d> DOFregK;   // regularization stiffness (Kmin,K0,Kmax) for each DOF
    std::vector<Vec2d> DOFlimits;   // limits (xmin,xmax) for each DOF
    std::vector<double> DOFinvMass;   // inverse mass for each DOF ( for dynamical relaxation )

    alignas(32) double*   DOFs =0;       // [nDOFs]
    alignas(32) double*   fDOFs=0;       // [nDOFs]
    alignas(32) double*   vDOFs=0;       // [nDOFs]
    alignas(32) double*   DOFs_old =0;   // [nDOFs]
    alignas(32) double*   fDOFs_old=0;   // [nDOFs]
    alignas(32) Vec2d*    fDOFbounds=0; // [nDOFs] minimum and maximum value of fDOFs over all samples

    alignas(32) double*   sample_fdofs = 0; // [nDOFs*nsamples] - arrays for parallelization to avoid atomic-write conflicts

    bool  bEvalJ          = false;    // Should we evaluate variational derivatives on Fregment J 
    bool  bWriteJ         = false;    // Should we write variational derivatives to Fregment J ( inner loop over j )
    bool  bCheckRepulsion = false;    // Should we check maximum repulsion (EijMax) inside inner loop over j for each sample atoms ?
    bool  bRegularize     = true;     // Should we apply additional regularization forces to otimizer ( beside the true variational forces from inter-atomic forcefield ? )
    bool  bAddRegError    = true;     // Should we add regularization error to total error ?
    bool  bEpairs         = true;     // Should we add electron pairs to the molecule ?
    bool  bEpairDistByType = false;   // Should we use different electron pair distances for different atom types ?
    //bool  bOptEpR = false;          // Should we optimize electron pair distance (from host atom) ?
    bool  bBroadcastFDOFs = false;    // Should we broadcast fDOFs (each sample to its own chunk of memory) to prevent atomic-write conflicts ?
    bool  bUdateDOFbounds = true;     // Should we update fDOFbounds after each sample ?
    bool  bClearDOFboundsEpoch = false; // Should we clear fDOFbounds after each epoch ?
    bool  bEvalOnlyCorrections = false;  // Split evaluation and optimization to Emodel0 and Ecorrection (where only Ecorrection is updated every iteration)

    bool  buseTypeQ = false;    // Use type-based charges instead of per-atom charges from XYZ file

    // what to do with samples with E>EmodelCut ?
    bool bListOverRepulsive    = true;   // Should we list overrepulsive samples? 
    bool bSaveOverRepulsive    = false;  // Should we save overrepulsive samples to .xyz file?
    bool bPrintOverRepulsive   = true;   // Should we print overrepulsive samples? 
    bool bDiscardOverRepulsive = true;   // Should we discard overrepulsive samples? ( i.e. ignore them as training examples )
    bool bWeightByEmodel       = true;   // Should we weight samples by their model energy ?
    std::vector<int> overRepulsiveList;  // List of overrepulsive samples indexes (for recent epoch)
    char* fname_overRepulsive  = "overRepulsive.xyz";

    bool bPrintDOFs     = false;
    bool bPrintfDOFs    = true;
    bool bPrintBeforReg = true;
    bool bPrintAfterReg = false;

    bool bUpdateHostCharge = true;

    double r_safe = 1e-4;  ///< softening to avoid 1/r singularity when epair overlaps atom (r=0)

    bool bSaveSampleToXYZ = false;
    char* xyz_out         = "out.xyz";

    std::vector<int> typesPresent;
    std::vector<int> fittedTypes;
    /// @brief Per-type-pair column offset for epair correction coefficients in the linear fit
    /// Used by buildPairFits() to map (epairType, atomType) -> contiguous column block in phi[]
    struct PairFit{ int epairCol=-1; };
    std::vector<PairFit> pairFits;
    int nPairCols = 0; ///< total number of linear correction columns across all type pairs
    std::vector<Vec2d> typeKep;   ///< [ntype] per-epair-type stiffness (kpar,kperp) [eV/A^2] in the epair local frame; k<=0 => epair stays rigid (not relaxed)

    // parameters
    int    iWeightModel    = 1;    // weight of model energy 1=linear, 2=cubic_smooth_step  
    double EmodelCut       = 10.0; // sample model energy when we consider it too repulsive and ignore it during fitting
    double EmodelCutStart  = 5.0;  // sample model energy when we start to decrease weight in the fitting  
    double invWsum         = 1.0;

    //double kMorse          = 1.4;
    //double kMorse          = 1.5;
    //double kMorse          = 1.6;
    //double kMorse          = 1.7;
    double kMorse            = 1.8;
    double Lepairs           = 1.0;
    double linearEpairCutoff = 3.0;   ///< Rc: cutoff radius for polynomial basis. Beyond Rc, φ=0 (compact support).
    int epairBasisType = 1;  ///< Sign selects basis class: >0 = linear polynomial (1=polyExp, 2=polyGauss, 3=smoothstep), <0 = nonlinear width-dependent (-1=gauss, -2=exp, -3=fcLorentz)
    int epairBasisPow  = 2;  ///< Linear: number of basis functions (powers 2..npow+1). Nonlinear: unused (single function).
    int epairPowScheme = 0;  ///< Power iteration: 0=sequential (fp*=f → 2,3,4,5...), 1=doubling (fp*=fp → 2,4,8,16...)
    

    // check pairwise repulsion betwee atoms within one sample
    double EijMax    = 5.0;
    int isamp_debug  = 0;
    int iBadFound    = 0; 
    int nBadFoundMax = 10;

    double*  weights = 0; // [nbatch] scaling importaince of parameters

    std::vector<Atoms*> samples;    // ToDo: would be more convenient to store Atoms* rather than Atoms

    // Persistent atom positions after fillTempArrays (for Python to read)
    // Allocated as [nbatch * natoms_max * 3] flattened, set by reallocAposPersist
    double* apos_persist = 0;
    int    natoms_max    = 0;   // max natoms across all samples
    bool   bPersistApos  = false; // if true, fillTempArrays writes to apos_persist

    void clearSamples(){
        for(int i=0; i<samples.size(); i++){ delete samples[i]; }
        samples.clear();
        nbatch = 0;
        _dealloc( apos_persist );
        natoms_max = 0;
    }

    MM::BuilderBase builder;
    MMFFparams* params=0; 

    // New members for H-bond optimization
    

// =================================
// =========== Functions ===========
// =================================

/**
 * @brief Allocate persistent apos buffer for all samples.
 * Call after loadXYZ (when samples.size() is known).
 * Finds max natoms across all samples and allocates [nbatch * natoms_max * 3].
 */
void reallocAposPersist(){
    natoms_max = 0;
    for(int i=0; i<samples.size(); i++){
        if(samples[i]->natoms > natoms_max) natoms_max = samples[i]->natoms;
    }
    int n = samples.size() * natoms_max * 3;
    _realloc0( apos_persist, n, 0.0 );
    bPersistApos = true;
}

/**
 * @brief Reallocates the DOFs (degrees of freedom) array to the given size. affects the size of the fDOFs and vDOFs arrays as well.
 * 
 * @param nDOFs_ The new size of the DOFs array.
 */
void realloc_DOFs( int nDOFs_ ){
    //nDOFs=nR+nE+nQ;
    nDOFs=nDOFs_;
    _realloc0(  DOFs, nDOFs, 0.0 );
    _realloc0( fDOFs, nDOFs, 0.0 );
    _realloc0( vDOFs, nDOFs, 0.0 ); 
    _realloc0(  DOFs_old,  nDOFs, 0.0 );
    _realloc0( fDOFs_old,  nDOFs, 0.0 );
    _realloc0( fDOFbounds, nDOFs, Vec2dZero );
    //Rs=DOFs;Es=DOFs+nR;Qs=DOFs+nR+nE;
    //fRs=fDOFs;fEs=fDOFs+nR;fQs=fDOFs+nR+nE;
}

void initDOFs(){
    for (int iDOF=0; iDOF<nDOFs; iDOF++) {
        double xstart = DOFregX[iDOF].y;
        DOFs[iDOF] = xstart;
        fDOFs[iDOF] = 0.0;
        vDOFs[iDOF] = 0.0;
    }
}

void realloc_sample_fdofs(){
    _realloc0( sample_fdofs, nDOFs*samples.size(), 0.0 );
}


void initTypeParamsFromDOFs() {
    for (int iDOF=0; iDOF<nDOFs; iDOF++) {
        Vec2i rt = DOFtoTyp[iDOF];
        int ityp = rt.x;
        int comp = rt.y;
        typToREQ[ityp].array[comp] = iDOF;
        double xstart = DOFregX[iDOF].y;
        if(verbosity>0) printf("ityp=%i comp=%i iDOF=%i xstart=%g\n", ityp, comp, iDOF, xstart);
        typeREQs      [ityp].array[comp] = xstart;  // Initialize with xstart
        typeREQs0     [ityp].array[comp] = xstart;
        typeREQsMin   [ityp].array[comp] = DOFlimits[iDOF].x;
        typeREQsMax   [ityp].array[comp] = DOFlimits[iDOF].y;
        typeREQs0_low [ityp].array[comp] = DOFregX  [iDOF].x;
        typeREQs0_high[ityp].array[comp] = DOFregX  [iDOF].z;
        typeKreg_low  [ityp].array[comp] = DOFregK  [iDOF].x;
        typeKreg_high [ityp].array[comp] = DOFregK  [iDOF].z;
    }
}

int initAllTypes(){
    ntype = params->atypes.size();
    if(verbosity>0)printf( "FitREQ::initAllTypes() ntype=%i \n", ntype );
    reallocTypeParams(ntype);
    for(int i=0; i<ntype; i++){
        Quat4d tREQH = Quat4d{ params->atypes[i].RvdW, sqrt(params->atypes[i].EvdW), params->atypes[i].Qbase, params->atypes[i].Hb };
        typeREQs [i] = tREQH;
        typeREQs0[i] = tREQH;
    }
    fittedTypes.resize(ntype);  for(int i=0; i<ntype; i++){ fittedTypes[i]=0; }  // initialize all types as not fitted
    return ntype;
}

void reallocTypeParams(int ntype_) {
    ntype = ntype_;
    _realloc0( typToREQ,       ntype_, Quat4iMinusOnes );
    _realloc0( typeREQs,       ntype_, Quat4dZero );
    _realloc0( typeREQs0,      ntype_, Quat4dZero );
    _realloc0( typeREQsMin,    ntype_, Quat4dmin );
    _realloc0( typeREQsMax,    ntype_, Quat4dmax );
    _realloc0( typeREQs0_low,  ntype_, Quat4dZero );
    _realloc0( typeREQs0_high, ntype_, Quat4dZero );
    _realloc0( typeKreg_low,   ntype_, Quat4dZero );
    _realloc0( typeKreg,       ntype_, Quat4dZero );
    _realloc0( typeKreg_high,  ntype_, Quat4dZero );
    typeKep.assign( ntype_, Vec2d{0.0,0.0} );  // (kpar,kperp)=0 => epair not flexible (rigid)
}

void reduce_sample_fdofs(){
    int nsamples = samples.size();
    for(int j=0; j<nDOFs; j++){ fDOFs[j] = 0.0; }
    for(int i=0; i<nsamples; i++){
        double* fs = sample_fdofs + i*nDOFs;
        for(int j=0; j<nDOFs; j++){ fDOFs[j] += fs[j]; }
    }
}

void printTypeParams( bool bOnlyPresent=true ){
    printf("printTypeParams():\n");
    int needNtype = params->atypes.size();
    if( (typeREQs==nullptr) || (ntype < needNtype) ){
        printf("  WARNING: typeREQs not initialized (ntype=%d < need=%d). Skipping.\n", ntype, needNtype);
        return;
    }
    bool bCounted = typesPresent.size() > 0;
    for(int i=0; i<needNtype; i++){
        int ncount = -1;
        if(bCounted){
            ncount = typesPresent[i];
            if( bOnlyPresent && (ncount==0) ){ continue; }
        }
        Quat4d tREQH = typeREQs[i]; 
        printf("type %3i %-8s count: %6i REQH: %10.3f %10.3f %10.3f %10.3f \n", i, params->atypes[i].name, ncount, tREQH.x, tREQH.y, tREQH.z, tREQH.w );
    }
}

void countTypesPresent( ){
    typesPresent.resize( params->atypes.size() );
    for( int it=0; it<typesPresent.size(); it++ ){ typesPresent[it]=0; }
    int nsamples = samples.size();
    for( int isamp=0; isamp<nsamples; isamp++ ){
        const Atoms* atoms = samples[isamp];
        for(int i=0; i<atoms->natoms; i++){
            int ityp = atoms->atypes[i];
            typesPresent[ityp]+=1;
        }
    }
}

double updateWeightsSum(){
    double wsum = 0.0;
    int nsamples = samples.size();
    if(weights==0){
        wsum=nsamples;
    }else{
        for(int i=0; i<samples.size(); i++){ wsum += weights[i]; }
    }
    invWsum = 1.0/wsum;
    printf("updateWeightsSum() nsamples=%i sum=%g invWsum=%g \n", samples.size(), wsum, invWsum );
    return wsum;
}

int loadWeights( const char* fname ){
    FILE* fin = fopen( fname, "r" );
    if(fin==0){ printf("cannot open '%s' \n", fname ); exit(0);}
    const int nline=1024;
    char line[1024];
    int n = 0;
    while( fgets(line, nline, fin) ){
        double w;
        sscanf( line, "%g\n", &w ); 
        n++;
    }
    fseek( fin, 0, SEEK_SET );
    _realloc( weights, n );
    int i = 0;
    while( fgets(line, nline, fin) ){
        double w;
        sscanf( line, "%g\n", &w ); 
        weights[i]=w;
        i++;
    }
    fclose(fin);
    return n;
}

/**
 * @brief Load DOF selection from new format file that specifies individual degrees of freedom per type
 * Format: typename comp Min Max xlo xhi Klo Khi xstart
 * where:
 * - typename: Atom type name (e.g. "N_3", "H_O")
 * - comp: Which component (0=R, 1=E, 2=Q, 3=H) 
 * - Min/Max: Hard limits on parameter value
 * - xlo/xhi: Regularization targets
 * - Klo/Khi: Regularization constants
 * - xstart: Initial value
 * @return Number of DOFs loaded
 */
int loadDOFSelection( const char* fname ){
    initAllTypes();
    if(verbosity>0) printf("loadDOFSelection() fname=%s\n", fname);
    FILE* fin = fopen( fname, "r" );
    if(fin==0){ printf("cannot open '%s' \n", fname ); exit(0);}
    const int nline=1024;
    char line[1024];
    char at_name[8];
    //              at_name,comp, xmin,xmax, xlo,xhi, klo,khi, K0,       xstart     invMass     
    int nw_min    = 1 + 1 + 2 + 2 + 2 +1;
    int nw_xstart = nw_min + 1;
    DOFtoTyp .clear();
    DOFregX  .clear();
    DOFregK  .clear();
    DOFlimits.clear();
    DOFinvMass.clear();
    int iDOF = 0;
    while( fgets(line, nline, fin) ){
        if(line[0]=='#')continue;
        int comp;
        double xmin, xmax, xlo, xhi, klo, khi, K0, xstart, invMass;
        int nw = sscanf( line, "%s %i %lf %lf %lf %lf %lf %lf %lf %lf %lf",  at_name, &comp, &xmin, &xmax, &xlo, &xhi, &klo, &khi, &K0, &xstart, &invMass );
        if(nw < nw_min){ printf("ERROR in loadDOFSelection(): expected min. %i words, got %i in line '%s'\n", nw_min, nw, line); exit(0); }
        int ityp = params->getAtomType(at_name);
        if(ityp < 0){  printf("ERROR in loadDOFSelection(): unknown atom type %s\n", at_name); exit(0); }
        // Add new DOF
        fittedTypes[ityp] = 1;
        if(nw<nw_xstart){ 
            printf("iDOF: %i %8s.%i xstart missing (nw=%i) => xstart=%g \n", iDOF, at_name, comp, nw, typeREQs0[ityp].array[comp]  );
            xstart = typeREQs0[ityp].array[comp]; 
        }
        if (nw<nw_xstart+1){ printf("iDOF: %i %8s.%i invMass missing (nw=%i) => invMass=%g \n", iDOF, at_name, comp, nw, 1.0 ); invMass = 1.0; }
        DOFtoTyp .push_back( {ityp, comp}       );
        DOFregX  .push_back( {xlo, xstart, xhi} );
        DOFregK  .push_back( {klo, K0,     khi} );
        DOFlimits.push_back( {xmin, xmax}       );
        DOFinvMass.push_back( invMass           );
        if(verbosity>0)
            printf( "DOF[%3i] %3i|%i %-8s %c  range(%g,%g) reg(x0=(%g,%g),K=(%g,%g)) xstart=%g invMass=%g\n",  iDOF, ityp,comp,  at_name, "REQH"[comp], xmin, xmax, xlo, xhi, klo, khi, xstart, invMass );
        iDOF++;
    }
    fclose(fin);
    realloc_DOFs( DOFtoTyp.size() );
    initDOFs();
    initTypeParamsFromDOFs();
    //DOFsToTypes();
    if(verbosity>0){
        printDOFsToTypes();
        printTypesToDOFs();
        printDOFregularization();
    }
    return nDOFs;
}

// Deprecated, moved to MMFFBuilder::buildBondsAndEpairs()
// Atoms* addEpairs( Atoms* mol ){
//     builder.params = params;
//     builder.clear();
//     if(mol->lvec){ builder.lvec = *(mol->lvec); builder.bPBC=true; }
//     builder.insertAtoms(*mol);
//     //builder.printCappingTypes();
//     //builder.printAtomConfs(false, true );
//     builder.tryAddConfsToAtoms( 0, -1 );
//     builder.cleanPis();
//     if( builder.bPBC ){ 
//         builder.autoBondsPBC( -.5,  0      , mol->n0     ); // we should not add bonds between rigid and flexible parts
//         builder.autoBondsPBC( -.5,  mol->n0, mol->natoms ); 
//     }else{ 
//         builder.autoBonds( -.5,  0      , mol->n0     ); // we should not add bonds between rigid and flexible parts
//         builder.autoBonds( -.5,  mol->n0, mol->natoms ); 
//     }
//     //builder.printAtomConfs(false, true );
//     builder.checkNumberOfBonds( true, true );
//     builder.bDummyEpair = true;
//     builder.autoAllConfEPi( ); 
//     //builder.printAtomConfs(false, true );
//     builder.setPiLoop       ( 0, -1, 10 );
//     builder.addAllEpairsByPi( 0, -1 );  
//     builder.addSigmaHoles();     
//     //builder.printAtomConfs(false, true );
//     //exit(0);
//     return builder.exportAtoms(); 
// }




int initFittedAdata( Atoms* atoms, AddedData* adata, bool byType=true ) {
    //printf("initFittedAdata() isamp=%3i: ntypes=%3i natoms=%3i \n", samples.size(), fittedTypes.size(), atoms->natoms );
    int nfound  =  0;
    int nfound0 = -1;
    //for(int i=0; i<fittedTypes.size(); i++){ printf("initFittedAdata(): fittedTypes[%i]: %i %s \n", i, fittedTypes[i], params->atypes[i].name ); }
    // if( adata ){
    //     //printf("initFittedAdata(): nepairs=%i \n", adata->nep );
    //     for(int i=0; i<adata->nep; i++){ 
    //         //printf("initFittedAdata(): adata->bs[%i]: %i %i \n", i, adata->bs[i].x, adata->bs[i].y );
    //         Vec2i b=adata->bs[i]; adata->host[b.y] = b.x; 
    //     } // (host_atom_index, epair_index)
    // }
    if( adata ){ adata->fill_host(); }
    for(int ia=0; ia<atoms->natoms; ia++ ) {
        int ityp   = atoms->atypes[ia];
        Quat4d REQ = typeREQs[ ityp ];
        if( adata ){
            //printf( "initFittedAdata(): ia=%3i ityp=%3i %-8s fitted: %i \n", ia, ityp, params->atypes[ityp].name, fittedTypes[ityp] );
            //adata->host[ia] = adata->bs[ia].x;
            //adata->type[ia] = ityp;
            adata->REQs[ia] = REQ;
        }
        if( byType ){
            if( !fittedTypes[ityp] ) continue; 
        }else{
            if( fabs(REQ.w) < 1e-300 ) continue;
        }
        if( adata ){
           // DEBUG
            adata->HBtoFit    [ia    ] = nfound;
            adata->HBatomsInd [nfound] = ia;
            // adata->HBtoFit    [ia    ] = nfound;
            // adata->HBatomsInd [nfound] = ia;
            // adata->HBatomsHost[nfound] = adata->bs[ia].x;
            // adata->HBatomsType[nfound] = ityp;
            // adata->HBatomsPos [nfound] = atoms->apos[ia];
            // adata->HBatomsREQs[nfound] = REQ;
        }
        if( ia < atoms->n0 ) nfound0 = nfound;
        //printf( "initFittedAdata(): ia=%3i nfound=%i ityp=%3i %-8s  fitted: %i \n", ia, nfound, ityp, params->atypes[ityp].name, fittedTypes[ityp] );
        nfound++;
    }
    if( adata ){
        adata->HBna = nfound;
        adata->HBn0 = nfound0+1;
    }
    return nfound;
}

void printSampleFittedAtoms(int isamp){
    // prints only the fitted atoms from the sample
    //printf("printFittedAdata():\n");
    Atoms* atoms     = samples[isamp];
    AddedData* adata = (AddedData*) atoms->userData;
    int nFit = adata->HBna;
    int n0   = adata->HBn0;
    printf("printFittedAdata(isamp=%i): (natoms=%i,n0=%i) (HBna=%i,HBn0=%i) \n", isamp,   atoms->natoms, atoms->n0, nFit, n0 );
    for(int i=0; i<nFit; i++){
        int ia = adata->HBatomsInd[i];
        int it = atoms->atypes[ia];
        Quat4d REQ = adata->REQs[ia];
        //int it = adata->HBatomsType[i];
        //Quat4d REQ = adata->HBatomsREQs[i];
        printf("fit_atom: %3i ia: %3i frag: %i it: %3i %-8s REQ: %10.3e %10.3e %10.3e %10.3e \n", i, ia,  i>=n0, it, params->atypes[it].name, REQ.x, REQ.y, REQ.z, REQ.w );
    }
}

void printSampleFitSplit(int isamp){
    // print sample atoms showing which atoms are fitted
    //printf("printFittedAdata():\n");
    Atoms* atoms     = samples[isamp];
    AddedData* adata = (AddedData*) atoms->userData;
    int na   = atoms->natoms; 
    int n0   = atoms->n0;
    printf("printSampleFitSplit(isamp=%i): (natoms=%i,n0=%i) (HBna=%i,HBn0=%i) \n", isamp,   na, n0, adata->HBna, adata->HBn0 );
    for(int ia=0; ia<na; ia++){
        int it = atoms->atypes[ia];
        Quat4d REQ = adata->REQs[ia];
        printf("atom: ia: %3i frag: %i fitted: %3i it: %3i %-8s REQ: %10.3e %10.3e %10.3e %10.3e \n", ia, ia>=n0, adata->HBtoFit[ia], it, params->atypes[it].name, REQ.x, REQ.y, REQ.z, REQ.w );
    }
}

/**
 * @brief Process a molecular system by adding electron pairs and reordering atoms to maintain a specific structure
 * 
 * This function performs the following steps:
 * 1. Adds electron pairs to the molecular system using the builder
 * 2. Identifies root atoms and directions for electron pairs
 * 3. Reorders atoms to maintain the structure: Atoms(mol1), Epairs(mol1), Atoms(mol2), Epairs(mol2)
 * 4. Stores the electron pair data in the atoms' userData
 * 
 * @param atoms Input molecular system to process
 * @param fout Optional file pointer to write XYZ output (can be null)
 * @return void, but modifies atoms in place
 */
void addAndReorderEpairs(Atoms*& atoms) {
    //printf( "addAndReorderEpairs() samples.size()=%i \n", samples.size() );
    // Store original system information
    Atoms* bak = atoms;
    int n0bak  = bak->n0;        // Number of atoms in first molecule
    int natbak = bak->natoms;    // Total number of atoms before adding epairs
    int n1bak  = natbak - n0bak; // Number of atoms in second molecule
    double Ebak = bak->Energy;

    // Add electron pairs to the system
    // Ensure metadata is set before builder runs
    //atoms->n0     = bak->n0;
    //atoms->Energy = bak->Energy;
    //atoms = addEpairs(atoms);      // This modifies the builder's state
    builder.params = params;
    //printf("addAndReorderEpairs(): before buildBondsAndEpairs nat=%d n0=%d\n", atoms->natoms, atoms->n0);
    //atoms = builder.buildBondsAndEpairs(atoms, false, -1.35, false ); // by Ruff
    atoms = builder.buildBondsAndEpairs(atoms, false, -0.5,  true  );   // by Rvdw
    atoms->Energy = Ebak;
    //printf("addAndReorderEpairs(): after buildBondsAndEpairs nat=%d n0=%d\n", atoms->natoms, atoms->n0);
    //builder.checkNumberOfBonds(true, false);
    for(int i=0; i<natbak; i++){ atoms->charge[i] = bak->charge[i]; }
    // Electron pair atoms (added by builder) have uninitialized charges from _realloc
    // Epairs are dummy atoms — their charge is 0; H-bond interaction is controlled by
    // the H parameter in typeREQs, not by Coulomb charge. Zero them to prevent garbage.
    for(int i=natbak; i<atoms->natoms; i++){ atoms->charge[i] = 0.0; }
    // Get electron pair information from builder
    Vec2i* bs   =nullptr;    // electron pair bond { ia= Host_atom_index,  ja=Electron_Pair_Index }
    Vec3d* dirs =nullptr;    // direction of electron pair bond  (Builder will allocate bs,dirs internally )
    int nep_found = builder.listEpairBonds(bs, dirs);  // This uses builder's state from addEpairs
    printf("addAndReorderEpairs(): natbak=%d n0bak=%d atoms->natoms=%d nep_found=%d\n", natbak, n0bak, atoms->natoms, nep_found);
    if(nep_found <= 0) { printf("Warning: No electron pairs found\n"); return;  }
    //int ntypesTot = params->atypes.size();
    //bool fittedTypes[ ntypesTot ];
    // Store original bonds and directions before any reordering
    std::vector<Vec2i> bsbak;
    std::vector<Vec3d> dirsbak;
    bsbak  .reserve(nep_found);
    dirsbak.reserve(nep_found);
    for(int i=0; i < nep_found; i++){
        dirs[i].normalize();
        bsbak  .push_back(bs  [i]);
        dirsbak.push_back(dirs[i]);
        //printf("  initial bs[%d]: host=%d epair=%d\n", i, bs[i].x, bs[i].y);
    }
    // Initialize array marking which atoms are electron pairs
    // Start with all zeros; we will mark only final placed epair slots as 1
    int* isep = new int[atoms->natoms];
    for(int i=0; i < atoms->natoms; i++){ isep[i]=0; }
    // Make temporary copy for reordering
    Atoms bak2;
    bak2.copyOf(*atoms);
    // Process electron pairs for first molecule (mol1)
    int nE0 = 0;  // Number of epairs in first molecule (to be placed right after mol1 cores)
    for(int i=0; i<nep_found; i++) {
        if(bsbak[i].x < n0bak) {  // Check if root atom is in first molecule
            int j = n0bak + nE0;   // Target position for this epair
            int k = bsbak[i].y;    // Source position of this epair
            
            if(j < atoms->natoms && k < bak2.natoms) {  // Bounds check
                // Copy epair data to its new position
                atoms->apos[j]   = bak2.apos[k];
                atoms->atypes[j] = bak2.atypes[k];
                atoms->charge[j] = bak2.charge[k];
                // Sanity: the placed epair index j should be of dummy type 'E'
                //printf("    mol1 place epair at j=%d from old k=%d type(new)=%s type(old)=%s\n", j, k, params->atypes[atoms->atypes[j]].name, params->atypes[bak2.atypes[k]].name);
                if(params->atomTypeNames[ atoms->atypes[j] ][0] != 'E'){ printf("WARNING mol1 epair placement: j=%d has non-E type=%s (old k=%d type(old)=%s)\n", j, params->atypes[atoms->atypes[j]].name, k, params->atypes[bak2.atypes[k]].name);  }
                // Update bond and direction information
                if(nE0 < nep_found) {  // Bounds check
                    bs[nE0].x = bsbak[i].x;  // Root atom index stays same
                    bs[nE0].y = j;           // Update epair's new position
                    dirs[nE0] = dirsbak[i];
                    isep[j] = 1;
                    //printf("  mol1 map: i=%d oldE=%d -> newE=%d host=%d\n", i, k, j, bs[nE0].x);
                    nE0++;
                }
            }
        }
    }
    // Now set the split between mol1 and mol2: after core(mol1) + epairs(mol1)
    atoms->n0 = n0bak + nE0;
    int nE1 = atoms->natoms - natbak - nE0;  // Number of epairs in second molecule
    // Copy atoms from second molecule (mol2) right after mol1 epairs
    for(int i=0; i<n1bak; i++) {
        int j = atoms->n0 + i;     // Target position (after mol1 core + epairs)
        int k = n0bak + i;         // Source position (original mol2 core)
        if(j < atoms->natoms && k < bak2.natoms) {  // Bounds check
            atoms->apos[j]   = bak2.apos[k];
            atoms->atypes[j] = bak2.atypes[k];
            atoms->charge[j] = bak2.charge[k];
            isep[j] = 0; // core atoms are not epairs
        }
    }
    // Process electron pairs for second molecule (mol2)
    int iE = -1;
    for(int i=0; i<nep_found; i++) {
        if(bsbak[i].x >= n0bak) {  // Check if root atom is in second molecule
            iE++;
            int j = n0bak + nE0 + n1bak + iE;  // Target position for this epair
            int k = bsbak[i].y;                // Source position of this epair
            
            if(j < atoms->natoms && k < bak2.natoms && (nE0+iE) < nep_found) {  // Bounds check
                // Copy epair data to its new position
                atoms->apos[j]   = bak2.apos[k];
                atoms->atypes[j] = bak2.atypes[k];
                atoms->charge[j] = bak2.charge[k];
                // Sanity: the placed epair index j should be of dummy type 'E'
                if(params->atomTypeNames[ atoms->atypes[j] ][0] != 'E'){ printf("WARNING mol2 epair placement: j=%d has non-E type=%s (old k=%d type(old)=%s)\n", j, params->atypes[atoms->atypes[j]].name, k, params->atypes[bak2.atypes[k]].name);  }
                
                // Update bond and direction information
                bs  [nE0+iE].x = bsbak[i].x + nE0;  // Adjust root atom index
                bs  [nE0+iE].y = j;
                dirs[nE0+iE]   = dirsbak[i];
                isep[j] = 1;
                //printf("    mol2 place epair at j=%d from old k=%d type(new)=%s type(old)=%s\n", j, k, params->atypes[atoms->atypes[j]].name, params->atypes[bak2.atypes[k]].name);
            }
        }
    }

    int nbad = atoms->checkTypeInRange( params->atypes.size()-1, 1, true );
    if( nbad>0 ){ 
        printf("ERROR in FitREQ::addAndReorderEpairs() samples[%5i]->checkTypeInRange() return nbad=%i => exit()\n", nbatch, nbad ); 
        params->printTypesOfAtoms(atoms->natoms, atoms->atypes);
        params->printTypesOfAtoms(bak->natoms,   bak->atypes);
        
        exit(0); 
    }

    delete bak;

    // // Store electron pair relationships in AddedData
    // Debug dump: isep and types
    printf("  isep/type dump: ");
    for(int i=0;i<atoms->natoms;i++){
        if(isep[i]){ printf(" [i=%d %s]", i, params->atypes[atoms->atypes[i]].name); }
    }
    printf("\n");
    // Sanity: any isep[i]==1 must have type starting with 'E'
    for(int i=0;i<atoms->natoms;i++){
        if(isep[i]){
            if(params->atomTypeNames[ atoms->atypes[i] ][0] != 'E'){
                printf("WARNING: isep[%d]=1 but type=%s is not E\n", i, params->atypes[atoms->atypes[i]].name);
            }
        }
    }

    AddedData* data = new AddedData();
    atoms->userData = data;
    data->nep       = nep_found;
    data->bs        = bs;
    data->dirs      = dirs;   
    _realloc0( data->host, atoms->natoms, -1 );
    for(int i=0; i<nep_found; i++){
        data->host[bs[i].y] = bs[i].x;
        //printf("  store bs[%d]: host=%d epair(new)=%d -> host[epair]=%d\n", i, bs[i].x, bs[i].y, data->host[bs[i].y]);
    }
    // Print a quick summary of which indices are epairs and their host
    // for(int i=0; i<atoms->natoms; i++){ if(isep[i]){printf("    epair index %d host=%d\n", i, data->host[i]);}}
    //data->isep      = isep;
    if(bEvalOnlyCorrections){
        int naFit = initFittedAdata( atoms, 0 );  // first pass just count the number of fitted atoms
        data->reallocHB( atoms->natoms, naFit );  // then we can allocate the arrays
        initFittedAdata( atoms, data );           // second pass store the fitted atoms
    }
    //printf( "addAndReorderEpairs() DONE \n" );
    //return atoms;
}

/**
 * Loads XYZ file and creates Atoms objects for each molecule inside it. It saves the molecules to the "samples" vector.
 * Optionally adds electron pairs and outputs XYZ file with epairs.
 *
 * @param fname The name of the XYZ file to load.
 * @param bAddEpairs Flag indicating whether to add epairs to the loaded atoms.
 * @param bOutXYZ Flag indicating whether to output XYZ file with epairs.
 * @return The number of batches created.
 */
int loadXYZ( const char* fname, bool bAddEpairs=false, bool bOutXYZ=false ){
    printf( "FitREQ::loadXYZ(%s) bAddEpairs=%i bOutXYZ=%i\n", fname, bAddEpairs, bOutXYZ );
    printf( "FitREQ::loadXYZ params=%p\n", (void*)params );
    if(params==nullptr){
        printf("ERROR in FitREQ::loadXYZ: params==nullptr. Did you call loadTypes() before loadXYZ()?\n");
        fflush(stdout);
        exit(0);
    }
    FILE* fin = fopen( fname, "r" );
    if(fin==0){ printf("cannot open '%s' \n", fname ); exit(0);}
    const int nline=1024;
    char line[1024];
    char str_bak[1024];
    char at_name[8];
    // --- Open output file
    FILE* fout=0;
    if(bAddEpairs && bOutXYZ){
        sprintf(line,"%s_Epairs.xyz", fname );
        fout = fopen(line,"w");
    }
    int il   = 0;
    nbatch=0;
    Atoms* atoms=0;
    while( fgets(line, nline, fin) ){
        if      ( il==0 ){               // --- Read number of atoms
            int na=-1;
            sscanf( line, "%i", &na );
            if( (na>0)&&(na<10000) ){
                atoms = new Atoms(na);
            }else{ printf( "ERROR in FitREQ::loadXYZ() Suspicious number of atoms (%i) while reading `%s`  => Exit() \n", na, fname ); exit(0); }
        }else if( il==1 ){               // --- Read comment line ( read reference energy )
            int offset=0;
            sscanf( line, "%*s %*s %i %*s %lf %n", &(atoms->n0), &(atoms->Energy), &offset );
            strcpy(str_bak, line + offset);
            printf("sscanf comment %s | n:  %i E: %lf | %s\n", line, atoms->n0, atoms->Energy, str_bak);
        }else if( il<atoms->natoms+2 ){  // --- Road atom line (type, position, charge)
            double x,y,z,q;
            int nret = sscanf( line, "%s %lf %lf %lf %lf", at_name, &x, &y, &z, &q );
            //printf( ".xyz[%i] %s %lf %lf %lf %lf\n", il, at_name, x, y, z, q );
            if(nret<5){q=0;}
            int i=il-2;
            atoms->apos[i].set(x,y,z);
            atoms->atypes[i]=params->getAtomType(at_name);
            atoms->charge[i]=q;
        }
        il++;
        if( il >= atoms->natoms+2 ){    // ---- store sample atoms to batch
            if(bAddEpairs){ 
                addAndReorderEpairs(atoms);
            }else{
                AddedData* data = new AddedData();
                _realloc0( data->host, atoms->natoms, -1 );
                atoms->userData = data;
            }
            int nbad = atoms->checkTypeInRange( params->atypes.size()-1, 1, true );
            if( nbad>0 ){ 
                printf("ERROR in FitREQ::loadXYZ() samples[%5i]->checkTypeInRange() return nbad=%i => exit()\n", nbatch, nbad ); 
                params->printTypesOfAtoms(atoms->natoms, atoms->atypes);
                exit(0); 
            }
            samples.push_back( atoms );
            //if(fout){ writeSampleToFile(fout, (int)samples.size()-1, str_bak); }     // ouput for NonBondFitting.py on GPU
            if(fout){ writeSampleToFile(fout, (int)samples.size()-1, str_bak, true); } // Debug with Jmol
            
            //if(bEvalOnlyCorrections){ printFittedAdata( samples.size()-1 ); }
            il=0; nbatch++;
        }
    }
    if(fout)fclose(fout);
    fclose(fin);
    //init_types();
    countTypesPresent( );
    printTypeParams( true );
    return nbatch;
}

int export_Erefs( double* Erefs ){
    if(Erefs){ for(int i=0; i<nbatch; i++){ Erefs[i] = samples[i]->Energy; } }
    return nbatch;
}

void DOFsToTypes(){
    //printf( "DOFsToTypes() nDOFs: %i @DOFtoTyp=%p \n", nDOFs, DOFtoTyp );
    for(int i=0; i<nDOFs; i++){
        const Vec2i& rt = DOFtoTyp[i];
        //printf( "DOFsToType()[%3i] rt(%3i|%i) %8s.%c  %g \n", i, rt.x,rt.y,   params->atypes[rt.x].name,"REQH"[rt.y], DOFs[i] );
        typeREQs[rt.x].array[rt.y] = DOFs[i];
    }
}

void DOFsFromTypes(){
    for(int i=0; i<nDOFs; i++){
        const Vec2i& rt = DOFtoTyp[i];
        DOFs[i] = typeREQs[rt.x].array[rt.y];
    }
}

/**
 * @brief reads non-colvalent interaction parameter REQH(Rvdw,Evdw,Q,Hb) of given atom-type from aproprieate degrees of freedom (DOF) according to index stored in typToREQ[ityp]. If index of DOF is negative, the parameter is not read.  
 * @param ityp Index of the type
 */
inline void typeFromDOFs(int ityp){
    const Quat4i& tt = typToREQ[ityp];
    Quat4d& REQ      = typeREQs[ityp];
    if(tt.x>=0)REQ.x = DOFs[tt.x];
    if(tt.y>=0)REQ.y = DOFs[tt.y];
    if(tt.z>=0)REQ.z = DOFs[tt.z];
    if(tt.w>=0)REQ.w = DOFs[tt.w];
    //printf( "DOFsToType(%i) %g %g %g %g \n", ityp,   tt.x,tt.y,tt.z,tt.w,  REQ.x,REQ.y,REQ.z,REQ.w ); // Debug
}
void typesFromDOFs(){ for(int i=0; i<ntype; i++ ){ typeFromDOFs(i); } }
void getTypeFromDOFs(int i, Quat4d& REQ ){ typeFromDOFs(i); REQ=typeREQs[i]; }

/**
 * @brief writes non-colvalent interaction parameter REQH(Rvdw,Evdw,Q,Hb) of given atom-type from aproprieate degrees of freedom (DOF) according to index stored in typToREQ[ityp]. If index of DOF is negative, the parameter is not writen.  
 * 
 * @param ityp The index of the type.
 */
inline void typeToDOFs(int ityp){
    const Quat4i& tt  = typToREQ[ityp];
    const Quat4d& REQ = typeREQs[ityp];
    if(tt.x>=0)DOFs[tt.x] = REQ.x;
    if(tt.y>=0)DOFs[tt.y] = REQ.y;
    if(tt.z>=0)DOFs[tt.z] = REQ.z;
    if(tt.w>=0)DOFs[tt.w] = REQ.w;
}
void typesToDOFs(){ for(int i=0; i<ntype; i++ ){ typeToDOFs(i); } }
void setTypeToDOFs(int i, Quat4d REQ ){ typeREQs[i]=REQ; typeToDOFs(i); }

// ======================================
// =========  EVAL DERIVS  ==============
// ======================================

//void clean_fs(int n){ for(int i=0; i<n; i++){fs[i]=Quat4dZero;} }

/// @brief Prepare per-atom positions (apos) and charges (Qs) for energy evaluation.
///
/// This function is called at the start of every evalSample / evalExampleDerivs_* call.
/// It does two non-obvious things:
///
/// **1. Charge redistribution.** When bUpdateHostCharge=true, the epair's charge Qep
/// is subtracted from the host atom's charge: Qs[host] -= Qep. This ensures charge
/// conservation — the total charge of (host + epair) equals the original host charge.
/// Without this, adding epairs would artificially increase the total system charge.
///
/// **2. Virtual site placement.** Each epair is a virtual site placed at distance
/// Lepairs from its host atom along the bond direction (ad->dirs[j]):
///   apos[epair] = apos[host] + dir * Lepairs
/// If bEpairDistByType=true, Lepairs is replaced by typeREQs[epairType].w, allowing
/// per-type epair distances. The direction vector comes from the molecular geometry
/// (e.g., along the O-H bond for water lone pairs).
///
/// **Caveat: buseTypeQ.** When true, charges come from typeREQs (type-based) rather
/// than from the XYZ file (per-atom). Fitted charges (via DOFs) override both.
/// The GUI uses buseTypeQ=false (per-atom charges from XYZ), while the GPU path
/// defaults to buseTypeQ=true.
__attribute__((hot))
void fillTempArrays( const Atoms* atoms, Vec3d* apos, double* Qs  )const{
    //printf( "FillTempArrays() bEpairs=%i \n", bEpairs );
    for(int j=0; j<atoms->natoms; j++){
        Qs[j]   = atoms->charge[j];
        apos[j] = atoms->apos [j];

        // Apply charge source selection
        if(buseTypeQ){
            // Type-based charges (GPU default behavior)
            int ityp = atoms->atypes[j];
            Qs[j] = typeREQs[ityp].z;
        }
        // else: Keep per-atom charges (current CPU behavior)

        // Apply fitted charge overrides for fitted atom types
        int ityp = atoms->atypes[j];
        Quat4i tt = typToREQ[ityp];
        if(tt.z >= 0 && tt.z < nDOFs){
            Qs[j] = DOFs[tt.z];  // Override with fitted charge
        }
        //isEp[j] = 0;
        //printf( "FillTempArrays()[ia=%3i] t %3i %-8s iDOF=%3i Q=%12.3e \n", j, ityp, params->atypes[ityp].name,  tt.z, Qs[j] );
    }
    if( bEpairs ){  // electron pairs
        AddedData * ad = (AddedData*)atoms->userData;
        int   nep = ad->nep;
        Vec2i* bs = ad->bs;
        //printf( "FillTempArrays() 2  ad->nep=%i \n", ad->nep );
        for(int j=0; j<ad->nep; j++){
            int    iX  = bs[j].x; // index of the host atom
            int    iE  = bs[j].y; // index of the electron pair
            if( (iX<0) || (iE<0) || (iX>=atoms->natoms) || (iE>=atoms->natoms) ){
                printf("ERROR in fillTempArrays(): bs[%d]={%d,%d} out of range (natoms=%d)\n", j, iX, iE, atoms->natoms);
                exit(0);
            }
            //Quat4d REQ = typeREQs[atoms->atypes[iE]];
            //printf( "FillTempArrays()[iap=%i] iE=%i iX=%i  name=%8s REQ(%12.3e,%12.3e,%12.3e,%12.3e) \n", j, iE, iX, params->atypes[atoms->atypes[iE]].name, REQ.x,REQ.y,REQ.z,REQ.w );
            //double Qep = REQ.z; // charge of the electron pair
            
            int ityp = atoms->atypes[iE];
            Quat4i tt = typToREQ[ityp];
            double Qep;
            if(buseTypeQ){
                // Type-based baseline, with optional fitted override
                Qep = typeREQs[ityp].z;
                if( tt.z>=0 && tt.z<nDOFs ){
                    Qep = DOFs[tt.z];
                }
            }else{
                // Per-atom baseline, no fitted override
                Qep = atoms->charge[iE];
            }
            //printf( "FillTempArrays()[iap=%3i] iE=%3i iX=%3i  t %3i %-8s iDOF=%3i Qep=%12.3e \n", j, iE, iX, ityp, params->atypes[ityp].name,  tt.z, Qep );

            Qs[iE]     = Qep;
            if(bUpdateHostCharge){
                Qs[iX]    -= Qep;
            }
// #if IF_DEBUG
//     if(  (fabs(Qs[iX])>1e+10) || (fabs(Qs[iE])>1e+10) ){ printf( "fillTempArrays() j=%i Qs[iX]=%12.3e Qs[iE]=%12.3e Qep=%12.3e \n", j, Qs[iX], Qs[iE], Qep ); exit(0); }
// #endif
            double lep = Lepairs;
            if( bEpairDistByType ){ lep = typeREQs[atoms->atypes[iE]].w; }
            apos[iE] = apos[iX] + ad->dirs[j] * lep;  // We move the electron pair to proper distance from the atom
            if( ad->dpos ) apos[iE].add( ad->dpos[j] );  // flexible-epair relaxation displacement (null => rigid, bit-identical legacy behaviour)
            //isEp[iE] = 1;
        }
    }
}

// ════════════════════════════════════════════════════════════════
// Epair basis function structs (DEPRECATED — kept for reference only)
// ════════════════════════════════════════════════════════════════
/// WARNING: These structs are NOT used by the fitting pipeline anymore.
/// They were replaced by getEpairSR() as the single source of truth for
/// basis function evaluation. Both evalSampleCorrectionPhi() and the model
/// energy functions (evalExampleDerivs_*_SR) now call getEpairSR() directly.
///
/// The structs are kept here for documentation and potential future testing.
/// Historically, having two implementations (structs for fitting + getEpairSR
/// for model evaluation) caused a subtle bug: the structs started at power 1
/// (fp=f) while getEpairSR started at power 2 (fp=f*f), causing the fit to
/// optimize different basis functions than the model used.
///
/// All linear polynomial basis functions share the same iterative evaluation:
///   φ_0 = f²,  φ_1 = f³,  φ_2 = f⁴,  ...  φ_p = f^(p+2)
/// where f(r) is a dimensionless envelope function with f(Rc) = 0 and f'(Rc) = 0.
/// Starting at power 2 (not 1) ensures C1 continuity at the cutoff Rc:
/// both φ and dφ/dr vanish at r = Rc, so the correction turns on/off smoothly.
///
/// The structs below differ only in the choice of f(r):
/// - polyExp:    f = 1 - r/Rc           (linear decay, approximates exp(-r/w))
/// - polyGauss:  f = 1 - (r/Rc)²        (quadratic decay, approximates Gaussian)
/// - smoothstep: f = 1 - 3u² + 2u³      (Hermite smoothstep, C1 by construction)
///
/// Note: smoothstep's f is already C1, so φ_0 = f (not f²) suffices for C1 at Rc.
///       For polyExp and polyGauss, f itself is only C0 at Rc, so φ_0 = f² is needed.

/// @brief polyExp: (1-r/rc)^p for p=2..(npow+1) — polynomial approximation of exponential (C1 continuous at Rc)
struct Basis_EpairPolyExp{
    int nEpair;
    double rc;
    Basis_EpairPolyExp(double rc_, int npow_) : rc(rc_), nEpair(npow_){}
    inline void evalEpair(double r, double w, double* phi, int col)const{
        const double u = r/rc;
        if(u>=1.0) return;
        double f = 1.0-u;
        double fp = f*f;  // start at power 2 (C1 at Rc, matches getEpairSR)
        for(int p=0; p<nEpair; p++){ if(p>0) fp *= f; phi[col+p] += fp; }
    }
};

/// @brief polyGauss: (1-(r/rc)^2)^p for p=2..(npow+1) — polynomial approximation of gaussian (C1 continuous at Rc)
/// Note: R4blob is the same as polyGauss, so it is redundant and removed.
struct Basis_EpairPolyGauss{
    int nEpair;
    double rc;
    Basis_EpairPolyGauss(double rc_, int npow_) : rc(rc_), nEpair(npow_){}
    inline void evalEpair(double r, double w, double* phi, int col)const{
        const double u = r/rc;
        if(u>=1.0) return;
        double f = 1.0-u*u;
        double fp = f*f;  // start at power 2 (C1 at Rc, matches getEpairSR)
        for(int p=0; p<nEpair; p++){ if(p>0) fp *= f; phi[col+p] += fp; }
    }
};

/// @brief smoothstep: smoothstep_down(r,0,rc)^p for p=2..(npow+1) (C1 continuous at Rc)
struct Basis_EpairSmoothstep{
    int nEpair;
    double rc;
    Basis_EpairSmoothstep(double rc_, int npow_) : rc(rc_), nEpair(npow_){}
    inline void evalEpair(double r, double w, double* phi, int col)const{
        const double u = r/rc;
        if(u>=1.0) return;
        const double ss = 1.0 - u*u*(3.0-2.0*u);
        double fp = ss;  // start at power 2
        for(int p=0; p<nEpair; p++){ if(p>0) fp *= ss; phi[col+p] += fp; }
    }
};

/// @brief fcLorentz: (1-(r/rc)^2)^2 * 1/(w^2+r^2) — nonlinear, width w cannot be linearly fitted
struct Basis_EpairFcLorentz{
    double rc;
    Basis_EpairFcLorentz(double rc_) : rc(rc_){}
    inline double eval(double r, double w) const {
        const double u = r/rc;
        if(u>=1.0) return 0.0;
        double f = 1.0-u*u;
        return f*f / (w*w + r*r);
    }
};

/// @brief Return number of epair basis functions per type pair. Linear: npow (powers 2..npow+1). Nonlinear: 1 (single function).
int getNEpair()const{ return (epairBasisType > 0) ? epairBasisPow : 1; }
/// @brief True if current epairBasisType is a linear (polynomial) basis that can be linearly fitted.
bool isLinearEpairBasis()const{ return epairBasisType > 0; }

// ════════════════════════════════════════════════════════════════
// Linear least-squares epair fitting (streamed normal equations)
// ════════════════════════════════════════════════════════════════
/// The linear fitting pipeline works as follows:
///
/// 1. **buildPairFits()** — scans all samples to discover which epair types are
///    present. Each unique epair type gets `getNEpair()` columns (= npow for linear
///    basis). The mapping is stored in pairFits[te*ntype+te] (diagonal, per-type).
///    This matches the model: getEpairSR uses one coefficient set per epair type,
///    regardless of which atom type it interacts with.
///
/// 2. **evalSampleBaseAtoms()** — computes the baseline cross-fragment energy:
///    E_base = Σ_{real-real} E_Morse + Σ_{epair-real} E_Coulomb.
///    Morse is only for real-real pairs; Coulomb is for all non-epair-epair pairs.
///    Uses fillTempArrays() for charges and positions, matching evalSample() exactly.
///    The residual target for linear fitting is b = E_ref - E_base.
///
/// 3. **evalSampleCorrectionPhi()** — evaluates the basis vector φ[npar] for one sample
///    by calling getEpairSR() with zero coefficients to extract basis values φ_p(r).
///    Only epair–atom cross-fragment pairs contribute (bEpi ≠ bEpj); atom–atom and
///    epair–epair pairs are skipped. Basis values from all atom types are accumulated
///    into the same epair-type column block, so the fit solves for per-type coefficients
///    that directly match the model's parameter structure.
///
/// 4. **buildNormalEqs()** — streams over all samples, accumulating A^T W A and A^T W b
///    without ever forming the full design matrix A. This is memory-efficient: O(npar²)
///    storage instead of O(nsamp × npar). Weights from weights[] downweight samples
///    with high model energy (over-repulsive configurations).
///
/// **Consistency guarantee:** With the above design, Emodel = Ebase + φ^T x holds
/// to machine precision (~1e-15), as verified by verify_consistency.py.

/// @brief Scan all samples and assign contiguous epair correction column offsets per epair type (not per pair)
/// Each epair type gets getNEpair() columns. This matches the model: getEpairSR uses one set of coefficients per epair type.
void buildPairFits(){
    pairFits.assign(ntype*ntype, PairFit{});
    nPairCols = 0;
    for(const Atoms* atoms : samples){
        const AddedData* adata = (const AddedData*)atoms->userData;
        for(int i=0; i<atoms->natoms; i++){
            if(adata->host[i]<0) continue;
            const int te = atoms->atypes[i];
            PairFit& fit = pairFits[te*ntype + te]; // use te*ntype+te as storage for per-type mapping
            if(fit.epairCol>=0) continue;
            fit.epairCol = nPairCols;
            nPairCols += getNEpair();
        }
    }
}

/// @brief Baseline cross-fragment energy = real-real Morse+Coulomb + epair-real Coulomb
/// This is the baseline subtracted from Eref to form the residual target b for linear epair fitting.
/// Includes epair-real Coulomb (using fillTempArrays charges) so that Emodel = Ebase + phi^T x holds exactly.
/// Epair-epair pairs are skipped entirely (no Morse, no Coulomb, no SR correction).
double evalSampleBaseAtoms(int isamp)const{
    const Atoms* atoms = samples[isamp];
    const AddedData* adata = (const AddedData*)atoms->userData;
    const int j0=0, nj=atoms->n0;
    const int i0=atoms->n0, ni=atoms->natoms-atoms->n0;
    // Use fillTempArrays for charges (matches evalSample exactly, including epair charge handling)
    alignas(32) double Qs[atoms->natoms];
    alignas(32) Vec3d  apos[atoms->natoms];
    fillTempArrays(atoms, apos, Qs);
    double E=0.0;
    for(int ii=0; ii<ni; ii++){
        const int i=i0+ii;
        const bool bEpi = adata->host[i]>=0;
        const Quat4d& REQi=typeREQs[atoms->atypes[i]];
        for(int jj=0; jj<nj; jj++){
            const int j=j0+jj;
            const bool bEpj = adata->host[j]>=0;
            if(bEpi && bEpj) continue; // skip epair-epair (not in model either after fix)
            const Quat4d& REQj=typeREQs[atoms->atypes[j]];
            const double r=sqrt((apos[j]-apos[i]).norm2() + r_safe*r_safe);
            // Coulomb for all pairs (real-real + epair-real)
            E += Qs[i]*Qs[j]*COULOMB_CONST/r;
            // Morse only for real-real pairs
            if(!bEpi && !bEpj){
                const double R0=REQi.x+REQj.x;
                const double E0=REQi.y*REQj.y;
                double H=REQi.w*REQj.w;
                if(H>=0.0) H=0.0;
                const double e=exp(-kMorse*(r-R0));
                E += E0*((1.0+H)*e*e-2.0*e);
            }
        }
    }
    E += evalEpairElastic( atoms );  // 0 when rigid (dpos==null); keeps Emodel = Ebase + phi^T x consistent
    return E;
}

/// @brief Evaluate the epair correction basis vector phi[npar] for one sample
/// Only epair–atom cross-fragment pairs contribute (bEpi != bEpj); atom–atom and epair–epair are skipped.
/// Uses getEpairSR() with zero coefficients to extract basis values φ_p(r) — single source of truth.
/// Basis values from all atom types are accumulated into the same epair-type column block,
/// so the fit solves for per-type coefficients matching the model's parameter structure.
void evalSampleCorrectionPhi(int isamp, double* phi, int npar)const{
    const Atoms* atoms=samples[isamp];
    const AddedData* adata=(const AddedData*)atoms->userData;
    for(int k=0; k<npar; k++) phi[k]=0.0;
    alignas(32) Vec3d apos[atoms->natoms];
    alignas(32) double Qs[atoms->natoms];
    fillTempArrays(atoms, apos, Qs);
    const int j0=0, nj=atoms->n0;
    const int i0=atoms->n0, ni=atoms->natoms-atoms->n0;
    const int npow=epairBasisPow;
    double zero_coefs[npow]; for(int p=0;p<npow;p++) zero_coefs[p]=0.0;
    for(int ii=0; ii<ni; ii++){
        const int i=i0+ii;
        const bool bEpi=adata->host[i]>=0;
        for(int jj=0; jj<nj; jj++){
            const int j=j0+jj;
            const bool bEpj=adata->host[j]>=0;
            if(bEpi==bEpj) continue;
            const int te=atoms->atypes[bEpi ? i : j];
            const PairFit& fit=pairFits[te*ntype+te];
            if(fit.epairCol<0) continue;
            double dEdcoef[4]={0,0,0,0};
            getEpairSR((apos[j]-apos[i]).norm(), zero_coefs, 0.0, dEdcoef);
            for(int p=0;p<npow;p++) phi[fit.epairCol+p] += dEdcoef[p];
        }
    }
}

/// @brief Accumulate one sample's contribution into the normal equations (streamed, no design matrix)
void accumNormalEqs(int npar, const double* phi, double b, double w, double* ATWA, double* ATWb, double& sumWB2)const{
    sumWB2 += w*b*b;
    for(int p=0; p<npar; p++){
        const double wp=w*phi[p];
        ATWb[p] += wp*b;
        for(int q=0; q<=p; q++) ATWA[p*npar+q] += wp*phi[q];
    }
}

/// @brief Serial streamed normal-equation builder: loops samples, evaluates phi, accumulates ATWA/ATWb/sumWB2
/// Fills upper triangle then mirrors to lower.  Weights from weights[] or 1.0 if null.
void buildNormalEqs(double* ATWA, double* ATWb, double& sumWB2)const{
    const int npar=nPairCols;
    for(int i=0; i<npar*npar; i++) ATWA[i]=0.0;
    for(int i=0; i<npar; i++) ATWb[i]=0.0;
    sumWB2=0.0;
    std::vector<double> phi(npar);
    for(int isamp=0; isamp<samples.size(); isamp++){
        const double w=weights ? weights[isamp] : 1.0;
        if(!(w>=0.0) || !std::isfinite(w)) continue;
        evalSampleCorrectionPhi(isamp, phi.data(), npar);
        accumNormalEqs(npar, phi.data(), samples[isamp]->Energy-evalSampleBaseAtoms(isamp), w, ATWA, ATWb, sumWB2);
    }
    for(int p=0; p<npar; p++) for(int q=0; q<p; q++) ATWA[q*npar+p]=ATWA[p*npar+q];
}

/// @brief Convenience wrapper: rebuild pairFits then buildNormalEqs (backward compat for old R4blobLorentz name)
void buildNormalEqs_EpairR4blobLorentz(double* ATWA, double* ATWb, double& sumWB2){
    buildPairFits();
    buildNormalEqs(ATWA, ATWb, sumWB2);
}

/// @brief Per-sample phi for parity testing — rebuilds pairFits, checks npar (backward compat)
void evalSampleCorrectionPhi_EpairR4blobLorentz(int isamp, double* phi, int npar){
    buildPairFits();
    if(npar!=nPairCols){ printf("ERROR evalSampleCorrectionPhi: npar=%i expected=%i\n", npar, nPairCols); abort(); }
    evalSampleCorrectionPhi(isamp, phi, npar);
}

/// @brief Generic dispatcher: build normal equations using the selected linear epairBasisType (>0 only)
void buildNormalEqs_Epair(double* ATWA, double* ATWb, double& sumWB2){
    buildPairFits();
    if(epairBasisType<=0){ printf("ERROR buildNormalEqs_Epair: epairBasisType=%i not a linear basis (>0 required)\n", epairBasisType); abort(); }
    buildNormalEqs(ATWA, ATWb, sumWB2);
}

/// @brief Generic dispatcher: per-sample phi using the selected linear epairBasisType (>0 only)
void evalSampleCorrectionPhi_Epair(int isamp, double* phi, int npar){
    buildPairFits();
    if(npar!=nPairCols){ printf("ERROR evalSampleCorrectionPhi_Epair: npar=%i expected=%i\n", npar, nPairCols); abort(); }
    if(epairBasisType<=0){ printf("ERROR evalSampleCorrectionPhi_Epair: epairBasisType=%i not a linear basis (>0 required)\n", epairBasisType); abort(); }
    evalSampleCorrectionPhi(isamp, phi, npar);
}

// ════════════════════════════════════════════════════════════════
// Flexible epair relaxation (Hessian-aware fitting)
// ════════════════════════════════════════════════════════════════
/// Design: doc/plans/flexible_epairs_hessian_plan.md (§9). Neutral epairs, no epair-epair
/// interactions => each epair is an independent 3D minimization against the fixed real atoms
/// of the opposing fragment. Stiffness per epair type: typeKep[ityp]=(kpar,kperp) in the frame
/// of the rigid anchor direction dirs[j];  K = kpar d dᵀ + kperp (I - d dᵀ).
/// k<=0 means the epair type is not flexible (stays at rigid anchor).

/// @brief Elastic restraint energy ½ Σ_e δᵀ K_e δ for one sample (0 if rigid / no dpos).
/// Added symmetrically in evalSample AND evalSampleBaseAtoms so Emodel = Ebase + phi^T x survives.
double evalEpairElastic( const Atoms* atoms )const{
    if( !bEpairs ) return 0.0;
    const AddedData* ad = (const AddedData*)atoms->userData;
    if( !ad || !ad->dpos ) return 0.0;
    double E = 0.0;
    for(int j=0; j<ad->nep; j++){
        const int iE = ad->bs[j].y;
        const Vec2d kk = typeKep[atoms->atypes[iE]];
        if( kk.x<=0.0 || kk.y<=0.0 ) continue;
        const Vec3d& dp = ad->dpos[j];
        const Vec3d& d  = ad->dirs[j];
        const double dpar = dp.dot(d);
        const double d2   = dp.norm2();
        E += 0.5*( kk.x*dpar*dpar + kk.y*(d2 - dpar*dpar) );
    }
    return E;
}

/// @brief Energy of one epair against the real atoms of the opposing fragment (SR + Coulomb).
/// Position of the epair is given explicitly (anchor + δ); everything else fixed.
/// Uses the same softened distance as the model. No Morse (epairs never have it), no epair-epair terms.
/// @param pep    epair position
/// @param coefs  SR coefficient array of the epair type (typeREQs[te].array)
/// @param Qep    effective charge of the epair (0 in the default neutral model)
/// @param nj,j0  index range of opposing fragment
/// @param types,apos,Qs  per-atom arrays from fillTempArrays
/// @param host   [natoms] host index array (to skip epairs in the opposing fragment)
/// @param V1,V2  optional outputs: accumulated first and second radial derivatives Σ dV/ds, Σ d²V/ds² ... NOT used (kept for debugging)
double evalEpairSiteEnergy( const Vec3d& pep, const double* coefs, double Qep, int j0, int nj, const int* types, const Vec3d* apos, const double* Qs, const int* host )const{
    double E = 0.0;
    double zero_check[4] = {0,0,0,0}; (void)zero_check;
    for(int jj=0; jj<nj; jj++){
        const int j = j0+jj;
        if( host[j]>=0 ) continue;  // opposing epairs never interact (design goal: no epair-epair coupling)
        const Vec3d d = pep - apos[j];
        const double s  = sqrt( d.norm2() + r_safe*r_safe );
        // SR correction
        double dEdcoef[4] = {0,0,0,0};
        E += getEpairSR( s, coefs, 0.0, dEdcoef );
        // Coulomb (zero for neutral epairs)
        if( Qep!=0.0 ) E += Qep*Qs[j]*COULOMB_CONST/s;
    }
    return E;
}

/// @brief Force and interaction Hessian for one epair, from the opposing fragment's real atoms.
/// Accumulates F (force on epair, i.e. -∂E/∂p_ep) and H_intra = ∂²E/∂p² (3x3, symmetric).
/// For pair displacement d = p_ep - p_atom, s = sqrt(d²+eps²), pair energy V(s):
///   grad = (V'/s) d ;  Hess = (V'/s) I + (V'' - V'/s) ddᵀ/s² ;  F = -grad.
/// At exact overlap the softened gradient is zero and the Hessian is finite and isotropic (V'(eps)/eps).
void evalEpairSiteForceHessian( const Vec3d& pep, const double* coefs, double Qep, int j0, int nj, const int* types, const Vec3d* apos, const double* Qs, const int* host, Vec3d& F, Mat3d& H )const{
    F.set(0.0,0.0,0.0);
    H.set(0.0);
    for(int jj=0; jj<nj; jj++){
        const int j = j0+jj;
        if( host[j]>=0 ) continue;
        const Vec3d d = pep - apos[j];
        const double s2 = d.norm2() + r_safe*r_safe;
        const double s  = sqrt( s2 );
        // --- radial derivatives of pair energy V(s) ---
        double dEdcoef[4] = {0,0,0,0};
        double Vsr1 = 0.0, Vsr2 = 0.0;
        getEpairSR( s, coefs, 0.0, dEdcoef, &Vsr1, &Vsr2 );
        double V1 = Vsr1, V2 = Vsr2;
        if( Qep!=0.0 ){  // Coulomb V = Q/s => V' = -Q/s², V'' = 2Q/s³
            const double Q = Qep*Qs[j]*COULOMB_CONST;
            const double is = 1.0/s;
            V1 += -Q*is*is;
            V2 +=  2.0*Q*is*is*is;
        }
        // --- Cartesian gradient and Hessian ---
        const double a  = V1/s;               // isotropic coefficient
        const double b  = (V2 - a)/s2;        // outer-product coefficient
        F.add_mul( d, -a );                   // F = -grad = -(V'/s) d  (outer-product part is along d, included below)
        // full Hessian contribution: a*I + b*ddᵀ ; note the force is -a*d exactly (the b-term in grad is zero since grad=(V'/s)d is purely radial)
        H.xx += a + b*d.x*d.x;  H.xy += b*d.x*d.y;  H.xz += b*d.x*d.z;
        H.yx += b*d.y*d.x;      H.yy += a + b*d.y*d.y;  H.yz += b*d.y*d.z;
        H.zx += b*d.z*d.x;      H.zy += b*d.z*d.y;      H.zz += a + b*d.z*d.z;
    }
}

/// @brief Force+Hessian for ALL epairs of one sample (both fragments), for diagnostics and FD verification.
/// Output arrays must have room for ad->nep entries. Positions include current dpos (via fillTempArrays).
void evalEpairForcesHessian( int isamp, Vec3d* Fep, Mat3d* Hep )const{
    const Atoms* atoms = samples[isamp];
    const AddedData* ad = (const AddedData*)atoms->userData;
    if( epairBasisType<=0 ){ printf("ERROR evalEpairForcesHessian: epairBasisType=%i not a linear basis (>0 required)\n", epairBasisType); abort(); }
    alignas(32) Vec3d  apos[atoms->natoms];
    alignas(32) double Qs  [atoms->natoms];
    fillTempArrays( atoms, apos, Qs );
    const int n0 = atoms->n0;
    for(int e=0; e<ad->nep; e++){
        const int iE = ad->bs[e].y;
        const int te = atoms->atypes[iE];
        // opposing fragment: epair in fragment I (iE>=n0) sees fragment J (j in [0,n0)) and vice versa
        int j0, nj;
        if( iE>=n0 ){ j0=0;  nj=n0;               }
        else        { j0=n0; nj=atoms->natoms-n0; }
        evalEpairSiteForceHessian( apos[iE], typeREQs[te].array, Qs[iE], j0, nj, atoms->atypes, apos, Qs, ad->host, Fep[e], Hep[e] );
    }
}

/// @brief Cholesky solve of symmetric 3x3 (H + lam*I) x = b. Returns false if not positive definite.
/// Plain Cholesky without pivoting is stable for PD symmetric matrices.
static inline bool chol3solve( const Mat3d& H, double lam, const Vec3d& b, Vec3d& x ){
    const double a11 = H.xx+lam, a12 = H.xy, a13 = H.xz;
    const double a22 = H.yy+lam, a23 = H.yz;
    const double a33 = H.zz+lam;
    if( a11<=0.0 ) return false;
    const double l11 = sqrt(a11);
    const double l21 = a12/l11, l31 = a13/l11;
    const double d22 = a22 - l21*l21;
    if( d22<=0.0 ) return false;
    const double l22 = sqrt(d22);
    const double l32 = (a23 - l31*l21)/l22;
    const double d33 = a33 - l31*l31 - l32*l32;
    if( d33<=0.0 ) return false;
    const double l33 = sqrt(d33);
    // forward substitution L y = b
    const double y1 = b.x/l11;
    const double y2 = (b.y - l21*y1)/l22;
    const double y3 = (b.z - l31*y1 - l32*y2)/l33;
    // back substitution Lᵀ x = y
    x.z = y3/l33;
    x.y = (y2 - l32*x.z)/l22;
    x.x = (y1 - l21*x.y - l31*x.z)/l11;
    return true;
}

/// @brief Minimize the site energy of one epair: g(δ) = E_inter(anchor+δ) + ½ δᵀ K δ.
/// Damped Newton with shifted Cholesky, step cap, and energy-only backtracking.
/// Independent per epair (no epair-epair coupling). Warm-starts from dpos[j] if present.
/// @param pep0   rigid anchor position (host + dir*Lep)
/// @param dir    anchor direction (defines stiffness frame)
/// @param kk     (kpar,kperp) stiffness; must be positive (checked by caller)
/// @param coefs  SR coefficients of the epair type
/// @param delta  in/out displacement
/// @param st     output stats: x=niter used, y=final residual |g|, z=min eigenvalue of unshifted total Hessian, w=max|step|
/// @return status bitmask: 0=converged minimum, 1=iteration limit, 2=negative curvature at endpoint, 4=reverted to rigid (energy worse than δ=0)
int relaxEpairSite( const Vec3d& pep0, const Vec3d& dir, Vec2d kk, const double* coefs, double Qep, int j0, int nj, const int* types, const Vec3d* apos, const double* Qs, const int* host, int niter, double dmax, double tolF, Vec3d& delta, double* st )const{
    // stiffness matrix action: K δ = kperp δ + (kpar-kperp)(d·δ) d
    auto applyK = [&]( const Vec3d& v, Vec3d& out ){
        const double dp = v.dot(dir);
        out.x = kk.y*v.x + (kk.x-kk.y)*dp*dir.x;
        out.y = kk.y*v.y + (kk.x-kk.y)*dp*dir.y;
        out.z = kk.y*v.z + (kk.x-kk.y)*dp*dir.z;
    };
    auto addKtoH = [&]( Mat3d& H ){
        const double dk = kk.x - kk.y;
        H.xx += kk.y + dk*dir.x*dir.x;  H.xy += dk*dir.x*dir.y;  H.xz += dk*dir.x*dir.z;
        H.yx += dk*dir.y*dir.x;         H.yy += kk.y + dk*dir.y*dir.y;  H.yz += dk*dir.y*dir.z;
        H.zx += dk*dir.z*dir.x;         H.zy += dk*dir.z*dir.y;         H.zz += kk.y + dk*dir.z*dir.z;
    };
    auto siteE = [&]( const Vec3d& dp )->double{
        const Vec3d pep = pep0 + dp;
        const double Ei = evalEpairSiteEnergy( pep, coefs, Qep, j0, nj, types, apos, Qs, host );
        const double dpar = dp.dot(dir);
        return Ei + 0.5*( kk.x*dpar*dpar + kk.y*(dp.norm2() - dpar*dpar) );
    };
    const double Erigid = siteE( Vec3d{0.0,0.0,0.0} );
    double Ecur = siteE( delta );
    int status = 0;
    double res = 0.0, maxstep = 0.0;
    int it = 0;
    Mat3d Htot;
    for( ; it<niter; it++ ){
        const Vec3d pep = pep0 + delta;
        Vec3d F; Mat3d Hint;
        evalEpairSiteForceHessian( pep, coefs, Qep, j0, nj, types, apos, Qs, host, F, Hint );
        // gradient of total objective: g = -F + K δ
        Vec3d Kd; applyK( delta, Kd );
        Vec3d g{ Kd.x - F.x, Kd.y - F.y, Kd.z - F.z };
        res = g.norm();
        if( res < tolF ) break;
        // total Hessian: H = H_intra + K
        Htot.set( Hint ); addKtoH( Htot );
        // shifted Cholesky solve H p = g ; increase shift until PD
        Vec3d p; double lam = 0.0; bool ok = chol3solve( Htot, 0.0, g, p );
        if( !ok ){
            lam = 1e-9;
            for( int is=0; is<12; is++ ){
                if( chol3solve( Htot, lam, g, p ) ){ ok=true; break; }
                lam *= 10.0;
            }
        }
        if( !ok ){ status |= 1; break; }  // cannot even shift to PD — give up on this epair
        // Newton step with cap
        double np = p.norm();
        double scale = 1.0;
        if( np>dmax ) scale = dmax/np;
        // energy-only backtracking
        double alpha = scale;
        bool accepted = false;
        for( int ib=0; ib<12; ib++ ){
            const Vec3d trial{ delta.x - alpha*p.x, delta.y - alpha*p.y, delta.z - alpha*p.z };
            const double Et = siteE( trial );
            if( Et < Ecur ){
                delta = trial; Ecur = Et;
                maxstep = fmax( maxstep, alpha*np );
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if( !accepted ){ status |= 1; break; }  // line search failed — treat like iteration-limit failure
    }
    if( it>=niter ) status |= 1;
    // minimum check: eigenvalues of the unshifted total Hessian at the endpoint
    {
        const Vec3d pep = pep0 + delta;
        Vec3d F; Mat3d Hint;
        evalEpairSiteForceHessian( pep, coefs, Qep, j0, nj, types, apos, Qs, host, F, Hint );
        Mat3d Hf; Hf.set( Hint ); addKtoH( Hf );
        Vec3d evs; Hf.eigenvals( evs );
        st[2] = evs.x;  // sorted ascending
        if( evs.x < 0.0 ) status |= 2;
        st[1] = res;
    }
    // rigid reference: never accept a result worse than δ=0
    if( Ecur > Erigid ){
        delta.set(0.0,0.0,0.0);
        status |= 4;
    }
    st[0] = it;
    st[3] = maxstep;
    return status;
}

/// @brief Relax all epairs of one sample in place (writes ad->dpos). Returns bitmask OR over epairs + stats aggregation.
/// Stats output [4]: total iters, max residual, min curvature (lowest eigenvalue), max|δ|
int relaxSampleEpairs( int isamp, int niter, double dmax, double tolF, double* stats )const{
    Atoms* atoms = samples[isamp];
    AddedData* ad = (AddedData*)atoms->userData;
    if( !ad || ad->nep==0 ){ stats[0]=stats[1]=stats[2]=stats[3]=0.0; return 0; }
    if( epairBasisType<=0 ){ printf("ERROR relaxSampleEpairs: epairBasisType=%i not a linear basis (>0 required)\n", epairBasisType); abort(); }
    if( !ad->dpos ){ ad->dpos = new Vec3d[ad->nep]; for(int e=0;e<ad->nep;e++) ad->dpos[e].set(0.0,0.0,0.0); }
    alignas(32) Vec3d  apos[atoms->natoms];
    alignas(32) double Qs  [atoms->natoms];
    fillTempArrays( atoms, apos, Qs );   // positions with current dpos — only used for REAL atoms here; epair positions recomputed from anchors
    const int n0 = atoms->n0;
    int statusAll = 0;
    double totiter = 0.0, maxres = 0.0, mincurv = 1e300, maxd = 0.0;
    for(int e=0; e<ad->nep; e++){
        const int iE = ad->bs[e].y;
        const int te = atoms->atypes[iE];
        const Vec2d kk = typeKep[te];
        if( kk.x<=0.0 || kk.y<=0.0 ) continue;  // not flexible — stays rigid (defined semantics, see header)
        // rigid anchor from UNSHIFTED positions: host real position + dir*lep (host atoms never move)
        const int iX = ad->bs[e].x;
        double lep = Lepairs;
        if( bEpairDistByType ){ printf("ERROR relaxSampleEpairs: bEpairDistByType unsupported with relaxation (collides with SR coefficient c3)\n"); abort(); }
        const Vec3d pep0 = atoms->apos[iX] + ad->dirs[e]*lep;
        int j0, nj;
        if( iE>=n0 ){ j0=0;  nj=n0;               }
        else        { j0=n0; nj=atoms->natoms-n0; }
        double st[4];
        int st1 = relaxEpairSite( pep0, ad->dirs[e], kk, typeREQs[te].array, Qs[iE], j0, nj, atoms->atypes, apos, Qs, ad->host, niter, dmax, tolF, ad->dpos[e], st );
        statusAll |= st1;
        totiter += st[0];
        if( st[1]>maxres ) maxres = st[1];
        if( st[2]<mincurv ) mincurv = st[2];
        const double dn = ad->dpos[e].norm();
        if( dn>maxd ) maxd = dn;
    }
    stats[0]=totiter; stats[1]=maxres; stats[2]=mincurv; stats[3]=maxd;
    return statusAll;
}

/// @brief Relax epairs for all samples (OpenMP over samples). Fills per-sample stats [nbatch*5]:
/// iters, maxresidual, mincurvature, max|delta|, status. Returns number of samples with nonzero status.
int relaxEpairs( int niter, double dmax, double tolF, double* stats5 ){
    if( epairBasisType<=0 ){ printf("ERROR relaxEpairs: epairBasisType=%i not a linear basis (>0 required)\n", epairBasisType); abort(); }
    const int nsamp = samples.size();
    int nfail = 0;
    #pragma omp parallel for reduction(+:nfail) schedule(dynamic)
    for(int isamp=0; isamp<nsamp; isamp++){
        double st4[4];
        int status = relaxSampleEpairs( isamp, niter, dmax, tolF, st4 );
        double* dst = stats5 + isamp*5;
        dst[0]=st4[0]; dst[1]=st4[1]; dst[2]=st4[2]; dst[3]=st4[3]; dst[4]=(double)status;
        if( status!=0 ) nfail++;
    }
    if(verbosity>0){
        double maxd=0.0, maxres=0.0, mincurv=1e300, totit=0.0;
        for(int isamp=0; isamp<nsamp; isamp++){
            const double* s5 = stats5 + isamp*5;
            totit += s5[0];
            if( s5[1]>maxres ) maxres = s5[1];
            if( s5[2]<mincurv ) mincurv = s5[2];
            if( s5[3]>maxd   ) maxd   = s5[3];
        }
        printf("relaxEpairs(niter=%i,dmax=%g,tolF=%g): nfail=%i/%i maxres=%.3e mincurv=%.3e max|delta|=%.4f totiter=%.0f\n", niter, dmax, tolF, nfail, nsamp, maxres, mincurv, maxd, totit );
    }
    return nfail;
}

/// @brief Reset all epair displacements to rigid (frees dpos arrays).
void clearEpairRelax(){
    for( Atoms* atoms : samples ){
        AddedData* ad = (AddedData*)atoms->userData;
        if( ad && ad->dpos ){ delete [] ad->dpos; ad->dpos = 0; }
    }
}

/// @brief Main energy+gradient evaluation for one sample — dispatches to the model selected by `imodel`.
///
/// The `imodel` integer selects which pair-energy function evaluates cross-fragment interactions:
/// - **imodel=1**: LJQH2 (Lennard-Jones + Coulomb + H-bond, no epair SR)
/// - **imodel=2**: MorseQH2 (Morse + Coulomb + H-bond, no epair SR) — epairs contribute only Coulomb
/// - **imodel=3**: LJQH2_SR (LJ + Coulomb + epair SR via getEpairSR)
/// - **imodel=5**: MorseQ_SR (Morse + Coulomb + epair SR via getEpairSR) — **GUI default**
/// - **imodel=6**: LJr8QH2_SR (LJ with r⁸ repulsion + epair SR)
///
/// The **_SR** suffix marks functions that call getEpairSR() for epair short-range corrections.
/// Without _SR, epairs only interact via Coulomb (Q/r) — their SR correction is absent.
/// This is why the GUI must use imodel=5 (not 2) to visualize epair basis function effects.
///
/// **Fragment split.** Each sample has atoms[0..n0) = fragment J (inner loop, j) and
/// atoms[n0..natoms) = fragment I (outer loop, i). Only cross-fragment pairs (i ∈ I, j ∈ J)
/// are evaluated — intra-fragment interactions are zero (rigid fragments).
///
/// **bEvalJ / bWriteJ.** If bEvalJ=true, derivatives w.r.t. fragment J atoms are also computed.
/// If bWriteJ=true, those derivatives are accumulated into dEdREQs (the J-side force array).
/// When both are true, bJ = false (derivatives computed but not written — used for error checking).
__attribute__((hot))
double evalSample( int isamp, const Atoms* atoms, double wi, Quat4d* fREQs ) const {
    //printf( "evalSample() isamp: %i imodel: %i buseTypeQ: %i \n", isamp, imodel, buseTypeQ );
    //double wi   = (weights)? weights[isamp] : 1.0; 
    const AddedData* adata = (const AddedData*)(atoms->userData);
    alignas(32) double Qs  [atoms->natoms];
    alignas(32) Vec3d  apos[atoms->natoms];   // atomic positions
    fillTempArrays( atoms, apos, Qs );
    // Persist positions for Python to read
    if( bPersistApos && apos_persist ){
        double* dst = apos_persist + isamp * natoms_max * 3;
        for(int i=0; i<atoms->natoms; i++){
            dst[i*3  ] = apos[i].x;
            dst[i*3+1] = apos[i].y;
            dst[i*3+2] = apos[i].z;
        }
    }
    int     nj = atoms->n0;
    int     j0 = 0; 
    int     ni = atoms->natoms - atoms->n0;
    int     i0 = atoms->n0;
    for(int i=0; i<atoms->natoms; i++){ fREQs[i]=Quat4dZero; }
    double E=0;
    bool bJ = bEvalJ && ( !bWriteJ );
    switch (imodel){
        case 0:{ 
            E =   evalExampleDerivs( funcVar_LJQH2, i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 1
            if(bJ)evalExampleDerivs( funcVar_LJQH2, j0, nj, i0, ni, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 2
        }break;
        case 1:{ 
            E =   evalExampleDerivs_LJQH2   ( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 1
            //if(bJ)evalExampleDerivs_LJQH2   ( j0, nj, i0, ni, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 2
        }break;
        case 2:{ 
            E =   evalExampleDerivs_MorseQH2( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 1
            if(bJ)evalExampleDerivs_MorseQH2( j0, nj, i0, ni, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 2
        }break;
        case 3:{ 
            E =   evalExampleDerivs_LJQH2_SR  ( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, adata->host, fREQs );    // variational derivatives on molecule 1
            if(bJ)evalExampleDerivs_LJQH2_SR  ( j0, nj, i0, ni, atoms->atypes, apos, typeREQs, Qs, adata->host, fREQs );    // variational derivatives on molecule 2
        }break;
        case 4:{ 
            E =   evalExampleDerivs_LJQr8H2   ( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, fREQs );     // variational derivatives on molecule 1
            if(bJ)evalExampleDerivs_LJQr8H2   ( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, fREQs );     // variational derivatives on molecule 2
        }break;
        case 5:{ 
            E =   evalExampleDerivs_MorseQ_SR ( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, adata->host, fREQs );    // variational derivatives on molecule 1
            if(bJ)evalExampleDerivs_MorseQ_SR ( j0, nj, i0, ni, atoms->atypes, apos, typeREQs, Qs, adata->host, fREQs );    // variational derivatives on molecule 2
        }break;
        case 6:{ 
            E =   evalExampleDerivs_LJr8QH2_SR ( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, adata->host, fREQs );    // variational derivatives on molecule 1
            if(bJ)evalExampleDerivs_LJr8QH2_SR ( j0, nj, i0, ni, atoms->atypes, apos, typeREQs, Qs, adata->host, fREQs );    // variational derivatives on molecule 2
        }break;
        //case 4:{ 
        //    E =   evalExampleDerivs_MorseQH2_SR( i0, ni, j0, nj, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 1
        //    if(bJ)evalExampleDerivs_MorseQH2_SR( j0, nj, i0, ni, atoms->atypes, apos, typeREQs, Qs, fREQs );    // variational derivatives on molecule 2
        //}break;
    }
// #if IF_DEBUG
//     if(fabs(E)>1e+10){ 
//         for(int i=0; i<atoms->natoms; i++){
//             int ityp = atoms->atypes[i];
//             printf( "evalSample() atom %3i  t: %3i %-8s   pos: %12.3e %12.3e %12.3e  Q:  %12.3e \n", i, ityp, params->atypes[ityp].name,  apos[i].x,apos[i].y,apos[i].z,Qs[i] );
//         }
//         printf( "evalSample() E=%12.3e imodel=%i samp=%i \n", E, imodel, isamp ); exit(0);
//     }
// #endif
    E += evalEpairElastic( atoms );  // 0 when rigid (dpos==null); symmetric with evalSampleBaseAtoms
    return E;
}

double evalSample_corr( int isamp, Quat4d* fREQs ) const {
    printf( "evalSample_corr() \n" );
    Atoms*           atoms = samples[isamp];
    const AddedData* adata = (const AddedData*)(atoms->userData);
    int     nj = adata->HBn0;
    int     j0 = 0; 
    int     ni = adata->HBna - adata->HBn0;
    int     i0 = adata->HBn0;

    int     nj_ = atoms->n0;
    int     j0_ = 0; 
    int     ni_ = atoms->natoms - atoms->n0;
    int     i0_ = atoms->n0;

    for(int i=0; i<adata->HBna; i++){ fREQs[i]=Quat4dZero; }
    double E=0;
    bool bJ = bEvalJ && ( !bWriteJ );
    switch (imodel){
        case 1:{ 
            // double evalExampleDerivs_LJQH2_corr( int i0, int ni, int j0, int nj, Vec3d* ps, Quat4d* REQs, int* host, Quat4d* dEdREQs ) const {
            // NOTE: there may be problem with double-counting of Energy, if both i and j atom are fitted
            E = evalExampleDerivs_LJQH2_corr( i0, ni, j0_, nj_, adata->HBatomsInd, atoms->apos, adata->REQs, adata->host, adata->HBtoFit, fREQs, false )     // variational derivatives on molecule 1
              + evalExampleDerivs_LJQH2_corr( j0, nj, i0_, ni_, adata->HBatomsInd, atoms->apos, adata->REQs, adata->host, adata->HBtoFit, fREQs, true  );    // variational derivatives on molecule 2
        }break;
    }
    return E;
}

double evalSample_uncorr( int isamp ) const {
    printf( "evalSample_uncorr() \n" );
    Atoms* atoms     = samples[isamp];
    AddedData* adata = (AddedData*)atoms->userData;
    int     nj = atoms->n0;
    int     j0 = 0; 
    int     ni = atoms->natoms - atoms->n0;
    int     i0 = atoms->n0;
    double  E=0;
    switch (imodel){
        case 1:{ 
            E = evalExampleDerivs_LJQH2_uncorr( i0, ni, j0, nj, atoms->apos, adata->REQs, adata->host, adata->HBtoFit ); 
        }break;
    }
    adata->Emodel0 = E;
    return E;
}

void evalSamples_uncorr( ){ 
    for(int isamp=0; isamp<samples.size(); isamp++){evalSample_uncorr( isamp );}
}

__attribute__((hot)) 
void smoothWeight( double E, double& wi )const{
    switch (iWeightModel){
        case 1:{ wi = linstep_down   ( E, EmodelCutStart, EmodelCut);} break;
        case 2:{ wi = smoothstep_down( E, EmodelCutStart, EmodelCut);} break;
    }
}

__attribute__((hot)) 
void handleOverRepulsive( int isamp, double E, const Atoms* atoms, double wi ){
    if(bListOverRepulsive   ){ if(E>EmodelCut) overRepulsiveList.push_back( isamp  );  };
    if(bPrintOverRepulsive || bSaveOverRepulsive ){
        char tmp[256];
        sprintf(tmp, "sample[%4i] Eref: %16.6e Emodel: %16.6e wi: %16.6e EmodelCutStart,EmodelCut: %16.6e %16.6e", isamp, atoms->Energy, E, wi, EmodelCutStart, EmodelCut );
        //if(bSaveOverRepulsive ){ atoms->saveXYZ( fname_overRepulsive, "a", true, true, {1,1,1}, tmp, true ); };
        //if(bSaveOverRepulsive ){ params->saveXYZ( fname_overRepulsive, "a", true, true, {1,1,1}, tmp, true ); };
        if(bSaveOverRepulsive ){ saveDebugXYZ( 0, atoms->natoms, atoms->atypes, atoms->apos, fname_overRepulsive, tmp );}
        if(bPrintOverRepulsive){ printf( "handleOverRepulsive() skipped %s \n", tmp ); }
    }    
}

void printOverRepulsiveList(){
    printf( "printOverRepulsiveList() nfound=%i: { ", overRepulsiveList.size() );
    for(auto i : overRepulsiveList){ printf( "%i,", i ); }  
    printf( "}\n" );  
}

__attribute__((hot)) 
double evalSampleError( int isamp, double& E ){
    //printf( "evalSampleError() isamp = %i \n", isamp );
    //isamp_debug = i;
    Atoms* atoms  = samples[isamp];
    double wi     = (weights)? weights[isamp] : 1.0;
    if(wi<-1e-300) return 0;
    alignas(32) Quat4d fREQs [atoms->natoms];
    alignas(32) double fDOFs_[nDOFs];
    E = evalSample( isamp, atoms, wi, fREQs );
    //if(verbosity>3)
    //printf( "evalSampleError() isamp: %3i Emodel: %20.6f Eref: %20.6f bBroadcastFDOFs=%i @sample_fdofs=%p \n", isamp, E, atoms->Energy, bBroadcastFDOFs, sample_fdofs );
    // if( E>EmodelCutStart ){ 
    //     if(bWeightByEmodel){ smoothWeight( E, wi ); };
    //     handleOverRepulsive( isamp, E, atoms, wi );  
    //     if( weights ) weights[isamp] = wi;   // store to weights so that we know 
    //     if( bDiscardOverRepulsive && (E>EmodelCut) ){ E=NAN; return 0; }  
    // }
    if( bSaveSampleToXYZ ){
        char comment[256];
        sprintf(comment, "# %4i Eref: %16.6e Emodel: %16.6e wi: %16.6e", isamp, atoms->Energy, E, wi );
        printf( "evalSampleError() saving %s comment: %s \n", xyz_out, comment );
        saveDebugXYZ( 0, atoms->natoms, atoms->atypes, atoms->apos, xyz_out, comment );
    }
    double Eref    = atoms->Energy;
    double dE      = E - Eref;
    wi*= invWsum;
    double dEw     = 2.0*dE*wi;
    double Error   =  dE*dE*wi;
    //printf( "evalSampleError() isamp: %3i Emodel: %20.6f Eref: %20.6f bBroadcastFDOFs=%i @sample_fdofs=%p \n", isamp, E, atoms->Energy, bBroadcastFDOFs, sample_fdofs );
    double* fDOFs__ = bBroadcastFDOFs ? sample_fdofs + isamp*nDOFs : fDOFs_;   // broadcast fDOFs ?
    for(int k=0; k<nDOFs; k++){ fDOFs__[k]=0; }                                // clean fDOFs
    acumDerivs( atoms->natoms, atoms->atypes, dEw, fREQs, fDOFs_ );            // accumulate fDOFs from fREQs
    if( bEpairs && bUpdateHostCharge ){
        AddedData * ad = (AddedData*)atoms->userData;
        acumHostDerivs( ad->nep, ad->bs, atoms->atypes, dEw, fREQs, fDOFs_ );
    }
    if( bUdateDOFbounds  ){ updateDOFbounds( fDOFs__ ); }
    
    if( !bBroadcastFDOFs ){ 
        double F2=0.0;
        for(int k=0; k<nDOFs; k++){ double fi=fDOFs__[k]; fDOFs[k] += fi; F2+=fi*fi;  } 
        //printf( "evalSampleError() isamp: %3i Eref: %20.6f Emodel: %20.6f |F|: %20.6f  wi: %20.6f dEw: %20.6f \n", isamp, atoms->Energy, E, sqrt(F2), wi, dEw );
    }
    return Error;
}

__attribute__((hot)) 
double evalSampleError_corr( int isamp, double& E ){
    printf( "evalSampleError_corr() \n" );
    //isamp_debug = i;
    Atoms* atoms  = samples[isamp];
    const AddedData* adata = (const AddedData*)(atoms->userData);
    double wi     = (weights)? weights[isamp] : 1.0;
    //if(wi<1e-300) return 0;
    alignas(32) Quat4d fREQs  [adata->HBna];
    E = evalSample_corr( isamp, fREQs );
    //if(bWeightByEmodel){ if(E>EmodelCut){ return 0; } smoothWeight(E,wi); }
    //printf( "evalDerivsSamp() isamp: %3i E: %20.10f Eref: %20.10f \n", i, E, Eref );
    double Emodel0 = adata->Emodel0;
    double Eref    = atoms->Energy;
    double dE      = E - Emodel0 - Eref;
    double dEw     = 2.0*dE*wi;
    double Error   = dE*dE*wi;
    double* fDOFs_ = fDOFs;
    if(bBroadcastFDOFs){ 
        fDOFs_ = sample_fdofs + isamp*nDOFs; 
        for(int k=0; k<nDOFs; k++){ fDOFs_[k]=0; }
    }
    //acumDerivs_corr( adata->HBna, adata->HBatomsType, adata->HBatomsHost, dEw, fREQs, fDOFs_ );
    acumDerivs_corr( adata->HBna, adata->HBatomsInd, atoms->atypes, adata->host, dEw, fREQs, fDOFs_ );
    return Error;
}

// =========== Correction Only optimized versions of evalSample and evalSampleError

void clear_fDOFbounds(){
    for(int i=0; i<nDOFs; i++){ fDOFbounds[i] = Vec2d{1.e+300,-1.e+300}; }
}

/**
 * @brief Evaluates the variational derivatives of the fitting error (sumed batch training samples) with respect to all fitting parameters (i.e. non-covalent interaction parameters REQH(Rvdw,Evdw,Q,Hb) for each atom type). The atomic systems are not assumed rigid (i.e. the atomic positions can vary freely from sample to sample).
 * 
 * @param Eout array to store the non-covalent interaction energy values of each atomic system in the batch. if Eout==null, the function will not store the energy values.
 * @return double, returns the total fitting error.
 */
__attribute__((hot)) 
double evalSamples_noOmp( double* Eout=0 ){ 
    if( bListOverRepulsive   ) overRepulsiveList.clear();
    if( bSaveOverRepulsive   ) clearFile( fname_overRepulsive );
    if( bClearDOFboundsEpoch ) clear_fDOFbounds(); // clean fDOFbounds
    bBroadcastFDOFs    = false; 
    double Error = 0.0;
    int nsamp = samples.size();
    //printf( "evalSamples_noOmp() nsamp=%i\n", nsamp );
    for(int isamp=0; isamp<nsamp; isamp++){
        double E; 
        Error+=evalSampleError( isamp, E );
        //if(bEvalOnlyCorrections){ ((AddedData*)samples[isamp]->userData)->Emodel0 = E; }
        if(Eout){
            //if( bListOverRepulsive ){ if(overRepulsiveList.back()==isamp) E=NAN; }
            //printf( "evalSamples_noOmp() isamp: %3i Emodel: %20.6f Eref: %20.6f @Eout=%p \n", isamp, E, samples[isamp]->Energy, Eout );
            Eout[isamp]=E;
        }
    }
    if(bListOverRepulsive){ printOverRepulsiveList(); }
    return Error;
}

__attribute__((hot)) 
double evalSamples_omp( double* Eout=0 ){ 
    bListOverRepulsive = false;
    bBroadcastFDOFs    = true; 
    double Error       = 0.0;
    int nsamp = samples.size();
    printf( "evalSamples_omp() nsamp=%i\n", nsamp );
    #pragma omp parallel for reduction(+:Error)
    for(int isamp=0; isamp<nsamp; isamp++){
       double E; 
       Error+=evalSampleError( isamp, E );
       if(Eout)Eout[isamp]=E;
    }
    if(bBroadcastFDOFs){ reduce_sample_fdofs(); }
    return Error;
}

__attribute__((hot)) 
double evalSamples_corr( double* Eout=0 ){ 
    bBroadcastFDOFs = false; 
    double Error    = 0.0;
    int nsamp       = samples.size();
    for(int isamp=0; isamp<nsamp; isamp++){
        double E; 
        Error+=evalSampleError_corr( isamp, E );
        if(Eout){ Eout[isamp]=E;}
    }
    if(bListOverRepulsive){ printOverRepulsiveList(); }
    return Error;
}

void printDebugArrays(int na, int* atypes, Vec3d* apos, double* aq, int* aisep, int nj, int* jtyp, Vec3d* jpos, double* jq, int* jisep, int nep, Vec2i* bs, const Atoms* atoms, bool bEpairs) {
    //printf("=== DEBUG: Arrays in evalDerivsSamp ===\n");
    //printf("Number of atoms in first molecule (nj):  %d\n", nj);
    //printf("Number of atoms in second molecule (na): %d\n", na);
    //printf("Number of electron pairs (nep): %d\n", nep);
    AddedData * ad = (AddedData*)atoms->userData;
    printf("idx  type  charge  isep   position(x,y,z)  \n");
    printf("Molecule  #1:\n"); 
    for(int j=0; j<nj; j++){  printf("[%-3d] type %-3d %8s  Q=%7.3f ep?=%i  apos(%8.3f,%8.3f,%8.3f)\n",  j, jtyp[j], params->atypes[jtyp[j]].name, jq[j], jisep[j], jpos[j].x, jpos[j].y, jpos[j].z ); }
    printf("Molecule  #2:\n"); 
    for(int i=0; i<na; i++){  printf("[%-3d] type %-3d %8s  Q=%7.3f ep?=%i  apos(%8.3f,%8.3f,%8.3f)\n",  i, atypes[i], params->atypes[atypes[i]].name, aq[i], aisep[i], apos[i].x, apos[i].y, apos[i].z );}
    // Print electron pair bonds if present
    if(bEpairs && nep>0 && bs){
        printf("Electron pairs\n");
        //printf("idx  host_atom  e-pair\n");
        //printf("----------------------\n");
        for(int i=0; i<nep; i++){ printf("[%-3d]  ihost,iep(%-3d,%-3d) dir(%6.3f,%6.3f,%6.3f)\n", i, bs[i].x, bs[i].y, ad->dirs[i].x,ad->dirs[i].y,ad->dirs[i].z ); }
    }
    //printf("\n=== End Debug Print ===\n\n");
}

__attribute__((hot)) 
void acumDerivs_omp_atomic( int n, int* types, double dEw, Quat4d* fREQs ){
    for(int i=0; i<n; i++){
        int t            = types[i];     // map atom index i to atom type t
        const Quat4i& tt = typToREQ[t];  // get index of degrees of freedom for atom type t
        const Quat4d  f  = fREQs[i];
        if(tt.x>=0){ 
            #pragma omp atomic
            fDOFs[tt.x]+=f.x*dEw; }
        if(tt.y>=0){ 
            #pragma omp atomic
            fDOFs[tt.y]+=f.y*dEw; }
        if(tt.z>=0){ 
            #pragma omp atomic
             fDOFs[tt.z]+=f.z*dEw; }
        if(tt.w>=0){ 
            #pragma omp atomic
            fDOFs[tt.w]+=f.w*dEw; }
        //if((tt.y>=0)&&(i==0))printf( "acumDerivs i= %i f= %g f*dEw= %g fDOFs= %g\n", i, f.y, f.y*dEw, fDOFs[tt.y] );
        //if((tt.x>=0)||(tt.y>=0))printf( "acumDerivs i= %i dE= %g f.x= %g fDOFs= %g f.y= %g fDOFs= %g\n", i, dE, f.x, fDOFs[tt.x], f.y, fDOFs[tt.y] );
    }
    //exit(0);
}

__attribute__((hot)) 
void acumHostDerivs_omp_atomic( int nepair, Vec2i* epairAndHostIndex, int* types, double dEw, Quat4d* fREQs  ){
    for(int i=0; i<nepair; i++){
        Vec2i ab         = epairAndHostIndex[i];
        int t            = types[ab.i];      // map atom index i to atom type t
        const Quat4i& tt = typToREQ[t];      // get index of degrees of freedom for atom type t
        const Quat4d&  f = fREQs[ab.j];         // get variation from the host atom
        if(tt.z>=0){ 
            #pragma omp atomic
            fDOFs[tt.z]  -= f.z*dEw; } // we subtract the variational derivative of the host atom charge because the charge is transfered from host to the electron pair
    }
}

__attribute__((hot)) 
void acumDerivs( int n, int* types, double dEw, Quat4d* fREQs, double* fDOFs ){
    for(int ia=0; ia<n; ia++){           // loop over all atoms in the sample
        int t            = types[ia];    // [natom] map atom index i to atom type t
        const Quat4i& tt = typToREQ[t];  // [ntype] get DOF index for type t
        const Quat4d  f  = fREQs[ia];    // [natom] variational derivative of parameters of atom i
        if(tt.x>=0){ fDOFs[tt.x]+=f.x*dEw; }
        if(tt.y>=0){ fDOFs[tt.y]+=f.y*dEw; }
        if(tt.z>=0){ fDOFs[tt.z]+=f.z*dEw; }
        if(tt.w>=0){ fDOFs[tt.w]+=f.w*dEw; }
        //if( ( tt.x>=0 ) || ( tt.y>=0 ) || ( tt.z>=0 ) || ( tt.w>=0 ) )printf( "acumDerivs() ia: %3i  %2i|%-8s  dEw= %g fREQ( %10.2e %10.2e %10.2e %10.2e ) tt(%2i,%2i,%2i,%2i)\n", ia, t, params->atypes[t].name, dEw, f.x,f.y,f.z,f.w, tt.x,tt.y,tt.z,tt.w );
        //if( ( tt.x>=0 ) || ( tt.y>=0 ) || ( tt.z>=0 ) || ( tt.w>=0 ) )printf( "acumDerivs() ia: %3i  %2i|%-8s f.z %10.2e f.z*dEw %10.2e dEw %10.2e \n", ia, t, params->atypes[t].name, f.z, f.z*dEw, dEw );
        //if((tt.y>=0)&&(i==0))printf( "acumDerivs i= %i f= %g f*dEw= %g fDOFs= %g\n", i, f.y, f.y*dEw, fDOFs[tt.y] );
        //if((tt.x>=0)||(tt.y>=0))printf( "acumDerivs i= %i dE= %g f.x= %g fDOFs= %g f.y= %g fDOFs= %g\n", i, dE, f.x, fDOFs[tt.x], f.y, fDOFs[tt.y] );
    }
    //for(int i=0; i<nDOFs; i++){  printf( "acumDerivs() fDOFs[%3i] %10.2e\n", i, fDOFs[i] );}
    //exit(0);
}

__attribute__((hot)) 
void acumHostDerivs( int nepair, Vec2i* epairAndHostIndex, int* types, double dEw, Quat4d* fREQs, double* fDOFs  ){
    //printf( "acumHostDerivs() nepair %i\n", nepair );
    for(int i=0; i<nepair; i++){
        Vec2i b             = epairAndHostIndex[i];
        int  tE             = types[b.y];        // type of the electron pair
        const Quat4i&  ttE  = typToREQ[tE];      // get index of degrees of freedom for atom type t
        //printf( "acumHostDerivs() iEpair %i t %i %-8s tt.z %i f.z %g f.z*dEw %g dEw %g\n", i, t, params->atypes[t].name, tt.z, f.z, f.z*dEw, dEw );
        if(ttE.z>=0){ 
            //int tX              = types[b.x];        // type of the host atom
            fDOFs[ttE.z]       -= fREQs[b.x].z*dEw; 
            //printf( "acumHostDerivs() iEpair %3i t %3i %-8s tt.z %2i f.z %10.2e f.z*dEw %10.2e dEw %10.2e\n", i, tE, params->atypes[tE].name, ttE.z, fREQs[b.x].z, fREQs[b.x].z*dEw, dEw );
        } // we subtract the variational derivative of the host atom charge because the charge is transfered from host to the electron pair
    }
}


__attribute__((hot)) 
void acumDerivs_corr( int n, int* aInd, int* types, int* host, double dEw, Quat4d* fREQs, double* fDOFs ){
    for(int i=0; i<n; i++){
        int ia           = aInd[i];
        int t            = types[ia];    // map atom index i to atom type t
        int ih           = host [ia];
        const Quat4i& tt = typToREQ[t];  // get index of degrees of freedom for atom type t
        const Quat4d  f  = fREQs[i];
        if(tt.x>=0){ fDOFs[tt.x]+=f.x*dEw; }
        if(tt.y>=0){ fDOFs[tt.y]+=f.y*dEw; }
        if(tt.z>=0){ fDOFs[tt.z]+=f.z*dEw; }
        if(tt.w>=0){ fDOFs[tt.w]+=f.w*dEw; }
        if(ih>=0){  // electron pair
            const Quat4i& tth = typToREQ[ih];       // get index of degrees of freedom for atom type ih
            if(tth.z>=0){ fDOFs[tth.z]-=f.z*dEw; }  // we subtract the variational derivative of the host atom charge because the charge is transfered from host to the electron pair
        }
    }
}



/**
 * Calculates the correction to the electrostatic energy and its derivative with respect to the charge.
 */
__attribute__((hot)) 
double corr_elec( double ir, double ir2, double Q, Vec3d d, Vec3d* dirs, int i, int nep, Vec2i* bs, int nj, Vec3d* pos, int j, Vec3d* ps, double &dE_dQ){
    double dE_dr = ir * ir2 * COULOMB_CONST * Q * d.dot(dirs[i]);
    for(int k=0; k<nep; k++){
        if(bs[k].y==nj+i){
            Vec3d dd = pos[j] - ps[bs[k].x-nj];
            dE_dQ -= COULOMB_CONST / dd.norm();
            break;
        }
    }
    return dE_dr;
}


void printAtomsParams( int i0, int n, int* types, Vec3d* ps, Quat4d* typeREQs, double* Qs ){
    printf("printAtomsParams()\n");
    //printf("# i  ti   pi(xyz)   REQi(REQH)   Qi\n");
    for(int ii=0; ii<n; ii++){
        const int i=i0+ii;
        const Quat4d& REQi = typeREQs[types[i]];
        printf("Atom[%3i] %3i=%-8s pos(%7.3f,%7.3f,%7.3f) REQH(%7.3f,%7.3f,%7.3f,%7.3f) Q: %7.3f \n",  i, types[i], params->atypes[types[i]].name, ps[i].x, ps[i].y, ps[i].z,REQi.x, REQi.y, REQi.z, REQi.w, Qs[i] );
    }
}

void printAtomParamDerivs( int na, Quat4d* dEdREQs, int isamp ){
    printf( "printAtomParamDerivs() isamp: %i natoms: %i Forces: \n", isamp, na );
    for(int i=0; i<na; i++){
        printf( "dEdREQs[%3i] %12.3f %12.3f %12.3f %12.3f\n", i, dEdREQs[i].x, dEdREQs[i].y, dEdREQs[i].z, dEdREQs[i].w );
    }
}

void saveDebugXYZ( int i0, int n, const int* types, const Vec3d* ps, const char* fname="debug.xyz", const char* comment="" )const{
    FILE* fout = fopen(fname,"a");
    fprintf(fout, "%i\n", n );
    fprintf(fout, "%s\n", comment );
    for(int ii=0; ii<n; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const Vec3d&  pi    = ps      [i ]; 
        //const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        //printf( "atom[%i] ti=%i\n", ii, ti );
        fprintf(fout, "%c %7.3f %7.3f %7.3f \n", params->atypes[ti].name[0], pi.x, pi.y, pi.z );
    }
    fclose(fout);
}

double findRmin( Atoms* atoms, Vec2i* inds=0 )const{
    double rmin = 1e+300;
    int ni = atoms->n0;
    int n0 = atoms->n0;
    int nj = atoms->natoms - n0;
    for(int i=0; i<ni; i++){ // loop over all atoms[i] in system
        int itype        = atoms->atypes[i];
        if(params->atypes[itype].name[0]=='E'){ continue; } // ignore electron pairs ( ToDo: should be done in more robuts way )
        const Vec3d&  pi = atoms->apos[i ]; 
        for(int jj=0; jj<nj; jj++){ 
            const int   j        = n0+jj;
            const int   jtype    = atoms->atypes[j];
            if(params->atypes[jtype].name[0]=='E'){ continue; } // ignore electron pairs ( ToDo: should be done in more robuts way )
            const Vec3d      dij = atoms->apos[j] - pi;
            const double r       = dij.norm();
            if(r<rmin){
                rmin=r;
                if(inds){ inds->i=i; inds->j=j; }
            }
        }
    }
    return rmin;
}

bool checkSampleRepulsion( double Eij, int i, int j, int ti, int tj, double r, bool bPrint=true, bool bSave=true )const{
    if(Eij<EijMax) return false;
    char comment[256];
    //char comment[256];
    double rmin = findRmin( samples[isamp_debug] );
    sprintf(comment, "checkSampleRepulsion(isamp=%3i)[%3i,%3i] (%8s,%8s) r: %20.10f rmin: %20.10f ELJ:  %20.10f Eref: %20.10f", isamp_debug, i,j, params->atypes[ti].name, params->atypes[tj].name , r, rmin, Eij, samples[isamp_debug]->Energy  );
    //printf( "checkSampleRepulsion(isamp=%3i)[%3i,%3i] (%8s,%8s) r: %20.10f ELJ:  %20.10f \n", isamp_debug, i,j, params->atypes[ti].name, params->atypes[tj].name , r, ELJ  ); 
    if(bPrint)printf( "%s\n", comment );
    if(bSave)samples[isamp_debug]->saveXYZ( "debug.xyz", "a", true, true, Vec3i{1,1,1}, comment );
    //saveDebugXYZ( 0, ni+nj, types, ps, typeREQs, Qs, "debug.xyz", comment );
    //iBadFound++; if(iBadFound>=nBadFoundMax){ printf("ERROR in evalExampleDerivs_LJQH2(): too many bad pairs (%i) \n", iBadFound); exit(0); }
    return true;
}

// Optimized versions of evaluation functions
__attribute__((hot)) 
static double evalExampleDerivs_LJQH2_uncorr( int i0, int ni, int j0, int nj, Vec3d* ps, Quat4d* REQs, int* host, int* fitted ){
    constexpr double r_safe = 0.1;
    // this function compute energy of pairs of atoms which are not fitted, and  not variational derivatives, i.e. they are not included in the optimization
    printf("evalExampleDerivs_LJQH2_uncorr() i0: %i ni: %i j0: %i nj: %i \n", i0, ni, j0, nj );
    double Etot = 0.0;
    for(int ii=0; ii<ni; ii++) {
        const int     i     = i0+ii;
        const Vec3d&  pi    = ps[i];
        const int     ih    = host[i];
        const bool    bEpi  = ih>=0;  // is this atom an electron pair?
        const Quat4d& REQi  = REQs[ii];
        //Quat4d        fREQi = Quat4dZero;
        const int     ommit_i  = (fitted[i]>=0);
        for(int jj=0; jj<nj; jj++) {
            const int j = j0+jj;
            //printf( "evalExampleDerivs_LJQH2_uncorr() i: %3i j: %3i  ommit_i: %i fitted[j]: %i\n", i, j, ommit_i, fitted[j] );
            if( ommit_i || ( fitted[j]>=0) ) continue;  // if atom i or j is fitted, skip
            const Quat4d& REQj = REQs[j];
            double H         = REQi.w * REQj.w;   
            const double sH      = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            int jh           = host[j];
            const double R0  = REQi.x + REQj.x;
            const double E0  = REQi.y * REQj.y;
            const double Q   = REQi.z + REQj.z;
            const Vec3d  dij = ps[j] - pi;
            const double r       = sqrt(dij.norm2() + r_safe*r_safe);
            const double ir      = 1/r;
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;
            double Eij = Eel;
            double dE_dH;
            double dE_dw;
            if       (bEpi ){ // i is an electron pair
                Eij  += getSR( r, H, REQi.x, dE_dH, dE_dw );
            }else if (jh>=0){ // j is an electron pair
                double dE_dH;
                Eij  += getSR( r, H, REQj.x, dE_dH, dE_dw ); // Note - radius of electron REQi.x is used for decay constant
            }else{           // both i and j are real atoms
                const double u       = R0/r;
                const double u3      = u*u*u;
                const double u6      = u3*u3;
                const double u6p     = (1.0 + H) * u6;                     
                const double dE_dE0  = u6 * (u6p - 2.0);
                Eij                 +=  E0 * dE_dE0;
            }
            Etot += Eij;
            printf( "evalExampleDerivs_LJQH2_uncorr() i: %3i j: %3i Eij: %10.3e     fitted[i]: %3i fitted[j]: %3i \n", i, j, Eij, fitted[i], fitted[j] );
            //printf( "evalExampleDerivs_LJQH2_uncorr() i: %3i j: %3i H: %10.3e R0: %10.3e E0: %10.3e Q: %10.3e Eel: %10.3e Eij: %10.3e\n", i, j, R0,E0,Q,H,  Eij );
        }
    }
    //exit(0);
    return Etot;
}


// Optimized versions of evaluation functions
__attribute__((hot)) 
static double evalExampleDerivs_LJQH2_corr( int i0, int ni, int j0, int nj, int* aInd, Vec3d* ps, Quat4d* REQs, int* host, int* fitted, Quat4d* dEdREQs, bool bCheckAddJ ){
    constexpr double r_safe = 0.1;
    printf("evalExampleDerivs_LJQH2_corr() i0: %i ni: %i j0: %i nj: %i \n", i0, ni, j0, nj );
    double Etot = 0.0;
    for(int ii=0; ii<ni; ii++) {
        int           i      = i0+ii;
        const int     ia     = aInd[i];
        //printf( "evalExampleDerivs_LJQH2_corr() i: %3i ia: %3i \n", ii, ia );
        const Vec3d&  pi    = ps[ia];
        const int     ih    = host[ia];
        const bool    bEpi  = ih>=0;  // is this atom an electron pair?
        const Quat4d& REQi  = REQs[ia];
        Quat4d        fREQi = Quat4dZero;
        for(int jj=0; jj<nj; jj++) {
            const int j = j0+jj;
            //if( fitted[j]<0 ) continue;     // evaluate only fitted atoms 
            const Quat4d& REQj = REQs[j];
            double H         = REQi.w * REQj.w;   
            const double sH  = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            int jh           = host[j];
            const double R0  = REQi.x + REQj.x;
            const double E0  = REQi.y * REQj.y;
            const double Q   = REQi.z + REQj.z;
            const Vec3d  dij = ps[j] - pi;
            const double r       = sqrt(dij.norm2() + r_safe*r_safe);
            const double ir      = 1/r;
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;
            double Eij = Eel;
            double dE_dw;
            if       (bEpi ){ // i is an electron pair
                double dE_dH;    
                Eij     += getSR( r, H, REQi.x, dE_dH, dE_dw );
                fREQi.z  += dE_dQ * REQj.z;  // dEtot/dH2i
                fREQi.w  += dE_dH * REQj.w;  // dEtot/dH2i
            }else if (jh>=0){ // j is an electron pair
                double dE_dH;
                Eij     += getSR( r, H, REQj.x, dE_dH, dE_dw ); // Note - radius of electron REQi.x is used for decay constant
                fREQi.w  += dE_dH * REQi.w;  // dEtot/dH2i
            }else{           // both i and j are real atoms
                const double u       = R0/r;
                const double u3      = u*u*u;
                const double u6      = u3*u3;
                const double u6p     = (1.0 + H) * u6;                     
                const double dE_dE0  = u6 * (u6p - 2.0);
                const double dE_dH   = -E0 * u6 * u6;
                Eij                 +=  E0 * dE_dE0;
                fREQi.w             +=  dE_dH * REQj.w * sH;     // dEtot/dH2i
            }
            if( bCheckAddJ ){  if( fitted[j]>=0 ){ Eij=0.0; } }  // We must check if j is also fitted atom to avoid double counting
            printf( "evalExampleDerivs_LJQH2_corr() i: %3i j: %3i  Eij: %10.3e       fitted[i]: %3i fitted[j]: %3i \n", ia, j,   Eij,  fitted[ia], fitted[j]  );
            //printf( "evalExampleDerivs_LJQH2_corr() i: %3i j: %3i H: %10.3e R0: %10.3e E0: %10.3e Q: %10.3e Eel: %10.3e Eij: %10.3e\n", i, j, R0,E0,Q,H,  Eij );
            Etot += Eij;
        }
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }
    return Etot;
}

/// @brief Unified epair short-range correction evaluator — dispatches between linear and nonlinear basis.
///
/// **Mathematical form.**
///
/// *Linear (epairBasisType > 0):*  E(r) = Σ_p c_p · φ_p(r),  where φ_p = f^(p+2)
///   - f is a dimensionless envelope: polyExp → (1-u), polyGauss → (1-u²), smoothstep → (1-3u²+2u³)
///   - u = r/Rc, compact support: φ = 0 for r ≥ Rc
///   - Powers start at 2 for C1 continuity at Rc (see basis struct docs above)
///   - The iterative scheme: fp ← f² (or f for smoothstep), then fp *= f each iteration
///   - dE/dc_p = φ_p(r) — these are the variational derivatives used by both the optimizer
///     and the linear least-squares normal equations (φ_p is the "design matrix row")
///
/// *Nonlinear (epairBasisType < 0):*  E(r) = H · g(r, w)
///   - g depends on width w = coefs[0] = REQH.x: gauss → exp(-(r/w)²), exp → exp(-r/w), fcLorentz → (1-u²)²/(w²+r²)
///   - H = amplitude = product of both partners' REQH.w (passed in as 3rd arg)
///   - dE/dw → dEdcoef[0] (maps to fREQs.x = R component = width derivative)
///   - dE/dH → dEdcoef[3] (maps to fREQs.w = H component = amplitude derivative)
///   - The width w is a *nonlinear* parameter: ∂E/∂w is not a simple basis function evaluation,
///     so these types cannot be used with buildNormalEqs_Epair (linear fitting). They require
///     variational optimization (gradient descent on w and H via fREQs).
///
/// **Why the same function handles both.** The call sites in evalExampleDerivs_*_SR branch
/// on epairBasisType > 0 to decide how to accumulate derivatives into fREQs:
/// - Linear: fREQi.array[p] += -dEdcoef[p]  (each REQH component is an independent coefficient)
/// - Nonlinear: fREQi.x += -dEdcoef[0]; fREQi.w += -dEdcoef[3] * REQj.w * sH  (width and amplitude)
/// This keeps the energy evaluation unified while respecting the different physical meaning of REQH.
///
/// **Caveat: smoothstep starts at f¹, not f².** The smoothstep function f = 1-3u²+2u³ is
/// already C1 at u=1 (both f and f' vanish), so φ_0 = f¹ provides C1 continuity.
/// For polyExp and polyGauss, f is only C0 (f'=0 but f''≠0 at Rc is irrelevant — f'≠0 at Rc
/// for polyExp), so φ_0 = f² is needed. This is why the switch sets fp differently per type.
///
/// @param r distance between epair and atom
/// @param coefs linear: REQH.array[0..npow-1] = polynomial coefficients; nonlinear: coefs[0] = width w
/// @param H amplitude (nonlinear only): typically REQi.w * REQj.w, clamped ≤ 0
/// @param dEdcoef output: linear → dE/dc_p = φ_p; nonlinear → [0]=dE/dw, [3]=dE/dH
/// @param dEdr   optional output (linear basis only): first radial derivative dE/dr — needed for epair forces
/// @param d2Edr2 optional output (linear basis only): second radial derivative d²E/dr² — needed for the relaxation Hessian
/// @return E_epair contribution to pair energy
inline double getEpairSR( double r, const double* coefs, double H, double* dEdcoef, double* dEdr=0, double* d2Edr2=0 )const{
    if( epairBasisType > 0 ) {
        // --- Linear polynomial basis: shared iterative scheme ---
        const int npow = epairBasisPow;
        const double rc = linearEpairCutoff;
        const double u = r/rc;
        if(u>=1.0){ for(int p=0;p<npow;p++) dEdcoef[p]=0.0; if(dEdr)*dEdr=0.0; if(d2Edr2)*d2Edr2=0.0; return 0.0; }
        double f, df, d2f;
        double fp, dfp, d2fp;  // start at power 2 (power 1 for smoothstep)
        const bool bD = dEdr!=0;
        switch(epairBasisType){
            case 1:  f = 1.0 - u;               fp=f*f;  df=-1.0/rc;                 d2f=0.0;                 break;  // polyExp
            case 2:  f = 1.0 - u*u;             fp=f*f;  df=-2.0*u/rc;               d2f=-2.0/(rc*rc);       break;  // polyGauss
            case 3:  f = 1.0 - u*u*(3.0-2.0*u); fp=f;    df=(-6.0*u+6.0*u*u)/rc;     d2f=(-6.0+12.0*u)/(rc*rc); break;  // smoothstep
            default: { for(int p=0;p<npow;p++) dEdcoef[p]=0.0; if(dEdr)*dEdr=0.0; if(d2Edr2)*d2Edr2=0.0; return 0.0; }
        }
        if(epairBasisType==3){ dfp=df; d2fp=d2f; }else{ dfp=2.0*f*df; d2fp=2.0*df*df+2.0*f*d2f; }  // fp=f^1 (smoothstep) or f^2 — must key on type, not fp==f (coincides at f=1)
        double E = 0.0, dE = 0.0, d2E = 0.0;
        if(epairPowScheme){ // doubling: fp <- fp^2  => powers 2,4,8,16...
            for(int p=0; p<npow; p++){
                dEdcoef[p]=fp; E+=coefs[p]*fp;
                if(bD){ dE+=coefs[p]*dfp; d2E+=coefs[p]*d2fp; }
                double fp_=fp, dfp_=dfp;
                d2fp = 2.0*(dfp_*dfp_ + fp_*d2fp);
                dfp  = 2.0*fp_*dfp_;
                fp   = fp_*fp_;
            }
        }else{              // sequential: fp <- fp*f => powers 2,3,4,5...
            for(int p=0; p<npow; p++){
                dEdcoef[p]=fp; E+=coefs[p]*fp;
                if(bD){ dE+=coefs[p]*dfp; d2E+=coefs[p]*d2fp; }
                double fp_=fp, dfp_=dfp, d2fp_=d2fp;
                d2fp = d2fp_*f + 2.0*dfp_*df + fp_*d2f;
                dfp  = dfp_*f + fp_*df;
                fp   = fp_*f;
            }
        }
        if(dEdr  )*dEdr   = dE;
        if(d2Edr2)*d2Edr2 = d2E;
        return E;
    } else {
        // --- Nonlinear basis: width w = coefs[0], amplitude H ---
        const double w = coefs[0];
        for(int p=0;p<4;p++) dEdcoef[p]=0.0;
        double dEdH, dEdw;
        double E = 0.0;
        switch(epairBasisType){
            case -1: { // gaussian (getSR2): H * exp(-(r/w)^2)
                double iw = 1.0/w; double u = r*iw;
                dEdH = exp(-u*u);
                dEdw = dEdH * 2.0*u*u*iw * H;
                E = H * dEdH;
            } break;
            case -2: { // exponential (getSR): H * exp(-r/w)
                double iw = 1.0/w; double u = r*iw;
                dEdH = exp(-u);
                dEdw = dEdH * u*iw * H;
                E = H * dEdH;
            } break;
            case -3: { // fcLorentz: (1-(r/rc)^2)^2 * 1/(w^2+r^2) * H
                const double rc = linearEpairCutoff;
                const double u = r/rc;
                if(u>=1.0) return 0.0;
                double f = 1.0-u*u; double fc = f*f;
                double lor = 1.0/(w*w + r*r);
                double phi = fc * lor;
                E = H * phi;
                // dE/dH = phi
                dEdH = phi;
                // dE/dw = H * fc * (-2w) / (w^2+r^2)^2
                dEdw = H * fc * (-2.0*w) / ((w*w+r*r)*(w*w+r*r));
            } break;
            default: return 0.0;
        }
        dEdcoef[0] = dEdw;   // dE/dw -> fREQs.x (R component = width)
        dEdcoef[3] = dEdH;   // dE/dH -> fREQs.w (H component = amplitude)
        return E;
    }
}
    
/// @brief Cross-fragment LJ + Coulomb + epair SR energy with variational derivatives.
///
/// This is one of three _SR functions (LJQH2_SR, MorseQ_SR, LJr8QH2_SR) that share
/// the same epair branching structure. They differ only in the atom–atom pair energy
/// (LJ vs Morse vs LJ-r8) — the epair correction path is identical:
///
/// **Three-way branch per pair (i, j):**
/// - **bEpi (i is epair):** Eij += getEpairSR(r, REQi.array, H, dEdcoef).
///   Derivatives go to fREQi (the epair's own force accumulator).
///   - Linear: fREQi.array[p] += -dEdcoef[p]  (each coefficient gets its own gradient)
///   - Nonlinear: fREQi.x += -dEdcoef[0]  (width), fREQi.w += -dEdcoef[3] * REQj.w * sH  (amplitude)
/// - **bEpj (j is epair):** Same but with REQj, and derivatives go to dEdREQs[j] (if bWJ).
///   The amplitude derivative is scaled by REQi.w (the partner's amplitude factor).
/// - **Neither is epair:** Standard atom–atom LJ/Morse + Coulomb. No epair correction.
///
/// **H sign convention.** H = REQi.w * REQj.w is clamped to ≤ 0 (attractive only).
/// sH = (H < 0) ? 1 : 0 gates the H-derivative. If either partner has w=0, H=0 and
/// the entire H-dependent correction vanishes. This is by design: H-bond corrections
/// should only appear when both partners participate.
///
/// **Epair–epair pairs are skipped.** When both bEpi and bEpj are true, no energy
/// contribution is added (only Coulomb from the Eel line above remains). This is
/// intentional — epair corrections model the epair–real-atom interaction, not
/// epair–epair. This also ensures Emodel = Ebase + phi^T x holds exactly, since
/// evalSampleBaseAtoms and evalSampleCorrectionPhi also skip epair–epair pairs.
__attribute__((hot))
double evalExampleDerivs_LJQH2_SR( int i0, int ni, int j0, int nj, int*  types, Vec3d* ps, Quat4d* typeREQs, double* Qs, int* host, Quat4d* dEdREQs )const{
    //printf("evalExampleDerivs_LJQH2_SR() i0: %i ni: %i j0: %i nj: %i \n", i0, ni, j0, nj );
    // this differes form evalExampleDerivs_LJQH2() in that it uses short range corrections for electron pairs
    double Etot = 0.0;
    const bool bWJ = bWriteJ&&dEdREQs;
    for(int ii=0; ii<ni; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const int     ih    = host[i];
        const bool    bEpi  = ih>=0;
        const Vec3d&  pi    = ps      [i ]; 
        const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        const Quat4d& REQi  = typeREQs[ti];
        Quat4d        fREQi = Quat4dZero;

        //if( bEpi ){ Vec3d dr = ps[ih]-pi; printf( "i ih |dij|=%g \n", i, ih, dr.norm() );  }
        for(int jj=0; jj<nj; jj++){ 
            const int   j        = j0+jj;
            const int   jh       = host[j];
            const double     Qj  = Qs[j];
            const Vec3d      dij = ps[j] - pi;
            const int        tj  = types[j];
            const Quat4d& REQj   = typeREQs[tj];
            const double R0      = REQi.x + REQj.x;
            const double E0      = REQi.y * REQj.y; 
            const double Q       = Qi     * Qj    ;
            double       H       = REQi.w * REQj.w;     // expected H2<0
            const double sH      = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            // --- Electrostatic
            const double r       = sqrt(dij.norm2() + r_safe*r_safe);
            const double ir      = 1/r;
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;

            double Eij    = Eel;
            double dE_dR0 = 0.0;
            double dE_dE0 = 0.0;
            double dE_dH  = 0.0;
            double dE_dw  = 0.0;
            const bool bEpj = jh>=0;
            // if( bEpi||bEpj ){     // i or j is an electron pair
            //     double w=0; 
            //     if( bEpj       ){ w += REQj.x; }
            //     if( bEpi       ){ w += REQi.x; }
            //     if( bEpi&&bEpi ){ w *= 0.5;    }
            //     Eij += getSR( r, H, w, dE_dH, dE_dw );
            
            if( bEpi && !bEpj ){  
                // epair SR correction (epair-real only, skip epair-epair)
                double dEdcoef[4] = {0,0,0,0};
                Eij += getEpairSR( r, REQi.array, H, dEdcoef );
                if( epairBasisType > 0 ){ for(int p=0;p<epairBasisPow;p++) fREQi.array[p] += -dEdcoef[p]; }
                else { fREQi.x += -dEdcoef[0]; fREQi.w += -dEdcoef[3] * REQj.w * sH; }
            }else if( bEpj && !bEpi ){
                double dEdcoef[4] = {0,0,0,0};
                Eij += getEpairSR( r, REQj.array, H, dEdcoef );
                if( epairBasisType > 0 ){ if( bWJ ){ for(int p=0;p<epairBasisPow;p++) dEdREQs[j].array[p] += -dEdcoef[p]; } }
                else { if( bWJ ){ dEdREQs[j].x += -dEdcoef[0]; dEdREQs[j].w += -dEdcoef[3] * REQi.w * sH; } }
            }else if( !bEpi && !bEpj ){
                const double u   = R0/r;
                const double u3  = u*u*u;
                const double u6  = u3*u3;
                const double u6p = ( 1.0 + H ) * u6;                     
                dE_dE0           = u6 * ( u6p - 2.0 );
                dE_dR0           = 12.0 * (E0/R0) * u6 * ( u6p - 1.0 );
                dE_dH            = -E0 * u6 * u6;
                Eij              += E0 * dE_dE0;
            }

            if( bWJ ){ dEdREQs[j].add( Quat4d{
                        -dE_dR0,                    // dEtot/dR0_j
                        -dE_dE0  * REQi.y,          // dEtot/dE0_j
                        -dE_dQ   * Qi,              // dEtot/dQ_j
                         dE_dH   * REQi.w * sH,     // dEtot/dH2j
            }); }

            //if(bCheckRepulsion)[[unlikely]]{ checkSampleRepulsion( ELJ, i,j, ti,tj, r, true, true ); }
            // --- Energy and forces
            Etot    +=  Eij;
            fREQi.x += -dE_dR0;                    // dEtot/dR0_i
            fREQi.y += -dE_dE0  * REQj.y;          // dEtot/dE0_i
            fREQi.z += -dE_dQ   * Qj;              // dEtot/dQ_i
            fREQi.w +=  dE_dH   * REQj.w * sH;     // dEtot/dH2i
        }
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }
    // printAtomParamDerivs( ni+nj, dEdREQs, isamp_debug );
    //printf( "debug Etot= %g\n", Etot );exit(0);    
    return Etot;
}

__attribute__((hot)) 
double evalExampleDerivs_LJr8QH2_SR( int i0, int ni, int j0, int nj, int*  types, Vec3d* ps, Quat4d* typeREQs, double* Qs, int* host, Quat4d* dEdREQs )const{
    //printf("evalExampleDerivs_LJQH2_SR() i0: %i ni: %i j0: %i nj: %i \n", i0, ni, j0, nj );
    // this differes form evalExampleDerivs_LJQH2() in that it uses short range corrections for electron pairs
    double Etot = 0.0;
    const bool bWJ = bWriteJ&&dEdREQs;
    for(int ii=0; ii<ni; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const int     ih    = host[i];
        const bool    bEpi  = ih>=0;
        const Vec3d&  pi    = ps      [i ]; 
        const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        const Quat4d& REQi  = typeREQs[ti];
        Quat4d        fREQi = Quat4dZero;

        //if( bEpi ){ Vec3d dr = ps[ih]-pi; printf( "i ih |dij|=%g \n", i, ih, dr.norm() );  }
        for(int jj=0; jj<nj; jj++){ 
            const int   j        = j0+jj;
            const int   jh       = host[j];
            const double     Qj  = Qs[j];
            const Vec3d      dij = ps[j] - pi;
            const int        tj  = types[j];
            const Quat4d& REQj   = typeREQs[tj];
            const double R0      = REQi.x + REQj.x;
            const double E0      = REQi.y * REQj.y; 
            const double Q       = Qi     * Qj    ;
            double       H       = REQi.w * REQj.w;     // expected H2<0
            const double sH      = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            // --- Electrostatic
            const double r       = sqrt(dij.norm2() + r_safe*r_safe);
            const double ir      = 1/r;
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;

            double Eij    = Eel;
            double dE_dR0 = 0.0;
            double dE_dE0 = 0.0;
            double dE_dH  = 0.0;
            double dE_dw  = 0.0;
            const bool bEpj = jh>=0;            
            if( bEpi && !bEpj ){  
                // epair SR correction (epair-real only, skip epair-epair)
                double dEdcoef[4] = {0,0,0,0};
                Eij += getEpairSR( r, REQi.array, H, dEdcoef );
                if( epairBasisType > 0 ){ for(int p=0;p<epairBasisPow;p++) fREQi.array[p] += -dEdcoef[p]; }
                else { fREQi.x += -dEdcoef[0]; fREQi.w += -dEdcoef[3] * REQj.w * sH; }
            }else if( bEpj && !bEpi ){
                double dEdcoef[4] = {0,0,0,0};
                Eij += getEpairSR( r, REQj.array, H, dEdcoef );
                if( epairBasisType > 0 ){ if( bWJ ){ for(int p=0;p<epairBasisPow;p++) dEdREQs[j].array[p] += -dEdcoef[p]; } }
                else { if( bWJ ){ dEdREQs[j].x += -dEdcoef[0]; dEdREQs[j].w += -dEdcoef[3] * REQi.w * sH; } }
            }else if( !bEpi && !bEpj ){
                const double u   = R0*ir;
                const double u2  = u  * u;
                const double u4  = u2 * u2;
                const double u6  = u4 * u2;
                const double u2p = ( 1.0 + H ) * u2;                     
                dE_dE0  = u6 * ( 3.0 * u2p - 4.0 );
                dE_dR0  = 24.0 * E0 / R0 * u6 * ( u2p - 1.0 );
                dE_dH   = -3.0 * E0 * u6 * u2;
                Eij              += E0 * dE_dE0;
            }
            if( bWJ ){ dEdREQs[j].add( Quat4d{
                        -dE_dR0,                    // dEtot/dR0_j
                        -dE_dE0  * REQi.y,          // dEtot/dE0_j
                        -dE_dQ   * Qi,              // dEtot/dQ_j
                         dE_dH   * REQi.w * sH,     // dEtot/dH2j
            }); }

            //if(bCheckRepulsion)[[unlikely]]{ checkSampleRepulsion( ELJ, i,j, ti,tj, r, true, true ); }
            // --- Energy and forces
            Etot    +=  Eij;
            fREQi.x += -dE_dR0;                    // dEtot/dR0_i
            fREQi.y += -dE_dE0  * REQj.y;          // dEtot/dE0_i
            fREQi.z += -dE_dQ   * Qj;              // dEtot/dQ_i
            fREQi.w +=  dE_dH   * REQj.w * sH;     // dEtot/dH2i
        }
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }
    // printAtomParamDerivs( ni+nj, dEdREQs, isamp_debug );
    //printf( "debug Etot= %g\n", Etot );exit(0);    
    return Etot;
}

__attribute__((hot)) 
double evalExampleDerivs_MorseQ_SR( int i0, int ni, int j0, int nj, int*  types, Vec3d* ps, Quat4d* typeREQs, double* Qs, int* host, Quat4d* dEdREQs )const{
    //printf("evalExampleDerivs_MorseQ_SR() i0: %i ni: %i j0: %i nj: %i \n", i0, ni, j0, nj );
    // this differes form evalExampleDerivs_LJQH2() in that it uses short range corrections for electron pairs
    double Etot = 0.0;
    const double alpha   = kMorse;
    const bool bWJ = bWriteJ&&dEdREQs;
    for(int ii=0; ii<ni; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const int     ih    = host[i];
        const bool    bEpi  = ih>=0;
        const Vec3d&  pi    = ps      [i ]; 
        const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        const Quat4d& REQi  = typeREQs[ti];
        Quat4d        fREQi = Quat4dZero;

        //if( bEpi ){ Vec3d dr = ps[ih]-pi; printf( "i ih |dij|=%g \n", i, ih, dr.norm() );  }
        for(int jj=0; jj<nj; jj++){ 
            const int   j        = j0+jj;
            const int   jh       = host[j];
            const double     Qj  = Qs[j];
            const Vec3d      dij = ps[j] - pi;
            const int        tj  = types[j];
            const Quat4d& REQj   = typeREQs[tj];
            const double R0      = REQi.x + REQj.x;
            const double E0      = REQi.y * REQj.y; 
            const double Q       = Qi     * Qj    ;
            double       H       = REQi.w * REQj.w;     // expected H2<0
            const double sH      = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            // --- Electrostatic
            const double r       = sqrt(dij.norm2() + r_safe*r_safe);
            const double ir      = 1/r;
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;

            double Eij    = Eel;
            double dE_dR0 = 0.0;
            double dE_dE0 = 0.0;
            double dE_dH  = 0.0;
            double dE_dw  = 0.0;
            const bool bEpj = jh>=0;
            
            if( bEpi && !bEpj ){  
                // epair SR correction (epair-real only, skip epair-epair)
                double dEdcoef[4] = {0,0,0,0};
                Eij += getEpairSR( r, REQi.array, H, dEdcoef );
                if( epairBasisType > 0 ){ for(int p=0;p<epairBasisPow;p++) fREQi.array[p] += -dEdcoef[p]; }
                else { fREQi.x += -dEdcoef[0]; fREQi.w += -dEdcoef[3] * REQj.w * sH; }
            }else if( bEpj && !bEpi ){
                double dEdcoef[4] = {0,0,0,0};
                Eij += getEpairSR( r, REQj.array, H, dEdcoef );
                if( epairBasisType > 0 ){ if( bWJ ){ for(int p=0;p<epairBasisPow;p++) dEdREQs[j].array[p] += -dEdcoef[p]; } }
                else { if( bWJ ){ dEdREQs[j].x += -dEdcoef[0]; dEdREQs[j].w += -dEdcoef[3] * REQi.w * sH; } }
            }else if( !bEpi && !bEpj ){
                const double e       = exp( -alpha * ( r - R0 ) );
                const double e2      = e * e;
                const double e2p     = ( 1.0 + H ) * e2;
                const double dE_dE0  = e2p - 2.0 * e;
                const double dE_dR0  = 2.0 * alpha * E0 * ( e2p - e );
                const double dE_dH   = - E0 * e2;
                const double ELJ     =   E0 * dE_dE0;
                Eij += ELJ;
            }

// #if IF_DEBUG
//     if(fabs(Eij)>1e+10){
//         printf( "evalExampleDerivs_MorseQ_SR() i %3i j %3i Eij=%12.3e Eel=%12.3e r=%12.3e R0=%12.3e E0=%12.3e Q=%12.3e H=%12.3e \n", i, j, Eij, Eel, r, R0, E0, Q, H  ); 
//         //exit(0); 
//     }
// #endif            

            if( bWJ ){ dEdREQs[j].add( Quat4d{
                        -dE_dR0,                    // dEtot/dR0_j
                        -dE_dE0  * REQi.y,          // dEtot/dE0_j
                        -dE_dQ   * Qi,              // dEtot/dQ_j
                         dE_dH   * REQi.w * sH,     // dEtot/dH2j
            }); }

            //if(bCheckRepulsion)[[unlikely]]{ checkSampleRepulsion( ELJ, i,j, ti,tj, r, true, true ); }
            // --- Energy and forces
            Etot    +=  Eij;
            fREQi.x += -dE_dR0;                    // dEtot/dR0_i
            fREQi.y += -dE_dE0  * REQj.y;          // dEtot/dE0_i
            fREQi.z += -dE_dQ   * Qj;              // dEtot/dQ_i
            fREQi.w +=  dE_dH   * REQj.w * sH;     // dEtot/dH2i
        }
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }

// #if IF_DEBUG
//     if(fabs(Etot)>1e+10){ 
//         // for(int i=0; i<ni+nj; i++){
//         //         const Vec3d&  pi    = ps      [i ]; 
//         //         const double  Qi    = Qs      [i ]; 
//         //         const int     ti    = types   [i ];
//         //         const Quat4d& REQi  = typeREQs[ti];
//         //         printf( "evalExampleDerivs_LJQH2() i: %3i REQH( %10.3e %10.3e %10.3e %10.3e) Q: %10.3e pos( %10.3f %10.3f %10.3f )\n", i,  REQi.x,REQi.y,REQi.z,REQi.w, Qi, pi.x,pi.y,pi.z );
//         // }
//         printf( "evalExampleDerivs_MorseQ_SR() Etot=%12.3e \n", Etot ); 
//         //exit(0); 
//     }
// #endif
    // printAtomParamDerivs( ni+nj, dEdREQs, isamp_debug );
    //printf( "debug Etot= %g\n", Etot );exit(0);    
    return Etot;
}

double evalExampleDerivs_LJQr8H2( int i0, int ni, int j0, int nj, int* __restrict__ types, Vec3d* __restrict__ ps, Quat4d* __restrict__ typeREQs, double* __restrict__ Qs, Quat4d* __restrict__ dEdREQs )const{
    const bool bWJ = bWriteJ&&dEdREQs;
    //printf("evalExampleDerivs_LJQr8H2() i0: %i ni: %i j0: %i nj: %i \n", i0, ni, j0, nj );
    double Etot = 0.0;
    for(int ii=0; ii<ni; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const Vec3d&  pi    = ps      [i ]; 
        const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        const Quat4d& REQi  = typeREQs[ti];
        Quat4d        fREQi = Quat4dZero;
        for(int jj=0; jj<nj; jj++){ 
            const int   j        = j0+jj;
            const double     Qj  = Qs[j];
            const Vec3d      dij = ps[j] - pi;
            const int        tj  = types[j];
            const Quat4d& REQj   = typeREQs[tj];
            const double R0      = REQi.x + REQj.x;
            const double E0      = REQi.y * REQj.y; 
            const double Q       = Qi     * Qj    ;
            double       H       = REQi.w * REQj.w;      // expected H2<0
            const double sH      = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            // --- Electrostatic
            const double r       = sqrt(dij.norm2() + r_safe*r_safe);
            const double ir      = 1/r;
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;
            //printf( "evalExampleDerivs_LJQH2() i: %3i j: %3i  r: %10.3e ir: %10.3e dE_dQ: %10.3e Eel: %10.3e Qi: %10.3e Qj: %10.3e\n", i, j, r, ir, dE_dQ, Eel, Qi, Qj );      
            // --- Lennard-Jones
            const double u       = R0*ir;
            const double u2      = u  * u;
            const double u4      = u2 * u2;
            const double u6      = u4 * u2;
            const double u2p     = ( 1.0 + H ) * u2;                     
            const double dE_dE0  = u6 * ( 3.0 * u2p - 4.0 );
            const double dE_dR0  = 24.0 * E0 / R0 * u6 * ( u2p - 1.0 );
            const double dE_dH   = -3.0 * E0 * u6 * u2;
            
            const double ELJ     = E0 * dE_dE0;
            // --- Energy and forces
            Etot    +=  ELJ + Eel;
            fREQi.x += -dE_dR0;                    // dEtot/dR0_i
            fREQi.y += -dE_dE0  * REQj.y;          // dEtot/dE0_i
            fREQi.z += -dE_dQ   * Qj;              // dEtot/dQ_i
            fREQi.w +=  dE_dH   * REQj.w * sH;     // dEtot/dH2i
            //printf( "evalExampleDerivs_LJQH2()[%3i,%3i] (%8s,%8s) dE_dH:  %20.10f   ELJ: %20.10f \n", i,j, params->atypes[ti].name, params->atypes[tj].name, dE_dH, ELJ, sH, REQj.w, REQi.w );
            if( bWJ ){ dEdREQs[j].add( Quat4d{
                       -dE_dR0,                    // dEtot/dR0_j
                       -dE_dE0  * REQi.y,          // dEtot/dE0_j
                       -dE_dQ   * Qi,              // dEtot/dQ_j
                        dE_dH   * REQi.w * sH,     // dEtot/dH2j
            }); }
        }
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }
//printf( "debug Etot= %g\n", Etot );exit(0);    
    return Etot;
}

__attribute__((hot)) 
//double evalExampleDerivs_LJQH2( int i0, int ni, int j0, int nj, int*  types, Vec3d* ps, Quat4d*  typeREQs, double* Qs, Quat4d* dEdREQs )const{
double evalExampleDerivs_LJQH2( int i0, int ni, int j0, int nj, int* __restrict__ types, Vec3d* __restrict__ ps, Quat4d* __restrict__ typeREQs, double* __restrict__ Qs, Quat4d* __restrict__ dEdREQs )const{
    const bool bWJ = bWriteJ&&dEdREQs;
    // printf("evalExampleDerivs_LJQH2() i0: %i ni: %i j0: %i nj: %i bWJ=%i\n", i0, ni, j0, nj, bWJ );
    // 
    // for(int i=0; i<ni+nj; i++){
    //     const Vec3d&  pi    = ps      [i ]; 
    //     const double  Qi    = Qs      [i ]; 
    //     const int     ti    = types   [i ];
    //     const Quat4d& REQi  = typeREQs[ti];
    //     printf( "evalExampleDerivs_LJQH2() i: %3i REQH( %10.3e %10.3e %10.3e %10.3e) Q: %10.3e pos( %10.3f %10.3f %10.3f )\n", i,  REQi.x,REQi.y,REQi.z,REQi.w, Qi, pi.x,pi.y,pi.z );
    // }
    double Etot = 0.0;
    for(int ii=0; ii<ni; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const Vec3d&  pi    = ps      [i ]; 
        const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        const Quat4d& REQi  = typeREQs[ti];
        Quat4d        fREQi = Quat4dZero;
        for(int jj=0; jj<nj; jj++){ 
            const int   j        = j0+jj;
            const double     Qj  = Qs[j];
            const Vec3d      dij = ps[j] - pi;
            const int        tj  = types[j];
            const Quat4d& REQj   = typeREQs[tj];
            const double R0      = REQi.x + REQj.x;
            const double E0      = REQi.y * REQj.y; 
            const double Q       = Qi     * Qj    ;
            double       H       = REQi.w * REQj.w;      // expected H2<0
            const double sH      = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            // --- Electrostatic
            const double r       = sqrt(dij.norm2() + r_safe*r_safe);
            const double ir      = 1/r;
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;
            //printf( "evalExampleDerivs_LJQH2() i: %3i j: %3i  r: %10.3e ir: %10.3e dE_dQ: %10.3e Eel: %10.3e Qi: %10.3e Qj: %10.3e\n", i, j, r, ir, dE_dQ, Eel, Qi, Qj );
            const double u       = R0/r;
            const double u3      = u*u*u;
            const double u6      = u3*u3;
            const double u6p     = ( 1.0 + H ) * u6;                     
            const double dE_dE0  = u6 * ( u6p - 2.0 );
            const double dE_dR0  = 12.0 * (E0/R0) * u6 * ( u6p - 1.0 );
            const double dE_dH  = -E0 * u6 * u6;
            const double ELJ     = E0 * dE_dE0;
            //if(bCheckRepulsion)[[unlikely]]{ checkSampleRepulsion( ELJ, i,j, ti,tj, r, true, true ); }
            // --- Energy and forces
            Etot    +=  ELJ + Eel;
            //printf( "evalExampleDerivs_LJQH2() i: %3i j: %3i  Eij: %10.3e\n", i, j, ELJ + Eel );
            //printf( "evalExampleDerivs_LJQH2() i: %3i j: %3i H: %10.3e R0: %10.3e E0: %10.3e Q: %10.3e Eel: %10.3e Eij: %10.3e\n", i, j, R0,E0,Q,H,  ELJ + Eel );
            //printf( "evalExampleDerivs_LJQH2()[%3i,%3i] (%8s,%8s) ELJ:  %20.10f   Eel: %20.10f \n", i,j, params->atypes[ti].name, params->atypes[tj].name , ELJ,Eel  );
            //{ int itypPrint=4; if( (ti==itypPrint) || (tj==itypPrint) ){ printf( "evalExampleDerivs_LJQH2()[%3i,%3i] (%8s,%8s) ELJ,Eel: %12.3e,%12.3e Q(%12.3e|%12.3e,%12.3e) dEdREQH(%12.3e,%12.3e,%12.3e,%12.3e)\n", i,j, params->atypes[ti].name, params->atypes[tj].name , ELJ,Eel, Q,Qi,Qj,  dE_dR0, dE_deps, dE_dQ, dE_dH2  ); } }
            fREQi.x += -dE_dR0;                    // dEtot/dR0_i
            fREQi.y += -dE_dE0  * REQj.y;          // dEtot/dE0_i
            fREQi.z += -dE_dQ   * Qj;              // dEtot/dQ_i
            fREQi.w +=  dE_dH   * REQj.w * sH;     // dEtot/dH2i
            //printf( "evalExampleDerivs_LJQH2()[%3i,%3i] (%8s,%8s) dE_dH:  %20.10f   ELJ: %20.10f \n", i,j, params->atypes[ti].name, params->atypes[tj].name, dE_dH, ELJ, sH, REQj.w, REQi.w );
            if( bWJ ){ dEdREQs[j].add( Quat4d{
                       -dE_dR0,                    // dEtot/dR0_j
                       -dE_dE0  * REQi.y,          // dEtot/dE0_j
                       -dE_dQ   * Qi,              // dEtot/dQ_j
                        dE_dH   * REQi.w * sH,     // dEtot/dH2j
            }); }
        }
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }
    // printAtomParamDerivs( ni+nj, dEdREQs, isamp_debug );
    //printf( "debug Etot= %g\n", Etot );exit(0);    
    return Etot;
}


void printFragAtoms(
    int i0, int ni, const int* __restrict__ types, const Vec3d* __restrict__ ps, const Quat4d* __restrict__ typeREQs, const double* __restrict__ Qs
)const{
    for(int k=0; k<ni; k++){
        int ia = i0 + k;
        int ti = types[ia];
        const Vec3d&  pi = ps[ia];
        const Quat4d& REQi = typeREQs[ti];
        double Qi = Qs[ia];
            printf("CPU: atom i %3d it %3d pos %16.8f %16.8f %16.8f %16.8f  REQH %16.8f %16.8f %16.8f %16.8f \n",
                   ia, ti, pi.x, pi.y, pi.z, Qi, REQi.x, REQi.y, REQi.z, REQi.w);
    }
}


__attribute__((hot)) 
double evalExampleDerivs_MorseQH2( int i0, int ni, int j0, int nj, int* __restrict__ types, Vec3d* __restrict__ ps, Quat4d* __restrict__ typeREQs, double* __restrict__ Qs, Quat4d* __restrict__ dEdREQs )const{
    double Etot = 0.0;
    const bool bWJ = bWriteJ&&dEdREQs;
    const double alpha   = kMorse; 
    // --- Debug block: print atom parameters for fragments i and j (CPU, similar to GPU)
    if(verbosity>0){
        printFragAtoms(j0,nj,types,ps,typeREQs,Qs);
        printFragAtoms(i0,ni,types,ps,typeREQs,Qs);
    }
    for(int ii=0; ii<ni; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const Vec3d&  pi    = ps      [i ]; 
        const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        const Quat4d& REQi  = typeREQs[ti];
        Quat4d        fREQi = Quat4dZero;
        double        Ei    = 0;  
        for(int jj=0; jj<nj; jj++){ 
            const int   j        = j0+jj;
            const double     Qj  = Qs[j];
            const Vec3d      dij = ps[j] - pi;
            const int        tj  = types[j];
            const Quat4d& REQj   = typeREQs[tj];
            const double R0      = REQi.x + REQj.x;
            const double E0      = REQi.y * REQj.y; 
            const double Q       = Qi     * Qj    ;
            double       H       = REQi.w * REQj.w;      // expected H2<0
            const double sH      = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            // --- Electrostatic
            double r             = sqrt(dij.norm2() + r_safe*r_safe);
            double ir            = 1/r;    
            const double dE_dQ   = ir * COULOMB_CONST;
            const double Eel     = Q * dE_dQ;

            // --- Morse
            //double alpha   = 6.0 / R0;
            
            double e       = exp( -alpha * ( r - R0 ) );
            double e2      = e * e;
            double e2p     = ( 1.0 + H ) * e2;
            double dE_dE0  = e2p - 2.0 * e;
            double dE_dR0  = 2.0 * alpha * E0 * ( e2p - e );
            double dE_dH   = - E0 * e2;
            double ELJ     =   E0 * dE_dE0;
            //if(bCheckRepulsion)[[unlikely]]{ checkSampleRepulsion( ELJ, i,j, ti,tj, r, true, true ); }
            // --- Energy and forces
            Ei    +=  ELJ + Eel;
            //if(verbosity>3)
            //printf("CPU: [%3i,%3i] tij(%2i,%2d) r %+10.6f REQH(%+10.6f,%+12.6e,%+12.6e,%+12.6e) | dE %+12.6e | dREQH( %+12.6e, %+12.6e, %+12.6e, %+12.6e)\n", i, j, ti, tj, r, R0, E0, Q, H, ELJ+Eel, -dE_dR0, -dE_dE0*REQj.y, -dE_dQ*Qj, dE_dH*REQj.w*sH );
            
            //{ int itypPrint=4; if( (ti==itypPrint) || (tj==itypPrint) ){ printf( "evalExampleDerivs_LJQH2()[%3i,%3i] (%8s,%8s) ELJ,Eel: %12.3e,%12.3e Q(%12.3e|%12.3e,%12.3e) dEdREQH(%12.3e,%12.3e,%12.3e,%12.3e)\n", i,j, params->atypes[ti].name, params->atypes[tj].name , ELJ,Eel, Q,Qi,Qj,  dE_dR0, dE_deps, dE_dQ, dE_dH2  ); } }
            fREQi.x +=  -dE_dR0;                   // dEtot/dR0_i
            fREQi.y +=  -dE_dE0 * REQj.y;          // dEtot/dE0_i
            fREQi.z +=  -dE_dQ  * Qj;              // dEtot/dQ_i
            fREQi.w +=  dE_dH   * REQj.w * sH;     // dEtot/dH2i

            if( bWJ ){ dEdREQs[j].add( Quat4d{
                        -dE_dR0,                   // dEtot/dR0_j
                        -dE_dE0 * REQi.y,          // dEtot/dE0_j
                        -dE_dQ  * Qi,              // dEtot/dQ_j
                         dE_dH  * REQi.w * sH,     // dEtot/dH2j
            }); }
            //printf( "debug i= %i j= %i fsi.x= %g fsi.y= %g fsi.z= %g fsi.w= %g fsj.x= %g fsj.y= %g fsj.z= %g fsj.w= %g\n", i, j, fsi.x, fsi.y, fsi.z, fsi.w, fsj.x, fsj.y, fsj.z, fsj.w );
        }

        //printf("CPU: atom i %3i ti %3i Ei %+12.6e fREQi( %+12.6e, %+12.6e, %+12.6e, %+12.6e )\n", i, ti, Ei,  fREQi.x, fREQi.y, fREQi.z, fREQi.w ); 
        Etot += Ei;
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }
    //printAtomParamDerivs( ni+nj, dEdREQs, isamp_debug );
    //printf( "CPU debug Etot= %g\n", Etot );
    return Etot;
}

__attribute__((hot)) 
inline static double funcVar_LJQH2( double r, double R0, double E0, double Q, double H, Quat4d& dEdREQH ){
    //const double ir2     = 1.0 / dij.norm2();
    //const double ir      = sqrt( ir2 );
    const double ir      = 1/r;
    const double ir2     = ir*ir;
    const double u2      = ir2 * ( R0 * R0 );
    const double u4      = u2 * u2;
    const double u6      = u4 * u2;
    const double u6p     = ( 1.0 + H ) * u6;                     
    dEdREQH.x            = 12.0 * (E0/R0) * u6 * ( u6p - 1.0 );
    dEdREQH.y            = u6 * ( u6p - 2.0 );
    dEdREQH.z            = ir * COULOMB_CONST;
    dEdREQH.w            = -E0 * u6 * u6;
    return E0*dEdREQH.y + Q*dEdREQH.z;
}

template <typename Func>
double evalExampleDerivs( Func func, int i0, int ni, int j0, int nj, int* types, Vec3d* ps, Quat4d* typeREQs, double* Qs, Quat4d* dEdREQs )const{
    double Etot = 0.0;
    const bool bWJ = bWriteJ&&dEdREQs;
    for(int ii=0; ii<ni; ii++){ // loop over all atoms[i] in system
        const int      i    = i0+ii;
        const Vec3d&  pi    = ps      [i ]; 
        const double  Qi    = Qs      [i ]; 
        const int     ti    = types   [i ];
        const Quat4d& REQi  = typeREQs[ti];
        Quat4d        fREQi = Quat4dZero;
        for(int jj=0; jj<nj; jj++){
            const int   j        = j0+jj;
            const double     Qj  = Qs[j];
            const Vec3d      dij = ps[j] - pi;
            const int        tj  = types[j];
            const Quat4d& REQj   = typeREQs[tj];
            double        H      = REQi.w * REQj.w;      // expected H2<0
            const double  sH     = (H<0.0) ? 1.0 : 0.0; // sH=1.0 if H2<0
            H *= sH;
            // --- Electrostatic
            Quat4d fREQH;
            Etot    += func( dij.norm(), REQi.x+REQj.x, REQi.y*REQj.y, Qi*Qj, H, fREQH );
            // --- Energy and forces
            fREQi.x +=  fREQH.x;                   // dEtot/dR0_i
            fREQi.y +=  fREQH.y * 0.5 * REQj.y;    // dEtot/dE0_i
            fREQi.z +=  fREQH.z   * Qj;            // dEtot/dQ_i
            fREQi.w +=  fREQH.w  * REQj.w * sH;    // dEtot/dH2i
            if(bWJ){ dEdREQs[j].add( Quat4d{
                        fREQH.x,                   // dEtot/dR0_j
                        fREQH.y * 0.5 * REQi.y,    // dEtot/dE0_j
                        fREQH.z   * Qi,            // dEtot/dQ_j
                        fREQH.w  * REQi.w * sH,    // dEtot/dH2j
            }); }
        }
        if(dEdREQs)dEdREQs[i].add(fREQi);
    }
//printf( "debug Etot= %g\n", Etot );exit(0);    
    return Etot;
}


// ======================================
// =========  OPTIMIZE  =================
// ======================================

__attribute__((hot)) 
double evalFitError(int itr, bool bOMP=true, bool bEvalSamples=true){
    double Err=0.0;
    DOFsToTypes(); 
    clean_fDOFs();
    if(bEvalSamples)[[likely]]{
        if(bOMP){  Err = evalSamples_omp();   }
        else    {  Err = evalSamples_noOmp(); }
    }
    if(bPrintBeforReg)printStepDOFinfo( itr, Err, "BEFOR_REG: " );
    if(bRegularize){ 
        double Ereg = regularizeDOFs(); 
        if(bAddRegError)Err += Ereg;
    }   
    if(bPrintAfterReg)printStepDOFinfo( itr, Err, "AFTER_REG: " );
    return Err;
}

void printDOFvalues(){
    printf( "FitREQ::printDOFvalues() \n" );
    printf( "# i          ityp    type_name                x                   dE/dx \n" );
    for(int i=0;i<nDOFs;i++){
        int ityp = DOFtoTyp[i].x;
        printf( "DOF %3i  t: %3i  %-8s %c :  %30.15f   %10.2e \n", i, ityp, params->atypes[ityp].name, "REQH"[DOFtoTyp[i].y],  DOFs[i], fDOFs[i] );
    }
}

__attribute__((hot)) 
double run( int ialg, int nstep, double Fmax, double dt, double max_step, double damping, bool bClamp, bool bOMP ){
    bSaveSampleToXYZ=false; 
    if( verbosity>1){ printf( "FitREQ::run() imodel %i ialg %i nstep %i Fmax %g dt %g max_step %g \n", imodel, ialg, nstep, Fmax, dt, max_step ); }
    if(weights){updateWeightsSum();}
    double Err=0;
    //noiseToDOFs(0.2);
    clear_fDOFbounds();
    if(bOMP){ bBroadcastFDOFs=true; realloc_sample_fdofs();  }
    double F2max=Fmax*Fmax;
    double F2;
    int nsamp = samples.size();
    for(int itr=0; itr<nstep; itr++){
        Err = evalFitError( itr, bOMP );
        switch(ialg){
            case 0: F2 = move_GD         (      dt, max_step          ); break;
            case 1: F2 = move_MD         (      dt, max_step, damping ); break;
            case 2: F2 = move_GD_BB_short( itr, dt, max_step          ); break;
            case 3: F2 = move_GD_BB_long ( itr, dt, max_step          ); break;
        }
        if( bClamp ){ limitDOFs(); } // TODO: should we put this before evalFitError() ?
        if( F2<F2max ){ printf("CONVERGED in %i iterations (|F|=%g < F2max= %g) \n", itr, sqrt(F2), Fmax ); break; }
    }
    printf("VERY FINAL |E|=%.15g  DOFs= ",Err     ); for(int j=0;j<nDOFs;j++){ printf("%.15g ", DOFs[j]); };printf("\n");
    printf("VERY FINAL |F|=%.15g fDOFs= ",sqrt(F2)); for(int j=0;j<nDOFs;j++){ printf("%.15g ",fDOFs[j]); };printf("\n");
    printDOFvalues();
    return Err;
}

__attribute__((hot)) 
double run_omp( int ialg, int nstep, double Fmax, double dt, double max_step, double damping, bool bClamp ){
    bSaveSampleToXYZ=false; 
    double Err=0;
    if( verbosity>1){ printf( "FitREQ::run() nstep %i Fmax %g dt %g isamp %i \n", nstep, Fmax, dt ); }
    if(weights){updateWeightsSum();}
    double F2max=Fmax*Fmax;
    double F2;
    int nsamp = samples.size();
    double Error=0;
    int itr=0;
    { bBroadcastFDOFs=true; realloc_sample_fdofs();  }
    #pragma omp parallel shared(itr, Error, nsamp, ialg, nstep, dt, max_step, F2, bRegularize, bClamp, verbosity )
    while(itr<nstep){
        #pragma omp single
        {
            DOFsToTypes(); 
            clean_fDOFs();
            Error = 0.0;
        }
        #pragma omp for reduction(+:Error)
        for(int i=0; i<nsamp; i++){
            double E; 
            Error+=evalSampleError( i, E );
        }
        #pragma omp single
        {
            reduce_sample_fdofs();
            //if(bPrintAfterReg)printStepDOFinfo( itr, Err, "FitREQ::run() BEFORE REGULARIZATION" );
            if(bRegularize){ 
                double Ereg = regularizeDOFs(); 
                if(bAddRegError)Err += Ereg;
            }   
            switch(ialg){
                case 0: F2 = move_GD         (      dt, max_step          ); break;
                case 1: F2 = move_MD         (      dt, max_step, damping ); break;
                case 2: F2 = move_GD_BB_short( itr, dt, max_step          ); break;
                case 3: F2 = move_GD_BB_long ( itr, dt, max_step          ); break;
            }
            if(bClamp     ){ limitDOFs();  }
            if( F2<F2max ){ 
                printf("CONVERGED in %i iterations \n", itr); 
                itr = nstep;  // to terminate the while-loop
            }
            itr++;
        }
    } // while(itr<nstep){
    printf("VERY FINAL  DOFs= "); for(int j=0;j<nDOFs;j++){ printf("%.15g ", DOFs[j]); };printf("\n");
    printf("VERY FINAL fDOFs= "); for(int j=0;j<nDOFs;j++){ printf("%.15g ",fDOFs[j]); };printf("\n");
    printDOFvalues();
    return Error;
}

__attribute__((hot)) 
__attribute__((pure))
static inline double constrain( double x, const Vec3d& regX, const Vec3d& regK, double& fout ){
    double E = 0;
    double f = 0;
    if(x<regX.x){
        double d = x      -regX.x; 
        f        =      -d*regK.x;
        E        = 0.5*d*d*regK.x;
    }else if(x>regX.z){
        double d = x      -regX.z; 
        f        =      -d*regK.z;
        E        = 0.5*d*d*regK.z;
    }
    if( regK.y > 0){
        double d  = x-regX.y;
        f        -=       d*regK.y;
        E        += 0.5*d*d*regK.y;
    }
    fout += f;
    return E;
}

void noiseToDOFs(double d){
    for(int i=0; i<nDOFs; i++){ DOFs[i]+=randf(-d,d); }
}


// New regularization function operating per-DOF
__attribute__((hot)) 
double regularizeDOFs(){
    //printf("regularizeDOFs() nDOFs=%i @DOFregX=%p @DOFregX=%p @DOFs=%p @fDOFs=%p @DOFtoTyp=%p \n",  nDOFs, DOFregX, DOFregK, DOFs, fDOFs, DOFtoTyp); 
    double E = 0;
    for(int i=0; i<nDOFs; i++){   
        E += constrain( DOFs[i], DOFregX[i], DOFregK[i], fDOFs[i] );
        //{ Vec2i tc    = DOFtoTyp[i]; printf( "regularizeDOFs() i: %3i   %8s|%c x: %10.3e f: %10.3e E: %10.3e\n", i,  params->atypes[tc.x].name, "REQH"[tc.y],  DOFs[i], fDOFs[i], E );   }
    }
    //printf( "regularizeDOFs() END E: %10.3e\n", E );
    return E;
}

__attribute__((hot)) 
void limitDOFs(){
    for(int i=0; i<nDOFs; i++){   DOFs[i] = _clamp(DOFs[i], DOFlimits[i].x, DOFlimits[i].y); }
    //printf("limitDOFs() DOFs: "); for(int i=0;i<nDOFs;i++){ printf("%8.2e ", DOFs[i]); };printf("\n");
    //printf("limitDOFs() DOFs: "); for(int i=0;i<nDOFs;i++){ printf("%8.2e ", DOFlimits[i].x); };printf("\n");
    //printf("limitDOFs() DOFs: "); for(int i=0;i<nDOFs;i++){  printf("%8.2e ", DOFlimits[i].y); };printf("\n");
}



/**
 * This function limits the time step based on the maximum step size and the actual maximum force magnitude in the fDOFs array. It is used in the gradient descent and molecular dynamics optimization algorithms to make sure it is stable.
 * @param dt The time step to be limited.
 * @return The limited time step.
 */
__attribute__((hot)) 
double limit_dt(double dt, double max_step){
    double fm=0;
    int ifm;
    for(int i=0; i<nDOFs; i++){ double f=fabs(fDOFs[i]);  if(f>fm){fm=f; ifm=i;}  }
    //for(int i=0; i<nDOFs; i++){double f=fabs(fDOFs[i]/DOFs[i]); if(f>fm){fm=f; ifm=i;}}
    if(dt*fm>max_step){
        double new_dt = max_step/fm;
        //printf( "limit_dt %10.3e -> %10.3e max_fDOF[%3i]=%10.3e  max_fDOF*dt: %10.3e max_step: %8.3e \n", dt, new_dt, ifm, fDOFs[ifm], -fDOFs[ifm]*dt, max_step );
        //printf( "limit_dt %g\n", dt );
        dt=new_dt;
    }
    return dt;
}

__attribute__((hot)) 
double limit_dt_MD(double dt, double max_step, double cdamp){
    double sm = 0.0;
    int ism;
    for(int i=0; i<nDOFs; i++){double s=fabs((vDOFs[i]*cdamp-fDOFs[i]*dt)*dt); if(s>sm){sm=s;ism=i;}}
    if(sm>max_step){
        double v = vDOFs[ism] * cdamp;
        double finv = 1.0/fDOFs[ism];
        dt = sqrt( 0.25*v*v*finv*finv + max_step*fabs(finv) ) - 0.5*fabs(v*finv);
//sm=0.0;for(int i=0; i<nDOFs; i++){double s=fabs((vDOFs[i]*cdamp-fDOFs[i]*dt)*dt); if(s>sm){sm=s;}}
        printf( "limit_dt %g\n", dt );
    }
//printf( "check_dt dt=%g max_step=%g\n", dt, sm );
    return dt;
}

__attribute__((hot)) 
double limit_dt_MD_nodamp(double dt, double max_step){
    double sm = 0.0;
    int ism;
    for(int i=0; i<nDOFs; i++){double s=fabs((vDOFs[i]-fDOFs[i]*dt)*dt); if(s>sm){sm=s;ism=i;}}
    if(sm>max_step){
        double v = vDOFs[ism];
        double finv = 1.0/fDOFs[ism];
        dt = sqrt( 0.25*v*v*finv*finv + max_step*fabs(finv) ) - 0.5*fabs(v*finv);
//sm=0.0;for(int i=0; i<nDOFs; i++){double s=fabs((vDOFs[i]-fDOFs[i]*dt)*dt); if(s>sm){sm=s;}}
        printf( "limit_dt %g\n", dt );
    }
//printf( "check_dt dt=%g max_step=%g\n", dt, sm );
    return dt;
}

/**
 * Moves fitting parameters using the gradient descent (GD) method in order to minimize the fitting error.
 * @param dt The time step ( the higher the value, the faster the convergence, but the less stable the algorithm is).
 * @return Sum of squares of the variatinal derivatives of the fitting error with respect to all fitting parameters.
 */
__attribute__((hot)) 
double move_GD( double dt, double max_step=-0.1 ){
    //printf("now in move_GD\n");
    double F2 = 0;
    if(max_step>0)dt=limit_dt(dt,max_step);
    for(int i=0; i<nDOFs; i++){
        double f = fDOFs[i];
        DOFs[i] += f*dt;
        F2      += f*f;
    }
    return F2;
}

// compute optimal dt according to the Barzilai-Borwein method
__attribute__((hot)) 
double move_GD_BB_short( int step, double dt, double max_step ){
    double F2 = 0;
    if(step>0){
        double dxdg = 0.0;
        double dgdg = 0.0;
        for(int i=0; i<nDOFs; i++){
            double dx = DOFs[i] - DOFs_old[i];
            double dg = fDOFs[i] - fDOFs_old[i];
            dxdg += dx*dg;
            dgdg += dg*dg;
        }
        dt = fabs(dxdg)/dgdg;
        //dt = dxdg/dgdg;
        if(fabs(dxdg)<=1e-10*dgdg){dt=1e-11;}
    }
    if(max_step>0)dt=limit_dt(dt,max_step);
    printf("step= %i dt= %g\n", step, dt );
    for(int i=0; i<nDOFs; i++){
        DOFs_old[i] = DOFs[i];
        fDOFs_old[i] = fDOFs[i];
        double f = fDOFs[i];
        DOFs[i] += f*dt;
        F2 += f*f;
    }
    // stop the algorithm if the step is too small
    //if(dt<1e-10){ return -F2; }
    return F2;
}

// compute optimal dt according to the Barzilai-Borwein method
__attribute__((hot)) 
double move_GD_BB_long( int step, double dt, double max_step ){
    double F2 = 0;
    if(step>0){
        double dxdx = 0.0;
        double dxdg = 0.0;
        for(int i=0; i<nDOFs; i++){
            double dx = DOFs[i] - DOFs_old[i];
            double dg = fDOFs[i] - fDOFs_old[i];
            dxdx += dx*dx;
            dxdg += dx*dg;
        }
        dt = dxdx/fabs(dxdg); // long BB step
        //dt = dxdx/dxdg; // long BB step
        if(dxdx<=1e-10*fabs(dxdg)){dt=1e-11;}
    }
    if(max_step>0)dt=limit_dt(dt,max_step);
    printf("step= %i dt= %g\n", step, dt );
    for(int i=0; i<nDOFs; i++){
        DOFs_old[i] = DOFs[i];
        fDOFs_old[i] = fDOFs[i];
        double f = fDOFs[i];
        DOFs[i] += f*dt;
        F2 += f*f;
    }
    // stop the algorithm if the step is too small
    //if(dt<1e-10){ return -F2; }
    return F2;
}

/**
 * Moves fitting parameters using the damped molecular dynamics (leap-frog algorithm) in order to minimize the fitting error.
 * @param dt The time step ( the higher the value, the faster the convergence, but the less stable the algorithm is).
 * @param damp The damping factor to apply to the velocity of each degree of freedom. Default value is 0.1.
 * @return Sum of squares of the variatinal derivatives of the fitting error with respect to all fitting parameters.
 */
__attribute__((hot)) 
double move_MD( double dt, double max_step=-0.1, double damp=0.1, bool bClimbBreak=true ){
    double cdamp = 1.0-damp;
    if(bClimbBreak){
        double fv = 0.0; for(int i=0; i<nDOFs; i++){ fv += vDOFs[i]*fDOFs[i]; }
        //printf( "move_MD fv= %g\n", fv );
        if(fv<0.0){      for(int i=0; i<nDOFs; i++){       vDOFs[i] = 0.0;    }; printf( "ClimbBreak <f|v>=%g\n", fv ); } 
    }
    double F2 = 0.0;
    if(max_step>0.0){ dt=limit_dt_MD(dt,max_step,cdamp); };
    for(int i=0; i<nDOFs; i++){
        double f = fDOFs[i];
        double v = vDOFs[i];
        v       *= cdamp;
        v       += f*dt * DOFinvMass[i];
        vDOFs[i] = v;
        DOFs[i] += v*dt;
        F2      += f*f;
    }
    return F2;
}

/// @brief Cleans the derivative array by setting all its elements to zero.
void clean_fDOFs    ()                { for(int i=0; i<nDOFs; i++){ fDOFs[i]=0;                          }}
void updateDOFbounds( double* fDOFs_ ){ for(int i=0; i<nDOFs; i++){ fDOFbounds[i].enclose( fDOFs_[i] );  }}

Vec2d getMinMax( int n, double* vec ){
    Vec2d bd = Vec2d{+1e+300,-1e+300};
    for(int i=0; i<n; i++){
        double v = vec[i];
        if(v<bd.x){ bd.x=v; }
        if(v>bd.y){ bd.y=v; }
    }
    return bd;
} 

void printStepDOFinfo( int istep, double Err, const char* label="" ){
    Vec2d bd = getMinMax( nDOFs, fDOFs );
    if( verbosity>2){ 
        printf( "%s step: %i Err= %g  min,max= %g %g \n", label, istep, Err, bd.x, bd.y );
        printDOFs(); 
    }else if( verbosity>1){
        //int nsamp = samples.size();
        double F2 = 0.0;                           for(int i=0; i<nDOFs; i++){ F2 += fDOFs[i]*fDOFs[i]; }
        double F = sqrt(F2);
        if(bPrintDOFs ){ printf("%s step: %5i |E|: %8.3e |F|: %8.3e  DOFs: ",label, istep, Err, F); for(int j=0; j<nDOFs; j++){ printf("%10.2e ", DOFs[j]); }; printf("\n"); }
        if(bPrintfDOFs){ printf("%s step: %5i |E|: %8.3e |F|: %8.3e fDOFs: ",label, istep, Err, F); for(int j=0; j<nDOFs; j++){ printf("%10.2e ",fDOFs[j]); }; printf("\n"); }
    }
    if( isnan(Err)                   ){ printf( "ERROR in %s step: %i Err= %g \n"        , label, istep, Err ); exit(0); }
    if ( bd.x < -1e+8 || bd.y > 1e+8 ){ printf( "ERROR in %s step: %i Fmin,max= %g %g \n", label, istep, bd.x, bd.y ); exit(0); }
}

const char* REQcomponentToStr(int i){
    switch(i){
        case 0: return "R";
        case 1: return "E";
        case 2: return "Q";
        case 3: return "H";
        default: return "?";
    }
}

void printDOFmapping() {
    printf("printDOFmapping()\n");
    for(int i=0; i<ntype; i++){
        const Quat4i& tt = typToREQ[i];
        if(tt.x>=0 || tt.y>=0 || tt.z>=0 || tt.w>=0){
            printf("Type %3d (%8s):\n", i, params->atypes[i].name);
            if(tt.x>=0) printf("  DOF[%3d] -> %s (vdW radius)\n",     tt.x, REQcomponentToStr(0));
            if(tt.y>=0) printf("  DOF[%3d] -> %s (vdW energy)\n",     tt.y, REQcomponentToStr(1));
            if(tt.z>=0) printf("  DOF[%3d] -> %s (charge)\n",         tt.z, REQcomponentToStr(2));
            if(tt.w>=0) printf("  DOF[%3d] -> %s (H-bond param)\n",   tt.w, REQcomponentToStr(3));
        }
    }
}

void printDOFsToTypes() const {
    printf("printDOFsToTypes() nDOFs=%i\n", nDOFs);
    for(int i=0; i<nDOFs; i++){
        const Vec2i& rt = DOFtoTyp[i];
        const char comp = "REQH"[rt.y];
        printf("%3i -> %3i|%i  %-8s %c \n", i, rt.x, rt.y,  params->atypes[rt.x].name, comp);
    }
    //printf("\n");
}

void printTypesToDOFs() const {
    printf("printTypesToDOFs() ntype=%i\n", ntype);
    for(int i=0; i<ntype; i++){
        const Quat4i& tt = typToREQ[i];
        if(tt.x>=0 || tt.y>=0 || tt.z>=0 || tt.w>=0){
            printf("%-8s %3i { ", params->atypes[i].name, i );
            if(tt.x>=0) printf("R=%d ", tt.x);
            if(tt.y>=0) printf("E=%d ", tt.y);
            if(tt.z>=0) printf("Q=%d ", tt.z);
            if(tt.w>=0) printf("H=%d ", tt.w);
            printf("}\n");
        }
    }
    //printf("\n");
}

void printDOFs() const {
    printf("printDOFvalues() nDOFs=%i\n", nDOFs);
    for(int i=0; i<nDOFs; i++){
        const Vec2i& rt = DOFtoTyp[i];
        char* tname = params->atypes[rt.x].name;
        const char comp = "REQH"[rt.y];
        printf("%3i ->(%3i|%i) %8s.%c : %20.10f dE/d%c: %20.10f \n", i, rt.x,rt.y, tname,  comp, DOFs[i], comp, fDOFs[i]);
    }
    //printf("\n");
}

void writeSampleToFile(FILE* fout, int iSample, const char* commentRest, bool bOneLetter=false){
    Atoms* atoms = samples[iSample];
    // Header with n0, energy, and optional remainder of original comment
    fprintf(fout, "%d\n", atoms->natoms);
    if(commentRest && commentRest[0]!='\0'){
        fprintf(fout, "# n0 %d E_tot %g %s", atoms->n0, atoms->Energy, commentRest);
    }else{
        fprintf(fout, "# n0 %d E_tot %g\n", atoms->n0, atoms->Energy);
    }

    // Use raw atoms data to avoid dependency on typToREQ/DOFs during early loadXYZ phase
    AddedData* ad = (AddedData*)atoms->userData;
    if(ad){ ad->fill_host(); }
    //printf("writeSampleToFile(iSample=%d): natoms=%d n0=%d nep=%d\n", iSample, atoms->natoms, atoms->n0, ad?ad->nep:-1);
    int ndummy=0; for(int i=0;i<atoms->natoms;i++){ if(ad && ad->host && ad->host[i]>=0) ndummy++; }
    //printf("  host-detected dummy count: %d\n", ndummy);
    std::string aname;
    for(int i=0; i<atoms->natoms; i++){
        int ityp = atoms->atypes[i];
        aname = params->atomTypeNames[ityp];
        const Vec3d& p = atoms->apos[i];
        double q = atoms->charge ? atoms->charge[i] : 0.0;
        int host = (ad && ad->host) ? ad->host[i] : -1;

        // Only truncate to one-letter for core atoms; keep full dummy names (e.g., E_h)
        if(bOneLetter && host<0){ aname[1] = '\0'; }
        if(host<0){ fprintf(fout, "%s   %15.10f   %15.10f   %15.10f   %12.6f \n",     aname.c_str(), p.x, p.y, p.z, q); }
        else      { fprintf(fout, "%s   %15.10f   %15.10f   %15.10f   %12.6f   0.50%i\n", aname.c_str(), p.x, p.y, p.z, q, host); }
        //if(host>=0){ printf("  atom %d type=%s is DUMMY host=%d\n", i, aname, host); }
        //fprintf(fout, "%s   %15.10f   %15.10f   %15.10f   %12.6f   -%i\n", aname, p.x, p.y, p.z, q, host);
    }
}

void exportSampleToXYZ(int iSample, const char* filename){
    if(iSample < 0 || iSample >= samples.size()){
        printf("ERROR in FitREQ::exportSampleToXYZ: iSample=%d is out of range [0..%ld-1]\n", iSample, samples.size());
        return;
    }
    FILE* fout = fopen(filename, "w");
    if(fout == NULL){
        printf("ERROR in FitREQ::exportSampleToXYZ: Cannot open file '%s' for writing.\n", filename);
        return;
    }
    writeSampleToFile(fout, iSample, nullptr);
    fclose(fout);
}

void exportAllSamplesToXYZ(const char* filename){
    printf("FitREQ::exportAllSamplesToXYZ(%s) samples.size()=%ld\n", filename, samples.size());
    FILE* fout = fopen(filename, "w");
    if(fout == NULL){
        printf("ERROR in FitREQ::exportAllSamplesToXYZ: Cannot open file '%s' for writing.\n", filename);
        return;
    }
    for(int i=0; i<samples.size(); i++){
        writeSampleToFile(fout, i, nullptr);
    }
    fclose(fout);
}


void printDOFregularization(){
    printf( "printDOFregularization()\n" );
    //printf("DOF  Type      Comp  Current       Position(min,x0,max)           Stiffness(min,k0,max)\n");
    for(int i=0; i<nDOFs; i++){
        const Vec2i& rt   = DOFtoTyp[i];
        const Vec2d& lim  = DOFlimits[i];
        const Vec3d& regX = DOFregX[i];
        const Vec3d& regK = DOFregK[i];
        //printf("[%2i] %8s.%c(%8.3f) limits( %10.2e %10.2e ) reg: x(%10.2e,%10.2e,%10.2e ) K(%10.2e,%10.2e,%10.2e )\n",   i, params->atypes[rt.x].name, "REQH"[rt.y],  DOFs[i], lim.x, lim.y,   regX.x, regX.y, regX.z,      regK.x, regK.y, regK.z        );
        printf("DOF: %2i %-8s %c x: %10.3f limits( %10.2e %10.2e ) reg: x( %10.3f %10.3f %10.3f ) K( %10.3f %10.3f %10.3f ) invMass: %10.3f\n",   i, params->atypes[rt.x].name, "REQH"[rt.y],  DOFs[i], lim.x, lim.y,   regX.x, regX.y, regX.z,      regK.x, regK.y, regK.z , DOFinvMass[i] );
    }
}

/**
 * @brief Copy static layout data for sample isamp into Python-provided buffers.
 * Cold path — call once on system load.
 * @param isamp Sample index
 * @param pos_out[natoms*3] — atom positions (x,y,z interleaved)
 * @param host_out[natoms] — host atom index (-1 for core atoms)
 * @param atype_out[natoms] — atom type index
 * @param dirs_out[nep*3] — normalized epair direction vectors (interleaved)
 * @param bs_out[nep*2] — (host_idx, epair_idx) bonds
 * @param n0_out — number of core atoms in fragment 0
 * @param nep_out — number of epairs
 */
void getSampleLayout( int isamp, double* pos_out, int* host_out, int* atype_out,
                      double* dirs_out, int* bs_out, int* n0_out, int* nep_out, int* natoms_out ){
    if(isamp<0 || isamp>=samples.size()) return;
    Atoms* atoms = samples[isamp];
    AddedData* ad = (AddedData*)atoms->userData;
    *n0_out = atoms->n0;
    *nep_out = ad ? ad->nep : 0;
    *natoms_out = atoms->natoms;
    for(int i=0; i<atoms->natoms; i++){
        pos_out[i*3  ] = atoms->apos[i].x;
        pos_out[i*3+1] = atoms->apos[i].y;
        pos_out[i*3+2] = atoms->apos[i].z;
        host_out[i] = (ad && ad->host) ? ad->host[i] : -1;
        atype_out[i] = atoms->atypes[i];
    }
    if(ad && dirs_out && bs_out){
        for(int j=0; j<ad->nep; j++){
            dirs_out[j*3  ] = ad->dirs[j].x;
            dirs_out[j*3+1] = ad->dirs[j].y;
            dirs_out[j*3+2] = ad->dirs[j].z;
            bs_out[j*2  ] = ad->bs[j].x;
            bs_out[j*2+1] = ad->bs[j].y;
        }
    }
}

/**
 * @brief Recompute epair positions for a range of samples [i0, i1) using current Lepairs.
 * Does NOT evaluate energies — pure geometry only.
 * Writes into apos_persist buffer (must call reallocAposPersist first).
 * @param i0 First sample index (inclusive)
 * @param i1 Last sample index (exclusive)
 */
const char* getAtomTypeName( int ityp ){
    if(ityp<0 || ityp>=params->atomTypeNames.size()) return "";
    return params->atomTypeNames[ityp].c_str();
}

void updateAllEpairPositions( int i0, int i1 ){
    if(!bPersistApos || !apos_persist) return;
    for(int isamp=i0; isamp<i1 && isamp<samples.size(); isamp++){
        Atoms* atoms = samples[isamp];
        AddedData* ad = (AddedData*)atoms->userData;
        if(!ad) continue;
        double* dst = apos_persist + isamp * natoms_max * 3;
        // Copy core positions
        for(int i=0; i<atoms->natoms; i++){
            dst[i*3  ] = atoms->apos[i].x;
            dst[i*3+1] = atoms->apos[i].y;
            dst[i*3+2] = atoms->apos[i].z;
        }
        // Reposition epairs
        for(int j=0; j<ad->nep; j++){
            int iX = ad->bs[j].x;
            int iE = ad->bs[j].y;
            double lep = Lepairs;
            if(bEpairDistByType){ lep = typeREQs[atoms->atypes[iE]].w; }
            double dx=0.0, dy=0.0, dz=0.0;
            if( ad->dpos ){ dx=ad->dpos[j].x; dy=ad->dpos[j].y; dz=ad->dpos[j].z; }  // flexible-epair displacement (must match fillTempArrays)
            dst[iE*3  ] = dst[iX*3  ] + ad->dirs[j].x * lep + dx;
            dst[iE*3+1] = dst[iX*3+1] + ad->dirs[j].y * lep + dy;
            dst[iE*3+2] = dst[iX*3+2] + ad->dirs[j].z * lep + dz;
        }
    }
}

}; // class FitREQ



#endif

