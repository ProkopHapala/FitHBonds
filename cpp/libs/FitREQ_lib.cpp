

#include "globals.h"

#include "testUtils.h"
#include "FitREQ.h"

// --- Segfault handler: prints stack trace on crash (near-zero overhead) ---
#include <execinfo.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>
static void crash_handler(int sig) {
    void *bt[64];
    int n = backtrace(bt, 64);
    fprintf(stderr, "\n=== CRASH (signal %d) — C++ stack trace ===\n", sig);
    backtrace_symbols_fd(bt, n, STDERR_FILENO);
    fprintf(stderr, "=== End stack trace ===\n");
    _exit(sig);
}
__attribute__((constructor)) static void init_crash_handler() {
    signal(SIGSEGV, crash_handler);
    signal(SIGABRT, crash_handler);
    signal(SIGFPE,  crash_handler);
    signal(SIGBUS,  crash_handler);
}
// --- End segfault handler ---

MMFFparams params;
FitREQ W;

#include "OptRandomWalk.h"
OptRandomWalk ropt;

//============================

//const std::vector<std::string>* atomTypeNames = 0;
#include "libUtils.h"

extern "C"{

void setVerbosity( int verbosity_, int idebug_, int PrintDOFs, int PrintfDOFs, int PrintBeforReg, int PrintAfterReg ){
    verbosity = verbosity_;
    idebug    = idebug_;
    #define _setbool(name) { if(name>0){W.b##name=true;}else if(name<0){W.b##name=false;} }
    _setbool( PrintDOFs     );
    _setbool( PrintfDOFs    );
    _setbool( PrintBeforReg );
    _setbool( PrintAfterReg );
    #undef _setbool
    printf( "setVerbosity() verbosity %i idebug %i \n", verbosity, idebug );
    printf( "setVerbosity() PrintDOFs %i PrintfDOFs %i PrintBeforReg %i PrintAfterReg %i \n", W.bPrintDOFs, W.bPrintfDOFs, W.bPrintBeforReg, W.bPrintAfterReg );
}

// bool  bEvalJ          = false;    // Should we evaluate variational derivatives on Fregment J 
// bool  bWriteJ         = false;    // Should we write variational derivatives to Fregment J ( inner loop over j )
// bool  bCheckRepulsion = false;    // Should we check maximum repulsion (EijMax) inside inner loop over j for each sample atoms ?
// bool  bRegularize     = true;     // Should we apply additional regularization forces to otimizer ( beside the true variational forces from inter-atomic forcefield ? )
// bool  bAddRegError    = true;     // Should we add regularization error to total error ?
// bool  bEpairs         = true;     // Should we add electron pairs to the molecule ?
// //bool  bOptEpR = false;          // Should we optimize electron pair distance (from host atom) ?
// bool  bBroadcastFDOFs = false;    // Should we broadcast fDOFs (each sample to its own chunk of memory) to prevent atomic-write conflicts ?
// bool  bUdateDOFbounds = true;     // Should we update fDOFbounds after each sample ?
// bool  bEvalOnlyCorrections = false;  // Split evaluation and optimization to Emodel0 and Ecorrection (where only Ecorrection is updated every iteration)
void setup( int imodel, int EvalJ, int WriteJ, int CheckRepulsion, int Regularize, int AddRegError, int Epairs, int BroadcastFDOFs, int UdateDOFbounds, int EvalOnlyCorrections, int useTypeQ){
    W.imodel = imodel;
    #define _setbool(name) { if(name>0){W.b##name=true;}else if(name<0){W.b##name=false;} }
    _setbool( EvalJ          );
    _setbool( WriteJ         );
    _setbool( CheckRepulsion );
    _setbool( Regularize     );
    _setbool( AddRegError    );
    _setbool( Epairs         );
    _setbool( BroadcastFDOFs );
    _setbool( UdateDOFbounds );
    _setbool( EvalOnlyCorrections );
    _setbool( useTypeQ       );
    printf("FitREQ::setup() buseTypeQ=%i\n", W.buseTypeQ);
    #undef _setbool
}

void setGlobalParams( double kMorse, double Lepairs ){
    W.kMorse   = kMorse;
    W.Lepairs  = Lepairs;
}

void getSampleLayout( int isamp, double* pos_out, int* host_out, int* atype_out,
                      double* dirs_out, int* bs_out, int* n0_out, int* nep_out, int* natoms_out ){
    W.getSampleLayout( isamp, pos_out, host_out, atype_out, dirs_out, bs_out, n0_out, nep_out, natoms_out );
}

const char* getAtomTypeName( int ityp ){
    return W.getAtomTypeName( ityp );
}

void updateAllEpairPositions( int i0, int i1 ){
    W.updateAllEpairPositions( i0, i1 );
}

void reallocAposPersist(){
    W.reallocAposPersist();
}

int getTypesPresent( int* out ){
    int n = W.typesPresent.size();
    if(out){ for(int i=0; i<n; i++){ out[i] = W.typesPresent[i]; } }
    return n;
}

//bool bListOverRepulsive    = true;   // Should we list overrepulsive samples? 
//bool bSaveOverRepulsive    = false;  // Should we save overrepulsive samples to .xyz file?
//bool bPrintOverRepulsive   = true;   // Should we print overrepulsive samples? 
//bool bDiscardOverRepulsive = true;   // Should we discard overrepulsive samples? ( i.e. ignore them as training examples )

// int    iWeightModel    = 1;    // weight of model energy 1=linear, 2=cubic_smooth_step  
// double EmodelCut       = 10.0; // sample model energy when we consider it too repulsive and ignore it during fitting
// double EmodelCutStart  = 5.0;  // sample model energy when we start to decrease weight in the fitting  

void setFilter( double EmodelCut, double EmodelCutStart, int iWeightModel, int ListOverRepulsive, int SaveOverRepulsive, int PrintOverRepulsive, int DiscardOverRepulsive, int WeightByEmodel ){
    W.EmodelCut      = EmodelCut;
    W.EmodelCutStart = EmodelCutStart;
    W.iWeightModel   = iWeightModel;
    #define _setbool(name) { if(name>0){W.b##name=true;}else if(name<0){W.b##name=false;} }
    _setbool( ListOverRepulsive );
    _setbool( SaveOverRepulsive );
    _setbool( PrintOverRepulsive);
    _setbool( DiscardOverRepulsive );
    _setbool( WeightByEmodel );
    #undef _setbool
    printf( "setFilter(): EmodelCut=%g EmodelCutStart=%g iWeightModel=%i ListOverRepulsive=%i SaveOverRepulsive=%i PrintOverRepulsive=%i DiscardOverRepulsive=%i \n",  W.EmodelCut, W.EmodelCutStart, W.iWeightModel, W.bListOverRepulsive, W.bSaveOverRepulsive, W.bPrintOverRepulsive, W.bDiscardOverRepulsive );
    { printf( "setFilter() weight samples:\n #i     E            weight \n" ); int n=10; for(int i=0; i<=n; i++){  double wi,E=W.EmodelCutStart+i*(W.EmodelCut-W.EmodelCutStart)/n; W.smoothWeight( E, wi ); printf( "%3i %16.8e %16.8e \n", i, E, wi ); } }
}


int loadDOFSelection( const char* fname ){
    return W.loadDOFSelection( fname );
}

// int loadTypeSelection( const char* fname ){
//     return W.loadTypeSelection( fname );
// }

int loadWeights( const char* fname ){
    return W.loadWeights( fname );
}

void loadTypes( const char* fname_ElemTypes, const char* fname_AtomTypes ){
    params.loadElementTypes( fname_ElemTypes );
    params.loadAtomTypes( fname_AtomTypes ); 
    W.params=&params;
}

int loadXYZ( const char* fname, bool bAddEpairs, bool bOutXYZ, bool bEvalOnlyCorrections ){ W.bEvalOnlyCorrections=bEvalOnlyCorrections; return W.loadXYZ( fname, bAddEpairs, bOutXYZ );}

void clearSamples(){ W.clearSamples(); }

void setWeights( int n, double* weights ){
   _realloc( W.weights, n );
   for(int i=0; i<n; i++){ W.weights[i]=weights[i]; }     
}

int export_Erefs( double* Erefs ){ return W.export_Erefs( Erefs ); }

/// @brief Return total number of epair correction columns (rebuilds pairFits)
int getNPairCols(){
    W.buildPairFits();
    return W.nPairCols;
}

/// @brief Build streamed normal equations for epair R4blob-Lorentz basis; returns sumWB2
/// @param npar must match W.nPairCols (checked)
/// @param ATWA output npar×npar matrix (row-major)
/// @param ATWb output npar vector
double buildNormalEqs_EpairR4blobLorentz(int npar, double* ATWA, double* ATWb){
    W.buildPairFits();
    if(npar!=W.nPairCols){ printf("ERROR buildNormalEqs_EpairR4blobLorentz(): npar=%i expected=%i\n", npar, W.nPairCols); abort(); }
    double sumWB2;
    W.buildNormalEqs_EpairR4blobLorentz(ATWA, ATWb, sumWB2);
    return sumWB2;
}

/// @brief Per-sample correction basis vector for parity testing
void evalSampleCorrectionPhi_EpairR4blobLorentz(int isamp, int npar, double* phi){
    W.evalSampleCorrectionPhi_EpairR4blobLorentz(isamp, phi, npar);
}

/// @brief Fixed atom-only Morse+Coulomb cross-fragment energy for sample isamp
double evalSampleBaseAtoms(int isamp){
    return W.evalSampleBaseAtoms(isamp);
}

/// @brief Set epair basis type (>0: linear 1=polyExp,2=polyGauss,3=smoothstep; <0: nonlinear -1=gauss,-2=exp,-3=fcLorentz) and power/npow
void setEpairBasis(int ibasis, int npow){
    W.epairBasisType = ibasis;
    W.epairBasisPow  = npow;
}

/// @brief Set epair power iteration scheme: 0=sequential (powers 2,3,4,5...), 1=doubling (powers 2,4,8,16...)
void setEpairPowScheme(int scheme){
    W.epairPowScheme = scheme;
}

/// @brief Set cutoff distance Rc for linear epair basis functions
void setLinearEpairCutoff(double rc){
    W.linearEpairCutoff = rc;
}

/// @brief Generic streamed normal equations using selected epair basis; returns sumWB2
double buildNormalEqs_Epair(int npar, double* ATWA, double* ATWb){
    W.buildPairFits();
    if(npar!=W.nPairCols){ printf("ERROR buildNormalEqs_Epair(): npar=%i expected=%i\n", npar, W.nPairCols); abort(); }
    double sumWB2;
    W.buildNormalEqs_Epair(ATWA, ATWb, sumWB2);
    return sumWB2;
}

/// @brief Generic per-sample correction basis vector for parity testing
void evalSampleCorrectionPhi_Epair(int isamp, int npar, double* phi){
    W.evalSampleCorrectionPhi_Epair(isamp, phi, npar);
}

/// @brief Export pair fits mapping: for each active pair, write (te, ta, epairCol) into output arrays.
/// Returns the number of active pairs.  Call after buildPairFits (e.g. after getNPairCols).
int getPairFitsMapping(int* te_out, int* ta_out, int* col_out){
    W.buildPairFits();
    int n = 0;
    for(int te=0; te<W.ntype; te++){
        for(int ta=0; ta<W.ntype; ta++){
            int col = W.pairFits[te*W.ntype + ta].epairCol;
            if(col >= 0){
                if(te_out) te_out[n] = te;
                if(ta_out) ta_out[n] = ta;
                if(col_out) col_out[n] = col;
                n++;
            }
        }
    }
    return n;
}

double run( int ialg, int iparallel, int nstep, double Fmax, double dt, double max_step, double damping, bool bClamp ){
    printf( "run(ialg=%i,iparallel=%i,imodel=%i,nstep=%6i,nsamp=%6i) bEvalJ=%i bWriteJ=%i bJ=%i \n", ialg, iparallel, W.imodel, nstep, W.samples.size(),  W.bEvalJ, W.bWriteJ, (W.bEvalJ&&(!W.bWriteJ)) );
    long t0 = getCPUticks();
    double Err=0;
    switch (iparallel){
        case 0:{ Err=W.run    ( ialg, nstep, Fmax, dt, max_step, damping, bClamp, false ); } break;
        case 1:{ Err=W.run    ( ialg, nstep, Fmax, dt, max_step, damping, bClamp, true  ); } break;
        case 2:{ Err=W.run_omp( ialg, nstep, Fmax, dt, max_step, damping, bClamp        ); } break;
    }
    double T = (getCPUticks()-t0);
    printf( "Time: run(nstep=%6i,nsamp=%6i,iparallel=%i) T= %8.3f [MTicks] %8.3f [ticks/conf]\n", nstep, W.samples.size(), iparallel, T*1e-6, T/(W.samples.size()*nstep) );
    return Err;
}

void exportSampleToXYZ(int i, const char* fname){
    if(W.samples.size() > i && i >= 0) {
        W.exportSampleToXYZ(i, fname);
    } else {
        printf("ERROR in exportSampleToXYZ: sample index %d is out of range.\n", i);
    }
}

void exportAllSamplesToXYZ(const char* fname){
    W.exportAllSamplesToXYZ(fname);
}

static double evalFitError( int n, double * Xs ){
    for(int i=0; i<W.nDOFs; i++) { W.DOFs[i] = Xs[i]; }
    return W.evalFitError( -1, W.iparallel>0 );
};
double optimize_random(int nstep, double stepSize=0.1) {
    ropt.getEnergy = evalFitError;
    ropt.realloc(W.nDOFs, W.DOFs);
    ropt.run(nstep, stepSize);
    ropt.dealloc();
    return ropt.Ebest;
}

void setTypeToDOFs  (int i, double* REQ ){ W.setTypeToDOFs  ( i, *(Quat4d*)REQ ); }
void getTypeFromDOFs(int i, double* REQ ){ W.getTypeFromDOFs( i, *(Quat4d*)REQ ); }

double getEs( double* Es, double* Fs, bool bOmp, bool bDOFtoTypes, char* xyz_name){
    //printf( "getEs() imodel %i nDOFs %i bOmp %i bDOFtoTypes %i bEvalOnlyCorrections=%i xyz_name=%s @DOFtoTyp=%p  @Es=%p @Fs=%p \n", W.imodel, W.nDOFs, bOmp, bDOFtoTypes, W.bEvalOnlyCorrections, xyz_name, W.DOFtoTyp, Es, Fs );
    //W.imodel=imodel;
    if(xyz_name){ W.xyz_out=xyz_name; W.bSaveSampleToXYZ=true; }else{ W.bSaveSampleToXYZ=false; }
    if(bDOFtoTypes)W.DOFsToTypes(); 
    W.clean_fDOFs();
    double E = 0;
    if(W.bEvalOnlyCorrections){
       int isamp=0;
       W.printSampleFitSplit(isamp);
       W.printSampleFittedAtoms(isamp);
       double Ecorr=0, Efull=0;  
       W.evalSample_uncorr   ( isamp );
       W.evalSampleError_corr( isamp, Ecorr );
       W.evalSampleError     ( isamp, Efull );
       exit(0);
       W.evalSamples_uncorr();
       E = W.evalSamples_corr( Es ); 
       
    }else
    if( bOmp ){ E = W.evalSamples_omp  ( Es ); }
    else      { E = W.evalSamples_noOmp( Es ); }
    //for(int i=0; i<W.samples.size(); i++){ printf( "getEs() sample[%i] E: %20.10f \n", i, Es[i] ); }
    if( Fs ){ for(int i=0; i<W.nDOFs; i++){ Fs[i] = W.fDOFs[i]; } }
    W.bSaveSampleToXYZ=false; 
    return E;
}

void scanParam( int iDOF, int n, double* xs,  double* Es, double* Fs, bool bEvalSamples ){
    //W.bRegularize=bRegularize;
    bool bOmp = W.iparallel>0;
    printf( "scanParam() iDOF: %i imodel: %i n: %i bOmp: %i\n", iDOF, W.imodel, n, bOmp );
    {// Add DOF name and component info
        int typ = W.DOFtoTyp[iDOF].x;
        int comp = W.DOFtoTyp[iDOF].y;
        char compName[5] = "REQH";
        printf( "scanParam() DOF[%i]: type %i (%s) component %i (%c) xstart: %g\n", iDOF, typ, W.params->atypes[typ].name, comp, compName[comp], W.DOFs[iDOF] );
    }
    W.clear_fDOFbounds();
    if(bOmp){ W.bBroadcastFDOFs=true; W.realloc_sample_fdofs();  }
    for(int i=0; i<n; i++){
        W.DOFs[iDOF] = xs[i];
        printf( "\n##### scanParam()[%3i] W.DOFs[%3i]: %20.10f      %8s.%c \n", i, iDOF,     W.DOFs[iDOF],    W.params->atypes[W.DOFtoTyp[iDOF].x].name,  "REQH"[W.DOFtoTyp[iDOF].y]  );
        double E = W.evalFitError( i, bOmp, bEvalSamples );
        if(Fs)Es[i] = E;
        if(Fs)Fs[i] = W.fDOFs[iDOF];
        //if( verbosity>1){ printf( "scanParam()[%3i] W.DOFs[%3i]: %20.10f E: %20.10f  F: %20.10f \n", i, iDOF, W.DOFs[iDOF], E, W.fDOFs[iDOF] ); }
    }
}

void scanParam2D( int iDOFx, int iDOFy, int nx, int ny, double* xs, double* ys,  double* Es, double* Fx, double* Fy, bool bEvalSamples ){
    printf( "scanParam() iDOFx %i iDOFy %i imodel %i nx %i ny %i \n", iDOFx, iDOFy, W.imodel, nx, ny );
    W.clear_fDOFbounds();
    //W.bRegularize=bRegularize;
    bool bOmp = W.iparallel>0;
    if(bOmp){ W.bBroadcastFDOFs=true; W.realloc_sample_fdofs();  }
    for(int iy=0; iy<ny; iy++){
        W.DOFs[iDOFy] = ys[iy];
        for(int ix=0; ix<nx; ix++){
            int i = iy*nx + ix; 
            //printf( "scanParam2D() ix %i iy %i i %i \n", ix, iy, i );
            W.DOFs[iDOFx] = xs[ix];
            double E = W.evalFitError( i, bOmp );
            if(Es)Es[i] = E;
            if(Fx)Fx[i] = W.fDOFs[iDOFx];
            if(Fy)Fy[i] = W.fDOFs[iDOFy];
        }
    }
}

void init_buffers(){
    //printf( "init_buffers() \n" );

    ibuffers.insert( { "ndims", &W.nDOFs  } );
    ibuffers.insert( { "typToREQ",      (int*)W.typToREQ  } );

    buffers.insert( { "DOFs",  (double*)W.DOFs  } );
    buffers.insert( { "fDOFs", (double*)W.fDOFs } );
    buffers.insert( { "vDOFs", (double*)W.fDOFs } );

    buffers.insert( { "fDOFbounds",     (double*)W.fDOFbounds } );
    
    buffers.insert( { "typeREQs",       (double*)W.typeREQs  } );
    buffers.insert( { "typeREQsMin",    (double*)W.typeREQsMin  } );
    buffers.insert( { "typeREQsMax",    (double*)W.typeREQsMax  } );

    buffers.insert( { "typeREQs0",      (double*)W.typeREQs0 } );
    buffers.insert( { "typeREQs0_low",  (double*)W.typeREQs0_low } );
    buffers.insert( { "typeREQs0_high", (double*)W.typeREQs0_high } );

    buffers.insert( { "typeKreg",       (double*)W.typeKreg  } );
    buffers.insert( { "typeKreg_low",   (double*)W.typeKreg_low  } );
    buffers.insert( { "typeKreg_high",  (double*)W.typeKreg_high  } );

    if(W.weights)buffers.insert( { "weights", (double*)W.weights  } );

    // Persistent atom positions buffer [nbatch * natoms_max * 3]
    if(W.apos_persist) buffers.insert( { "apos_persist", (double*)W.apos_persist } );
    // Expose natoms_max and nbatch as ibuffer for Python to compute shape
    ibuffers.insert( { "natoms_max", &W.natoms_max } );

    // Expose typesPresent as ibuffer (size = ntype, value = atom count per type)
    if(W.typesPresent.size() > 0) ibuffers.insert( { "typesPresent", (int*)W.typesPresent.data() } );
    //ibuffers.insert( { "vDOFs", (double*)W.fDOFs } );
    //printBuffNames();
}

// ══════════ Flexible epair relaxation (doc/plans/flexible_epairs_hessian_plan.md) ══════════

/// @brief Set per-type epair stiffness (kpar,kperp) [eV/A^2]. k<=0 => epair type stays rigid.
void setEpairStiffness( int ityp, double kpar, double kperp ){
    if( ityp<0 || ityp>=(int)W.typeKep.size() ){ printf("ERROR setEpairStiffness: ityp=%i out of range (ntype=%i)\n", ityp, (int)W.typeKep.size()); abort(); }
    W.typeKep[ityp] = Vec2d{ kpar, kperp };
}

/// @brief Number of epairs in sample isamp (0 if none)
int getNEpairsSample( int isamp ){
    if( isamp<0 || isamp>=(int)W.samples.size() ){ printf("ERROR getNEpairsSample: isamp=%i out of range\n", isamp); abort(); }
    AddedData* ad = (AddedData*)W.samples[isamp]->userData;
    return ad ? ad->nep : 0;
}

/// @brief Relax all epairs (OpenMP over samples). stats5: [nbatch*5] iters,maxresidual,mincurv,max|d|,status. Returns nfail (samples with nonzero status).
int relaxEpairs( int niter, double dmax, double tolF, double* stats5 ){
    return W.relaxEpairs( niter, dmax, tolF, stats5 );
}

/// @brief Reset all epair displacements to rigid
void clearEpairRelax(){ W.clearEpairRelax(); }

/// @brief Force [nep*3] and interaction Hessian [nep*9] for all epairs of one sample (diagnostics/FD verification)
void evalEpairForcesHessian( int isamp, double* Fep, double* Hep ){
    W.evalEpairForcesHessian( isamp, (Vec3d*)Fep, (Mat3d*)Hep );
}

/// @brief Copy current epair displacements [nep*3] out (zeros if rigid)
void getEpairDpos( int isamp, double* out ){
    Atoms* atoms = W.samples[isamp];
    AddedData* ad = (AddedData*)atoms->userData;
    for(int e=0; e<ad->nep; e++){
        Vec3d v = ad->dpos ? ad->dpos[e] : Vec3d{0.0,0.0,0.0};
        out[e*3]=v.x; out[e*3+1]=v.y; out[e*3+2]=v.z;
    }
}

/// @brief Set epair displacements [nep*3] (allocates if needed) — for FD verification and warm starts
void setEpairDpos( int isamp, double* in ){
    Atoms* atoms = W.samples[isamp];
    AddedData* ad = (AddedData*)atoms->userData;
    if( !ad->dpos ){ ad->dpos = new Vec3d[ad->nep]; }
    for(int e=0; e<ad->nep; e++){
        ad->dpos[e].set( in[e*3], in[e*3+1], in[e*3+2] );
    }
}

/// @brief Elastic restraint energy of one sample (diagnostic)
double evalEpairElastic( int isamp ){
    return W.evalEpairElastic( W.samples[isamp] );
}

/// @brief Full model energy of one sample with current parameters/positions (for FD verification)
double evalSampleEnergy( int isamp ){
    Atoms* atoms = W.samples[isamp];
    std::vector<Quat4d> fREQs( atoms->natoms, Quat4dZero );
    return W.evalSample( isamp, atoms, 1.0, fREQs.data() );
}

} // extern "C"
