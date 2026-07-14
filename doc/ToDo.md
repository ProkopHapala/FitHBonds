
## ToDo

### 1D energy profile with stacked plot splitting
- [ ] Stacked: (a) isotropic atom-centered, (b) anisotropic epair correction, (c) weights, (d) reference DFT
- [ ] Both along distance (at Emin angle) and angle (at rmin)
- [x] Basic 1D min-line profiles (rmin vs angle, Emin vs angle) — ref vs model

### Linear fitting — basis selection
- [x] polyExp: (1-(r/rc))^2n
- [x] polyGauss: (1-(r/rc)^2)^2n
- [x] smoothstep^n
- [x] fcLorentz: fc(r,rc) * lorentz(r,w)
- [x] Power input box (sequential & doubling schemes)
- [x] GUI panel showing basis functions
- [x] C++ getEpairSR() unified evaluator (FitREQ.h)
- [x] Linear least-squares fitting (buildNormalEqs_Epair)

### Angular H-bond correction model (rigid-atom quaternions)
- [ ] Implement per-atom quaternion orientation in `cpp/molecular/FitREQ.h`
- [ ] Implement angular basis f_xz, f_z2 in C++ (getEpairSR or new function)
- [ ] Implement 4-parameter linear form: a1*f1 + a2*Y*f1 + a3*f2 + a4*Y*f2
- [ ] Add angular basis controls to `tests/tFitREQ/gui_fitreq_pg.py`
- [ ] Add local frame computation from epair directions in C++
- [x] Design document: `doc/ideas/angular_hbond_model.md`
- [x] Visualization: `tests/RigidAtomHfunc/vis_local_frames.py`
- [x] Interactive viewer: `tests/RigidAtomHfunc/orbital_viewer.html`
- [x] Local frame + angular functions in Python (vis_local_frames.py)
- [x] Sigma-hole (E+) placement for Cl in AtomicSystem.py