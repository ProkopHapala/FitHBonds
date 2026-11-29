#!/usr/bin/env python3
"""Generate electron pair positions based on VSEPR/hybridization theory."""
import numpy as np

def normalize(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v

def makeConfGeom(nb, npi, hs, Rlp=0.7):
    """
    Generate electron pair directions based on sigma bond count (nb) and pi bond count (npi).
    hs[0:nb] are existing bond directions (normalized, pointing away from central atom).
    Returns list of electron pair directions (unit vectors).
    Rlp is the distance at which to place the electron pair from the central atom.
    """
    hs = [np.array(h) for h in hs]
    if nb == 3:
        # e.g. NH3 (sp3) - one lone pair opposite to 3 bonds
        n = np.cross(hs[1] - hs[0], hs[2] - hs[0])
        n = normalize(n)
        if np.dot(n, hs[0] + hs[1] + hs[2]) > 0:
            n = -n
        return [n * Rlp]
    elif nb == 2:
        # Match C++ fromCrossSafe(hs[0], hs[1]):
        # b = normalize(cross(hs[0], hs[1]))
        # a = normalize(hs[1] - hs[0])
        # c = cross(b, a)
        b = normalize(np.cross(hs[0], hs[1]))
        d = hs[1] - hs[0]
        nd = np.linalg.norm(d)
        a = d / nd if nd > 1e-8 else np.array([1.0, 0.0, 0.0])
        c = np.cross(b, a)
        if npi == 0:
            # e.g. H2O (sp3) - two lone pairs at tetrahedral angles
            cb = 0.81649658092  # sqrt(2/3)
            cc = 0.57735026919  # sqrt(1/3)
            return [
                (c * cc + b * cb) * Rlp,
                (c * cc - b * cb) * Rlp
            ]
        else:
            # sp2 or sp - one lone pair in plane, one perpendicular
            return [c * Rlp, b * Rlp]
    elif nb == 1:
        c = normalize(hs[0])
        # Get orthonormal basis
        a = np.array([1.0, 0.0, 0.0])
        if abs(c[0]) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        b = normalize(np.cross(c, a))
        a = np.cross(b, c)
        if npi == 0:
            # sp3 e.g. HF - 3 lone pairs (tetrahedral)
            ca = 0.81649658092
            cb = 0.47140452079
            cc = -0.33333333333
            return [
                (c * cc + b * (cb * 2)) * Rlp,
                (c * cc - b * cb + a * ca) * Rlp,
                (c * cc - b * cb - a * ca) * Rlp
            ]
        elif npi == 1:
            # sp2 e.g. =CH2 - 2 lone pairs
            ca = 0.86602540378
            cc = -0.5
            return [
                (c * cc + a * ca) * Rlp,
                (c * cc - a * ca) * Rlp,
                b * Rlp
            ]
        else:
            # sp e.g. #CH - 1 lone pair (actually needs special handling)
            return [(-c) * Rlp, b * Rlp, a * Rlp]
    elif nb == 0:
        c = normalize(hs[0])
        a = np.array([1.0, 0.0, 0.0])
        if abs(c[0]) > 0.9:
            a = np.array([0.0, 1.0, 0.0])
        b = normalize(np.cross(c, a))
        a = np.cross(b, c)
        if npi == 0:
            # e.g. CH4 - 4 electron pairs (tetrahedral)
            ca = 0.81649658092
            cb = 0.47140452079
            cc = -0.33333333333
            return [
                (c * cc + b * (cb * 2)) * Rlp,
                (c * cc - b * cb + a * ca) * Rlp,
                (c * cc - b * cb - a * ca) * Rlp,
                c * Rlp
            ]
    return []

def findBonds(apos, RvdwCut=0.7):
    """Simple bond detection based on distance."""
    bonds = []
    n = len(apos)
    for i in range(n):
        for j in range(i+1, n):
            rij = np.linalg.norm(apos[i] - apos[j])
            # Use simple covalent radii: C=0.77, N=0.74, O=0.73, H=0.37, F=0.64
            radii = {'C': 0.77, 'N': 0.74, 'O': 0.73, 'H': 0.37, 'F': 0.64}
            # Get element symbols - this is a placeholder, in practice would need element info
            # For now, use average covalent radius of ~0.7
            Rsum = 1.4  # default
            if rij < RvdwCut * Rsum:
                bonds.append((i, j))
    return bonds

def generateElectronPairs(atoms, Rlp=0.7):
    """
    Generate electron pairs for a molecule.
    atoms: list of dicts with 'el', 'x', 'y', 'z', 'Q'
    Returns: (new_atoms, total_charge_adjustment)
    """
    import copy
    result = copy.deepcopy(atoms)
    
    # Build neighbor list
    n = len(atoms)
    neighs = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i+1, n):
            p1 = np.array([atoms[i]['x'], atoms[i]['y'], atoms[i]['z']])
            p2 = np.array([atoms[j]['x'], atoms[j]['y'], atoms[j]['z']])
            dist = np.linalg.norm(p1 - p2)
            # Simple distance-based bond detection
            Rcov = {'H': 0.37, 'C': 0.77, 'N': 0.74, 'O': 0.73, 'F': 0.64}
            ri = Rcov.get(atoms[i]['el'], 0.7)
            rj = Rcov.get(atoms[j]['el'], 0.7)
            if dist < 1.3 * (ri + rj):
                neighs[i].append(j)
                neighs[j].append(i)
    
    # Default electron pairs per element (known chemistry)
    DEFAULT_EPAIRS = {'C': 0, 'N': 1, 'O': 2, 'F': 3, 'Cl': 3, 'Br': 3, 'I': 3, 'H': 0}
    HALOGENS = {'F', 'Cl', 'Br', 'I'}
    
    for i in range(n):
        el = atoms[i]['el']
        if el == 'H':
            continue  # H has no lone pairs
        nb = len(neighs[i])  # number of sigma bonds
        ne = DEFAULT_EPAIRS.get(el, 0)  # known number of electron pairs
        
        # Special rule for halogens: 1 Lp (sigma hole) opposite to bond
        if el in HALOGENS:
            ne = 1
            if nb >= 1 and len(neighs[i]) > 0:
                # Place Lp opposite to bond direction (sigma hole)
                pos = np.array([atoms[i]['x'], atoms[i]['y'], atoms[i]['z']])
                j = neighs[i][0]
                pj = np.array([atoms[j]['x'], atoms[j]['y'], atoms[j]['z']])
                bond_dir = normalize(pj - pos)
                lp_dir = -bond_dir * Rlp
                result.append({
                    'el': 'Lp',
                    'x': pos[0] + lp_dir[0],
                    'y': pos[1] + lp_dir[1],
                    'z': pos[2] + lp_dir[2],
                    'Q': 0.0,
                    'R': 1.0,
                    'E': 0.1,
                    'H': 0.0
                })
            continue
        
        # Compute pi orbitals from octet rule: 4 = nb + npi + ne
        npi = 4 - nb - ne
        if npi < 0:
            npi = 0  # e.g. expanded octet or weird structures
        
        if ne <= 0:
            continue
        
        # Get bond directions from central atom
        pos = np.array([atoms[i]['x'], atoms[i]['y'], atoms[i]['z']])
        hs = []
        for j in neighs[i]:
            pj = np.array([atoms[j]['x'], atoms[j]['y'], atoms[j]['z']])
            hs.append(normalize(pj - pos))
        
        if len(hs) == 0:
            # Isolated atom - use default orientation
            hs = [np.array([1.0, 0.0, 0.0])]
        
        lp_dirs = makeConfGeom(nb, npi, hs, Rlp)
        
        # Only take ne directions (makeConfGeom fills all 4 slots, we may need fewer)
        for k in range(min(ne, len(lp_dirs))):
            d = lp_dirs[k]
            result.append({
                'el': 'Lp',
                'x': pos[0] + d[0],
                'y': pos[1] + d[1],
                'z': pos[2] + d[2],
                'Q': 0.0,
                'R': 1.0,
                'E': 0.1,
                'H': 0.0
            })
    
    return result

if __name__ == "__main__":
    # Test with H2O
    h2o = [
        {'el': 'O', 'x': 0.0, 'y': 0.0, 'z': 0.0, 'Q': -0.8},
        {'el': 'H', 'x': 0.96, 'y': 0.0, 'z': 0.0, 'Q': 0.4},
        {'el': 'H', 'x': -0.24, 'y': 0.93, 'z': 0.0, 'Q': 0.4}
    ]
    result = generateElectronPairs(h2o, Rlp=0.7)
    print(f"H2O + e-pairs: {len(result)} atoms")
    for a in result:
        print(f"  {a['el']}: ({a['x']:.3f}, {a['y']:.3f}, {a['z']:.3f})")
