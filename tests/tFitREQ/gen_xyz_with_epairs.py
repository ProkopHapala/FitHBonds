#!/usr/bin/env python3
"""Generate XYZ files with electron pairs for HBondPlay."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyBall.electronPairs import generateElectronPairs
from pyBall.atomicUtils import loadAtoms, save_xyz

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Add electron pairs to XYZ files")
    parser.add_argument("input", help="Input XYZ file")
    parser.add_argument("-o", "--output", help="Output XYZ file", default=None)
    parser.add_argument("-r", "--radius", type=float, default=0.7, help="Electron pair distance")
    parser.add_argument("-q", "--charge", type=float, default=0.0, help="Charge per electron pair")
    args = parser.parse_args()
    
    # Load molecule
    raw = loadAtoms(args.input)
    if not raw:
        print(f"Failed to load {args.input}")
        sys.exit(1)
    
    # Convert to dict format expected by generateElectronPairs
    atoms = []
    n = len(raw[0])
    for i in range(n):
        atoms.append({
            'el': raw[0][i],
            'x': raw[1][i],
            'y': raw[2][i],
            'z': raw[3][i],
            'Q': raw[4][i] if len(raw) > 4 else 0.0
        })
    
    # Generate electron pairs
    result = generateElectronPairs(atoms, Rlp=args.radius)
    
    # If charge specified, adjust to maintain neutrality
    if args.charge != 0.0:
        n_lp = len(result) - len(atoms)
        if n_lp > 0:
            total_added = n_lp * args.charge
            # Distribute negative charge evenly among host atoms
            host_indices = []
            for i, a in enumerate(atoms):
                if a['el'] in ['O', 'N', 'F']:
                    host_indices.append(i)
            
            if host_indices:
                per_host = -total_added / len(host_indices)
                for i in host_indices:
                    result[i]['Q'] = result[i].get('Q', 0.0) + per_host
            
            # Set Lp charges
            for i in range(len(atoms), len(result)):
                result[i]['Q'] = args.charge
    
    # Save
    output = args.output or args.input.replace('.xyz', '_epairs.xyz')
    enames = [a['el'] for a in result]
    apos = [[a['x'], a['y'], a['z']] for a in result]
    qs = [a.get('Q', 0.0) for a in result]
    
    save_xyz(output, enames, apos, comment=f"Generated with electron pairs, Rlp={args.radius}")
    print(f"Saved {len(result)} atoms to {output}")
    print(f"  Original atoms: {len(atoms)}")
    print(f"  Electron pairs: {len(result) - len(atoms)}")
    
    # Print charges
    total_Q = sum(qs)
    print(f"  Total charge: {total_Q:.4f}")
