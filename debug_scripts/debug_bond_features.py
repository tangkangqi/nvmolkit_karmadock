#!/usr/bin/env python3
"""Debug script to compare bond features across RDKit versions"""
import sys
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np

# Show RDKit version
print(f"RDKit version: {Chem.rdBase.rdkitVersion}")
print(f"Python version: {sys.version}")
print()

# Load a molecule from SDF
sdf_file = "pdbbind2020_core_set/2xb8/2xb8_ligand.sdf"
print(f"Loading molecule from: {sdf_file}")
mol = Chem.MolFromMolFile(sdf_file, removeHs=True)

if mol is None:
    print("Failed to load molecule from SDF")
    sys.exit(1)

print(f"Molecule: {Chem.MolToSmiles(mol)}")
print(f"Number of atoms: {mol.GetNumAtoms()}")
print(f"Number of bonds: {mol.GetNumBonds()}")
print()

# Import bond feature function from our code
sys.path.insert(0, '.')
from dataset.ligand_feature import bond_default, bond_stereo_vocab, bond_dir_vocab, bond_type_vocab

print("=" * 80)
print("BOND VOCABULARY SIZES:")
print("=" * 80)
print(f"bond_type_vocab: {len(bond_type_vocab)} values -> one-hot with allow_unknown=True -> 5 dims")
print(f"bond_dir_vocab: {len(bond_dir_vocab)} values -> one-hot -> {len(bond_dir_vocab)} dims")
print(f"bond_stereo_vocab: {len(bond_stereo_vocab)} values -> one-hot with allow_unknown=True -> {len(bond_stereo_vocab) + 1} dims")
print(f"is_conjugated: 1 dim")
print(f"TOTAL BOND FEATURE DIMENSION: 5 + {len(bond_dir_vocab)} + {len(bond_stereo_vocab) + 1} + 1 = {5 + len(bond_dir_vocab) + len(bond_stereo_vocab) + 1 + 1} dims")
print()

print("=" * 80)
print("BOND STEREO ENUM VALUES IN THIS RDKIT VERSION:")
print("=" * 80)
stereo_values = Chem.rdchem.BondStereo.values
print(f"Number of BondStereo values: {len(stereo_values)}")
for i, v in enumerate(stereo_values):
    print(f"  {i}: {v}")
print()

print("=" * 80)
print("BOND DIRECTION ENUM VALUES IN THIS RDKIT VERSION:")
print("=" * 80)
dir_values = Chem.rdchem.BondDir.values
print(f"Number of BondDir values: {len(dir_values)}")
for i, v in enumerate(dir_values):
    print(f"  {i}: {v}")
print()

print("=" * 80)
print("SAMPLE BOND FEATURES (first 5 bonds):")
print("=" * 80)
for i, bond in enumerate(mol.GetBonds()):
    if i >= 5:
        break
    feat = bond_default(bond)
    print(f"\nBond {i}: {bond.GetBeginAtomIdx()}-{bond.GetEndAtomIdx()}")
    print(f"  Type: {bond.GetBondType()}")
    print(f"  Dir: {bond.GetBondDir()}")
    print(f"  Stereo: {bond.GetStereo()}")
    print(f"  IsConjugated: {bond.GetIsConjugated()}")
    print(f"  Feature vector length: {len(feat)}")
    print(f"  Feature vector: {feat}")
print()

print("=" * 80)
print("ALL BOND FEATURES SUMMARY:")
print("=" * 80)
all_feats = []
for bond in mol.GetBonds():
    feat = bond_default(bond)
    all_feats.append(feat)

feat_dim = len(all_feats[0])
print(f"Number of bonds: {len(all_feats)}")
print(f"Feature dimension per bond: {feat_dim}")
print()

# Show feature distribution to identify which parts differ
print("Feature component breakdown (assuming [type:0-4, dir:5-11, stereo:12-20, conj:21]):")
feat_array = np.array(all_feats)
for col in range(feat_dim):
    nonzero = np.sum(feat_array[:, col] != 0)
    print(f"  Column {col:2d}: {nonzero:3d} bonds have non-zero values | avg={np.mean(feat_array[:, col]):.3f}")
