"""Convert SMILES strings into a small, interpretable descriptor set."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

FEATURES = ["Molecular weight", "LogP", "Polar surface area", "H-bond donors",
            "H-bond acceptors", "Rotatable bonds", "Ring count", "Aromatic atom fraction"]


def parse_molecule(smiles: str):
    """Validate a single, neutral organic molecule and return its RDKit structure.

    Salts, disconnected fragments, charged species, and molecules without carbon
    are outside this demonstration's intended scope and are rejected explicitly.
    """
    if not isinstance(smiles, str) or not smiles.strip() or len(smiles) > 2000:
        raise ValueError("Enter a SMILES string between 1 and 2,000 characters.")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("RDKit could not read that SMILES. Check the molecular structure.")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Please use a single molecule; salts and mixtures are not supported.")
    if any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms()):
        raise ValueError("Charged structures are outside this demo's scope. Use a neutral molecule.")
    if not any(atom.GetAtomicNum() == 6 for atom in mol.GetAtoms()):
        raise ValueError("This demo is intended for organic molecules containing carbon.")
    return mol


def canonical_smiles(smiles: str) -> str:
    """Normalize equivalent molecular representations for duplicate-safe splitting."""
    return Chem.MolToSmiles(parse_molecule(smiles), isomericSmiles=True)


def describe(smiles: str) -> np.ndarray:
    """Calculate eight structural inputs; never use measured or ESOL-predicted solubility."""
    mol = parse_molecule(smiles)
    return np.array([
        Descriptors.MolWt(mol), Crippen.MolLogP(mol), rdMolDescriptors.CalcTPSA(mol),
        Lipinski.NumHDonors(mol), Lipinski.NumHAcceptors(mol),
        Lipinski.NumRotatableBonds(mol), rdMolDescriptors.CalcNumRings(mol),
        sum(atom.GetIsAromatic() for atom in mol.GetAtoms()) / mol.GetNumAtoms(),
    ], dtype=np.float64)
