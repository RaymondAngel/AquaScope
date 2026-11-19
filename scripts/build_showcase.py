"""Export real saved molecule examples and RDKit drawings for the static showcase."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rdkit.Chem.Draw import rdMolDraw2D
from solubility.chemistry import canonical_smiles, describe, parse_molecule
from solubility.data import prepare_dataset
from solubility.models import train_models, predict_molecule


def main():
    """Train the existing random forest and export four labeled, precomputed examples."""
    output = ROOT / 'showcase'
    (output / 'assets').mkdir(exist_ok=True)
    frame, features, targets, _ = prepare_dataset()
    bundle = train_models(features, targets, include_neural=False)
    examples = {}
    for name, smiles in [('Caffeine', 'Cn1c(=O)c2c(ncn2C)n(C)c1=O'),
                         ('Ethanol', 'CCO'), ('Aspirin', 'CC(=O)Oc1ccccc1C(=O)O'),
                         ('Naphthalene', 'c1ccc2ccccc2c1')]:
        descriptors = describe(smiles)
        known = frame[frame.smiles == canonical_smiles(smiles)]
        partition = 'Not in benchmark'
        if not known.empty:
            index = known.index[0]
            partition = next(label for label in ['train', 'validation', 'test'] if index in bundle[label])
        examples[name.lower()] = dict(name=name, smiles=smiles, weight=float(descriptors[0]),
            logP=float(descriptors[1]), logS=float(predict_molecule(bundle, descriptors)['Random forest']),
            partition=partition)
        drawer = rdMolDraw2D.MolDraw2DSVG(560, 340)
        drawer.DrawMolecule(parse_molecule(smiles))
        drawer.FinishDrawing()
        (output / 'assets' / f'{name.lower()}.svg').write_text(drawer.GetDrawingText(), encoding='utf-8')
    (output / 'examples.js').write_text('window.AQUASCOPE_EXAMPLES = ' + json.dumps(examples, indent=2) + ';\n', encoding='utf-8')
    shutil.copyfile(ROOT / 'artifacts' / 'metrics.json', output / 'metrics.json')
    print('Exported four real predictions, chemical drawings, and recorded metrics.')


if __name__ == '__main__':
    main()
