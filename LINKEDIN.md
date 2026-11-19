# Portfolio presentation kit

## Suggested project title

**AquaScope: Predicting Molecular Water Solubility with Machine Learning**

## LinkedIn post draft

I've been exploring how machine learning can help us study chemical properties, and built
AquaScope with AI-assisted development: a Python app that estimates a molecule's water
solubility from its structure.

The project uses RDKit to calculate molecular descriptors, scikit-learn for a random-forest
model and evaluation, and PyTorch and TensorFlow for comparable small neural networks.
The interactive Streamlit dashboard shows molecular structures, predictions, and actual
held-out results on the Delaney/ESOL benchmark.

One useful lesson: PyTorch and TensorFlow are alternative ways to build a neural network.
Comparing them against a simpler model is more informative than assuming deep learning wins.

I focused on readable, documented functions, duplicate-aware data preparation, training-only
preprocessing, and explaining the limits of a single random holdout. This is an educational
prototype, with predictions that still require experimental validation.

[Add your GitHub repository link]
[Optional: add an actual metric from your completed run, including model, units, and split.]

#Python #Chemistry #MachineLearning #Cheminformatics #PyTorch #TensorFlow #ScikitLearn

## A 60–90 second demonstration

1. Open Molecule explorer. Explain that SMILES represents a molecular structure.
2. Select caffeine, then naphthalene. Show their structures and computed descriptors.
3. Explain logS: a one-unit difference means a tenfold change in mol/L.
4. Enable the three-library comparison. Explain that the neural frameworks operate independently.
5. Open Model benchmark. Show actual metrics, the mean baseline, and the parity plot.
6. Point out that a sample molecule may already belong to the benchmark; the test plot is the
   proper place to discuss overall held-out performance.
7. Close with the scientific limits: no pH/temperature inputs, no external validation, and no
   claim that neural networks are automatically better.

## Screenshots to capture before posting

- Molecule explorer with a clear molecular structure and predictions.
- Benchmark table with all three libraries enabled and the parity chart.
- How it works tab showing the responsibilities of the libraries.

Use real screenshots from the running application. Avoid calling the tool production-ready,
clinically validated, or more accurate than published methods. Attribute the benchmark.
Replace the placeholders in the draft before posting; choose wording that matches what you
personally understand and can explain. No post has been sent on your behalf.
