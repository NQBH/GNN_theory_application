# ESOL representation floor

This optional analysis uses the processed DeepChem MoleculeNet file at a specific Git revision. No dataset bytes need to be redistributed. From the directory containing the script:

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install rdkit==2026.9.3
curl -fL https://raw.githubusercontent.com/deepchem/deepchem/108af2176a5f876c2df1df922baadb02d647c826/datasets/delaney-processed.csv -o delaney-processed.csv
python3 esol_floor.py delaney-processed.csv > reproduced.json
```

Tested with Python 3.12.14, RDKit 2026.09.3; compare scientific fields with esol_floor_results.json (runtime version is recorded). The CSV SHA-256 is 8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189. Full rows, headers as supplied, measured decimal response, no stochastic split, no training, equal weight per row, all parses required. Isomorphism maps use zero-based RDKit atom indices from row_from to row_to; row ids start at one after the CSV header. Each within-class squared error is also checked by the pairwise-difference identity. Repeated signature classes are represented by full integer tuples and compared for equality, never by a truncated digest. Counts stop when the shared node partition stabilizes. RMSE is displayed in floating point; exact MSE is recorded as a rational string.

From this directory, run `python3 esol_loss_choices.py delaney-processed.csv esol_floor_results.json` to recompute the three empirical optima (MAE, MSE, maximum absolute error) from exact decimal labels. This command reads the previously certified partition; it checks the CSV digest but does not itself verify the molecular isomorphisms.
