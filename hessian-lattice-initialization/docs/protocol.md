# Experimental protocol and data dictionary

## Reproducibility

The original Spanish scripts and CSVs were created in December 2026. The repository preserves the scientific computations, translating only a few comments and filenames; the original ReportLab PDF script is retained for provenance but is Windows/font-specific and is not required by this workflow. The portable figure script calculates its values directly from the CSVs.

### Randomness and controls

| Random number stream | Seed |
|---|---|
| Xavier center | replicate (0–79) |
| Training and test data | 10000 + replicate |
| Initial sampling controls | 20000 + replicate |
| Execution-order randomization | 30000 + replicate |
| Independent validation | 40000 + replicate |
| Boundary-matched control | 50000 + replicate |
| Paired bootstrap | 847 |

Each replicate uses paired train/test data and starting vector. The two nonrandom lattice axes are sign-ambiguous eigenvectors: coordinate images can reflect without changing the set of nodes. Random points in the plane may change when eigenvector conventions differ.

### Files

Original CSV basenames and method codes are preserved for traceability.

- `trayectorias.csv` — 15,840 rows: learning-curve checkpoints for 80 × 6 experiments.
- `resumen.csv` — selected summary rows, including equal-forward-pass checkpoints.
- `nodos.csv` — 500 rows: all 25 lattice nodes trained in 20 replicates.
- `validacion.csv` — 960 rows: retrospective validation selections for 80 × 6 × 2 budgets.
- `borde.csv` — 240 rows: three checkpoints for the exploratory boundary control in 80 replicates.

Method codes: Adam = Xavier + Adam; Malla_H = Hessian lattice; Azar_H = Hessian uniform sampling; Malla_Q = random-plane lattice; Xavier25 = best of 25 Xavier; Momentum = Xavier + momentum; Borde = boundary-matched random control.

Key fields:

- seed: paired replicate index. idx: selected 0-based lattice/sample index; −1 for no exploration. Central grid node index 12.
- step: full-batch optimizer updates. passes: counted training and exploration forward evaluations, excluding diagnostic evaluation of checkpoints; this proxy is not FLOPs or elapsed time.
- train, test, valid, initial: binary cross-entropy (natural log); train_acc, test_acc, acc: fractions, not percentages.
- init_ms and train300_ms: initialization and full 300-update training times, repeated in every checkpoint row; never sum these columns over rows.
- lambda1/lambda2: signed Hessian eigenvalues ordered by absolute magnitude; h1/h2: corresponding step lengths. a,b: integer grid coordinates or random boundary coordinates.
- resumen delta, lo, hi: paired mean test-loss difference and percentile bootstrap interval, relative to Xavier + Adam at the same update count except at the equal-forward-pass checkpoint where the comparison uses baseline update 300. wins: number of negative paired differences. sd: sample standard deviation of test loss.
- validation rule `updates` uses all 300 updates; `passes` chooses candidates up to the budget-adjusted checkpoint (including the exact final eligible step). Selection is retrospective and uses only validation loss.
- Borde uses 1 centre, 8 random inner-perimeter points and 16 outer-perimeter points. This is a coverage control, not a new independent preregistered experiment.

The original runtime is machine-specific. The portable `metrics.json` explicitly separates the fixed-update and equal-forward-pass comparisons, and includes both paired train and test intervals.

## Publication and attribution

The project originated with Carlos Eduardo Díaz Jaramillo's question about choosing initial points from a lattice in neural-network parameter space. The associated pilot scripts, report and this repository package were prepared using AI assistance. Before public release, the author should review the research claims, verify authorship and choose a software license. No license is implied by this private preparation.
