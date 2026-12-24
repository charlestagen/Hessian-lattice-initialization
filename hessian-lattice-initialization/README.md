# Hessian-guided initialization for neural networks

**A reproducible numerical experiment · Carlos Eduardo Díaz Jaramillo · December 2026**

Can we improve a neural network's starting point by sampling a small lattice aligned with the local curvature of its loss landscape instead of relying on standard random initialization?

This project compares six initialization and optimization strategies across **80 paired replicates** of noisy two-moons classification. It implements a 33-parameter network, analytic gradients, a finite-difference Hessian, Adam, momentum, paired bootstrap uncertainty and independent validation in NumPy. No external dataset or GPU is required.

**Main finding:** at a fixed 300 optimizer updates, Hessian-guided initialization reduced training cross-entropy by 25.4% relative to Xavier + Adam. But that improvement cost more computation and did **not** translate into better held-out test loss. When the forward-pass budget was equalized, neither the training nor test difference from the baseline was statistically conclusive. That distinction between ease of optimization and generalization is the central result.

![Training and held-out test learning curves](figures/learning_curves.png)

## Results at a glance

All losses are binary cross-entropy in natural-log units; accuracy is held-out test accuracy. Means are across the same 80 seeds. Time is the median selection + training time **from the original archived run**, not a hardware-independent claim.

| Method | Train loss | Test loss | Test accuracy | Median time (ms) |
|---|---:|---:|---:|---:|
| Xavier + Adam (baseline) | 0.0577 | **0.1075** | 96.25% | 59.5 |
| Hessian lattice + Adam | **0.0430** | 0.1219 | 96.13% | 76.0 |
| Hessian random + Adam | 0.0472 | 0.1189 | 96.08% | 76.2 |
| Random-plane lattice + Adam | 0.0525 | 0.1116 | 96.18% | 64.4 |
| Best of 25 Xavier + Adam | 0.0454 | 0.1164 | 96.14% | 65.5 |
| Xavier + momentum | 0.2116 | 0.2268 | 90.98% | 53.2 |

### Fairer compute comparison

The Hessian lattice requires 66 gradient evaluations (central differences along 33 coordinates) and 25 loss evaluations. Charging these 91 forward passes to the same budget as Adam leaves 209 optimizer updates, not 300. This equalizes counted forward evaluations, **not** wall-clock time, backpropagation work, Hessian eigendecomposition or total FLOPs.

| Method | Optimizer updates | Counted forward passes | Train loss | Test loss |
|---|---:|---:|---:|---:|
| Xavier + Adam | 300 | 300 | 0.0577 | 0.1075 |
| Hessian lattice + Adam | 209 | 300 | 0.0542 | 0.1098 |
| Hessian random + Adam | 209 | 300 | 0.0596 | 0.1097 |
| Random-plane lattice + Adam | 275 | 300 | 0.0561 | 0.1103 |
| Best of 25 Xavier + Adam | 275 | 300 | 0.0479 | 0.1132 |
| Xavier + momentum | 300 | 300 | 0.2116 | 0.2268 |

The paired mean training-loss difference (Hessian lattice minus Xavier + Adam) is −0.00346, with a percentile bootstrap 95% interval of [−0.00642, +0.00019]. The test-loss difference is +0.00229 [−0.00004, +0.00488]. Both include zero. In contrast, at 300 optimizer updates the corresponding intervals are entirely negative for training and entirely positive for test.

![Paired comparisons for Adam variants](figures/paired_comparisons.png)

*The chart focuses on Adam variants to show the near-zero intervals; momentum is included in the tables and full metrics.*

### What does the loss geometry tell us?

![Initial and final losses on the curvature-oriented plane](figures/hessian_plane.png)

Each heatmap shows a separate color scale. The outlined node is the minimum in its own panel. Exhaustive training of all 25 nodes in the first 20 replicates (500 trajectories) showed that:

- The lowest-loss initial node was also the final training-loss winner in 16 of 20 replicates.
- Mean within-replicate Spearman rank correlation was 0.926 for initial versus final training loss, but only 0.125 for initial training loss versus final test loss.
- 76 of 80 selected lattice nodes were on the outer boundary. A post-hoc control with randomized points on the inner and outer square perimeters yielded a mean training loss of 0.0437; the lattice-minus-perimeter difference of −0.00072 had an interval [−0.00163, +0.00024], which includes zero.

The observed benefit may therefore be partly explained by exploration of the boundary rather than regular lattice spacing alone. These results do **not** establish that distinct local minima or the global minimum were reached.

### Independent validation

A separate validation set was used retrospectively to select each method's best checkpoint (every ten updates). The median selected checkpoint was update 160 for the Hessian lattice versus 260 for Xavier + Adam. Test losses were virtually identical (0.10441 vs. 0.10443); the best-of-25 Xavier strategy achieved 0.10432. All methods ran the full training schedule, so earlier selected checkpoints are **not measured time savings**.

![Retrospective checkpoint selection](figures/validation_checkpoints.png)

*The chart focuses on the five Adam variants. The momentum control's test loss was 0.22679.*

## Methodology

The synthetic dataset comprises two semicircles with radius 1, centres (0, 0) and (1, 0.5), the second inverted. Add isotropic Gaussian noise (standard deviation 0.20). Every replicate has balanced classes, 160 training examples and 800 test examples; the validation extension uses 160 further independent examples. Features are standardized using training statistics only.

A fully connected 2–8–1 network uses a tanh hidden activation and a sigmoid output. Its 33 trainable parameters are initialized with Xavier uniform weights and zero biases. For the curvature-guided variants, estimate the training-loss Hessian at the initial parameter vector using symmetric finite differences of the analytic gradient (step 10⁻⁴). Select the two eigenvectors with largest absolute eigenvalues.

Let **θ₀** be the initial vector, **v₁, v₂** the eigenvectors and **λ₁, λ₂** their eigenvalues. The lattice is defined as

```math
\theta(a,b) = \theta_0 + a\,h_1 v_1 + b\,h_2 v_2,
\quad a,b\in\{-2,-1,0,1,2\},
\qquad h_i = c/\sqrt{|\lambda_i|+10^{-3}}.
```

The constant c normalizes the root-mean-square step to 0.5. Evaluate all 25 nodes using **training loss only**, choose the lowest and then run Adam freely in the full 33-dimensional space. This is a one-time initialization procedure, not a modification of the Adam update rule.

Controls: (1) unmodified Xavier + Adam; (2) Hessian-aligned grid; (3) center plus 24 uniform points in the same Hessian rectangle; (4) 25 lattice points in a random orthonormal plane; (5) best of 25 independent Xavier initializations, including the shared start; (6) Xavier with momentum (learning rate 0.05, momentum 0.9). All Adam runs use learning rate 0.03, β₁=0.9, β₂=0.999 and ε=10⁻⁸, full-batch updates.

Replicate seeds 0–79 share data and initial weights across strategies. Uncertainty intervals are 20,000 percentile bootstrap resamples of paired differences (seed 847); no multiple-comparison correction. See [protocol and data dictionary](docs/protocol.md) for exact seed offsets and CSV semantics.

## Run it yourself

Python 3.12 is recommended (original and checked rerun: Python 3.12.16, NumPy 2.3.5). The dependencies are pinned and the dataset is generated locally.

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell, instead:
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

python -m unittest discover -s tests -v
python reproduce.py
```

This runs all 80 replicates, the exhaustive lattice-node follow-up, the validation extension and the boundary control. It writes CSVs, four charts, machine-readable metrics and a comparison against the archived experiment to `results/reproduced/`. The source CSVs remain unchanged.

For figures and analysis only, without retraining:

```bash
python reproduce.py --archived
```

Choose another output directory with `python reproduce.py --output my-run`. The verification script compares records by seed/method/checkpoint and accounts for reflected lattice axes by comparing sorted node-loss multisets. Timings are excluded; eigenvector sign conventions can affect sign-sensitive random controls. Use `python src/compare.py results/archived results/reproduced --strict` to require all compared methods to agree within 10⁻⁸ on the same numerical stack.

Reproduction was verified on Linux: all four tests passed, and all matched non-timing quantities were within 10⁻⁸ of the original archive. See [the verification record](docs/verification.md).

A GitHub Actions workflow is included to run tests and the full reproduction on push or pull request. Its first hosted run will occur only after the repository is uploaded.

## Repository map

| Path | Purpose |
|---|---|
| `src/experiment.py` | Original NumPy experiment, translated comments and filename |
| `src/validation.py`, `src/boundary.py` | Exploratory follow-up controls |
| `src/analyze.py`, `src/compare.py` | Portable plots, statistics, and archive comparison |
| `results/archived/` | Unmodified original CSVs |
| `figures/` | English PNG/SVG charts and `metrics.json` |
| `tests/` | Numerical and archive-integrity tests |
| `docs/` | Protocol, verification record and original Spanish report materials |

## Limitations and next experiment

This is a small synthetic test, with one architecture, one noise level and fixed optimizer settings. The Hessian estimate scales poorly with parameter count; these results cannot be directly extrapolated to large networks. The follow-up boundary and validation analyses were inspired by the initial findings and are exploratory. The test curves were inspected for analysis, not used to select initial parameter vectors.

A natural next step is a preregistered comparison under both a fixed wall-clock and a gradient-evaluation budget across several architectures, noise levels and datasets, replacing the dense Hessian with Hessian–vector products. Validate hyperparameters on separate data. The point is to test whether curvature offers an advantage over equally cheap multistart methods, rather than assuming that smaller training loss is better generalization.

## References

- Glorot, X. and Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks*. AISTATS, PMLR 9, 249–256.
- Kingma, D. P. and Ba, J. (2015). *Adam: A Method for Stochastic Optimization*. ICLR; arXiv:1412.6980.
- Li, C. et al. (2018). *Measuring the Intrinsic Dimension of Objective Landscapes*. ICLR; arXiv:1804.08838.

**Status:** independent exploratory research and portfolio project, not a claim of method novelty or a peer-reviewed publication.
