# GitHub publication checklist

## Suggested repository settings

- Repository name: `hessian-lattice-initialization`
- About: Reproducible study of Hessian-guided neural network initialization: 80 paired trials, Adam baselines, compute-budget controls, and generalization analysis.
- Topics: machine-learning, optimization, neural-networks, hessian, numpy, reproducibility, research, data-science
- Visibility: start private if you want to review first. Make public only when you are comfortable sharing the code and research results.
- Choose a license deliberately. No open-source license has been assigned to this package.

## Initialize locally

After extracting the ZIP, open a terminal in the `hessian-lattice-initialization` directory:

```bash
git init -b main
git add .
git commit -m "Initial reproducible research portfolio"
```

Create an empty repository on GitHub (no generated README or license yet), then copy its remote address into the command below, replacing the placeholder:

```bash
git remote add origin https://github.com/YOUR-USERNAME/hessian-lattice-initialization.git
git push -u origin main
```

GitHub will display the README with embedded figures. The Actions tab should show the initial reproducibility workflow. Check the run, then consider making it public and pinning it to your profile.

## Suggested portfolio description

Investigated curvature-guided neural network initialization in a reproducible NumPy experiment (80 paired seeds). Implemented analytical gradients, finite-difference Hessians, six optimization and initialization baselines, cost-controlled comparisons, bootstrap intervals, and independent validation. Distinguished reduced training loss from generalization gains and verified numerical reproducibility.
