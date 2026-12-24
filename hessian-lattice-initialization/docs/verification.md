# Reproduction record

**Run:** December 23, 2026 (Bogotá time)  
**Environment:** Linux, Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8.

The full experiment was rerun from the provided source, then rerun again through the repository's packaged command `python reproduce.py`:

- 80 paired seeds, 6 main strategies and 15,840 trajectory-checkpoint rows.
- All 500 lattice-node follow-up runs, 960 validation-selection records and 240 boundary-control records.
- All four numerical/integrity unit tests passed.
- All matched non-timing quantities compared by the verification script were within the absolute tolerance 10⁻⁸; the largest compared absolute difference was 4.94 × 10⁻¹¹; sorted node-loss differences were below 2 × 10⁻¹¹.
- Four PNG/SVG charts and JSON metrics generated successfully.

The machine-readable [verification record](verification.json) lists maximum absolute differences by method and field, including the exploratory controls. The original archived CSVs were kept unchanged. A hosted GitHub Actions run has not yet been executed; local verification exercised the same commands.

Runtime measurements, random-control orientation in other numerical libraries and eigenvector signs may vary. The verification script does not compare timing values or require identical lattice labels if the axes reflect.
