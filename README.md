PZF numerical reproducibility package

This package accompanies the revised manuscript by Satyaram Mandal,
Ton Viet Ta and Sankar Kumar Roy. All computations use the ODE as printed
in the manuscript; no empirical dataset is used.

Validated in the final package with Python 3.13.5; package versions are pinned in requirements.txt.
The included numerical outputs are deterministic for the stated fixed-step protocols,
apart from ordinary platform-level floating-point differences in chaotic trajectories.
From this directory:
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install -r requirements.txt
  python reproduce.py
On Windows, activate with .venv\Scripts\activate instead.
The first run includes Numba compilation. The full reproduction is computationally
substantial. The main experiment script is deterministic and sequential; the Sobol
design uses four worker processes while preserving row order. Scripts are called
sequentially by reproduce.py to avoid partial output reads.

To regenerate only the publication figures from the included numerical outputs:
  python reproduce.py --figures-only

Files
  model.py: ODE, analytic Jacobian, RK4 state/tangent integration.
  run_all.py: main sweeps, seven caption cases, 1000-run LHS, 64-run local
    uncertainty ensemble. Exact settings and seeds: outputs/settings.json.
  sobol.py: 26-input Jansen first/total variance estimators, base sample 256
    (7168 solves), paired-row bootstrap 500. Estimates are exploratory.
  convergence.py: time/step refinement and extra initial conditions.
  diagnostics.py: trajectories for Poincare sections and power spectra,
    sensitivity step checks, and four baseline initial conditions.
  make_figures.py: plot the numerical outputs, compute descriptive PRCCs,
    and export the same JPG filenames used by the LaTeX source plus PDFs.
  schematic.py: draw the model-consistent flow schematic.

Interpretation
  Time is in the model's nominal year unit; this is an illustrative model,
  not a calibration to a measured population. Temperature is fixed in each run.
  Main extrema and finite-time largest Lyapunov exponents use the identical
  state trajectory. RK4 has a fixed step, not adaptive solver tolerances.
  Near-zero finite-time exponents are not called positive evidence of chaos.
  Diagnostic Poincare sections use linearly interpolated upward P=12 crossings.
  Welch fish-density spectra use sample spacing 0.1, nperseg=8192, SciPy's
  default Hann window and 50 percent overlap. Both Poincare panels use the
  same coordinate scale; small interpolation errors are not separate attractors.

  LHS and Sobol outputs are the finite-window mean of F over [2000,3000],
  evaluated by trapezoidal quadrature at spacing 0.5. All 26 listed parameters
  vary independently and uniformly within 75--125 percent of baseline.
  The mean is defined for steady, oscillating, chaotic, and near-extinction runs.
  PRCC residual-decile diagnostics reveal nonmonotonic relationships; PRCCs
  are descriptive associations, not a global sensitivity ranking. The approximate
  t-test p values in prcc.json (973 df) are provided for transparency, are
  unadjusted, and are not used to mark significance or infer causal importance.
  Variance indices need no monotonicity assumption. Monte Carlo uncertainty
  remains substantial; bootstrap intervals are approximate, not guaranteed
  coverage statements for randomized quasi-Monte Carlo. First-order estimates
  may be negative from finite-sample error; they are not clipped or emphasized.

Outputs
  all_results.json: every sweep's peaks, envelopes, means, LLEs, LHS outputs
    and local-uncertainty parameter sets. Null LLE means not requested.
  sweep_*.csv: tabulated population envelopes, means, LLEs.
  lhs_inputs.npz and lhs_outputs.csv: exact LHS inputs and outputs.
  sobol_inputs_outputs.npz: A, B and all column-replacement outputs.
  sobol_indices.json: first/total indices and total-order bootstrap intervals.
  prcc.json and prcc_residual_diagnostics.pdf: descriptive rank analysis.
  convergence.json: duration, step, initial state and estimated LLE.
  sensitivity_step_checks.json: 20 preselected LHS rows at steps 0.1/0.05.
  diagnostic_*.npz: three representative diagnostic trajectories.
  case_*.npz: trajectories for all seven time-series/phase panels.
  baseline_start_*.npz: four baseline trajectories including P(0)>L.
  poincare_*.csv: all interpolated P=12 upward intersections.
  figures/: all 36 publication JPGs and corresponding vector PDFs.

Small differences in chaotic finite-time trajectories/exponents across platforms
or solvers are expected. The convergence checks assess the sign and scale of
Lyapunov estimates and qualitative dynamics, not trajectory identity.

Independent validation
  Run python independent_validation.py --output outputs/independent_validation.json
  This independently defines the ODE and Jacobian, compares 100 random states,
  checks finite differences, computes baseline equilibrium/eigenvalues, and
  performs adaptive DOP853 representative Lyapunov calculations.
