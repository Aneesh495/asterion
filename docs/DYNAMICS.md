# Physical integration and verification

Let R be positions in angstrom, V velocities in angstrom/fs, m masses in amu and F forces in
eV/angstrom. Define c = 0.009648533202185 angstrom/fs squared per (eV/angstrom/amu).
Then a = c F/m, with mass division per atom. The energy conversion makes kinetic energy
K = sum_i m_i |V_i| squared / (2c) in eV. [Unit derivation](UNITS.md) repeats this through SI.

For NVE, velocity Verlet implements

```text
R(n+1) = R(n) + dt V(n) + dt squared a(n)/2
F(n+1) = -gradient E(R(n+1))
V(n+1) = V(n) + dt [a(n) + a(n+1)]/2
```

The learned energy is evaluated at the exact candidate positions used in the second kick.
Topology-cache reuse changes indices only, never coordinate vectors. Detectors reject a candidate
before force evaluation and reject a bad force result before publishing a completed step.
The numerical integrator does not promise exact energy conservation. On smooth forces it has
second-order global coordinate accuracy at a matched fixed physical horizon. Decreasing dt and
decreasing the horizon would not test that claim.

NVT uses the BAOAB Langevin composition: half kick B, half drift A, Ornstein-Uhlenbeck O, half drift
A and half kick B. In O, q = exp(-friction dt), and every velocity component changes to
q V + sqrt[(1-q squared) c k_B T / m] xi, with independent unit Gaussian xi. Heat is the kinetic
energy change during O, before the remaining deterministic operations. The exact xi arrays are
retained. The mechanical accounting compares E+K and E+K-heat separately. Temperature is a kinetic
diagnostic; a thermostat-controlled temperature does not prove force accuracy or NVE conservation.

Initial velocities are sampled from the declared temperature, center-of-mass motion is removed,
and they are rescaled to 3N-3 kinetic degrees of freedom. No rotational constraint is removed.
The simulation policy tracks distance/bond/force/uncertainty heuristics relative to its initial
geometry. These are finite-run validity criteria, not a reaction classifier.

[Independent replay](../src/asterion/evaluation/replay.py) expresses acceleration and kinetic energy
through SI constants rather than importing the production integrator. It reconstructs every
completed kick/drift and heat event from arrays. Model-weight probes separately compare retained
forces/energies to the saved checkpoint. Agreement of those checks establishes recorded execution;
it does not supply independent electronic structure labels along generated trajectories.

[Analytic campaign](../src/asterion/evaluation/analytic_campaign.py) checks oscillator trajectories
against the analytic sine/cosine solution and LJ trajectories against an independently expressed
SciPy reference ODE. Three timesteps share one physical horizon. The retained campaign has 110
fixtures. [Dynamics tests](../tests/test_dynamics.py) additionally check thermal units, exact CPU
NVE/NVT continuation, second-order refinement and failed-start retention.

Atomic snapshots publish immutable arrays and metadata before updating a pointer. Simulation RNG,
state and completed frames resume from that pointer. Rebuilding a learned neighbor cache after
recovery may change diagnostic rebuild counts without changing the force. CPU analytic recovery
is exact in retained arrays; accelerator continuation remains an unmeasured numerical contract.

The separate learned study uses selected conservative weights and the first retained evaluation
geometry for each declared molecule/seed. Full execution runs a 300 K NVT path for 1000 steps at
0.1 fs. Three NVE paths use the same initial state and timesteps 0.1, 0.05 and 0.025 fs, with
1000, 2000 and 4000 requested steps respectively. Their completed horizons must match before
coordinate differences are compared. Failed refinements remain recorded with comparison
unavailable. The observed coarse/middle difference ratio is reported without an asymptotic-order
claim. CPU float64 is explicit for this physical-check study.

Structural reports exclude the initial frame. Bond references use the detector's declared
initial-distance heuristic, with species-pair histograms on fixed 0.05-angstrom bins from zero to
six angstrom. Out-of-range observations remain explicit counts. Means and sample deviations use
all retained samples, including overflow values. The time series is correlated; these deviations
are distributions of a finite path, not independent-frame standard errors or equilibrium estimates.

Temperature autocorrelation uses the centered recorded series and up to 200 lags. The positive
sequence before its first nonpositive value supplies a finite-path integrated-time diagnostic.
Constant and short series report this quantity unavailable. Center-of-mass displacement and
internal angular momentum changes are derived from retained masses, coordinates and velocities.
NVT drift subtracts the actual recorded thermostat heat. These checks cannot supply electronic
structure truth along generated coordinates.

Subtracting nearly conserved angular momentum is sensitive to cancellation. Reports retain a
declared float64 roundoff scale: 64N times machine epsilon times the largest sum of individual
atomic angular-momentum norms. The checker derives this scale independently. Changes below that
scale are marked unresolved; a small printed residual does not establish precision beyond its
retained input arithmetic.

### Finite-path temperature autocorrelation

Given a finite sequence \(T_i\), the diagnostic uses the centered lag-product mean divided by the centered second moment (each lag uses its own overlap count). This ratio is invariant under a common nonzero scale and translation. Directly squaring temperatures or deviations can overflow or underflow even when every input and every desired ratio is finite. The implementation first subtracts a representable anchor (so one-ULP differences on a large baseline survive), scales the residuals into a bounded range, and then centers. When the original subtraction would overflow, it scales the operands before subtracting. For a nonconstant sequence this preserves the ratio without squaring the original physical scale. The positive-sequence integrated-time summary stops at the first nonpositive lag; constant and fewer-than-four-frame sequences are unavailable. This is a finite-path diagnostic, not an equilibrium, effective sample-size, or independent-frame guarantee. The native test compares all four lag ratios to exact rational arithmetic on the actual representable samples, including subnormal and large values, plus ordinary and constant controls.

### Streaming bond-distance moments

The Cartesian norm uses hypot reduction rather than squaring components
in physical units. Each species-pair accumulator maintains a running
scale for the nonnegative physical mean and a separate anchor equal to
the first distance for variance. Adjacent distances are subtracted
before normalization (the subtraction is exact for sufficiently nearby
binary64 operands). The largest residual magnitude becomes the variance
scale; rebase the retained residual mean and centered sum of squares
when that scale increases, then merge the bounded chunk using the
parallel centered moment identity. Only final quantities are converted
back to angstroms. Histogram bins count original distances; truly
out-of-range norms are rejected. Storage remains bounded by the chunk and
pair limits. The independent rational controls span multiple chunks and
four scales with adjacent representable distances.

The verifier independently anchors the entire distance sequence at its
maximum and uses compensated scalar sums for the residual mean and
centered squares, then compares physical values with relative and
bounded representational tolerance. It does not allow a peak-relative
absolute floor to certify false zero variation. These finite-path
statistics establish neither equilibrium nor independent samples.


### Scale-safe finite temperature report verification

The physical-series producer computes the mean from a normalized sum.
For the sample standard deviation it translates by one retained sample
before rescaling residuals, so a one-ULP change on a large baseline is
not discarded by normalizing that baseline first. If subtraction itself
overflows, the values are scaled before translating. The desired
standard deviation is recovered by multiplying the bounded centered
norm by the retained physical scales, without squaring the original
Kelvin values. A genuinely unrepresentable result is rejected.

The report checker independently anchors at the largest-magnitude sample
and uses compensated sums and overlap-specific dot products. It verifies
the sample moments in physical units with relative and bounded ULP
tolerances, rather than accepting an arbitrary fixed absolute error in
Kelvin. Constant and short paths cannot invent lags or a correlation
time. Native tests compare exact rational means, centered lag products
and decimal sample standard deviations for synthetic finite extreme
scales, including adjacent large values and subnormals. The verifier
fixture alters only the diagnostic temperature series after obtaining
valid geometry/velocity replay evidence; it does not claim that the
modified synthetic path is a physically valid trajectory.
