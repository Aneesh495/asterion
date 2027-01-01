# Disagreement and finite-pool acquisition

Three independently seeded conservative models predict energies and forces for the same coordinate
identities. Member energy standard deviation is in eV. For each force component, sample standard
deviation uses denominator two. The per-geometry score is the square root of the mean squared
component standard deviations over all 3N components, in eV/angstrom. Element count does not
silently turn a geometry into 3N independent uncertainty observations.

Moment calculation promotes finite member outputs to float64 and scales each component before
summing or squaring. Per-geometry RMS uses another scale to avoid overflow in squared deviations.
Ordinary inputs reproduce direct sample moments. A mathematically unrepresentable deviation,
calibration ratio or final bound raises a contract error; no infinity or clipped surrogate enters
the production disagreement record.

Committee mean force is the negative derivative of committee mean energy. A nonconservative
force-head ablation cannot join the production committee. Sharing training labels is intentional;
different member seeds do not make correlated models statistically independent estimators of a
Bayesian posterior. Their disagreement is an empirical quantity.

Calibration uses a disjoint allowed geometry role. For geometry error e and score s, form
e/max(s,floor), with floor = max(0.01 median(s), 1e-8). The sorted ratio rank is
min(n, ceil[(n+1)(1-alpha)]). The selected ratio multiplies max(s,floor) at inference. The retained
alpha is 0.1. A finite-sample exchangeability argument would require exchangeable calibration and
evaluation units. Correlated MD frames and temporal shift do not justify that premise here.
Coverage and rank correlation are measured rather than guaranteed.

Acquisition is label-bounded. Released labels serve as a controlled finite-pool oracle. Coordinates
and invariant species-pair distance descriptors may be inspected before reveal; energy and forces
may not. Every policy starts from the same frozen first-round rows. Uniform selection samples the
remaining pool; diversity-only chooses descriptor novelty; uncertainty-plus-diversity combines
ranked disagreement with novelty. Scores, candidate rows and selected rows are retained before
the immutable reveal round is published. A repeated frame does not count as a new label.

The labels used for fitting, checkpoint selection, calibration and final evaluation occupy distinct
roles. A Python interface enforces ordinary call access but is not an adversarial sandbox. Round
lineage connects split digest, reveal digest, member weights and calibration identities. Full
analysis must compare matched final evaluation units, training cost, diversity and failure rate.

Each round records monotonic clock observations for member training, selection/reveal, calibration
and committee evaluation, and candidate inference. Overall round time includes checkpoint and
prediction writes and per-member evaluation. Shared descriptor preprocessing and the initial
reveal precede this interval; cost-summary and final-pairing publication follow it. Those exclusions
are explicit. Optimizer counts, processed examples and epoch durations are reconstructed from
retained histories. This is measured finite-pool work, not a measured electronic-structure oracle
cost or isolated hardware throughput claim.

Selected-geometry diversity uses species-pair coordinate descriptors standardized over the
permitted candidate pool. Reports retain mean nearest and mean pairwise descriptor distance,
with source coordinate reconstruction. Final policy comparisons use identical evaluation
identities and geometry-weighted errors. The paired temporal-block bootstrap has span 1000,
2000 draws and seed 491; a single block reports the interval unavailable. A negative or
inconclusive acquisition result remains a result.

The tiny integration experiment's error correlations are low and its bounds wide. It did not
establish useful acquisition or shift-calibrated uncertainty. See [retained findings](FINDINGS.md).
The original full 100/300/1000-label, three-policy, three-seed, two-molecule experiment is pending.

Committee members must load original trained checkpoints. The constructor checks actual seed and
checkpoint identities, distinct model objects, the physical task and executed parameter/buffer
fingerprints. Precision conversion or weight updates after loading invalidate that identity.
Inference checks the fingerprints before and after evaluation. Member list ownership is captured
so a caller cannot remove a member by changing the original list.

The loaded model's physical configuration is bound separately. Changing an energy scale, offset,
cutoff or label level after checkpoint loading cannot keep the old committee identity merely
because tensor values are unchanged. Configuration hashes are checked at construction and before
and after every inference call.

Retained training and validation identities are automatically excluded from calibration. Allowed
calibration identities are the intersection of the three saved calibration roles. A caller cannot
admit final evaluation labels by omitting a forbidden-row argument. Geometry identities must be
unique within each inference/calibration population. Bounds require a finite nonnegative vector;
zero bounds from a perfectly matched calibration sample remain available observations.

Trajectory records distinguish unavailable scores, raw force disagreement and calibrated force-MAE
bounds. Integer quantity codes and boolean availability are retained with every frame. Numeric zero
does not imply unavailability. Independent replay rejects contradictory codes, changing quantities
or metadata labels. The viewer uses that contract and labels calibrated bounds separately from
sample disagreement. Force overlays share one display scale; generated frames have no reference
labels, so reference/error overlays are disabled there.

Each acquisition trial additionally freezes a temporal suffix drawn from the last quarter of the
author's original trajectory order. It excludes the complete primary train pool, validation,
calibration and held-out evaluation roles. All policies and rounds use the same frozen rows and
the same geometry denominator as primary evaluation. The three saved members retain separate
predictions, physical author labels, coordinates and checkpoint probes for that suffix.
Calibration is reused unchanged; no shifted labels fit the multiplier or acquisition decisions.
Ranking, empirical coverage and mean bounds are independently recomputed for both conditions.
This is a disjoint temporal slice of a randomly sampled primary learner, not a temporally guarded
training comparison or a guarantee of out-of-distribution examples. The separate guarded study
retains its stronger information boundary.

## Three-member moments across exponent ranges

Committee aggregation is defined per geometry/component over three finite
float64 observations. Scaling by the largest magnitude avoids overflow,
but it can discard a small member before two opposite large members cancel.
When signs differ, the aggregation instead adds the sorted endpoints first
and retains rounding residuals from the two additions (TwoSum). The
corrected total is divided by three; if the raw total is not finite, it
uses the bounded normalized mean instead. Sorting fixes the cancellation
order independently of member ordering.

For three observations a, b, c, the unbiased sample variance is
`((a-b)^2 + (a-c)^2 + (b-c)^2) / 6`, by expanding the centered variance.
Finite original differences are formed before scale normalization so that
small adjacent-float gaps are not blurred by subtracting two separately
rounded normalized values. A raw difference that overflows is calculated
from the normalized operands. The squared sum is then bounded, and only
the final deviation is rescaled. Unrepresentable physical deviations still
fail the existing finite-output contract.

The independent regression uses exact decimal conversions of the input
floats and compares permutations of cancelling mixed-exponent means and
adjacent large members. This is a numerical aggregation correction, not a
claim that committee disagreement is calibrated uncertainty by itself,
or that the scientific model improves on a measured dataset.

## Tie-neutral acquisition ranks and bounded descriptor geometry

Diversity acquisition maintains d_i = min_{j in revealed} ||z_i-z_j||, updating all remaining distances after each selection. With no revealed rows it starts from the standardized descriptor centroid. Uncertainty-diversity combines the uncertainty and novelty ranks using the configured weight. A tied group occupying zero-based positions a through b receives (a+b)/(2(n-1)) for every member (singleton pool rank zero); this is the average-rank convention described in [SciPy's rankdata documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html). A sorted immutable row identity breaks actual score ties rather than incidental input order. The same canonical ordering makes a seeded uniform selection independent of row presentation.

For each descriptor column choose a binary exponent e from the largest absolute coordinate descriptor and form u_i = x_i 2^(-e). Subtract a fixed anchor first, d_i=u_i-u_0, then compute c_i=d_i-mean(d). The observable standardized coordinate is c_i/max(std(c),10^-6 2^(-e)). This is the same population deviation and original-unit scale floor in exact arithmetic. The power-of-two reduction avoids separately rounded division of adjacent large floats; anchoring keeps their small gaps before the mean is computed. When the floor dominates, compute (c_i/10^-6)2^e so a scaled floor cannot overflow. Selection and reporting use the same coordinate-only transform.

The independent verifier builds sorted species-pair distances from the author coordinates, subtracts original descriptor differences before dividing by their peak, and uses bounded operand differences only if a raw subtraction overflows. The physical bond norm and descriptor distances use a scaled hypotenuse reduction instead of summing raw squares. An unrepresentable physical difference is rejected, not replaced by a finite invented bond. For n geometries and d descriptors, normalization is O(nd) and the reported pairwise distances are O(n_selected²d), with 32-row blocks in the producer. Finite standardization does not promise exact resolution of arbitrary tiny selected gaps beside huge outliers in the same column; ordinary binary64 rounding still applies.

A high-precision decimal oracle checks adjacent large coordinates, opposite signs, the absolute floor, tiny representable distances and reconstruction of a large finite bond. The existing tie-neutral and permutation controls remain. These are numerical correctness checks, not measurements of improved physical prediction, calibration, or coordinate coverage.

For novelty only, sorted distances whose relative difference from the
smallest distance in the group is within 16 binary64 machine epsilons
receive the same average rank. This numerical tie policy removes
roundoff-induced ordering in otherwise equal, commonly rescaled
geometries. It has no absolute floor, so distinct near-zero distances
remain distinct. The uncertainty evidence ranks retain exact ties.
