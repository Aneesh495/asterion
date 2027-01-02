# Offset-invariant residuals and signed block bootstrap sums

Evaluation errors are differences of paired observations, not raw absolute magnitudes. Converting integral observations to binary64 before subtraction can erase exact small differences above 2^53, including 2^63+1 versus 2^63. The residual helper subtracts two integer inputs as exact integers; a mixed integer/floating pair uses the binary floating operand's exact numerator and denominator before rounding the resulting difference. Ordinary floating pairs retain promoted NumPy subtraction. The existing scaled absolute means then evaluate MAE/RMSE on residuals rather than on rounded observations.

A paired block bootstrap also needs accurate signed accumulation. A block containing [10^16, 1, -10^16] has total one, not zero. Grouping by the declared block identities and using floating expansions (math.fsum) preserves representable residuals independent of row order. Resample whole block totals and counts using the existing seeded draws; the geometry-weighted estimand, quantile definition, and draw order do not change. Nonnegative/nonpositive block totals use the existing vectorized sum; mixed-sign totals use accurate accumulation. Chunked evaluation bounds the temporary draw matrix. The signed path has the same asymptotic number of additions but a larger constant; no throughput improvement is claimed.

Native controls compare the paired interval against independently resampled literal geometry observations, signed cancellation over permutations, and exact integer or mixed offsets for energy and force metrics. This does not recover precision already lost in input storage, establish independent temporal blocks, or guarantee representable residuals outside floating-point range.

## Extreme block accumulation

If the largest residual magnitude times the worst resample population can
exceed the finite binary64 range, a single shared normalization scale
may erase a small residual before large opposite terms cancel. For
example, the exact total of [10^308, -10^308, 10^-100] is 10^-100,
although dividing all three inputs by 10^308 turns the last term into
zero. The final geometry-weighted mean can still be representable.

In that exceptional case, represent each already-rounded binary64
residual as its exact binary rational. Sum per block and per resample
without overflow or cancellation, divide by the actual number of
resampled geometries, and interpolate the two empirical percentile
positions in rational arithmetic before converting final values to
binary64. The random generator, chunked draws and block weighting
remain unchanged. This retains small signed totals and avoids overflow
when interpolating between opposite extreme finite means. It does not
recover precision lost before residual formation or validate the
physical realism of extreme errors.

The ordinary finite-accumulation path still uses its vectorized
single-sign and compensated mixed-sign sums. The exceptional rational
path costs larger integer arithmetic and stores one exact mean per
resample for ordering; no speed advantage is claimed. Regression
controls compare independently resampled literal observations for
three input permutations and large same-sign/opposite-sign blocks.
