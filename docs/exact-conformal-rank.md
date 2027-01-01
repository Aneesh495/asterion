# Exact finite-sample conformal rank

For n held-out calibration observations and target miscoverage alpha, split conformal uses rank ceil((n+1)(1-alpha)). When rank exceeds n, no finite order statistic can supply the requested guarantee under the usual exchangeability assumption.

A binary floating-point target just below a coverage cutoff can make the floating expression round down to the integer boundary, incorrectly selecting a smaller rank or admitting an unattainable finite bound. Represent alpha by its exact integer ratio p/q and compute the rank as ceil((n+1)(q-p)/q) with integer arithmetic. The minimum required observation count is ceil((q-p)/p). This preserves the actual supplied target rather than silently weakening it.

For n=19, the floating predecessor of 0.1 requires rank 19, but the old calculation returned 18. The predecessor of 0.05 requires rank 20, making a finite bound inadmissible; the old implementation did not refuse it. Exact usual 0.1 and 0.05 inputs retain their existing admissible ranks. These tests concern rank selection, not a guarantee of exchangeability or numerical exactness of error-to-score ratios and their final multiplication.
