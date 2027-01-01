# Exact finite-sample conformal rank

For n held-out calibration observations and target miscoverage alpha, split conformal uses rank ceil((n+1)(1-alpha)). When rank exceeds n, no finite order statistic can supply the requested guarantee under the usual exchangeability assumption.

A binary floating-point target just below a coverage cutoff can make the floating expression round down to the integer boundary, incorrectly selecting a smaller rank or admitting an unattainable finite bound. Represent alpha by its exact integer ratio p/q and compute the rank as ceil((n+1)(q-p)/q) with integer arithmetic. The minimum required observation count is ceil((q-p)/p). This preserves the actual supplied target rather than silently weakening it.

For n=19, the floating predecessor of 0.1 requires rank 19, but the old calculation returned 18. The predecessor of 0.05 requires rank 20, making a finite bound inadmissible; the old implementation did not refuse it. Exact usual 0.1 and 0.05 inputs retain their existing admissible ranks. These tests concern rank selection, not a guarantee of exchangeability.


## Conservative floating-point threshold

Let (r_i=e_i/\max(s_i,f)) be an exact ratio of stored finite binary64 inputs. Ordinary division is round-to-nearest and is monotone, but the selected rounded bin (m) may be below the exact rank-(k) ratio. A positive ratio can even round to zero. The implementation counts rounded ratios strictly below (m), then uses exact rational comparison (e_i \le m\max(s_i,f)) only within the tied bin. If fewer than (k) exact ratios are at or below (m), advance (m) to its immediate floating successor (or refuse an unrepresentable threshold). Monotonic rounding ensures every ratio in the selected bin is at most that successor; a larger advancement is unnecessary. Exact representable thresholds are unchanged. Complexity remains (O(n\log n)) for sorting with at most (O(n)) bounded-size rational comparisons; no assumption of continuous or distinct scores is needed.

The public bound calculation uses binary64 irrespective of float32 inputs, so the selected directed threshold is not narrowed before multiplication. The guarantee concerns the stored finite observations and usual exchangeability assumption, not physical model calibration quality or arbitrary future values outside the representable range. Independent Fraction comparisons check rank, minimality, positive subnormal ratios, and tied thresholds.
