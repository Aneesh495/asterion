# Use a C2 compact envelope

Status: implemented. See [cutoff and cache contract](../MODEL.md).

A radius graph changes discretely when an interatomic distance crosses its cutoff. A hard energy
contribution at that boundary can create jumps in energy and force. Production radial features
use a quintic compact envelope whose value, first derivative and second derivative vanish at the
cutoff. The model uses fixed expected-degree normalization so a changing neighbor count does not
rescale all surviving messages discontinuously.

A hard cutoff costs less arithmetic and is retained as an explicit architectural ablation. A
cosine taper removes the first-derivative discontinuity but lacks the chosen second-derivative
boundary contract. An unbounded graph avoids a radius boundary while introducing quadratic edge
storage and interactions outside the declared local approximation. The compact model does not
supply an explicit long-range electrostatic or dispersion correction.

Neighbor reuse stores candidate identities inside cutoff plus skin. It does not cache detached
physical distances or coordinate derivatives. Current distances are recomputed from current
coordinates, and the envelope removes inactive candidates. Movement, atom ordering, batch
ownership and configuration invalidate the candidate cache under its documented lifetime rule.
The skin increases stored edges and can consume memory without improving reuse on large motion.

Independent all-pairs graph cases check edge identities. Boundary finite differences check the
radial derivatives; cache tests move atoms and change batches. Collisions, nonfinite coordinates
and unsupported resource demand fail explicitly. Smooth boundaries remove one integration
failure source, but large timesteps, extrapolated forces and omitted physics can still terminate
a trajectory. No stability claim follows from the taper alone.

## Floating-point evaluation

For x = distance / cutoff in [0,1], the quintic is

```
S(x) = 1 - 10x^3 + 15x^4 - 6x^5
     = (1-x)^3 (1+3x+6x^2).
S'(x) = -30x^2(1-x)^2
S''(x) = -60x(1-x)(1-2x).
```

The expanded form near x=1 subtracts order-one terms to recover a cubic
small positive tail, which can round to zero or negative and degrade force
and Hessian derivatives. Use the interior polynomial for x <= 1/2 and
factor the boundary branch for x > 1/2. Obtain 1-x as (cutoff-distance)/cutoff
from the original operands, not as the complement of a rounded quotient.
The branches represent the same polynomial and match through its second
derivative at the switch point; outside the physical cutoff return zero.
The independent regression evaluates the analytic value, slope and curvature
with the appropriate cutoff scale at ordinary and adjacent representable
float32 and float64 positions. It checks the real differentiable Torch
implementation and does not claim new trajectory stability or chemical
accuracy.


### Radius topology and differentiable distances

Direct and cached active-edge selection use one strict squared-distance
predicate, evaluating stored coordinates in binary64 before subtraction.
This avoids selecting topology from a rounded model-dtype differentiable
norm. A radius whose square is nonrepresentable uses normalized displacement
instead. The comparison is a floating-point predicate, not a certificate
of exact geometry at every binary64 boundary.

Consider an edge absent from a candidate list built at radius R+s, with
reference separation at least R+s. If each endpoint moves less than s/2,
the reverse triangle inequality gives current separation greater than R:
|r'_i-r'_j| >= |r_i-r_j| - |d_i| - |d_j| > R. Therefore an omitted edge
cannot become active while the cache is reused, under exact arithmetic.
The implementation conservatively rebuilds at the half-skin boundary and
re-evaluates the same strict predicate on candidate edges. Batch ownership
and atom ordering are checked before reuse. Floating-point topology tests
compare exact rational representations of stored binary32 boundary points;
they are not general exact-real guarantees.

Distances and edge vectors remain differentiable and in the model dtype.
The usual Euclidean norm is retained for ordinary representable values.
If its intermediate sum of squares overflows, let a=max(|v_i|) for the
finite edge vector v. For a>0, ||v||=a*||v/a||, with normalized components
bounded by one. Treat a as a detached positive scaling constant so that
the chain rule yields the same derivative v/||v|| and Hessian
(I-u u^T)/||v|| (u=v/||v||) on nonzero vectors, without differentiating
the nonsmooth maximum. The fallback is evaluated only for a nonfinite norm;
a nonfinite displacement or still-unrepresentable result is rejected
rather than passed into the radial features. The zero-distance contract
remains intact.

The binary32 and binary64 direct/cached controls compare distance,
first derivatives and one Hessian component against an analytic 3-4-5
vector at scales that previously overflowed the intermediate square.
Two additional controls confirm distances outside the model dtype's range
raise an explicit contract error. These are numerical-representation
checks, not evidence that such scales are physically relevant to molecular
potentials or that chemical accuracy or physical trajectory stability
improved. The binary64 topology buffer incurs additional temporary memory
and arithmetic; the ordinary model path keeps its native dtype and the
scaled norm fallback incurs extra operations only on exceptional inputs.

Initial collision validation also operates on the actual stored coordinates. It promotes low-precision inputs before subtraction and evaluates the Euclidean norm with a chained hypot rather than a sum of squares. This avoids a false collision when a valid binary16 separation squares to zero, as well as a missed collision when a large distance squares to infinity. The strict minimum-distance comparison remains unchanged; nonfinite and negative thresholds are rejected. Tests compare stored binary16/32/64 values to an independent scalar hypot and exercise both sides of the threshold at very small and large representable scales. These are input numerical contract checks, not a promise of molecular validity at arbitrary distances.
