# Monotone FC-NCA: the G2 decision

Decision: G2 (monotone response) holds for a restricted family of update rules, proved below.
It does not hold for componentwise-monotone rules in general; a four-cell counterexample is given.
G1 (the envelope) follows from G2 as a corollary.

## Model

For cell i at step t: fire f, fuel u, exposure E (E_0 = 0). Let s be the fuel load the cell would
hold had it never burned, s = u exp(h(E)). An intervention scales s and u by the same factor.

    E_{t+1} = E_t + k(s) m sum_j W_ij f_t(j)
    d_t     = s (H(E_{t+1}) - H(E_t)),        H = 1 - exp(-h)
    u_{t+1} = u_t - d_t
    f_{t+1} = (1 - delta) f_t + d_t

Assumptions:

- (A1) W_ij >= 0, m >= 0, 0 <= delta <= 1, all constant in time and independent of f and u.
- (A2) h is nondecreasing with h(0) = 0; k is nonnegative and nondecreasing.
- (A3) f is not clamped inside the recursion. Only the readout is clamped to [0, 1].

## Theorem (G2)

Take two runs that share their history up to step a. At step a the second run has
s' <= s and f'_a <= f_a in every cell. Then for every T >= a and every cell, the fuel consumed after
step a satisfies B'_T <= B_T, and cumulative fire satisfies C'_T <= C_T.

Proof. Let C_T = sum_{t=a}^{T} f_t and B_T = sum_{t=a}^{T-1} d_t. The sum of d_t telescopes, so

    E_T = E_a + k(s) m W C_{T-1}
    B_T = s (H(E_T) - H(E_a)).                                             (1)

Summing the fire equation from a to T-1 gives f_T - f_a = B_T - delta C_{T-1}, hence

    C_T = (1 - delta) C_{T-1} + f_a + B_T.                                 (2)

E_a is common to both runs. By (1), E_T is nondecreasing in (C_{T-1}, s), since W, m, k(s) >= 0 and k
is nondecreasing. H is nondecreasing and E_T >= E_a, so H(E_T) - H(E_a) >= 0 and B_T is nondecreasing
in (C_{T-1}, s). By (2), with 1 - delta >= 0, C_T is nondecreasing in (C_{T-1}, f_a, s).
Since C_a = f_a, induction on T proves the claim. QED

For several interventions with nonincreasing s_t the same argument applies after summation by parts.
That extension is not used in the experiments.

## Corollary (G1)

(1) and (2) are also nondecreasing in m, and m is nonincreasing in moisture. If fuel, initial fire and
moisture lie in known intervals, two rollouts at the extreme corners bound B_T in every cell at every
step. The bounds are attained at the corners, so the envelope is exact for this input box.
f_t itself is not ordered: a cell that burns earlier also goes out earlier. The claim covers consumed
fuel and cumulative fire, not instantaneous fire.

## Counterexample for general monotone rules

Four cells in a row, f_0 = (0.6, 0, 0, 0), delta = 0.5. The burn fraction is a nondecreasing step
function of current neighborhood fire: 0 at 0, 0.3 below 0.7, 0.9 above. After 12 steps:

| u_0 | consumed in cell 3 | consumed in cells 2 to 4 |
|---|---|---|
| (1.0, 0.6, 0.6, 0.6) | 0.588 | 1.771 |
| (0.5, 0.6, 0.6, 0.6) | 0.600 | 1.783 |

Halving the first cell's fuel raises consumption elsewhere. The rule depends on how fire is spread over
time, not only on its sum. Placing the threshold on accumulated exposure removes this dependence.

## Scope limits

- Time-varying forcing (WSTS) breaks (A1). Thinning can delay a fire into a windier day, and then more
  can burn. On WSTS the G2 guarantee does not apply unless weather is held fixed within the rollout.
- The base simulator is not exactly in the family: it thresholds current heat and clamps f. In 320
  random plans, 0.31% of cells consumed more fuel after treatment (largest increase 0.0012), and no plan
  raised the number of burned cells. G2 is therefore a close approximation there, not an identity.
- The family is close to the base simulator's burn law, which favors this model on that simulator.
  The second simulator must fall outside the family.
- Checks: tests/test_fc_nca_mono.py, double precision, random weights.
