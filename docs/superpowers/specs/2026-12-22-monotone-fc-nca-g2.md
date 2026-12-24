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

- Time-varying forcing (WSTS) breaks one part of (A1): W, m and delta constant in time. See below.
- The base simulator is not exactly in the family: it thresholds current heat and clamps f. In 320
  random plans, 0.31% of cells consumed more fuel after treatment (largest increase 0.0012), and no plan
  raised the number of burned cells. G2 is therefore a close approximation there, not an identity.
- The family is close to the base simulator's burn law, which favors this model on that simulator.
  The second simulator must fall outside the family.
- The guarantee covers consumed fuel and cumulative fire. Zero wrong-way responses in those quantities is
  a consequence of the theorem, not an empirical finding, and is reported as such.
- Checks: tests/test_fc_nca_mono.py, double precision, random weights. They test the code, not the theorem.

## Time-varying weather: which assumption fails

If every one-step map were monotone in one fixed order, the composition would be monotone too, whatever
the weather does. That premise fails here. One step is not monotone in (f, u): more fire now leaves less
fuel later. The proof avoids this by using cumulative fire C, where the heat input of step t is
W_t f_t = W_t (C_t - C_{t-1}), which decreases in C_{t-1}. With constant W the terms telescope to
W C_{T-1} and the negative part cancels. With time-varying W, summation by parts leaves

    E_T = E_a + k(s) [ W_{T-1} C_{T-1} + sum_{t=a}^{T-2} (W_t - W_{t+1}) C_t ]

and similarly sum delta_t f_t = delta_{T-1} C_{T-1} - sum (delta_{t+1} - delta_t) C_t.

So, with h fixed in time, G2 still holds when W_t m_t is nonincreasing and delta_t is nondecreasing in
every cell, that is, when fire weather only eases. It can fail when weather worsens.

Counterexample: three cells in a row, u_0 = 1, f_0 = (0.6, 0, 0), delta = 0.95, h(E) = E. All weights are 0.5
for five steps, then 2.0 for five steps. Removing the fuel of cell 1 raises consumption in cell 3 from
0.902 to 0.924. The treatment delays the fire into the worse weather. This is a plausible physical effect, so a
model that ruled it out would be wrong, not safer.

On WSTS the forcing changes daily and h depends on it as well, so no G2 claim is made there. Fuel stays
nonnegative and nonincreasing, and ignition stays local, under any forcing.

## Exploratory: does G2 survive leaking heat?

Question (peak form in src/experiments/leaky_mono.py): heat leaks at rate lam in (0, 1), and a cell burns when its
heat reaches a new maximum M_T = max_{t<=T} E_t:

    E_{t+1} = (1-lam) E_t + k(s) m W f_t,   B_T = s (H(M_T) - H(M_a)),   f_{t+1} = (1-delta) f_t + B_{t+1} - B_t

Leaking accumulation and the running maximum are both monotone in the fire series f_a, ..., f_{T-1}. That is not
enough, because the induction does not order the fire series. It orders cumulative burning B only: with less fuel
a cell may burn later and so carry more fire at a later step. The question is whether E is monotone in B.

Write K(n) = sum_{j=0}^{n-1} (1-delta)^{n-1-j} (1-lam)^j for the heat left n steps after a unit of fuel burned, K(0) = 0.
Heat received after step a is, up to the factor k(s) m W and the initial fire term K(T-a) f_a,

    sum_{t=a+1}^{T-1} K(T-t) (B_t - B_{t-1}) = sum_{t=a+1}^{T-1} [K(T-t) - K(T-t-1)] B_t        (B_a = 0)

It is nondecreasing in B if K is nondecreasing. The rest of the G2 proof then applies unchanged.

- lam = 0: K(n) = sum (1-delta)^j is nondecreasing. This is G2.
- delta = 0 (fire never dies down): K(n) = sum (1-lam)^j is nondecreasing. G2 holds with leaking heat.
- lam > 0 and delta > 0: K rises, then falls to 0. The argument covers only the first steps after treatment, up to the
  lag where K peaks. For lam = 0.35 and delta = 0.32, K = 1, 1.33, 1.327, 1.177, ..., so it ends after about two steps.

Beyond that lag the claim is false, not only unproved. Five cells in a row, f_0 = (1, 0, 0, 0, 0),
u_0 = (1, 1, 0.5, 0.5, 0.5), lam = 0.35, delta = 0.32, h(E) = max(E - 0.6, 0), k = m = 1, weights in
tests/test_leaky_mono.py. Consumed fuel after 24 steps:

| u_0 of cell 1 | cell 1 | cell 2 | cell 3 | cell 4 | cell 5 |
|---|---|---|---|---|---|
| 1.0 | 1.000 | 0.999 | 0.497 | 0.113 | 0.000 |
| 0.3 (thinned) | 0.300 | 0.998 | 0.497 | 0.286 | 0.472 |

Thinning changes when the neighbors burn. Heat pulses that used to arrive apart now overlap, the peak is higher, and
the fire passes a cell it did not pass before. With lam = 0 or delta = 0 the same chain shows no increase. A random
search over 400,000 such chains per setting found none for lam = 0 or delta = 0, and increases in 0.5% of chains for
lam = 0.35, delta = 0.32.

Consequence: a model whose heat leaks and whose fire dies down cannot carry G2 with this proof, and the peak form does
not have the property. It stays exploratory. The constant-weather guarantee depends on heat that is never lost.
