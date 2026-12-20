# Sparse Hopfield network

`Hopfield` is an associative memory: the graded model of J. J. Hopfield's
1984 paper, "Neurons with graded response have collective computational
properties like those of two-state neurons" (Proc. Natl. Acad. Sci. USA
81, 3088–3092), built on a hypercube. Every vertex holds a floating-point
state and every edge a floating-point weight, both in [−1, 1].

The caller shows it a pattern, called an exposure, in one of two modes:

- **Training** adjusts the weights so the pattern becomes a low point of
  the network's energy.
- **Latch** uses the pattern as the starting state of the cube and as a
  steady push on every vertex for the whole settle, Hopfield's input
  current. The weights pull the cube toward what they have stored, the
  pattern pulls it back toward itself, and the network returns the state
  where the two balance.

It is a shaper, not a recall. A stored pattern comes back nearly as it
went in and an unknown one is moved. The output is the input bent toward
what the memory has seen, never a stored pattern looked up from a cue.

The states stay floats throughout. A large gain pushes them toward ±1,
where this graded model turns into the classical binary one, but nothing
is ever rounded.

## The hypercube graph

A vertex is an integer v from 0 to N − 1, where N = 2ᵈⁱᵐ and dim runs
from 1 to 31. Two vertices are neighbors when their indices differ in
exactly `distance` bits.

Each such difference is a mask, an index with `distance` bits set, and
stepping to a neighbor is one XOR: neighbor_j = v ^ mask_j. The masks are
kept in ascending order. Every vertex has the same degree,
C(dim, distance).

At distance 1 the masks are 1, 2, 4, …, and the graph is the ordinary
hypercube. On dim 10 the degrees for distance 1 to 5 are 10, 45, 120,
210, 252. The distance runs from 1 to max(1, dim/2); above that the
degrees repeat in reverse. Weight storage and the cost of a sweep grow
with the degree.

A mask is never zero, so no vertex is its own neighbor. Each edge is one
pair, read from either end. Its owner is the endpoint whose bit is clear
at the highest set bit of the mask, and the energy counts each edge once,
there.

Popcount is the number of 1-bits in an index. At odd distance every edge
joins an even-popcount vertex to an odd-popcount one, so the graph splits
into two classes with no edge inside either. At even distance an edge
joins two vertices of the same class. The sweep handles both.

## How a vertex moves

The local field at v is the weighted sum of its neighbors' states plus
the input current at v. The current is the input gain times the exposure
at v, and it stays applied for the whole settle:

hᵥ = Σ w · sᵤ  +  Iᵥ,   Iᵥ = input gain · eᵥ

The new state is the graded response:

sᵥ = tanh(gain · hᵥ)

A small gain holds a vertex near 0. A large gain drives it to −1 or +1 by
the sign of the field, which is the binary network's behavior.

tanh lands in (−1, 1). Stored as a float it rounds to exactly −1 or +1
once gain · hᵥ passes about 9 in size, so a state lies in [−1, 1].

In Hopfield's paper the sigmoid has a steepness and the input has a
resistance. Here both are the one number `gain`.

## The energy

The settle is a descent on Hopfield's energy. The first sum runs over
edges, the other two over vertices:

E = − Σ w · sᵥ · sᵤ  −  Σ Iᵥ · sᵥ  +  Σ ∫₀ to sᵥ of (artanh / gain)

Hold every vertex still except v. The slope of E in sᵥ is
−hᵥ + artanh(sᵥ)/gain, which is zero exactly when sᵥ = tanh(gain · hᵥ),
and that point is a minimum. So rewriting one vertex to its response,
while the vertices it reads hold still, lowers E or leaves it alone.

A cube with every vertex at its response is a stationary point of E: the
steady state of Hopfield's circuit equation for this exposure as input.
That is what the settle finds.

Two things make this work:

- The weight on an edge is one value read from both ends. Unequal values
  in the two directions would let the settle orbit instead of descending.
- Every rewrite reads states that hold still while it writes, which the
  sweep guarantees.

artanh is defined on (−1, 1). At exactly ±1 the integral takes its limit,
ln 2 / gain, so E is defined on [−1, 1] and nowhere outside it.

`Energy(exposure)` is the energy a settle of that exposure starts from and
`Energy(Cube(), exposure)` the energy it ends at. The settle itself never
computes E.

## The sweep

Rewriting every vertex at once from a frozen copy of the cube is not a
descent on E. Each vertex's neighbors move under it, and at odd distance
the two popcount classes trade answers, so a cube can swap with a second
cube every step and never rest.

The sweep instead rewrites one class at a time, in place:

1. Every even-popcount vertex, in index order.
2. Every odd-popcount vertex, in index order, reading the even states
   just written.

At odd distance no two vertices of a class share an edge, so each half
reads only states that are holding still. At even distance two vertices
of a class can share an edge, but every rewrite still reads the latest
states, so each is a single-vertex descent taken in index order. Either
way the schedule is fixed and a settle is reproducible.

Sweeps repeat until one moves every vertex by at most the rest tolerance,
or the sweep budget runs out. The tolerance is needed because graded
states creep: each sweep lowers E by a shrinking amount, and the last
bits of a float can keep changing long after the cube has stopped moving
in any way that matters.

| Setting | Unless set | Limit |
| --- | --- | --- |
| rest tolerance | 0.01 | never below 0.001 |
| sweep budget | 10 sweeps | never more than 20 |

`SweepCount` reports how many sweeps ran and `AtRest` whether the
tolerance or the budget stopped them. A count equal to the budget does
not decide that by itself: the cube can come to rest on the last sweep
allowed.

## Training

Training reads the exposure at the two ends of each edge and adds their
product, scaled by η, to the weight, then keeps the weight inside
[−1, 1]:

w ← w + η · eᵥ · eᵤ, clamped to [−1, 1]

At distance 1, with the exposure 0.4 at vertex 0 and −0.7 at vertex 1,
the edge between them changes by η · 0.4 · −0.7. A product is negative
when the two values have opposite signs, so a weight can fall as well as
rise, and one sitting on the clamp can be pulled back off it.

While the addition stays inside the clamp, E at that exposure drops by
η (eᵥ eᵤ)² on the edge. The exposure's well deepens, and so does the well
of every cube that agrees with it on that pair. The set of those wells is
what the network has stored.

Training never runs a sweep.

Weights start at 0, which is Hopfield's model: the weights are exactly
what training has added. With an initial scale above 0, each edge starts
at that scale times one `RngUniform11` draw, taken in a fixed order, so
the same seed gives the same start.

`Train` also takes many exposures and a number of passes in one call. The
weights come out bit for bit as from the loop.

## Latching

Latch mode loads the exposure as the starting state, holds it as the
input current, and runs the settle. The result is the latch: the cube
where the pull of the memory and the pull of the exposure balance.

A stored exposure is already near its well and comes back nearly as it
went in. One the network has never seen is moved. That difference is
familiarity.

The latch has length N, is valid until the next `Latch`, and leaves the
weights untouched.

`Latch` also takes many exposures in one call. A dozen or more settle
sixteen at a time, side by side, and each cube comes out bit for bit as
from its own `Latch`.

## Exposures shorter than the cube

An exposure has 2ᵏ values with k at most dim. The low k bits of a vertex
index name the value that vertex carries. When k equals dim the exposure
is the cube itself.

When k is less than dim the pattern repeats on every copy. The bits above
k are the extra axes, and a copy is the vertices that share one setting
of them. With dim 3 and k = 2, vertices 101 and 001 differ only in the
extra axis and both carry value 1.

Training treats copies alike: matching edges in different copies receive
the same addition. An edge that crosses an extra axis joins two vertices
carrying the same value, so its product is a square and training only
pushes it up until it rests at 1.

## Weights in and out

`Weights` returns the live weight matrix: N rows of degree floats, row v
holding v's weights in mask order, each edge in both of its endpoints'
rows.

`LoadWeights` replaces the matrix from the same layout. It rejects an
array with the wrong length, a value that is not finite or outside
[−1, 1], or two rows that disagree on an edge. Unequal rows would break
the descent, and they are also how weights from another dim or distance
show up.

The class reads and writes no files; the caller does that. Gain, input
gain, sweep budget, and rest tolerance do not touch the weights, so one
trained memory can be loaded under any of them. `LoadWeights` leaves the
cube where it was.

The rules a caller or a language binding needs for buffers, memory, and
threads are in [CPP_SDK.md](CPP_SDK.md), under "Input data layout" and
"Limitations".

## Operating points

Three products set how the network behaves:

| Product | What it controls | Target |
| --- | --- | --- |
| gain · input gain | How much of the exposure passes through. Near 1, blank weights return the exposure with its magnitudes; below 1 a shrunk copy; above about 1.5 a saturated one. | About 0.6: for a stored pattern the memory supplies the rest. |
| gain · degree | How hard the memory pulls. Of order 1 it shapes the cube; of order 100 it drives every vertex to ±1 and the exposure is lost. | 7.56 at the measured points below. |
| η · T · √P / 4 | The crosstalk on a weight after T passes over P stored patterns, which is what reaches the clamp. | Well under 1, so the weights stay graded. |

So gain is of order 1 / degree and input gain of order degree / 10.

The measured points, each with 50 training passes:

| dim | distance | degree | η | gain | input gain | patterns | stored cos / RMS | repair |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | 5 | 252 | 0.003 | 0.030 | 20 | 50 | 0.987 / 0.14 | 0.85 |
| 11 | 5 | 462 | 0.003 | 0.0164 | 36.7 | 50 | 0.991 / 0.14 | 0.85 |
| 12 | 6 | 924 | 0.003 | 0.0082 | 73.3 | 50 | 0.992 / 0.14 | 0.85 |

"Stored" is a stored pattern latched clean, as cosine to itself and RMS
error. "Repair" is the cosine to the pattern after an exposure with a
quarter of its sites randomized settles, from 0.75 before.

The three rows are one rule: gain = 7.56 / degree, input gain =
degree / 12.6.

The numbers do not change with the dimension. With these 1024-value
exemplars a larger cube holds copies of the same pattern, so its extra
neighbors carry nothing new. Capacity depends on the pattern count, not
the dimension.

`hopfield_example` runs at the dim 10 point, and
`examples/recall_benchmark.cpp` is the measurement. All of these settings
are fields of `HopfieldConfig`, fixed when the class is built.

## Symbols

| Symbol | Meaning |
| --- | --- |
| dim | Cube dimension, 1 through 31. N = 2ᵈⁱᵐ vertices. |
| v, u | Vertices: integer indices from 0 through N − 1. u is a neighbor of v. |
| distance | Hamming distance between neighbors, 1 through max(1, dim/2); 1 is the hypercube. Left unset it is max(1, dim/2), the most neighbors a dim allows. |
| mask, j | A mask is an index with exactly `distance` bits set; neighbor j of v is v XOR mask j. Masks are kept in ascending order, j from 0 through degree − 1. |
| degree | Neighbors per vertex, C(dim, distance). |
| edge | A neighbor pair. N·degree/2 of them. |
| owner | The endpoint of an edge whose bit is clear at the highest set bit of the edge's mask. The energy counts each edge once, there. |
| popcount | The number of 1-bits in an index. At odd distance every edge joins an even-popcount vertex to an odd-popcount one. |
| cube | The network's state: one float per vertex, in [−1, 1] once settled. |
| exposure, k | The caller's pattern: 2ᵏ finite floats, k from 0 through dim. Vertex v carries the value at the position named by its low k bits. |
| copy, extra axis | The bits above k are the extra axes; a copy is the vertices that share one setting of them. The exposure repeats on every copy. |
| eᵥ, eᵤ | The exposure value carried by v, or u. |
| sᵥ, sᵤ | The state of v, or u. |
| Iᵥ | Input current at v: input gain · eᵥ, held fixed during a settle. |
| input gain | Scale of the input current, ≥ 0. Zero makes the exposure a starting state only. Left unset it is 0.6 / gain. |
| w | The weight on an edge, in [−1, 1], read from both ends. |
| hᵥ | Local field at v: Σ w · sᵤ over the neighbors, plus Iᵥ. |
| gain | Positive scale on hᵥ inside tanh; Hopfield's sigmoid steepness and input resistance as one number. |
| artanh | The inverse of tanh. |
| E | Hopfield's energy for a cube with states in [−1, 1], under a given input current. |
| well | A low point of E. Training an exposure deepens its well. |
| sweep | One in-place rewrite of every even-popcount vertex in index order, then of every odd-popcount vertex. |
| settle | Sweeps repeated until one moves every vertex by at most the rest tolerance, or the sweep budget is spent. |
| rest tolerance | The largest move at one vertex that still counts as rest, ≥ 0.001; 0.01 unless set. |
| sweep budget | The most sweeps a settle will run, 1 through 20; 10 unless set. |
| `SweepCount`, `AtRest` | How many sweeps the last settle ran, and whether the tolerance rather than the budget stopped it. |
| Latch mode, latch | `Latch` loads the exposure as starting state and input current and runs the settle. The latch is the settled cube it returns: length N, valid until the next `Latch`. Weights unchanged. |
| Training mode | `Train` adds η · eᵥ · eᵤ to every edge, clamped to [−1, 1]. Cube unchanged. |
| η | The training step per exposure, > 0. |
| familiarity | How much of an exposure survives its own settle: a stored one comes back nearly unchanged, an unknown one is moved. |
| weights | The N · degree floats `Weights` returns and `LoadWeights` takes: row v holds v's weights in mask order, each edge in both endpoints' rows. |
| initial scale, seed | Weights start at 0 (initial scale 0, the default) or at initial scale · one `RngUniform11` draw per edge from the engine `seed` starts. `RngUniform11` is the project's uniform draw on [−1, 1), in `Rng.h`. |
| HopfieldConfig | The construction struct: dim, distance, gain, input gain, η, sweep budget, rest tolerance, initial scale, seed. |
| P, T | In the scaling rule: stored patterns, and training passes over them. |
| exemplar | One of the real stored patterns the diagnostics use, 1024 floats in [−1, 1]. |
