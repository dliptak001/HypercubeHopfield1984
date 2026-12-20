# HypercubeHopfield1984 Python SDK

HypercubeHopfield1984 is Hopfield's **graded associative memory**, the
model of his 1984 paper, built on a Boolean hypercube. One class,
`Hopfield`, owns the whole product: train, latch, energy, weights,
persistence.

It is a **shaper, not a recall**: in a latch the exposure is both the
starting state and a steady input current, so the output is the input
pulled part of the way toward what the memory has stored, never a stored
pattern looked up from a cue. For clean retrieval use
[HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield), the
modern Hopfield network in the same family.

- The C++ library and its contracts: **[CPP_SDK.md](CPP_SDK.md)**
- The network, the energy, and the sweep: **[hopfield.md](hopfield.md)**
- The package overview shown on PyPI: **[python/README.md](../python/README.md)**

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [What a latch is](#what-a-latch-is)
- [API reference](#api-reference)
- [Input data layout](#input-data-layout)
- [Error handling](#error-handling)
- [Model persistence](#model-persistence)
- [Limitations](#limitations)
- [Definitions](#definitions)

## Installation

### From PyPI (preferred)

Pre-built **wheels**, no compiler required:

```bash
pip install hypercube-hopfield1984
```

Import as `import hypercube_hopfield1984 as hh` (PyPI name
`hypercube-hopfield1984`). Wheels cover Python 3.10 through 3.14 on common
Windows (x64), Linux (x86_64, aarch64), and macOS (x86_64, arm64) builds.
The Linux wheels need glibc 2.28 or later and the macOS wheels macOS 13 or
later. The x86_64 wheels for Linux and macOS need a processor with the
x86-64-v2 instruction set (SSE4.2 and POPCNT). NumPy is the only runtime
dependency; the C++ core is compiled into the wheel.

### From source

Requirements: Python 3.10+, a C++23 compiler (GCC 13+, Clang 17+, MSVC
2022+), and CMake 3.20+. pip fetches the build tools, scikit-build-core
and pybind11, itself.

**From PyPI.** On a system with no matching wheel,
`pip install hypercube-hopfield1984` downloads the source package and
compiles it. The source package holds the C++ core, so it needs nothing
else. To compile even where a wheel exists:

```bash
pip install --no-binary hypercube-hopfield1984 hypercube-hopfield1984
```

**From a copy of the repository:**

```bash
git clone https://github.com/dliptak001/HypercubeHopfield1984.git
cd HypercubeHopfield1984/python
pip install .
```

On Windows with MinGW (for example the CLion toolchain):

```powershell
pip install scikit-build-core pybind11 numpy
$env:PATH = "C:\path\to\mingw\bin;" + $env:PATH
$env:CMAKE_GENERATOR = "Ninja"
$env:CMAKE_MAKE_PROGRAM = "C:\path\to\ninja.exe"
$env:CC = "C:\path\to\mingw\bin\gcc.exe"
$env:CXX = "C:\path\to\mingw\bin\g++.exe"
pip install . --no-build-isolation
```

### Running tests

From the `python/` directory after install:

```bash
pip install ".[test]"
pytest tests/ -v --import-mode=importlib
```

Or from the repository root: `pytest python/tests/ -v --import-mode=importlib`.

Keep `--import-mode=importlib`, and run `pytest`, not `python -m pytest`.
Otherwise Python can pick up the source folder, which has no compiled
extension, in place of the installed package.

### Examples

The [Quick start](#quick-start) below is enough after `pip install`. A
longer demo, `shaper.py`, is in the repository under
[`python/examples/`](../python/examples/README.md); pip does not install
it. To run it, download the repository, install the package, and start the
script:

```bash
git clone https://github.com/dliptak001/HypercubeHopfield1984.git
cd HypercubeHopfield1984
pip install hypercube-hopfield1984
python python/examples/shaper.py
```

The script reads `data/exemplars.bin` from the downloaded repository.

## Quick start

```python
import numpy as np
import hypercube_hopfield1984 as hh

net = hh.Hopfield(dim=10, gain=0.03, eta=0.003)
N = net.N                                   # 1024; distance is dim // 2 = 5
                                            # and input gain 0.6 / gain = 20

rng = np.random.default_rng(0)
patterns = rng.uniform(-1, 1, (50, N)).astype(np.float32)
net.train_batch(patterns, passes=50)        # 50 rounds over the patterns

latch = net.latch(patterns[0])              # (N,) float32: the settled cube
print(net.sweep_count, net.at_rest)         # a few sweeps, True
print(net.energy(patterns[0]), net.energy(net.cube, patterns[0]))
```

### The cycle

Every real run is these calls:

```text
construct Hopfield once
for each pass:
    for each pattern:
        net.train(pattern)          (adds eta * e_v * e_u to every edge, clamps)
net.latch(exposure)                 (settle; returns the latch)
net.energy(net.cube, exposure)      (where the settle ended; optional)
```

`train` never sweeps and `latch` never touches the weights, so the two can
be interleaved in any order. Every array the package returns is a copy, so
`latch` results can be kept.

With all the patterns in hand, `net.train_batch(patterns, passes=50)`
replaces the two training loops and `net.latch_batch(patterns)` replaces a
loop of `latch` calls. Both give bit for bit what the loops give;
`train_batch` is many times faster and `latch_batch` is faster from a
dozen patterns up. [Methods](#methods) has the details.

### Separate instances on threads

One instance is not thread-safe, but the extension releases the GIL during
`latch`, `latch_batch`, `train`, `train_batch`, `energy`, and a weights
load, so separate instances on separate `threading.Thread` workers get
real parallelism. The C++ benchmark runs one instance per grid cell on a
worker pool; the same pattern works here with one `Hopfield` per thread.

## What a latch is

```text
exposure  (2^k floats, tiled onto the cube)
    │
    ▼
 cube := exposure            (starting state)
 current := input_gain * e_v (held on every vertex for the whole settle)
    │
    ▼  repeat up to sweep_budget times:
 even-popcount vertices, in index order, in place:
     s_v := tanh(gain * (sum over neighbors of w * s_u + current_v))
 then odd-popcount vertices the same way
 stop when no vertex moved by more than rest_tolerance
    │
    ▼
 settled cube  =  the latch (length N)
```

- Every rewrite is a single-vertex descent on Hopfield's energy, so the
  settle heads for a stationary point of it for this exposure as input. It
  stops within `rest_tolerance` of one, or at `sweep_budget`.
- The exposure never stops pulling: a stored pattern comes back nearly
  as it went in, a damaged one is repaired toward its stored form, a
  novel one is moved toward the nearest thing the memory knows.

## API reference

### Constructor `Hopfield(dim, *, gain, eta, **kwargs)`

Every setting is fixed at construction (the same contract as the C++
`HopfieldConfig`). Three are required; all but `dim` are keyword-only.

```python
import hypercube_hopfield1984 as hh

net = hh.Hopfield(dim=10, gain=0.03, eta=0.003)     # the rest at their defaults
net = hh.Hopfield(dim=10, gain=0.03, eta=0.003,
                  input_gain=20.0, sweep_budget=20) # any of the others by keyword
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dim` | `int` | required | Hypercube dimension **[1, 31]**. N = 2^dim. |
| `gain` | `float` | required | Scale on the local field inside tanh. Finite, > 0. Of order 1 / degree; the rule is 7.56 / degree. |
| `eta` | `float` | required | Step one exposure adds to an edge weight. Finite, > 0. Keep eta · passes · √patterns well under 4. |
| `sweep_budget` | `int` | `10` | Most sweeps one settle will run, **[1, 20]**. A settle stops sooner, as soon as a sweep comes to rest. |
| `rest_tolerance` | `float` | `0.01` | Largest move at any vertex for a sweep to count as rest. Finite, ≥ 0.001. 0.01 is the measured value. |
| `input_gain` | `float` | 0.6 / gain | Scale of the input current held on every vertex during a settle. Finite, ≥ 0; at 0 the exposure is the starting state only. Of order degree / 10; the rule is degree / 12.6. The default keeps gain · input gain at the 0.6 of the measured operating points. |
| `seed` | `int` | `0` | Seeds the starting weights when `init_scale` > 0; unused otherwise. |
| `init_scale` | `float` | `0.0` | Scale of the starting weights, **[0, 1]**. 0 is Hopfield's model: every weight starts at 0. |
| `distance` | `int` | max(1, dim // 2) | Hamming distance between neighbors, **[1, max(1, dim // 2)]**. Degree C(dim, distance) is the capacity lever; the default is the most neighbors a dim allows. |

**Sizing note:** the weight matrix is `4 · N · degree` bytes. dim 10 at
distance 5 is 1 MB; dim 12 at distance 6 is 15 MB; dim 14 at distance 7 is
225 MB; dim 16 at distance 8 is 3.4 GB. Those are the distances the
default picks, the largest for each dim, so pass a smaller `distance` on a
large cube. A configuration that does not fit raises `MemoryError` with
the byte count.

### Methods

| Method | Role |
|--------|------|
| `latch(exposure)` | Load the exposure as starting state and input current, settle, return the settled cube as a length-N float32 array (a copy). |
| `latch_batch(exposures, return_record=False)` | Latch every exposure, in one call. `exposures` has shape (count, ...), one exposure per entry along the first axis. Returns a (count, N) float32 array, row i the settled cube of exposure i, bit for bit what the loop of `latch` calls gives; `cube`, `sweep_count`, and `at_rest` are left holding the last settle. With `return_record=True`, returns that array, an int64 array of sweep counts, and a bool array of rest flags. |
| `train(exposure)` | Add `eta * e_v * e_u` to every edge and clamp to [-1, 1]. No sweep; the cube is unchanged. |
| `train_batch(exposures, passes=1)` | `passes` rounds of `train` over every exposure, in one call. `exposures` has shape (count, ...), one exposure per entry along the first axis. Bit for bit the weights the loop gives, many times faster. |
| `energy(state, input=None)` | Hopfield's energy of `state` under the current weights with `input` as the current. `input` omitted means the state is its own input. `state` values must lie in [-1, 1]. |
| `save(path)` / `Hopfield.load(path)` | Save and load the constructor settings and the weights, by pickle. |

### Properties

| Property | Meaning |
|----------|---------|
| `dim`, `N`, `distance`, `degree` | Geometry: N = 2^dim, degree = C(dim, distance) |
| `gain`, `sweep_budget`, `eta`, `rest_tolerance`, `input_gain`, `seed`, `init_scale` | The constructor settings in use |
| `config` | The constructor arguments as a dict; `Hopfield(**net.config)` rebuilds an untrained twin |
| `num_weights` | N × degree |
| `weights` | All weights as a float32 array, row-major N × degree flattened. **Settable**: exact length, finite values in [-1, 1], the two rows of each edge equal |
| `latched` | True once `latch` has run |
| `cube` | The settled cube from the most recent `latch` (a copy). `RuntimeError` before the first `latch` |
| `sweep_count` | Sweeps the most recent `latch` ran, 1 through `sweep_budget`. `RuntimeError` before the first `latch` |
| `at_rest` | True if the tolerance stopped the last settle, False if the budget did. `RuntimeError` before the first `latch` |

## Input data layout

- **Exposures** are any array-like that ravels to length **2ᵏ, k ≤ dim**,
  every value finite. The low k bits of a vertex index name the value it
  carries, so a short exposure repeats on every copy of the low-k cube.
  Values outside [-1, 1] are accepted by `train` and `latch`; `energy`
  requires its state in [-1, 1], which every settled cube satisfies.
  Finite is the only check: a value so large that a field overflows a
  float32 can leave NaN in the cube.
- **Weights** are N rows of degree floats, row v in mask order (masks are
  every dim-bit integer with `distance` bits set, ascending), each edge
  present in both endpoints' rows with the same value. `net.weights`
  returns them flattened; reshape to `(N, degree)` for a matrix view.
- **Types:** arrays are float32. Other dtypes and nested lists are
  converted through NumPy to contiguous float32. `energy` returns a Python
  float, computed in double precision.
- **Packing** your data (images, spectra, sensor readings) into 2ᵏ floats
  is up to you.

## Error handling

A bad argument raises `ValueError`:

- a constructor setting outside its range;
- an exposure whose length is not a power of two in [1, N], or that holds
  a NaN or an infinity;
- a batch not shaped (count, ...), or a `passes` below 1;
- an `energy` state outside [-1, 1] (the input may be anything finite);
- a `weights` array of the wrong length, with a value that is not finite
  or lies outside [-1, 1], or with the two rows of an edge unequal.

`cube`, `sweep_count`, and `at_rest` raise `RuntimeError` before the first
`latch`. A weight matrix that does not fit raises `MemoryError` with the
byte count.

Typical mistakes:

- `distance` above `dim // 2`: rejected, because beyond it the degrees
  only repeat
- Reading `cube` before the first `latch`; check `latched`
- Setting `weights` from another dim or distance: the length or the
  edge symmetry check fails
- A latch that returns the exposure unchanged: weights still near zero,
  or `gain * input_gain` near 1 so the current dominates
- Every settle hitting the budget: `rest_tolerance` too tight for a cube
  that keeps drifting by small amounts; 0.01, the default, is the measured
  value

## Model persistence

`save` and `pickle` store the constructor settings and all the weights.
The latch record is not saved: a loaded instance is unlatched, with no
cube, sweep count, or at-rest flag.

```python
net.save("memory.pkl")
net2 = hh.Hopfield.load("memory.pkl")   # same settings + weights; unlatched
```

A loaded network is rebuilt from the constructor settings and the weight
array is loaded verbatim. `latch` on the loaded instance reproduces the
original bit for bit with the same wheel (a wheel for another platform can
differ in the last bits), and `train` continues from the stored weights.

A file saved by a newer version of the package than the one installed is
refused with a message to upgrade.

The raw weight array is also yours through `net.weights` (settable), so any
external format, `np.save`, HDF5, a database, works without pickle. Gain,
input gain, sweep budget, and rest tolerance do not touch the weights, so
one trained memory can be loaded into an instance built with different
values of them; only dim and distance must match.

**Security:** `load` uses `pickle.load`. Never load untrusted files.

## Limitations

- One `Hopfield` instance is **not thread-safe** for concurrent calls from
  multiple threads. Separate instances on separate threads are fine; see
  [Separate instances on threads](#separate-instances-on-threads).
- The settle is sequential by design: the in-place index order is what
  makes every rewrite a descent, so there is no parallel sweep.
- Per-sweep cost is `N · degree` multiply-adds plus a tanh per vertex;
  `train` rewrites all `N · degree` weights, and `energy` visits each of
  the `N · degree / 2` edges once.
- Every `weights` read copies `4 · N · degree` bytes; read it once and
  keep the array rather than reading it in a loop.
- There is no built-in noise, corruption, or packing helper; add those
  around the calls yourself (`python/examples/shaper.py` shows the damaged
  and novel cases).
- Native contracts and the C++ surface: **[CPP_SDK.md](CPP_SDK.md)**.

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| Hopfield | The Python class: train, latch, energy, weights, persistence. |
| dim | Hypercube dimension, 1 through 31. N = 2ᵈⁱᵐ vertices. |
| N | Vertex count, 2ᵈⁱᵐ. The length of a cube. |
| distance | Hamming distance between neighbors, 1 through max(1, dim // 2). 1 is the hypercube itself. Left unset it is max(1, dim // 2). |
| mask | A dim-bit integer with exactly `distance` bits set. A neighbor of a vertex is its index XOR a mask. |
| degree | Neighbors per vertex, C(dim, distance). |
| popcount | The number of 1-bits in a vertex index. |
| exposure, k | The caller's pattern: 2ᵏ finite floats, k from 0 through dim. A short one repeats onto every copy of the low-k cube. |
| cube | The network's state, one float32 per vertex. The latch is the settled cube. |
| e_v, s_v | The exposure value carried by vertex v; the state of v. u is a neighbor of v. |
| gain | Scale on the local field inside tanh. |
| input_gain | Scale of the input current held on every vertex during a settle. Left unset it is 0.6 / gain. |
| eta | The training step per exposure on an edge weight. |
| pass | One round of training over every pattern in a set. |
| sweep | One in-place rewrite of every even-popcount vertex in index order, then every odd-popcount vertex. |
| settle | Sweeps repeated until one moves every vertex by at most rest_tolerance, or sweep_budget is spent. |
| rest_tolerance | The largest move at one vertex, the absolute difference between its new and old state, that still counts as rest. 0.001 or more; default 0.01. |
| sweep_budget | The most sweeps one settle will run, 1 through 20; default 10. A cube still moving when it is spent stops there, with `at_rest` False. |
| operating point | A measured set of settings. The table is in [hopfield.md](hopfield.md). |
| weights | N · degree float32, row-major: row v holds v's weights in mask order, each edge in both endpoints' rows. |
| energy | Hopfield's energy of a cube under an input current. A settle is a descent on it. |
