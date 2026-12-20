# HypercubeHopfield1984 - Change Log

## v1.1.0 (Dec 20, 2026)
- Train and latch faster. On one thread of six CI machines (Linux x86 and ARM, Windows, macOS ARM and Intel) at dim 10 to 12 with 50 patterns, `Train` runs 1.0 to 2.6 times as fast as 1.0.0, `Latch` 1.4 to 2.7 times, and `Energy` 1.2 to 2.3 times.
- Add a one-call `Train(exposures, count, passes)` (Python `train_batch`): bit for bit the weights of the loop of `Train` calls, and 3.0 to 6.3 times as fast as that loop was in 1.0.0.
- Add a many-exposure `Latch(exposures, count, cubes)` (Python `latch_batch`): bit for bit the cubes of the loop of `Latch` calls. A dozen or more exposures settle sixteen at a time, 1.8 to 8.5 times as fast as that loop was in 1.0.0.
- Require only `dim`, `gain`, and `eta` (C++ and Python). `sweep_budget` was required; it is now 10 unless set.
- Change three defaults (C++ and Python): `rest_tolerance` 0.01 (was 0), `distance` max(1, dim / 2) (was 1), and `input_gain` 0.6 / gain (was 1). `Config()` and the Python properties return the values in use.
- Limit `sweep_budget` to 1 through 20 and `rest_tolerance` to 0.001 or more.
- Keep each vertex's sum in mask order during a sweep, on GCC and Clang, whatever fast-math would regroup, so a latch does not depend on how the compiler grouped it.
- Fix Clang builds, where fast-math could drop the checks that reject a NaN or an infinity in a setting, an exposure, or a weight. Clang builds now add `-fno-finite-math-only`.
- Python: raise `ValueError` for a `sweep_budget` of 2^64 or more and for a bool passed as a float setting.
- Example: `hopfield_example` shows what a settle does with a stored exemplar, a damaged copy of one, and a pattern it never saw, with a line on how to read each figure. A wrong-size exemplar file now returns 1.
- Benchmark: every mode says what it measures and how to read the result. Add a `time` mode (seconds in `Train`, `Energy`, and `Latch` on one thread, with hashes of the results) and `help`; an unknown mode is now an error.
- Python: the source package on PyPI holds the C++ core, so pip can compile it on a system that has no matching wheel. CI installs from it and runs the tests.
- CI: build the C++ programs and run the smoke test on six platforms before publishing; build the macOS wheels on macos-15.
- Docs: rework the READMEs, both SDK guides, and hopfield.md in plain words and short paragraphs; state what the wheels need; thin the comments in `Hopfield.h`; remove the paper PDF.
