# Python examples

Demo scripts for the `hypercube-hopfield1984` API. They call only the
installed package.

| Script | What it shows |
|--------|----------------|
| [`shaper.py`](shaper.py) | Store the fifty exemplars at the dim 10 operating point, then latch a stored, a damaged, and a novel pattern, with the latch energy as the familiarity readout |

## How to run

These files live in the GitHub repository. They are not part of `pip install`
— use the [Quick start](../README.md#quick-start) if you only want a snippet.

Download the repository, install the package, and start the script from
the repository's top folder:

```bash
git clone https://github.com/dliptak001/HypercubeHopfield1984.git
cd HypercubeHopfield1984
pip install hypercube-hopfield1984
python python/examples/shaper.py
```

To use the package built from the downloaded source instead of the one on
PyPI, replace the third line with `pip install ./python`, which needs a
C++ compiler.

The script reads `data/exemplars.bin` from the downloaded repository.
Without it the patterns are synthesized from a fixed seed and the run says
so.

## What these are not

- **Not** the C++ programs (`hopfield_example`, `hopfield_recall_benchmark`).
  Those live under [`examples/`](../../examples/).
- **Not** automated tests. Package tests are [`tests/test_basic.py`](../tests/test_basic.py).
- **Not** a benchmark. The numbers it prints are close to the operating
  point table in [`docs/hopfield.md`](../../docs/hopfield.md) on the bundled
  exemplars (it draws its own damage); do not cite them for other data.

## Going further

| Want… | See… |
|-------|------|
| Full Python API | [`docs/Python_SDK.md`](../../docs/Python_SDK.md) |
| C++ product guide | [`docs/CPP_SDK.md`](../../docs/CPP_SDK.md) |
| Package readme | [`README.md`](../README.md) |
| The network, the energy, and the sweep | [`docs/hopfield.md`](../../docs/hopfield.md) |

## Definitions

| Term | Meaning |
|------|---------|
| exemplar | One of the fifty bundled patterns in `data/exemplars.bin`, 1024 float32 values each. |
| operating point | The measured settings the script runs at: dim 10, distance 5, gain 0.03, input gain 20, η 0.003. |
| latch | The settled cube `latch` returns: the exposure pulled toward what the memory has stored. |
| stored, damaged, novel | A pattern the network was trained on; one with a quarter of its sites randomized; one it never saw. |
| latch energy | `net.energy(net.cube, exposure)`: Hopfield's energy where the settle ended. Lower means a more familiar input. |
