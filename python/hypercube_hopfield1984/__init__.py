"""HypercubeHopfield1984: Hopfield's graded associative memory on a hypercube.

The model of J. J. Hopfield's 1984 paper on a Boolean hypercube: every
vertex holds a float state and every edge a float weight, both in [-1, 1].
``train`` adjusts the weights so a pattern becomes a low point of the
energy; ``latch`` loads a pattern as the starting state, holds it as the
input current, and settles. The result is the input pulled toward what the
memory has stored: a shaper, not a recall.

Quick start::

    import numpy as np
    import hypercube_hopfield1984 as hh

    net = hh.Hopfield(dim=10, gain=0.03, eta=0.003)
    for _ in range(50):
        net.train(pattern)          # 2^k float32 values, k <= dim
    latch = net.latch(pattern)      # (N,) float32, N = 2^dim

    net.train_batch(patterns, passes=50)   # (count, 2^k): the same loop
                                           # over many patterns, in one call
    cubes = net.latch_batch(patterns)      # (count, N): every latch, in one call
"""

from __future__ import annotations

import math
import numbers
import operator
import pathlib
import pickle

import numpy as np

from ._core import _Core
from ._version import __version__

__all__ = ["Hopfield", "__version__"]

# Valid hypercube dimensions (matches the C++ constructor's [1, 31] check).
_DIM_MIN = 1
_DIM_MAX = 31
# Most sweeps one settle may be given (matches the C++ constructor's check).
_SWEEP_BUDGET_MAX = 20


def _to_float32(arr):
    """Flatten to a C-contiguous float32 vector.

    A contiguous float32 array of any shape passes through as a view with
    no copy; anything else is converted in one allocation.
    """
    return np.ascontiguousarray(arr, dtype=np.float32).ravel()


def _as_index(name, value):
    """An integer argument: any integral type (int, numpy ints) but not
    bool, float, or str."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r}") from None


def _as_float(name, value):
    """A real-number argument: int, float, or numpy numbers, not bool or
    str."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    raise ValueError(f"{name} must be a number, got {value!r}")


class Hopfield:
    """Hopfield's 1984 graded associative memory on a Boolean hypercube.

    A vertex is an integer from 0 to N - 1, N = 2^dim. Its neighbors are the
    vertices whose index differs in exactly ``distance`` bits, so each vertex
    has C(dim, distance) neighbors and every edge carries one weight read
    from both ends. A settle rewrites each vertex to
    ``tanh(gain * (sum of w * s_u + input_gain * e_v))``, one popcount class
    at a time and in place, until a sweep moves every vertex by at most
    ``rest_tolerance`` or ``sweep_budget`` sweeps have run.

    An exposure is any array of 2^k finite floats with k <= dim; a shorter
    one repeats onto every copy of the low-k cube. Exposures are converted to
    float32 and copied, so any array-like is accepted.

    Parameters
    ----------
    dim : int
        Hypercube dimension, 1 to 31. N = 2^dim vertices.
    gain : float
        Scale on the local field inside tanh. Finite, > 0. Of order
        1 / degree keeps a trained field in tanh's working range.
    eta : float
        Step one exposure adds to an edge weight. Finite, > 0.
    sweep_budget : int
        Most sweeps one settle will run, 1 to 20. Default 10. A settle
        stops sooner, as soon as a sweep comes to rest.
    rest_tolerance : float
        Largest move at any vertex for a sweep to count as rest. Finite,
        >= 0.001. Default 0.01.
    input_gain : float, optional
        Scale of the input current ``input_gain * e_v`` held on every
        vertex during a settle. Finite, >= 0; 0 makes the exposure a
        starting state only. Default ``0.6 / gain``, which puts
        ``gain * input_gain`` at the 0.6 of the measured operating points.
    seed : int
        Seeds the starting weights when ``init_scale`` > 0. Default 0.
    init_scale : float
        Scale of the starting weights, in [0, 1]. Default 0, Hopfield's
        model: every weight starts at 0.
    distance : int, optional
        Hamming distance between neighbors, 1 to max(1, dim // 2); 1 is the
        hypercube itself. Default max(1, dim // 2), the distance with the
        most neighbors and so the largest weight matrix.

    Notes
    -----
    This class is **not thread-safe** for concurrent calls on one instance.
    Separate instances on separate threads are independent: the extension
    releases the GIL during ``latch``, ``latch_batch``, ``train``,
    ``train_batch``, ``energy``, and a weights load.

    The weight matrix is 4 * N * degree bytes. dim 10 at distance 5 is
    1 MB; dim 12 at distance 6 is 15 MB; the top of the dim range does not
    fit in memory and the constructor raises ``MemoryError`` with the size.
    """

    def __init__(
        self,
        dim: int,
        *,
        gain: float,
        eta: float,
        sweep_budget: int = 10,
        rest_tolerance: float = 0.01,
        input_gain: float | None = None,
        seed: int = 0,
        init_scale: float = 0.0,
        distance: int | None = None,
    ):
        dim = _as_index("dim", dim)
        if not (_DIM_MIN <= dim <= _DIM_MAX):
            raise ValueError(f"dim must be in [{_DIM_MIN}, {_DIM_MAX}], got {dim}")
        sweep_budget = _as_index("sweep_budget", sweep_budget)
        if not (1 <= sweep_budget <= _SWEEP_BUDGET_MAX):
            raise ValueError(
                f"sweep_budget must be in [1, {_SWEEP_BUDGET_MAX}], got {sweep_budget}"
            )
        if distance is None:
            distance = max(1, dim // 2)
        distance = _as_index("distance", distance)
        unset_input_gain = input_gain is None
        if unset_input_gain:
            input_gain = -1.0               # the core's "unset": 0.6 / gain
        else:
            input_gain = _as_float("input_gain", input_gain)
            if input_gain < 0.0:
                raise ValueError(f"input_gain must be >= 0, got {input_gain}")
        if not (1 <= distance <= max(1, dim // 2)):
            raise ValueError(
                f"distance must be in [1, {max(1, dim // 2)}] for dim {dim}, got {distance}"
            )
        seed = _as_index("seed", seed)
        if not (0 <= seed < 2**64):
            raise ValueError(f"seed must be in [0, 2**64), got {seed}")
        self._ctor = {
            "dim": dim,
            "gain": _as_float("gain", gain),
            "sweep_budget": sweep_budget,
            "eta": _as_float("eta", eta),
            "rest_tolerance": _as_float("rest_tolerance", rest_tolerance),
            "input_gain": input_gain,
            "seed": seed,
            "init_scale": _as_float("init_scale", init_scale),
            "distance": distance,
        }
        try:
            self._core = _Core(**self._ctor)
        except MemoryError:
            n = 1 << dim
            degree = math.comb(dim, distance)
            raise MemoryError(
                f"the weight matrix for dim {dim} at distance {distance} is "
                f"{4 * n * degree:,} bytes (N = {n:,} x degree {degree:,} floats) "
                "and does not fit in memory"
            ) from None
        if unset_input_gain:                # the value in use, as the core holds it
            self._ctor["input_gain"] = float(self._core.input_gain)

    # ── Latch and train ──

    def latch(self, exposure) -> np.ndarray:
        """Load ``exposure`` as the starting state and the input current,
        settle, and return the settled cube.

        Parameters
        ----------
        exposure : array-like
            2^k finite values, k <= dim; any shape that ravels to that
            length. Converted to float32.

        Returns
        -------
        ndarray
            Length-N float32 cube (a copy). ``cube`` returns the same
            array until the next ``latch``.
        """
        return self._core.latch(_to_float32(exposure))

    def latch_batch(self, exposures, return_record: bool = False):
        """Latch every exposure, in one call.

        Each cube comes out bit for bit the same as from ::

            for e in exposures:
                net.latch(e)

        and afterwards ``cube``, ``sweep_count``, and ``at_rest`` are the
        last exposure's, as after that loop. A dozen or more exposures
        settle sixteen at a time, side by side, which takes less time than
        the loop; fewer are latched one by one.

        Parameters
        ----------
        exposures : array-like
            Shape (count, ...): one exposure per entry along the first
            axis, each raveling to the same 2^k finite values, k <= dim.
            Converted to float32.
        return_record : bool
            Also return each settle's sweep count and whether it came to
            rest. Default False.

        Returns
        -------
        ndarray
            Shape (count, N), float32: row i is exposure i's settled cube.
            With ``return_record``, a tuple of that array, an int64 array
            of the count sweep counts, and a bool array of the count rest
            flags.
        """
        arr = np.ascontiguousarray(exposures, dtype=np.float32)
        if arr.ndim < 2 or arr.shape[0] == 0:
            raise ValueError(
                "exposures must have shape (count, ...) with count >= 1, "
                f"got shape {arr.shape}"
            )
        # Checked here so a bad length raises before the cubes are allocated.
        length = arr.size // arr.shape[0]
        if length == 0 or length > self.N or length & (length - 1):
            raise ValueError(
                "each exposure must hold a power-of-two number of values in "
                f"[1, {self.N}], got {length}"
            )
        cubes, sweep_counts, at_rest = self._core.latch_batch(arr.ravel(), arr.shape[0])
        if return_record:
            return cubes, sweep_counts, at_rest
        return cubes

    def train(self, exposure) -> None:
        """Add ``eta * e_v * e_u`` to every edge and clamp to [-1, 1]. No
        sweep; the cube is unchanged."""
        self._core.train(_to_float32(exposure))

    def train_batch(self, exposures, passes: int = 1) -> None:
        """``passes`` rounds of ``train`` over every exposure, in one call.

        The weights come out bit for bit the same as from ::

            for _ in range(passes):
                for e in exposures:
                    net.train(e)

        but each weight is read and written in memory once, which is many
        times faster.

        Parameters
        ----------
        exposures : array-like
            Shape (count, ...): one exposure per entry along the first
            axis, each raveling to the same 2^k finite values, k <= dim.
            Converted to float32.
        passes : int
            Rounds over the whole set. >= 1. Default 1.
        """
        arr = np.ascontiguousarray(exposures, dtype=np.float32)
        if arr.ndim < 2 or arr.shape[0] == 0:
            raise ValueError(
                "exposures must have shape (count, ...) with count >= 1, "
                f"got shape {arr.shape}"
            )
        passes = _as_index("passes", passes)
        if not (1 <= passes < 2**64):
            raise ValueError(f"passes must be in [1, 2**64), got {passes}")
        self._core.train_batch(arr.ravel(), arr.shape[0], passes)

    def energy(self, state, input=None) -> float:
        """Hopfield's energy of ``state`` under the current weights with
        ``input`` applied as the current ``input_gain * input_v``.

        Both follow the exposure rules and need not have the same length.
        ``state`` values must lie in [-1, 1]. With ``input`` omitted the
        state is its own input: ``energy(e)`` is where a settle of ``e``
        starts and ``energy(net.cube, e)`` is where it ended.
        """
        s = _to_float32(state)
        i = s if input is None else _to_float32(input)
        return float(self._core.energy(s, i))

    # ── Latch record ──

    @property
    def latched(self) -> bool:
        """True once ``latch`` has run; ``cube``, ``sweep_count``, and
        ``at_rest`` are valid only then."""
        return bool(self._core.latched)

    @property
    def cube(self) -> np.ndarray:
        """The settled cube from the most recent ``latch`` (a copy).
        Raises ``RuntimeError`` before the first ``latch``."""
        return self._core.cube()

    @property
    def sweep_count(self) -> int:
        """Sweeps the most recent ``latch`` ran, 1 through ``sweep_budget``.
        Raises ``RuntimeError`` before the first ``latch``."""
        return int(self._core.sweep_count)

    @property
    def at_rest(self) -> bool:
        """True if the most recent ``latch`` stopped on ``rest_tolerance``,
        False if the budget stopped it while the cube was still moving.
        Raises ``RuntimeError`` before the first ``latch``."""
        return bool(self._core.at_rest)

    # ── Weights ──

    @property
    def weights(self) -> np.ndarray:
        """Copy of all weights, row-major N x degree, flattened: entry
        ``v * degree + k`` is the edge from v along mask k and equals the
        entry at ``(v ^ mask_k, k)``. Every value is in [-1, 1].
        **Settable**: exact length, finite values in [-1, 1], and the two
        rows of each edge must agree."""
        return self._core.weights()

    @weights.setter
    def weights(self, w) -> None:
        w = _to_float32(w)
        if w.size != self.num_weights:
            raise ValueError(
                f"weights length ({w.size}) must equal num_weights "
                f"({self.num_weights})"
            )
        self._core.load_weights(w)

    # ── Properties ──

    @property
    def dim(self) -> int:
        """Hypercube dimension."""
        return int(self._core.dim)

    @property
    def N(self) -> int:
        """Vertex count, 2^dim."""
        return int(self._core.N)

    @property
    def distance(self) -> int:
        """Hamming distance between neighbors."""
        return int(self._core.distance)

    @property
    def degree(self) -> int:
        """Neighbors per vertex, C(dim, distance)."""
        return int(self._core.degree)

    @property
    def num_weights(self) -> int:
        """N * degree."""
        return int(self._core.num_weights)

    @property
    def gain(self) -> float:
        return float(self._core.gain)

    @property
    def sweep_budget(self) -> int:
        return int(self._core.sweep_budget)

    @property
    def eta(self) -> float:
        return float(self._core.eta)

    @property
    def rest_tolerance(self) -> float:
        return float(self._core.rest_tolerance)

    @property
    def input_gain(self) -> float:
        return float(self._core.input_gain)

    @property
    def seed(self) -> int:
        return int(self._core.seed)

    @property
    def init_scale(self) -> float:
        return float(self._core.init_scale)

    @property
    def config(self) -> dict:
        """The constructor arguments as a dict; ``Hopfield(**net.config)``
        rebuilds an untrained twin."""
        return dict(self._ctor)

    def __repr__(self) -> str:
        return (
            f"Hopfield(dim={self.dim}, N={self.N}, distance={self.distance}, "
            f"degree={self.degree}, gain={self.gain:g}, input_gain={self.input_gain:g}, "
            f"eta={self.eta:g}, sweep_budget={self.sweep_budget}, "
            f"rest_tolerance={self.rest_tolerance:g}, weights={self.num_weights})"
        )

    # ── Persistence ──

    _PERSISTENCE_VERSION = 1

    def __getstate__(self) -> dict:
        """Serialize constructor config + weights. The latch record (cube,
        sweep count, at rest) is **not** saved."""
        return {
            "_version": self._PERSISTENCE_VERSION,
            "ctor": dict(self._ctor),
            "weights": self._core.weights(),
        }

    def __setstate__(self, state: dict) -> None:
        version = state.get("_version", 0)
        if version > self._PERSISTENCE_VERSION:
            raise ValueError(
                f"Model was saved with persistence version {version}, "
                f"but this version only supports up to "
                f"{self._PERSISTENCE_VERSION}. Upgrade hypercube-hopfield1984."
            )
        self.__init__(**dict(state["ctor"]))
        self._core.load_weights(_to_float32(state["weights"]))

    def save(self, path) -> None:
        """Save config + weights to a pickle file (the latch record is not
        saved)."""
        with open(pathlib.Path(path), "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path) -> "Hopfield":
        """Load a model saved by :meth:`save`.

        .. warning::

            Uses ``pickle.load``. Never load untrusted files.
        """
        with open(pathlib.Path(path), "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected Hopfield, got {type(obj).__name__}")
        return obj
