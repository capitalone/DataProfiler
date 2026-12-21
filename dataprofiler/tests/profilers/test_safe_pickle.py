"""Tests for restricted loading of saved profiles (CWE-502)."""

import os
import pickle
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd

import dataprofiler as dp
from dataprofiler.labelers.base_data_labeler import BaseDataLabeler
from dataprofiler.profilers import _safe_pickle
from dataprofiler.profilers.profile_builder import BaseProfiler
from dataprofiler.profilers.profiler_options import ProfilerOptions


class _TracingUnpickler(pickle.Unpickler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.found = set()

    def find_class(self, module, name):
        self.found.add((module, name))
        return super().find_class(module, name)


class _Touch:
    """Gadget: unpickling it opens (creates) a marker file."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (open, (self.path, "w"))


def _reenter_load_pickle(inner_path):
    """Gadget bytes: getattr(BaseProfiler, "load")(inner_path).

    Written as raw opcodes because pickle refuses to build it from __reduce__.
    """
    return (
        pickle.PROTO
        + b"\x02"
        + b"cbuiltins\ngetattr\n("
        + b"cdataprofiler.profilers.profile_builder\nBaseProfiler\n"
        + b"S'load'\ntR("
        + f"S{inner_path!r}\n".encode()
        + b"tR."
    )


def _options(**extra):
    options = ProfilerOptions()
    options.set({"data_labeler.is_enabled": False, **extra})
    return options


class TestSafePickle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def _globals_of(self, path):
        with open(path, "rb") as infile:
            tracer = _TracingUnpickler(infile)
            tracer.load()
        return tracer.found

    def _saved_profiles(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame(
            {
                "dt": pd.date_range("2020-01-01", periods=200, freq="h").astype(str),
                "cat": rng.choice(["a", "b", "c"], 200),
                "f": rng.normal(size=200),
                "i": rng.integers(0, 100, 200),
                "txt": ["word " * (k % 7) for k in range(200)],
                "nul": [None] * 100 + list(range(100)),
            }
        )
        structured = dp.Profiler(
            df, options=_options(**{"correlation.is_enabled": True})
        )
        merged = dp.Profiler(df.iloc[:100], options=_options()) + dp.Profiler(
            df.iloc[100:], options=_options()
        )
        hll = dp.Profiler(
            df,
            options=_options(**{"row_statistics.unique_count.hashing_method": "hll"}),
        )
        unstructured = dp.Profiler(
            pd.Series(["some text", "more words here", "and 123 numbers"] * 20),
            profiler_type="unstructured",
            options=_options(),
        )
        graph = nx.Graph()
        graph.add_edge(1, 2, weight=1.5, kind="x")
        graph.add_edge(2, 3, weight=2.5, kind="y")
        graph.add_edge(3, 4, weight=0.5, kind="x")
        profiles = {
            "structured": structured,
            "merged": merged,
            "hll": hll,
            "unstructured": unstructured,
            "graph": dp.GraphProfiler(graph),
        }
        paths = {}
        for name, profile in profiles.items():
            paths[name] = self.path(f"{name}.pkl")
            profile.save(paths[name])
        return paths

    def test_saved_profiles_only_reference_allowed_globals(self):
        # Fails when a numpy/pandas/dataprofiler change adds a global to saved
        # profiles that the allow-list does not cover.
        for name, path in self._saved_profiles().items():
            with self.subTest(profile=name):
                missing = (
                    self._globals_of(path)
                    - _safe_pickle.ALLOWED_GLOBALS
                    - set(_safe_pickle._STAND_INS)
                )
                self.assertEqual(set(), missing)

    def test_saved_profiles_round_trip(self):
        paths = self._saved_profiles()
        for name in ("structured", "merged", "hll", "unstructured"):
            with self.subTest(profile=name):
                loaded = BaseProfiler.load(paths[name])
                self.assertIsInstance(loaded, BaseProfiler)
        self.assertIsInstance(dp.GraphProfiler.load(paths["graph"]), dp.GraphProfiler)

    def test_gadget_with_json_name_is_refused_before_running(self):
        marker = self.path("pwned")
        path = self.path("profile.json")
        with open(path, "wb") as outfile:
            pickle.dump(_Touch(marker), outfile)
        for loader in (BaseProfiler.load, dp.StructuredProfiler.load):
            with self.subTest(loader=loader.__qualname__):
                with self.assertRaisesRegex(
                    ValueError, "is not allowed in a saved profile"
                ):
                    loader(path)
                self.assertFalse(os.path.exists(marker))
        with self.assertRaisesRegex(ValueError, "is not allowed in a saved profile"):
            dp.GraphProfiler.load(path)
        self.assertFalse(os.path.exists(marker))

    def test_getattr_reentry_is_refused(self):
        marker = self.path("pwned")
        inner = self.path("inner.pkl")
        with open(inner, "wb") as outfile:
            pickle.dump(_Touch(marker), outfile)
        outer = self.path("outer.pkl")
        with open(outer, "wb") as outfile:
            outfile.write(_reenter_load_pickle(inner))
        with self.assertRaisesRegex(ValueError, "builtins.getattr"):
            BaseProfiler.load(outer)
        self.assertFalse(os.path.exists(marker))

    def test_data_labeler_stand_in_skips_init(self):
        # REDUCE with a path would make BaseDataLabeler.__init__ load a model.
        payload = (
            pickle.PROTO
            + b"\x02"
            + b"cdataprofiler.labelers.base_data_labeler\nBaseDataLabeler\n("
            + b"S'/nonexistent/model/dir'\ntR."
        )
        path = self.path("labeler.pkl")
        with open(path, "wb") as outfile:
            outfile.write(payload)
        with open(path, "rb") as infile:
            labeler = _safe_pickle.load(infile)
        self.assertIsInstance(labeler, BaseDataLabeler)
        self.assertEqual({}, vars(labeler))

    def test_pickle_method_on_non_pickle_file_raises(self):
        path = self.path("profile.json")
        dp.Profiler(pd.DataFrame({"a": [1, 2, 3]}), options=_options()).save(
            path, save_method="json"
        )
        with self.assertRaisesRegex(ValueError, "unable to be loaded as pickle"):
            BaseProfiler.load(path, load_method="pickle")
        self.assertIsInstance(BaseProfiler.load(path), BaseProfiler)


if __name__ == "__main__":
    unittest.main()
