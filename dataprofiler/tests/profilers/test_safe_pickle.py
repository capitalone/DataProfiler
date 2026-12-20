import json
import os
import pickle
import tempfile
import unittest

import networkx as nx
import numpy as np
import pandas as pd

import dataprofiler as dp
from dataprofiler.profilers import _safe_pickle
from dataprofiler.profilers.graph_profiler import GraphProfiler
from dataprofiler.profilers.profile_builder import BaseProfiler


class _RecordingUnpickler(pickle.Unpickler):
    def __init__(self, file):
        super().__init__(file)
        self.seen = set()

    def find_class(self, module, name):
        self.seen.add((module, name))
        return super().find_class(module, name)


def _globals_in(path):
    with open(path, "rb") as infile:
        unpickler = _RecordingUnpickler(infile)
        unpickler.load()
    return unpickler.seen


class _Gadget:
    """Pickles as a call to os.system that creates ``marker``."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return os.system, (f"touch {self.marker}",)


class _BoundLoad:
    """Pickles as getattr(BaseProfiler, "load")."""

    def __call__(self, *args):  # pragma: no cover - only pickled
        raise AssertionError

    def __reduce__(self):
        return getattr, (BaseProfiler, "load")


class _ReentryGadget:
    """Pickles as getattr(BaseProfiler, "load")(inner), re-entering load."""

    def __init__(self, inner):
        self.inner = inner

    def __reduce__(self):
        return _BoundLoad(), (self.inner,)


class TestSafePickle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _path(self, name):
        return os.path.join(self.dir, name)

    def _no_labeler_options(self):
        options = dp.ProfilerOptions()
        options.set({"data_labeler.is_enabled": False})
        return options

    def test_saved_profiles_only_reference_allowed_globals(self):
        # Fails when a numpy, pandas or DataProfiler change adds a global
        # that ALLOWED_GLOBALS does not list yet.
        data = pd.DataFrame(
            {
                "int": np.arange(60),
                "float": np.linspace(0, 1, 60),
                "text": [f"word{i % 7} other" for i in range(60)],
                "cat": ["a", "b", "c"] * 20,
                "date": pd.date_range("2024-01-01", periods=60).astype(str),
            }
        )
        options = self._no_labeler_options()
        options.set(
            {
                "correlation.is_enabled": True,
                "row_statistics.unique_count.hashing_method": "hll",
            }
        )
        graph = nx.Graph()
        graph.add_edge(1, 2, weight=1.5, label="a")
        graph.add_edge(2, 3, weight=2.5, label="b")
        graph.add_edge(3, 1, weight=0.5, label="a")
        profiles = {
            "structured.pkl": dp.Profiler(data, options=options),
            "unstructured.pkl": dp.Profiler(
                pd.Series(["hello world 1.5", "foo@bar.com", "x"] * 20),
                profiler_type="unstructured",
                options=self._no_labeler_options(),
            ),
            "graph.pkl": GraphProfiler(graph),
        }
        for name, profile in profiles.items():
            path = self._path(name)
            profile.save(path)
            missing = _globals_in(path) - _safe_pickle.ALLOWED_GLOBALS
            self.assertEqual(set(), missing, f"{name} references unlisted globals")

    def test_default_load_refuses_pickle_gadget_with_json_name(self):
        marker = self._path("marker")
        path = self._path("profile.json")
        with open(path, "wb") as outfile:
            pickle.dump(_Gadget(marker), outfile)

        with self.assertRaisesRegex(ValueError, "system"):
            dp.Profiler.load(path)
        self.assertFalse(os.path.exists(marker))

    def test_graph_load_refuses_pickle_gadget(self):
        marker = self._path("marker")
        path = self._path("graph.pkl")
        with open(path, "wb") as outfile:
            pickle.dump(_Gadget(marker), outfile)

        with self.assertRaisesRegex(ValueError, "system"):
            GraphProfiler.load(path)
        self.assertFalse(os.path.exists(marker))

    def test_load_refuses_getattr_reentry(self):
        marker = self._path("marker")
        inner = self._path("inner.pkl")
        with open(inner, "wb") as outfile:
            pickle.dump(_Gadget(marker), outfile)
        outer = self._path("outer.pkl")
        with open(outer, "wb") as outfile:
            pickle.dump(_ReentryGadget(inner), outfile)

        with self.assertRaisesRegex(ValueError, "builtins.getattr"):
            dp.Profiler.load(outer)
        self.assertFalse(os.path.exists(marker))

    def test_explicit_pickle_method_rejects_non_pickle_file(self):
        path = self._path("profile.json")
        with open(path, "w") as outfile:
            json.dump({"a": 1}, outfile)

        with self.assertRaisesRegex(ValueError, "unable to be loaded as pickle"):
            dp.Profiler.load(path, load_method="pickle")

    def test_is_pickle_header(self):
        self.assertTrue(_safe_pickle.is_pickle_header(pickle.dumps({"a": 1})))
        self.assertFalse(_safe_pickle.is_pickle_header(b'{"a": 1}'))
        self.assertFalse(_safe_pickle.is_pickle_header(b""))


if __name__ == "__main__":
    unittest.main()
