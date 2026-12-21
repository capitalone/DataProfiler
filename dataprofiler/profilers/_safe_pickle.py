"""Restricted unpickling for saved profiles.

``pickle.load`` runs any callable a file names, so loading an untrusted
profile could run arbitrary code (CWE-502). Saved profiles only ever reference
the globals below, so loading allows exactly those ``(module, name)`` pairs and
refuses everything else.

The list is exact pairs, not modules: allowing all of ``builtins`` would also
allow ``getattr``, and ``getattr(BaseProfiler, "load")`` re-enters the
unrestricted loader. A test saves structured, unstructured and graph profiles
with the installed numpy and pandas and checks every global they reference is
listed here, so a dependency that moves its internals fails CI, not a load.
"""

from __future__ import annotations

import pickle
from typing import IO, Any

_PROFILERS = "dataprofiler.profilers"

_ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        # builtins and stdlib containers
        ("builtins", "float"),
        ("builtins", "int"),
        ("builtins", "list"),
        ("builtins", "str"),
        ("builtins", "set"),
        ("builtins", "tuple"),
        ("builtins", "dict"),
        ("builtins", "bool"),
        ("collections", "Counter"),
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("re", "RegexFlag"),
        # row hashing (RowStatisticsOptions.unique_count.hashing_method="hll")
        ("HLL", "HyperLogLog"),
        # numpy 2.x and numpy 1.x paths for arrays and scalars
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy", "bool_"),
        ("numpy", "float32"),
        ("numpy", "float64"),
        ("numpy", "int32"),
        ("numpy", "int64"),
        ("numpy", "uint64"),
        ("numpy", "str_"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        # pandas
        ("pandas._libs.tslibs.timestamps", "_unpickle_timestamp"),
    }
)

# dataprofiler classes a saved profile holds, and the timed methods stored as
# keys of the profiles' calculation dicts (dotted qualnames)
_PROFILER_GLOBALS: dict[str, tuple[str, ...]] = {
    "categorical_column_profile": (
        "CategoricalColumn",
        "CategoricalColumn._get_categories_cms",
        "CategoricalColumn._merge_categories_cms",
        "CategoricalColumn._update_categories",
    ),
    "column_profile_compilers": (
        "ColumnDataLabelerCompiler",
        "ColumnPrimitiveTypeProfileCompiler",
        "ColumnStatsProfileCompiler",
        "UnstructuredCompiler",
    ),
    "data_labeler_column_profile": (
        "DataLabelerColumn",
        "DataLabelerColumn._update_predictions",
    ),
    "datetime_column_profile": (
        "DateTimeColumn",
        "DateTimeColumn._update_datetime",
    ),
    "float_column_profile": ("FloatColumn", "FloatColumn._update_precision"),
    "int_column_profile": ("IntColumn",),
    "numerical_column_stats": (
        "NumericStatsMixin._add_helper_merge_profile_histograms",
        "NumericStatsMixin._get_histogram_and_quantiles",
        "NumericStatsMixin._get_kurtosis",
        "NumericStatsMixin._get_max",
        "NumericStatsMixin._get_min",
        "NumericStatsMixin._get_num_negatives",
        "NumericStatsMixin._get_num_zeros",
        "NumericStatsMixin._get_skewness",
        "NumericStatsMixin._get_sum",
        "NumericStatsMixin._get_variance",
    ),
    "order_column_profile": (
        "OrderColumn",
        "OrderColumn._get_data_order",
        "OrderColumn._merge_order",
    ),
    "profile_builder": ("StructuredColProfiler",),
    "profiler_options": (
        "BooleanOption",
        "CategoricalOptions",
        "CorrelationOptions",
        "DataLabelerOptions",
        "DateTimeOptions",
        "FloatOptions",
        "HistogramAndQuantilesOption",
        "HyperLogLogOptions",
        "IntOptions",
        "ModeOption",
        "NumericalOptions",
        "OrderOptions",
        "PrecisionOptions",
        "ProfilerOptions",
        "RowStatisticsOptions",
        "StructuredOptions",
        "TextOptions",
        "TextProfilerOptions",
        "UniqueCountOptions",
        "UnstructuredOptions",
    ),
    "text_column_profile": ("TextColumn", "TextColumn._update_vocab"),
    "unstructured_labeler_profile": ("UnstructuredLabelerProfile",),
    "unstructured_text_profile": (
        "TextProfiler",
        "TextProfiler._update_vocab",
        "TextProfiler._update_words",
    ),
}

ALLOWED_GLOBALS: frozenset[tuple[str, str]] = _ALLOWED_GLOBALS | frozenset(
    (f"{_PROFILERS}.{module}", name)
    for module, names in _PROFILER_GLOBALS.items()
    for name in names
)


class _EmptyDataLabeler:
    """Stand-in for ``BaseDataLabeler`` while a profile is unpickled.

    Saving swaps each data labeler for an empty ``BaseDataLabeler()`` and
    restores the real one on load, so a saved profile only needs that empty
    placeholder. ``__new__`` returns a bare ``BaseDataLabeler`` and Python then
    skips ``__init__``, so a pickle cannot call ``BaseDataLabeler(dirpath)`` to
    make the labeler load a model from a path of its choosing.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        """Return a ``BaseDataLabeler`` without running its ``__init__``."""
        from ..labelers.base_data_labeler import BaseDataLabeler

        return object.__new__(BaseDataLabeler)


_STAND_INS: dict[tuple[str, str], type] = {
    ("dataprofiler.labelers.base_data_labeler", "BaseDataLabeler"): _EmptyDataLabeler,
}


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only resolves the globals in ``ALLOWED_GLOBALS``."""

    def find_class(self, module: str, name: str) -> Any:
        """Resolve ``module.name`` only when the pair is allowed."""
        if (module, name) in _STAND_INS:
            return _STAND_INS[(module, name)]
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(
                f"global '{module}.{name}' is not allowed in a saved profile"
            )
        return super().find_class(module, name)


def load(infile: IO[bytes]) -> Any:
    """Unpickle a saved profile, refusing any global not on the allow-list."""
    return RestrictedUnpickler(infile).load()


def is_pickle(infile: IO[bytes]) -> bool:
    """Return whether ``infile`` starts with a pickle protocol 2+ header.

    Reads one byte and rewinds, so the same handle can be loaded afterwards.
    """
    first = infile.read(1)
    infile.seek(0)
    return first == pickle.PROTO
