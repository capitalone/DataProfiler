"""Restricted unpickling for saved profiles.

``pickle.load`` runs any callable a file names, so loading a profile from an
untrusted source can execute code. :class:`RestrictedUnpickler` only resolves
the exact ``(module, name)`` globals that DataProfiler's own profiles reference
and refuses everything else with a :class:`ValueError` naming the global.

The list is exact on purpose. Allowing whole modules such as ``builtins`` would
also allow ``getattr``, which can reach ``BaseProfiler.load`` and from there an
unrestricted ``pickle.load``.

If a numpy, pandas or DataProfiler upgrade changes what a profile references,
``tests/profilers/test_safe_pickle.py`` saves each profiler type and fails on
any global that is missing here.
"""

from __future__ import annotations

import pickle
from typing import IO, Any

# Pickle protocol 2 and higher start with the PROTO opcode.
_PICKLE_PROTO_OPCODE = b"\x80"

ALLOWED_GLOBALS: frozenset[tuple[str, str]] = frozenset(
    {
        ("HLL", "HyperLogLog"),
        ("builtins", "float"),
        ("builtins", "int"),
        ("builtins", "list"),
        ("builtins", "str"),
        ("collections", "Counter"),
        ("collections", "OrderedDict"),
        ("collections", "defaultdict"),
        ("dataprofiler.labelers.base_data_labeler", "BaseDataLabeler"),
        ("dataprofiler.profilers.categorical_column_profile", "CategoricalColumn"),
        (
            "dataprofiler.profilers.column_profile_compilers",
            "ColumnDataLabelerCompiler",
        ),
        (
            "dataprofiler.profilers.column_profile_compilers",
            "ColumnPrimitiveTypeProfileCompiler",
        ),
        (
            "dataprofiler.profilers.column_profile_compilers",
            "ColumnStatsProfileCompiler",
        ),
        ("dataprofiler.profilers.column_profile_compilers", "UnstructuredCompiler"),
        ("dataprofiler.profilers.data_labeler_column_profile", "DataLabelerColumn"),
        ("dataprofiler.profilers.datetime_column_profile", "DateTimeColumn"),
        ("dataprofiler.profilers.float_column_profile", "FloatColumn"),
        (
            "dataprofiler.profilers.float_column_profile",
            "FloatColumn._update_precision",
        ),
        ("dataprofiler.profilers.int_column_profile", "IntColumn"),
        (
            "dataprofiler.profilers.numerical_column_stats",
            "NumericStatsMixin._get_histogram_and_quantiles",
        ),
        (
            "dataprofiler.profilers.numerical_column_stats",
            "NumericStatsMixin._get_kurtosis",
        ),
        ("dataprofiler.profilers.numerical_column_stats", "NumericStatsMixin._get_max"),
        ("dataprofiler.profilers.numerical_column_stats", "NumericStatsMixin._get_min"),
        (
            "dataprofiler.profilers.numerical_column_stats",
            "NumericStatsMixin._get_num_negatives",
        ),
        (
            "dataprofiler.profilers.numerical_column_stats",
            "NumericStatsMixin._get_num_zeros",
        ),
        (
            "dataprofiler.profilers.numerical_column_stats",
            "NumericStatsMixin._get_skewness",
        ),
        ("dataprofiler.profilers.numerical_column_stats", "NumericStatsMixin._get_sum"),
        (
            "dataprofiler.profilers.numerical_column_stats",
            "NumericStatsMixin._get_variance",
        ),
        ("dataprofiler.profilers.order_column_profile", "OrderColumn"),
        ("dataprofiler.profilers.profile_builder", "StructuredColProfiler"),
        ("dataprofiler.profilers.profiler_options", "BaseInspectorOptions"),
        ("dataprofiler.profilers.profiler_options", "BaseOption"),
        ("dataprofiler.profilers.profiler_options", "BooleanOption"),
        ("dataprofiler.profilers.profiler_options", "CategoricalOptions"),
        ("dataprofiler.profilers.profiler_options", "CorrelationOptions"),
        ("dataprofiler.profilers.profiler_options", "DataLabelerOptions"),
        ("dataprofiler.profilers.profiler_options", "DateTimeOptions"),
        ("dataprofiler.profilers.profiler_options", "FloatOptions"),
        ("dataprofiler.profilers.profiler_options", "HistogramAndQuantilesOption"),
        ("dataprofiler.profilers.profiler_options", "HyperLogLogOptions"),
        ("dataprofiler.profilers.profiler_options", "IntOptions"),
        ("dataprofiler.profilers.profiler_options", "ModeOption"),
        ("dataprofiler.profilers.profiler_options", "NumericalOptions"),
        ("dataprofiler.profilers.profiler_options", "OrderOptions"),
        ("dataprofiler.profilers.profiler_options", "PrecisionOptions"),
        ("dataprofiler.profilers.profiler_options", "ProfilerOptions"),
        ("dataprofiler.profilers.profiler_options", "RowStatisticsOptions"),
        ("dataprofiler.profilers.profiler_options", "StructuredOptions"),
        ("dataprofiler.profilers.profiler_options", "TextOptions"),
        ("dataprofiler.profilers.profiler_options", "TextProfilerOptions"),
        ("dataprofiler.profilers.profiler_options", "UniqueCountOptions"),
        ("dataprofiler.profilers.profiler_options", "UnstructuredOptions"),
        ("dataprofiler.profilers.text_column_profile", "TextColumn"),
        ("dataprofiler.profilers.text_column_profile", "TextColumn._update_vocab"),
        (
            "dataprofiler.profilers.unstructured_labeler_profile",
            "UnstructuredLabelerProfile",
        ),
        ("dataprofiler.profilers.unstructured_text_profile", "TextProfiler"),
        (
            "dataprofiler.profilers.unstructured_text_profile",
            "TextProfiler._update_vocab",
        ),
        (
            "dataprofiler.profilers.unstructured_text_profile",
            "TextProfiler._update_words",
        ),
        ("numpy", "dtype"),
        ("numpy", "float64"),
        ("numpy", "ndarray"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("pandas._libs.tslibs.timestamps", "_unpickle_timestamp"),
        ("re", "RegexFlag"),
        # numpy 1.x spells the reconstruct helpers under numpy.core
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
    }
)


class RestrictedUnpickler(pickle.Unpickler):
    """Unpickler that only resolves globals in :data:`ALLOWED_GLOBALS`."""

    def find_class(self, module: str, name: str) -> Any:
        """Resolve an allowed global, or raise ValueError naming the refused one."""
        if (module, name) not in ALLOWED_GLOBALS:
            raise ValueError(
                f"Refusing to load profile: it references {module}.{name}, "
                "which is not a type DataProfiler saves. Only load profiles "
                "from sources you trust."
            )
        return super().find_class(module, name)


def restricted_load(file: IO[bytes]) -> Any:
    """Unpickle ``file`` with :class:`RestrictedUnpickler`."""
    return RestrictedUnpickler(file).load()


def is_pickle_header(header: bytes) -> bool:
    """Return True if ``header`` starts with the pickle protocol 2+ marker."""
    return header[:1] == _PICKLE_PROTO_OPCODE
