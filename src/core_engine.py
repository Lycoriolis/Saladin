"""
DataUnderstandingEngine: Understand dirty data in ways sklearn doesn't.

This is the core of your library. Everything else flows from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import polars as pl


def _to_float_or_none(value: int | float | None) -> float | None:
    """Coerce numeric values to float, preserving None."""
    if value is None:
        return None
    if isinstance(value, float):
        return value
    return value * 1.0  # type: ignore


@dataclass
class DataUnderstanding:
    """
    Your system's native understanding of dirty data.

    This is NOT sklearn's statistics. This is YOUR understanding.
    """

    # Category stability: How consistent are the categories?
    categorical_stability: Dict[str, float]

    # Feature relationships: Which features naturally group?
    feature_relationships: Dict[str, list]

    # Data quality: Multi-dimensional assessment
    data_quality: Dict[str, float]

    # Missing patterns: Is missingness random or systematic?
    missing_patterns: Dict[str, str]

    # Transformation readiness: How hard will this be to transform?
    transformation_readiness: Dict[str, float]

    # Raw analysis: The detailed numbers behind decisions
    raw_analysis: Dict[str, Any]


class DataUnderstandingEngine:
    """
    Understand dirty data the way your system sees it.

    NOT: Generic statistics (mean, variance, etc.)
    BUT: Specific insights about transformability, consistency, quality.
    """

    def __init__(self):
        """Initialize the understanding engine."""
        self.data: pl.DataFrame = pl.DataFrame()
        self.target: pl.Series | None = None

    def understand(
        self, X: pl.DataFrame, y: Optional[pl.Series] = None
    ) -> DataUnderstanding:
        """
        Analyze data and return YOUR understanding of it.

        Parameters
        ----------
        X : pl.DataFrame
            The input data (your messy, dirty data)
        y : pl.Series, optional
            Target variable (if this is supervised learning)

        Returns
        -------
        DataUnderstanding
            Your system's understanding of this data
        """
        self.data = X.clone()
        if y is not None:
            self.target = y.clone()
        else:
            self.target = None

        # Ensure data is set before analysis
        assert self.data is not None, "Data must be provided"

        understanding = DataUnderstanding(
            categorical_stability=self._analyze_categorical_stability(),
            feature_relationships=self._discover_feature_relationships(),
            data_quality=self._assess_data_quality(),
            missing_patterns=self._analyze_missing_patterns(),
            transformation_readiness=self._assess_transformation_readiness(),
            raw_analysis=self._compute_raw_analysis(),
        )

        return understanding

    # ===== ANALYSIS METHODS =====

    def _analyze_categorical_stability(self) -> Dict[str, float]:
        """
        Analyze: How stable are the categories?

        Uses polars primitives (no pandas). Stability heuristics:
          - high fraction covered by top-3 categories
          - low cardinality relative to dataset size
        """
        data = self.data  # type: ignore[reportOptionalMemberAccess]
        stability = {}

        cat_cols = [
            col
            for col, dt in zip(data.columns, data.dtypes)  # type: ignore[reportOptionalMemberAccess]
            if dt == pl.Utf8 or dt == pl.Categorical
        ]

        n_total = max(len(data), 1)

        for col in cat_cols:
            vc = (
                data.group_by(col)
                .agg(pl.len().alias("counts"))
                .sort("counts", descending=True)
            )

            if vc.height == 0:
                stability[col] = 0.0
                continue

            counts = vc["counts"].to_list() if "counts" in vc.columns else []
            top_3_fraction = float(sum(counts[:3])) / n_total if counts else 0.0

            n_unique = int(data[col].n_unique())
            cardinality_ratio = n_unique / n_total

            stability_score = (top_3_fraction * 0.6) + ((1 - cardinality_ratio) * 0.4)
            stability[col] = float(np.clip(stability_score, 0, 1))

        return stability

    def _discover_feature_relationships(self) -> Dict[str, list]:
        """
        Discover: Which features naturally group together?

        Strategy:
          - numeric correlations computed via numpy on polars arrays
          - semantic/name-based grouping (prefixes)
        """
        data = self.data  # type: ignore[reportOptionalMemberAccess]
        relationships = {}

        numeric_types = {
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
            pl.Float32,
            pl.Float64,
        }
        numeric_cols = [
            col
            for col, dt in zip(data.columns, data.dtypes)  # type: ignore[reportOptionalMemberAccess]
            if dt in numeric_types
        ]

        if len(numeric_cols) > 1:
            arr = data.select(numeric_cols).to_numpy()
            with np.errstate(invalid="ignore"):
                corr_matrix = np.corrcoef(arr, rowvar=False)
            corr_matrix = np.nan_to_num(corr_matrix)  # convert NaNs to 0

            groups = {}
            for i, col in enumerate(numeric_cols):
                related = [
                    numeric_cols[j]
                    for j in range(len(numeric_cols))
                    if i != j and abs(corr_matrix[i, j]) > 0.7
                ]
                if related:
                    groups[col] = related

            relationships["correlation_groups"] = groups

        name_groups = {}
        for col in data.columns:
            parts = col.lower().split("_")
            if len(parts) > 1:
                prefix = parts[0]
                name_groups.setdefault(prefix, []).append(col)

        relationships["semantic_groups"] = {
            k: v for k, v in name_groups.items() if len(v) > 1
        }

        return relationships

    def _assess_data_quality(self) -> Dict[str, float]:
        """
        Assess: How good is this data? (Multi-dimensional)

        Implemented with polars operations and numpy where convenient.
        """
        data = self.data  # type: ignore[reportOptionalMemberAccess]
        quality = {}

        cols = list(data.columns)  # type: ignore[reportOptionalMemberAccess]
        n_total = max(len(data), 1)

        missing_fracs = [int(data[c].is_null().sum()) / n_total for c in cols]
        completeness = 1.0 - float(np.mean(missing_fracs))
        quality["completeness"] = float(completeness)

        n_duplicates = n_total - int(data.unique().height)
        consistency = 1.0 - (n_duplicates / max(n_total, 1))
        quality["consistency"] = float(consistency)

        categorical_cols = [
            col
            for col, dt in zip(data.columns, data.dtypes)
            if dt == pl.Utf8 or dt == pl.Categorical
        ]
        uniqueness_scores = []
        for col in categorical_cols:
            n_unique = int(data[col].n_unique())
            uniqueness_ratio = n_unique / max(n_total, 1)
            if uniqueness_ratio < 0.1 or uniqueness_ratio > 0.8:
                uniqueness_scores.append(0.5)
            else:
                uniqueness_scores.append(1.0)
        uniqueness = float(np.mean(uniqueness_scores)) if uniqueness_scores else 1.0
        quality["uniqueness"] = uniqueness

        numeric_types = {
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
            pl.Float32,
            pl.Float64,
        }
        numeric_cols = [
            col for col, dt in zip(data.columns, data.dtypes) if dt in numeric_types
        ]
        validity_scores = []
        for col in numeric_cols:
            s = data[col]
            Q1 = s.quantile(0.25)
            Q3 = s.quantile(0.75)
            if Q1 is None or Q3 is None:
                validity_scores.append(1.0)
                continue
            IQR = Q3 - Q1  # type: ignore
            lower = Q1 - 1.5 * IQR  # type: ignore
            upper = Q3 + 1.5 * IQR  # type: ignore

            outliers = int(((s < lower) | (s > upper)).sum())
            outlier_fraction = outliers / n_total

            validity = 1.0 - min(outlier_fraction / 0.05, 1.0)
            validity_scores.append(validity)

        validity = float(np.mean(validity_scores)) if validity_scores else 1.0
        quality["validity"] = validity

        quality["overall"] = float(
            np.mean(
                [
                    quality["completeness"],
                    quality["consistency"],
                    quality["uniqueness"],
                    quality["validity"],
                ]
            )
        )

        return quality

    def _analyze_missing_patterns(self) -> Dict[str, str]:
        """
        Analyze: what's the pattern of missingness using polars operations.
        """
        data = self.data  # type: ignore[reportOptionalMemberAccess]
        patterns = {}
        n_total = max(len(data), 1)

        for col in data.columns:  # type: ignore[reportOptionalMemberAccess]
            missing_count = int(data[col].is_null().sum())  # type: ignore[reportOptionalMemberAccess]
            missing_fraction = missing_count / n_total

            if missing_fraction == 0:
                patterns[col] = "complete"
            elif missing_fraction > 0.5:
                patterns[col] = "mostly_missing"
            else:
                missing_mask = data[col].is_null()
                other_missing_fracs = []
                for other_col in data.columns:
                    if other_col == col:
                        continue
                    overlap = int(((data[other_col].is_null()) & missing_mask).sum())
                    if overlap > 0:
                        other_missing_fracs.append(overlap / n_total)

                if other_missing_fracs and float(np.mean(other_missing_fracs)) > 0.3:
                    patterns[col] = "systematic"
                else:
                    patterns[col] = "random"

        return patterns

    def _assess_transformation_readiness(self) -> Dict[str, float]:
        """
        Assess: How hard will this data be to transform?

        Uses previously computed quality/stability heuristics where possible.
        """
        data = self.data  # type: ignore[reportOptionalMemberAccess]
        readiness = {}

        stability = self._analyze_categorical_stability()

        n_total = max(len(data), 1)

        for col in data.columns:  # type: ignore[reportOptionalMemberAccess]
            scores = []

            missing_fraction = int(data[col].is_null().sum()) / n_total  # type: ignore[reportOptionalMemberAccess]
            completeness_score = 1.0 - (missing_fraction * 0.5)
            scores.append(completeness_score)

            if col in stability:
                scores.append(stability[col])

            readiness[col] = float(np.mean(scores))

        # Compute overall without including the 'overall' key itself
        numeric_values = [v for k, v in readiness.items() if k != "overall"]
        readiness["overall"] = float(np.mean(numeric_values)) if numeric_values else 0.0

        return readiness

    def _compute_raw_analysis(self) -> Dict[str, Any]:
        """
        Compute detailed analysis for debugging/inspection using polars.

        Returns a dict with shape, columns, dtypes, missing counts and numeric stats.
        """
        data = self.data  # type: ignore[reportOptionalMemberAccess]
        cols = list(data.columns)  # type: ignore[reportOptionalMemberAccess]

        dtypes = {col: str(dt) for col, dt in zip(data.columns, data.dtypes)}  # type: ignore[reportOptionalMemberAccess]

        missing_count = {col: int(data[col].is_null().sum()) for col in cols}  # type: ignore[reportOptionalMemberAccess]

        numeric_types = {
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
            pl.Float32,
            pl.Float64,
        }
        numeric_cols = [
            col for col, dt in zip(data.columns, data.dtypes) if dt in numeric_types
        ]

        numeric_stats = {}
        for col in numeric_cols:
            s = data[col]
            mean_v = s.mean()
            std_v = s.std()
            min_v = s.min()
            q25_v = s.quantile(0.25)
            median_v = s.median()
            q75_v = s.quantile(0.75)
            max_v = s.max()
            mean_v = mean_v if isinstance(mean_v, (int, float)) else None
            std_v = std_v if isinstance(std_v, (int, float)) else None
            min_v = min_v if isinstance(min_v, (int, float)) else None
            q25_v = q25_v if isinstance(q25_v, (int, float)) else None
            median_v = median_v if isinstance(median_v, (int, float)) else None
            q75_v = q75_v if isinstance(q75_v, (int, float)) else None
            max_v = max_v if isinstance(max_v, (int, float)) else None

            try:
                numeric_stats[col] = {
                    "count": int(s.drop_nulls().len()),
                    "mean": _to_float_or_none(mean_v),  # type: ignore
                    "std": _to_float_or_none(std_v),  # type: ignore
                    "min": _to_float_or_none(min_v),  # type: ignore
                    "25%": _to_float_or_none(q25_v),  # type: ignore
                    "50%": _to_float_or_none(median_v),  # type: ignore
                    "75%": _to_float_or_none(q75_v),  # type: ignore
                    "max": _to_float_or_none(max_v),  # type: ignore
                }
            except Exception:
                numeric_stats[col] = {}

        raw = {
            "shape": (data.height, data.width),
            "columns": cols,
            "dtypes": dtypes,
            "missing_count": missing_count,
            "numeric_stats": numeric_stats,
        }

        return raw

    # ===== CONVENIENCE METHODS =====

    @property
    def data_quality(self) -> Dict[str, float]:
        """Quick access to data quality if already computed."""
        if not hasattr(self, "_cached_quality"):
            self._cached_quality = self._assess_data_quality()
        return self._cached_quality

    def summary(self, understanding: DataUnderstanding) -> str:
        """Return human-readable summary of understanding."""
        lines = [
            "\n=== DATA UNDERSTANDING SUMMARY ===\n",
            f"Shape: {understanding.raw_analysis['shape']}",
            f"Columns: {len(understanding.raw_analysis['columns'])}",
            "",
            "Categorical Stability (1.0 = stable, 0.0 = chaotic):",
        ]

        for col, score in understanding.categorical_stability.items():
            lines.append(f"  {col}: {score:.2f}")

        lines.extend(
            [
                "",
                "Data Quality Dimensions:",
                f"  Completeness: {understanding.data_quality.get('completeness', 0):.2f}",
                f"  Consistency: {understanding.data_quality.get('consistency', 0):.2f}",
                f"  Validity: {understanding.data_quality.get('validity', 0):.2f}",
                f"  Overall: {understanding.data_quality.get('overall', 0):.2f}",
                "",
                "Transformation Readiness (1.0 = easy, 0.0 = hard):",
                f"  Overall: {understanding.transformation_readiness.get('overall', 0):.2f}",
                "",
                "Feature Relationships:",
            ]
        )

        for rel_type, groups in understanding.feature_relationships.items():
            lines.append(f"  {rel_type}: {groups}")

        return "\n".join(lines)
