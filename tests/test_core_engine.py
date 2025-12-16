"""Tests for DataUnderstandingEngine."""

import numpy as np
import polars as pl
import pytest

from src.core_engine import DataUnderstandingEngine


class TestDataUnderstandingEngine:
    """Test the DataUnderstandingEngine."""

    def setup_method(self):
        """Set up test data before each test."""
        # Create sample dirty data
        self.X_clean = pl.DataFrame(
            {
                "age": [25, 30, 35, 40, 45],
                "income": [30000, 50000, 60000, 80000, 100000],
                "city": ["NYC", "NYC", "LA", "LA", "NYC"],
            }
        )

        self.X_dirty = pl.DataFrame(
            {
                "age": [25, 30, None, 40, 45],
                "income": [30000, 50000, 60000, 80000, 100000],
                "city": [
                    "NYC",
                    "nyc",
                    "Los Angeles",
                    "LA",
                    "New York",
                ],  # Inconsistent!
                "id": np.random.rand(5),  # Random IDs (low quality)
            }
        )

        self.engine = DataUnderstandingEngine()

    def test_engine_initialization(self):
        """Test that engine initializes."""
        engine = DataUnderstandingEngine()
        assert engine is not None

    def test_understand_returns_understanding(self):
        """Test that understand() returns DataUnderstanding object."""
        understanding = self.engine.understand(self.X_clean)

        assert understanding is not None
        assert hasattr(understanding, "categorical_stability")
        assert hasattr(understanding, "feature_relationships")
        assert hasattr(understanding, "data_quality")
        assert hasattr(understanding, "missing_patterns")
        assert hasattr(understanding, "transformation_readiness")

    def test_categorical_stability_scores(self):
        """Test that categorical stability scores are reasonable."""
        understanding = self.engine.understand(self.X_clean)

        # 'city' in X_clean is fairly stable
        assert "city" in understanding.categorical_stability
        score = understanding.categorical_stability["city"]
        assert 0 <= score <= 1.0
        # NYC appears 3/5 times, so should be reasonably stable
        assert score > 0.5

    def test_missing_patterns_detected(self):
        """Test that missing patterns are detected."""
        understanding = self.engine.understand(self.X_dirty)

        # 'age' has a missing value
        assert "age" in understanding.missing_patterns
        pattern = understanding.missing_patterns["age"]
        assert pattern in ["complete", "random", "systematic", "mostly_missing"]

    def test_data_quality_dimensions(self):
        """Test that all data quality dimensions are computed."""
        understanding = self.engine.understand(self.X_clean)

        quality = understanding.data_quality
        assert "completeness" in quality
        assert "consistency" in quality
        assert "validity" in quality
        assert "uniqueness" in quality
        assert "overall" in quality

        # All should be between 0 and 1
        for score in quality.values():
            assert 0 <= score <= 1.0

    def test_clean_data_has_higher_quality(self):
        """Test that clean data scores higher than dirty data."""
        understanding_clean = self.engine.understand(self.X_clean)

        self.engine = DataUnderstandingEngine()  # Reset
        understanding_dirty = self.engine.understand(self.X_dirty)

        clean_quality = understanding_clean.data_quality["overall"]
        dirty_quality = understanding_dirty.data_quality["overall"]

        # Clean data should score higher
        assert clean_quality > dirty_quality

    def test_transformation_readiness(self):
        """Test that transformation readiness is computed."""
        understanding = self.engine.understand(self.X_clean)

        readiness = understanding.transformation_readiness
        assert "overall" in readiness
        assert 0 <= readiness["overall"] <= 1.0

    def test_feature_relationships_discovered(self):
        """Test that feature relationships are discovered."""
        understanding = self.engine.understand(self.X_clean)

        relationships = understanding.feature_relationships
        assert isinstance(relationships, dict)
        # Should have at least one analysis type
        assert len(relationships) > 0

    def test_summary_is_readable(self):
        """Test that summary output is human-readable."""
        understanding = self.engine.understand(self.X_clean)
        summary = self.engine.summary(understanding)

        assert isinstance(summary, str)
        assert "UNDERSTANDING SUMMARY" in summary
        assert "Stability" in summary or "Quality" in summary

    def test_with_target_variable(self):
        """Test that engine handles target variable."""
        y = pl.Series([0, 1, 0, 1, 0])
        understanding = self.engine.understand(self.X_clean, y)

        # Should work without error
        assert understanding is not None

    def test_raw_analysis_present(self):
        """Test that raw analysis is included."""
        understanding = self.engine.understand(self.X_clean)

        raw = understanding.raw_analysis
        assert "shape" in raw
        assert "columns" in raw
        assert "dtypes" in raw
        assert raw["shape"] == self.X_clean.shape
