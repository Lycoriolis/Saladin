"""Manual test to see your engine in action."""

import polars as pl

from src.core_engine import DataUnderstandingEngine

# Create some dirty data
data = pl.DataFrame(
    {
        "customer_age": [25, 30, None, 40, 45, 50],
        "customer_income": [30000, 50000, 60000, 80000, 100000, 120000],
        "customer_city": ["NYC", "nyc", "Los Angeles", "LA", "New York", "NYC"],
        "purchase_count": [5, 3, 0, 10, 7, 2],
        "purchase_amount": [1500, 2000, 0, 5000, 3500, 1000],
    }
)

# Create engine
engine = DataUnderstandingEngine()

# Understand the data
understanding = engine.understand(data)

# Print summary
print(engine.summary(understanding))

# Raw understanding
print("\n=== RAW UNDERSTANDING ===")
print(f"Categorical Stability: {understanding.categorical_stability}")
print(f"Data Quality: {understanding.data_quality}")
print(f"Missing Patterns: {understanding.missing_patterns}")
print(f"Transformation Readiness: {understanding.transformation_readiness}")
