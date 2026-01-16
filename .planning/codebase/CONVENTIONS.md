# Coding Conventions

**Analysis Date:** 2026-01-16

## Naming Patterns

**Files:**
- `snake_case.py` for all Python modules
- Examples: `fetch_hiring.py`, `lseg_client.py`, `ticker_mapping.py`

**Classes:**
- PascalCase (no prefix)
- Examples: `RevenuePredictor`, `LSEGConsensusClient`, `DeweyIngester`

**Functions:**
- snake_case for all functions
- Verb-first pattern: `get_fiscal_quarter()`, `load_brand_signal()`
- Private methods: `_normalize_brand()`, `_get_fiscal_quarter()`

**Variables:**
- snake_case for local variables: `brand_df`, `spending_signal`
- UPPER_SNAKE_CASE for constants: `FISCAL_CALENDARS`, `QSR_BRANDS`

**Types:**
- PascalCase for type aliases
- Standard typing imports: `Dict`, `Optional`, `List`, `Tuple`

## Code Style

**Formatting:**
- 4-space indentation (PEP 8)
- Double quotes for strings
- F-strings for interpolation: `f"Message: {value}"`

**Linting:**
- No formal linting config (.pylintrc, .flake8)
- Code follows PEP 8 conventions

## Import Organization

**Order:**
1. Standard library imports (os, sys, datetime, pathlib)
2. Third-party imports (pandas, numpy, sklearn)
3. Local imports (ingest.*, utils.*)

**Grouping:**
- Blank line between groups
- No strict alphabetical ordering

**Fallback Pattern:**
```python
try:
    from ingest.lseg_client import LSEGConsensusClient
except ImportError:
    try:
        from lseg_client import LSEGConsensusClient
    except ImportError:
        LSEGConsensusClient = None
```

**Path Manipulation:**
- `sys.path.insert(0, str(ROOT))` pattern in scripts
- Enables running from different directories

## Error Handling

**Patterns:**
- Try/except with fallback chains
- Silent degradation for optional data
- `require_env()` pattern for mandatory config

**Error Types:**
- Return empty dict/DataFrame on recoverable errors
- Print warnings for missing optional data
- Raise RuntimeError for missing required config

## Logging

**Framework:**
- Console print statements (no structured logging)

**Patterns:**
- `print(f"Message: {value}")` for info
- `print(f"Warning: {msg}", file=sys.stderr)` for warnings
- No logging levels or structured output

## Comments

**When to Comment:**
- Section headers with `# =` delimiters
- Complex fiscal calendar logic
- Fallback/workaround explanations

**Docstrings:**
- Module docstrings with title and description
- Class docstrings (single line for simple classes)
- Method docstrings with Args/Returns for public APIs

**Example:**
```python
"""
Revenue Prediction Model
=========================
Uses linear regression to predict quarterly revenue.
"""

class RevenuePredictor:
    """Predicts quarterly revenue using alternative data signals."""

    def predict_revenue(self, brand: str) -> Dict:
        """
        Generate revenue signal for a brand.

        Args:
            brand: Uppercase brand name (e.g., "STARBUCKS")

        Returns:
            Dict with predicted_revenue, consensus, delta_pct, etc.
        """
```

## Function Design

**Size:**
- No strict limit, but some large files exist
- `dash_app/app.py` is ~2000 lines (callbacks)

**Parameters:**
- Type hints on parameters and return types
- Optional parameters with defaults
- `Optional[str]` for nullable parameters

**Return Values:**
- Explicit return types in type hints
- Empty dict/DataFrame for error cases
- None for not-found cases

## Module Design

**Exports:**
- Direct function imports (no `__all__`)
- Classes and functions at module level

**Singleton Pattern:**
```python
_predictor = None

def get_predictor() -> RevenuePredictor:
    global _predictor
    if _predictor is None:
        _predictor = RevenuePredictor()
    return _predictor
```

## Data Structure Patterns

**Mapping Dictionaries:**
- Centralized in `ticker_mapping.py`
- Type-annotated: `Dict[str, Optional[str]]`
- UPPERCASE keys for case-tolerant lookup

**Signal Dictionaries:**
- Consistent keys: `brand`, `quarter`, `predicted_revenue`, `delta_pct`
- Error cases include `error` key

---

*Convention analysis: 2026-01-16*
*Update when patterns change*
