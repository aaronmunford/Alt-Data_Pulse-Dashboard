# Codebase Concerns

**Analysis Date:** 2026-01-16

## Tech Debt

**Global State Not Thread-Safe:**
- Issue: Shared mutable state without locks
- Files: `ingest/lseg_client.py:57-60`, `ingest/news_client.py:37-45`
- Why: Global `_consecutive_failures`, `_circuit_break_until` shared across instances
- Impact: Using `workers > 1` in Dash will cause state corruption
- Fix: Use threading.Lock or move state to instance variables

**Fiscal Quarter Logic Duplicated:**
- Issue: Same logic in two places
- Files: `ingest/pipeline.py:89-113`, `ingest/predictor.py:131-141`
- Why: Both need fiscal quarter conversion, copied instead of shared
- Impact: Changes require updating both files
- Fix: Extract to shared utility in `ingest/fiscal_utils.py`

**Hardcoded API URLs:**
- Issue: Dewey project/folder IDs embedded in source code
- Files: `ingest/pipeline.py:51-53`, `ingest/fetch_hiring.py:329,332`, `ingest/fetch_app_data.py:42`
- Why: Rapid development without config abstraction
- Impact: Changing Dewey products requires code changes
- Fix: Move to `.env` or config file

## Known Bugs

**Division by Zero Risk:**
- Symptoms: Dashboard crash when consensus is 0
- Trigger: LSEG returns 0 consensus value (rare but possible)
- File: `ingest/predictor.py:507` - `((predicted - consensus) / consensus) * 100`
- Workaround: None currently
- Root cause: No guard against division by zero

**Singleton Not Thread-Safe:**
- Symptoms: Intermittent state corruption with multiple workers
- Trigger: Running Dash with `workers > 1`
- File: `dash_app/utils.py:25-27` - `_predictor` global
- Workaround: Run with `workers=1` (current config)
- Root cause: Global mutable state without synchronization

## Security Considerations

**Debug Mode Enabled:**
- Risk: Stack traces exposed to users
- File: `dash_app/app.py:2000-2003` - `debug=True`
- Current mitigation: Portfolio project, not production
- Recommendations: Control via environment variable

**API Keys in Source:**
- Risk: Dewey project IDs visible in source (not secrets, but identifiers)
- Files: `ingest/pipeline.py:51-53`
- Current mitigation: Actual API keys in `.env` (gitignored)
- Recommendations: Move all URLs/IDs to config

## Performance Bottlenecks

**N+1 Pattern in Date Filtering:**
- Problem: `get_pct_change()` called 5 times, each scans DataFrame
- File: `dash_app/utils.py:353-363`
- Measurement: Not profiled, but linear scaling per call
- Cause: Loop calls filter function repeatedly
- Fix: Filter once, calculate all changes in single pass

**Large Callback Function:**
- Problem: Single 380-line callback with 28 Outputs
- File: `dash_app/app.py:1256-1636`
- Measurement: Not profiled
- Cause: All dashboard updates in one callback
- Fix: Split into smaller, focused callbacks

## Fragile Areas

**LSEG Fallback Chain:**
- File: `ingest/predictor.py:495-541`
- Why fragile: 4-level fallback (live → cache → fallback estimate → model)
- Common failures: Unclear which data source is being used
- Safe modification: Add explicit logging of data source
- Test coverage: None

**Dashboard Startup Loading:**
- File: `dash_app/app.py:1504-1518`
- Why fragile: Classified job data loaded once at startup
- Common failures: Data never refreshes during session
- Safe modification: Add refresh mechanism
- Test coverage: None

## Missing Critical Features

**No Test Suite:**
- Problem: Zero automated tests
- Current workaround: Manual testing via debug scripts
- Blocks: Safe refactoring, CI/CD, regression prevention
- Complexity: Medium (pytest + fixtures)

**No Structured Logging:**
- Problem: Print statements only, no levels or structure
- Current workaround: Console output
- Blocks: Production debugging, log aggregation
- Complexity: Low (add python logging)

## Test Coverage Gaps

**Core Prediction Logic:**
- What's not tested: `RevenuePredictor` class methods
- Risk: Regressions in signal calculation
- Priority: High
- Difficulty: Medium (need mock data fixtures)

**API Client Fallbacks:**
- What's not tested: Cache/fallback chain behavior
- Risk: Silent failures when APIs unavailable
- Priority: High
- Difficulty: Medium (need mock LSEG client)

**Fiscal Calendar Logic:**
- What's not tested: Quarter boundary edge cases
- Risk: Incorrect quarter assignment (affects model training)
- Priority: Medium
- Difficulty: Low (pure function, easy to test)

## Dependencies at Risk

**Loose Version Pinning:**
- Files: `requirements.txt` lines 20-21
- Risk: `dash>=2.14.0` allows major version changes
- Impact: Breaking changes on fresh install
- Migration: Pin to specific versions

**Optional Dependencies:**
- File: `requirements.txt` line 27
- Risk: `refinitiv-data` is expensive enterprise dependency
- Impact: Confusion about what's required vs optional
- Migration: Document clearly, separate requirements files

---

*Concerns audit: 2026-01-16*
*Update as issues are fixed or new ones discovered*
