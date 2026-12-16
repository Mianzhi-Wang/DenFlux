0.1.1 (2026-12-15)
- Fixed `get_vpd()` so `RH` is no longer required when `VPD` is already provided (matches README specification).
- Fixed Step 1 diagnostic negative-`dden` filter to use `dropna()` instead of comparing `dden` against `night_threshold`.
- Clarified Step 5 rolling average comments and `apply_rolling` docstring to reflect that only dendrometer (`dden`) series are smoothed.

0.1.0 (2026-11-12) - Initial release