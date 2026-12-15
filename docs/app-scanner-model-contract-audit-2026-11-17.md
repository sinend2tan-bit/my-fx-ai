# App / Scanner model-contract audit

Audit refresh: 2026-12-13
Scope: static read-only review of the current `main` source. This is a contract inventory, not a performance comparison.
Current main at refresh: `79d5608ab4ae4fcb9447427d6f87c21802ee1120` (includes the independently approved PR #106 artifact-class contract hardening).
Source blobs: `app.py` `3867d13895efda5f7691b7b3ea0c6f5f86829499`; `scanner.py` `805429243ee7b6d387412449ab5ed0821a5a1978`; `aifx_indicator_utils.py` `8273ec56aa0cfca32894a9806b89a1d1cb0ab03e`.

## Executive finding

App and Scanner remain separate model contracts. Their feature inputs, indicator formulas, target reference prices, class balancing, model versions, and validation protocols differ. Their scores must not be interpreted as measurements of the same model or target.

Do not force feature or label parity for cosmetic consistency. First classify the intended product contract, then run isolated same-input synthetic contract tests. Predictive-performance selection requires an approved same-snapshot development dataset; no sealed/final data may be used.

## Current source contract

| Item | App | Scanner |
|---|---|---|
| Model version | 11 | 24 |
| Feature count | 17 | 16 |
| EMA deviation inputs | `Dev_EMA200`, `Dev_EMA20_200` | `Dev_EMA20`, `Dev_EMA200` |
| `Vol_Ratio` | ATR / 50-bar rolling mean ATR; included in model input | volume ratio / neutral fallback; diagnostic only and excluded from model input |
| RSI | rolling mean gain/loss, period 14, min periods 7 | Wilder EWM, alpha 1/14, min periods 14 |
| RSI difference | 1-bar difference | 3-bar difference |
| ATR | rolling mean true range, period 14, min periods 7 | Wilder EWM true range, alpha 1/14, min periods 14 |
| ADX | rolling-smoothed directional movement and DX | Wilder-style EWM smoothing |
| ROC | 10-bar percentage change multiplied by 100 | 10-bar percentage change as a fraction |
| Model-validation estimator | 220 trees, depth 7, min leaf 8, seed 42 | 250 trees, depth 7, min leaf 8, seed 42 per walk-forward fold |
| Final/candidate estimator | 260 trees, depth 7, min leaf 8, seed 43 | 300 trees, depth 7, min leaf 8, seed 42 |

These are source-level facts. They do not establish which implementation predicts better.

## 1h continuity and EMA200 eligibility

- Both paths split 1h bars into contiguous segments before indicator calculation; the existing continuity rule permits the defined weekend closure but does not bridge disallowed weekday gaps.
- Both paths use `ema_with_warmup(..., 200)` for 1h segments. The helper uses `ewm(span=200, min_periods=200, adjust=False)`.
- Both paths fail closed when the latest confirmed 1h bar is not feature-eligible; they do not silently fall back to an older pre-gap row.
- The warm-up is an eligibility cutoff, not a convergence guarantee. The recursive EMA seed still influences the first visible value at observation 200; the helper documentation records this distinction.
- This implementation is present in current main (App model version 11 / Scanner model version 24). The remaining Issue #69 item is the same-approved-snapshot paired impact comparison, which is blocked because the approved AlgoSpecial sample was deleted under its retention terms and the project records prohibit reconstruction or replacement with newly fetched data.

## 2. Target / label contract

### App

- Target is anchored to the signal bar close.
- Per-pair spread is converted to price units. Barrier distance is `max(signal-bar ATR, 2 × spread) + spread`.
- The first touch in the next 8 bars determines BUY/SELL; a same-bar touch of both barriers is NEUTRAL because intrabar order is unknowable.
- 1h and 4h label windows are checked against their continuity rules.

### Scanner

- Target entry reference is the next bar open, matching the simulated-PnL entry convention.
- Barrier distance is the signal-bar ATR: `next-bar open ± ATR`.
- The next 8 bars are scanned; a same-bar touch of both barriers is NEUTRAL for training labels. The simulated-PnL evaluator treats ambiguous same-bar movement adversely.
- 1h/4h label windows are checked for continuity; source-bar positions are retained for purge logic after feature-row filtering.

Therefore the two models learn different events. Their labels must not be merged or compared as if they were identical.

## 3. Validation and class balancing

### App

- Chronological holdout. Test size is bounded by the current implementation; the training end is embargoed by the 8-bar label horizon.
- Holdout completeness currently checks for presence of all three true classes; support of one observation can satisfy presence. This is not a statistical minimum-support guarantee. Issue #76 records the diagnostic limitation; do not invent a minimum threshold without a preregistered rationale.
- Both App RandomForest paths currently combine `class_weight="balanced_subsample"` with `compute_sample_weight("balanced")` passed as `sample_weight`. Scikit-learn multiplies these mechanisms. This is a confirmed implementation difference and the subject of Issue #72; it is not yet proven to cause the observed low balanced accuracy.

### Scanner

- Three-fold walk-forward validation with an 8-bar purge based on original source-bar positions.
- The fold estimator and final estimator use balanced `sample_weight` without also setting `class_weight`.
- Validation includes class metrics, baseline comparison, and a separate cost-stressed simulated-PnL assessment. Raw RandomForest `predict_proba` values are not calibrated probabilities.

Do not change class weighting, thresholds, labels, model versions, or gates based on synthetic results alone. The required real-data paired comparison remains blocked because the approved same-snapshot development data is unavailable under the existing retention and provenance constraints.

## 4. Shared data-source and deployment constraint

Both App and Scanner currently use Yahoo Finance via `yfinance`. The project has not confirmed written rights for automated retrieval, caching, public display, or distribution from the public Streamlit app. Issue #94 remains a provider-rights blocker, not a legal conclusion. Do not expand data collection, migrate providers, create keys, fetch data, or redeploy until the relevant provider terms and intended private/public boundary are confirmed.

## 5. Classification

- **Separate by design unless evidence says otherwise:** App vs Scanner feature schema, indicator formulas, label reference price, and validation protocol. Do not force parity solely to make metrics look comparable.
- **Confirmed issue requiring controlled evaluation:** App dual class weighting vs Scanner single sample weighting (Issue #72). No causal claim about low BA is established.
- **Implementation present; impact comparison blocked:** 1h EMA200 warm-up and latest-segment fail-closed behavior (Issue #69).
- **Documentation/diagnostic gap:** App class support completeness is presence-only; minimum support and uncertainty interpretation remain separate decisions (Issue #76).
- **External blocker:** Yahoo/yfinance usage rights for public app display and automated retrieval remain unverified (Issue #94).

## 6. Safe next work

1. Keep the model code, labels, features, thresholds, gates, and production artifacts unchanged while approved development data is unavailable.
2. Add synthetic contract tests that assert each model's own feature order, formula semantics, label anchor, horizon, and artifact-version separation. These tests must not force App/Scanner parity.
3. Keep the App dual-weighting experiment blocked until an approved same-snapshot dataset and preregistered paired protocol are legitimately available.
4. Resolve the Yahoo/public-display rights matrix or keep the data-dependent public path disabled/private; do not substitute a free tier without checking its separate terms.
5. Revisit measured model-performance comparisons only with approved development-only data and leave sealed/final data untouched.

## Historical note

The 2026-11-17 audit recorded App version 8 and Scanner version 21. Those values and the original source line numbers are historical, not current. The present contract above supersedes that earlier snapshot while preserving the original audit history in Git.

## Safety boundary

Documentation-only contract refresh. No model, feature, target, weighting, threshold, gate, data, workflow, deployment, broker, or order behavior was changed. No live market data was fetched and no model was trained.