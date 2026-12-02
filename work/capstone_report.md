# Capstone Report — Predicting High-Impact Page-1 Organic Search Decay Across 78.8M Daily Records

- **Author:** Murad Lodhi
- **Lane:** Lane 2 — Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/muradlodhi/flyrank
- **Deployed Paper:** https://muradlodhi.github.io/flyrank/
- **Date:** December 2026

## 0. Abstract

Which existing Page-1 web pages are most likely to experience a near-term drop in search impressions, and how should resource-constrained editorial teams prioritize them for refresh? Using Google Search Console (GSC), Google Analytics 4 (GA4), and content metadata from the 78.8M-row FlyRank warehouse release (`month=2026-03`, `month=2026-04`, and a sealed `month=2026-06` blind test), we framed Page-1 decay (`> 20%` daily impression decline while holding `0 < avg_position <= 10`) as a binary classification task evaluated primarily by Average Precision (PR-AUC). After auditing out-of-client generalization and removing a cross-system GA4-availability bias that distorted `1,985` March labels, a 10-feature regularized Logistic Regression pipeline beat both a frozen rule baseline and tree ensembles across 5-fold `GroupKFold` (`0.2133` vs. `0.1905–0.2007` AP) and blind April out-of-time testing (`0.5057` vs. `0.4442` rule baseline and `0.2122` base rate). On the once-only blind evaluation of sealed June 2026 (`50,712` items, `38` clients, `18.26%` base rate), all learned models exceeded the frozen rule (`0.3370` LR / `0.3464` RF vs. `0.3291` rule), separating high-risk Page-1 refresh tiers (`~34.5%–35.1%` observed decline) from low-risk passive monitoring (`9.94%`). These decision-support scores anchor a human-reviewed content refresh playbook with explicit non-causal limits, drift triggers, and no-go automation boundaries.

## 1. Problem framing

- **Decision improved:** Weekly and monthly editorial refresh triage (*"Which 25–50 or 200–500 existing URLs should SEO strategists inspect and refresh first rather than leaving in passive monitoring?"*).
- **Unit of analysis:** One actionable pseudonymized content item (`content_hash_id`) belonging to one `client_hash_id`, with `gsc_data_available IS TRUE`, `ga4_data_available IS TRUE` in the pre-cutoff feature window (`H1`, days 1–15), `imp_h1 >= 100`, and `sess_h1 > 0`.
- **Output & action:** Calibrated decline probability mapped to 5 operational archetypes (`priority_page1_refresh`, `refresh_and_review_ctr`, `refresh_watch`, `manual_serp_check`, `monitor`) with transparent reason codes.
- **Cost of wrong calls:** False positives waste scarce editorial hours on stable content; false negatives allow high-exposure Page-1 pages to erode before intervention.
- **Why ML over a fixed rule:** Signal audits in `w04_baseline_score.ipynb` showed raw impression volume moves in the *opposite* direction (`14.85%` decline at `100–250` imp down to `6.69%` at `5,000+` imp) and CTR inside Page 1 is flat/mixed (`21.8%–22.9%`), making multivariate calibration stronger than static cutoffs.

## 2. Data safety

- **Source:** Gated Hugging Face release `FlyRank/internship-warehouse` (`dim_clients` `104` clients, `dim_content` `519,606` items, `fact_content_daily_performance` `78,835,655` rows, and `fact_content_daily_performance_sample` `11,694,072` rows for sealed `2026-06`).
- **Deliberate exclusions:**
  - `dim_content.content_updated_date` & `last_optimized_date` (snapshot overwrites: `382,794` of `519,606` rows show updates after `2026-03-15`).
  - `fact_content_query_90d` (fixed 90-day snapshot overlapping final months).
  - Pseudonymous IDs (`client_hash_id`, `content_hash_id`) used solely for grain checks, joins, and `GroupShuffleSplit` / `GroupKFold` client splits.
- **GA4-in-H2 bug caught & fixed (`w06_validation_audit.ipynb`):** Requiring `ga4_data_available IS TRUE` across `H2` turned late-March GA4 pauses into artificial GSC drops, flipping `1,985` of `18,010` March labels. Keeping `H2` strictly pure-GSC (`gsc_data_available IS TRUE`) fixed the distortion (`mar_clean = 29,736`, `apr_clean = 46,034`, `jun_sealed = 50,712`).
- **Public safety:** Zero client names, URLs, raw queries, tokens, or CSV datasets appear in git.

## 3. Baseline

- **Frozen Week-4 Rule (`w04_baseline_score.ipynb`):** `0.50 * on_page1 * pos_proximity + 0.35 * on_page1 * (age >= 365) + 0.15 * on_page1 * (ctr < 0.5%)`.
- **Benchmarks (`Average Precision`):** `0.1708` on Week-5 grouped March (`base_rate = 0.1155`), `0.4442` on clean April out-of-time (`base_rate = 0.2122`), and `0.3291` on sealed June 2026 (`base_rate = 0.1826`).

## 4. Model / analysis

- **Methods compared:** `DummyClassifier`, `DecisionTree (max_depth=3)`, `LogisticRegression (StandardScaler)`, `RandomForest (200 trees, depth=8)`, and `HistGradientBoosting (depth=4)`.
- **10 pre-cutoff `H1` features:** `log_imp_h1`, `ctr_h1`, `avg_pos_h1`, `on_page1_h1`, `has_sub1_pos_h1`, `log_sessions_h1`, `engagement_rate_h1`, `scroll_rate_h1`, `active_days_h1`, `content_age_days_h1`.
- **Target (`H2`, days 16–end):** `high_impact_p1_decline = 1` when `imp_rate_h2 < 0.8 * imp_rate_h1` AND `0 < avg_pos_h2 <= 10`.

## 5. Evaluation

| Benchmark Split | Base Rate | Week-4 Rule AP | Logistic Regression AP | Best Tree AP | Winner / Finding |
|---|---:|---:|---:|---:|---|
| Week-5 March Random 25% (leaky) | `0.1155` | `0.2601` | `0.2776` | `0.3215` (RF) | Trees look inflated by client memorization |
| Week-5 March Grouped (7 unseen clients) | `0.1155` | `0.1708` | **`0.2291`** | `0.1977` (HGB) | LR drops least (`-4.85 pp`) and ranks #1 |
| Clean March 5-Fold `GroupKFold` (26 clients) | `0.1027` | — | **`0.2133`** | `0.2007` (HGB) | LR leads across unseen clients |
| Clean April Out-of-Time (34 clients) | `0.2122` | `0.4442` | **`0.5057`** | `0.4567` (RF) | LR leads (`0.8272` ROC-AUC; `0.5432` AP on 8 unseen clients) |
| **Sealed June 2026 Blind (`50,712` items)** | `0.1826` | `0.3291` | `0.3370` | **`0.3464`** (RF) | All learned models beat rule (`0.337–0.346` vs `0.329`; `0.2792` LR AP on 6 unseen clients) |

- **Error patterns:** Boundary misses (`avg_pos_h2` slipping just past `10`, turning strict Page-1 target to `0`), 15-day momentum reversals without slope features, and `0 < avg_pos_h1 < 1.0` SERP/Discover artifacts.

## 6. Interpretation

- Standardized `LogisticRegression` weights confirm `avg_pos_h1` (`-2.7109`) + `on_page1_h1` (`+0.2480`), `active_days_h1` (`+0.3279`), `log_sessions_h1` (`-0.2073`), and `ctr_h1` (`-0.1912`) drive risk, consistent with permutation importance and our signal audit.
- Regularized linear trade-offs generalize strongest across completely unseen clients (`March GroupKFold`, `April OOT`, and `6` unseen June clients), whereas `RandomForest` edges ahead slightly (`+0.0094` AP) on June when trained on two months (`75.8k` rows) where `32/38` clients repeat.

## 7. Recommendation

1. **Tier 1 (`priority_page1_refresh` & `refresh_and_review_ctr`):** Focus sprint capacity on Page-1 items scoring `lr_prob >= 0.25` (`34.5%–34.6%` observed June decline vs `18.3%` base rate; `55.1%–56.1%` in April).
2. **Tier 2 Human Gate (`manual_serp_check`):** Route `has_sub1_pos_h1 == 1` (`avg_pos < 1.0`) items to manual SERP/Discover verification before editing.
3. **Tier 2 Editorial (`refresh_watch`) & Tier 3 (`monitor`):** Leave low-risk items (`66.5%` of June inventory, `9.94%` decline rate) in passive monitoring.
4. **No-Go List & Drift Triggers:** Never auto-edit, auto-delete, or promise causal traffic lift; recalibrate probabilities when base-rate or calibration gap shifts `> 8 pp` (`10.27% → 21.22% → 18.26%`).

## 8. Reproducibility

- Random seed: `SEED = 42` across all splits and classifiers.
- Environment: Python `3.12.14`, `pandas 3.1.1`, `numpy 2.5.5`, `scikit-learn 1.9.1`, `duckdb 2.0.1` (see `requirements.txt`).
- Committed receipts: `work/outputs/baseline_metrics.json`, `work/outputs/model_metrics.json`, `work/outputs/validation_audit_metrics.json`, `work/outputs/playbook_metrics.json`, `work/outputs/sealed_june_metrics.json`.
- Blind evaluation code: `work/notebooks/capstone.ipynb` (Section 2 & Section 4).

## 9. Acknowledgments & data credit

Built on the **FlyRank ML Internship dataset** — [https://flyrank.ai](https://flyrank.ai).
