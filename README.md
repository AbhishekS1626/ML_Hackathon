# AnnaSuraksha: food shortage prediction and smart distribution

Forecasts how much ration grain each Karnataka district will give out next month, flags shortage risk,
groups similar districts, and shows who to help first.

## Run
    pip install -r requirements.txt      (needs Python 3.12 or newer)
    python prepare_data.py data/raw.csv --state Karnataka
    python member1_eda.py
    python member1_preprocess.py
    python forecast.py
    python risk.py
    python risk_draws.py
    python cluster.py
    python -m streamlit run app.py

Run them in this order. Tests: `python -m unittest tests.test_project`. `data/raw.csv` is "Monthly Food Distribution Data" from India Data Portal
(source: Annavitran, Government of India; Open Data Commons Attribution License).

## Contract
| Owner | Script | Output | Saved model |
|---|---|---|---|
| Shared | prepare_data.py | data/processed.csv, data/next_month_stock.csv | none |
| Member 1 | member1_eda.py, member1_preprocess.py, forecast.py | outputs/forecast.csv | models/forecast.joblib |
| Member 2 | risk.py | outputs/risk.csv | models/risk.joblib |
| Member 2 | risk_draws.py | outputs/risk_draws.csv, outputs/risk_draws_metrics.csv, outputs/risk_plot.html | none |
| Member 3 | cluster.py | outputs/clusters.csv, outputs/cluster_profile.csv | models/cluster.joblib |
| Member 3 | cluster_compare.py | outputs/cluster_comparison.csv (a check, the dashboard does not use it) | none |
| Member 4 | app.py, priority.py, transfers.py | dashboard | none, it never trains |

Columns are listed in `contract.py`. Every file is checked with `validate()`. Quantities are in tonnes.

## Members
**Member 1: demand forecast.** Predicts the change from last month, then multiplies by last month.
Model: Huber regression on the change in allocation, learned from the latest 12 months.

| Test (Dec 2022 to May 2023) | Same as last month | Allocation rule | Our model |
|---|---|---|---|
| Average error (MAE) | 69 t | 42 t | 44 t |
| Median error | 26 t | 30 t | 28 t |
| Error, % of demand | 1.17% | 0.63% | 0.69% |
| MAE without the biggest jump (Ballari, March 2023) | 39 t | 42 t | 42 t |
| MAE with allocation held flat, as in the June 2023 forecast | 69 t | same as last month | 69 t |

What this means: the model does not beat the allocation rule, which uses no machine learning. Demand is so steady that
"same as last month" is hard to beat too. The model beats that only when an allocation changes and we know it before the
month. One row creates the whole gain in MAE.
For June 2023 the new allocation is not known, so the forecast is almost the same as May 2023.

**Member 2: shortage risk.** Classifies High, Medium or Low from facts known at the start of the month.
Model: Random Forest. With the saved stock draw, test macro F1 is 0.98, against 0.96 for a simple stock / last demand rule.
That gap is mostly luck. `risk_draws.py` repeats the stock simulation with 200 seeds (mean ± standard deviation):

| Test score, 200 stock draws | Random Forest | Stock / last demand rule |
|---|---|---|
| Macro F1 | 0.972 ± 0.013 | 0.972 ± 0.012 |
| Accuracy | 0.972 ± 0.013 | 0.971 ± 0.012 |
| Precision for High | 0.961 ± 0.035 | 0.969 ± 0.027 |
| Recall for High | 0.989 ± 0.018 | 0.982 ± 0.019 |

The model scores higher in 106 draws, the same in 16 and lower in 78, so it adds almost nothing over the rule.
Limit: stock is SIMULATED, so this shows the method, not real shortages.

**Member 3: district groups.** K-Means on demand and share of allocation given out (real records only).
3 groups, silhouette 0.48. Match with groups made from 24 months: 0.78.
Limit: no delivery data, so the share given out stands in for it.

**Member 4: dashboard.** Priority rule: risk level first, then the "Least food given out" group, then the most extra
food needed to reach 1.2 times the forecast. It also applies the risk rule to Member 1's forecast and marks districts
where that disagrees with the risk model.
The transfer planner suggests moves from districts with spare grain to districts that are short, most urgent first.
Limit: it uses simulated stock, and leaves out distance, transport cost and storage.

## Data cleaning
- A district can have several rows in one month (shops with and without e-PoS, or city zones). Food given out is added.
  Allocation is taken from the e-PoS rows only, because the other row repeats it.
- Rice, wheat, fortified rice and coarse grain are added into `total_grain`, because some districts swap one for another.
- 2017 is left out: its numbers are on a different scale.
- 86 district-months are removed because their records are broken. Most fall in Nov-Dec 2018, Aug-Oct 2019 and May 2020,
  when most e-PoS records are missing.
- 78 of the 1,822 district-months left show more food given out than allocated (69 of them in 2020, 27 in April 2020 alone).
  The typical excess is 4%, the largest 33%. They are kept as they are. Their cause is not confirmed.
- 4 rows with no district name are dropped (Feb 2018 and Mar to May 2023; 31,730 of 12.8 million tonnes given out).
  Why the name is missing is not confirmed.

## Assumptions and limits
- **Stock is simulated.** No public stock data for these districts was found.
- The June 2023 risk counts (4 High, 22 Medium, 4 Low) come from one random draw. The average of 200 draws is about
  7, 13 and 10, and High ranges from 2 to 15 (`risk_draws.py`). The dashboard shows how often each district is High.
  We checked for a bug and found none: all 30 levels match stock / last month's demand. But 22 or more Medium is rare,
  about 1 in 2,000 draws. The seed was fixed before we saw the counts, and we did not change it to get a nicer picture.
- Risk limits (below 1.0 High, 1.0 to 1.2 Medium, above 1.2 Low) were chosen by the team.
- Demand means food given out. If a shop ran out, the real need was higher.
- The allocation of a month is assumed to be known before the month starts. For June 2023 it is assumed equal to May 2023.
- Splits are by time: validation June to Nov 2022, test Dec 2022 to May 2023. The test scores of Member 1 were seen once
  before the final model was made, so that test is not fully fresh.
- Data ends in May 2023, so "next month" means June 2023.

## Responsible use
- The tool suggests where to look first. A person must check before food is moved.
- A low share given out does not prove that people went hungry.
- Only district totals are used. There is no personal data.