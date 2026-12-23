# PDS food distribution intelligence: team starter

## Run
    pip install -r requirements.txt
    python make_sample_data.py
    python prepare_data.py data/sample_raw.csv --sample
    python make_mock_outputs.py
With real data: put it at data/raw.csv, then `python prepare_data.py data/raw.csv --state Karnataka`.
Do not run the mock script after real model outputs exist: it overwrites them.

## Targets
- Forecast: `distributed` quantity (consumption, not true demand), per district, commodity, month, one month ahead
- Risk: class for month t = risk_label(available_stock, distributed) in contract.py
- Clusters: one row per district, built from train + validation months only

## Contract
| Owner | Script | Input | Output | Saved model |
|---|---|---|---|---|
| Member 1 | forecast.py | data/processed.csv | outputs/forecast.csv | models/forecast.joblib |
| Member 2 | risk.py | data/processed.csv | outputs/risk.csv | models/risk.joblib |
| Member 3 | cluster.py | data/processed.csv | outputs/clusters.csv | models/cluster.joblib |
| Member 4 | app.py | the three output files + processed.csv | dashboard | none |

Columns are listed in contract.py. Call `validate()` before saving. Member 4 reads outputs and never retrains.
Each owner adds 5 lines below: how to run, input columns, output, metric, limitation.

## Rules
- Split with `split_by_time`; never randomly.
- Features for month t may use only month t-1 and earlier, plus `allocated` and `available_stock` for t
  (assumed known at the start of the month).
- Member 2 must not use `distributed` of month t as a feature: it defines the label.
- Member 2 builds its own lag features and does not depend on Member 1's model.

## Six hours
| Hour | Everyone delivers |
|---|---|
| 1 | Data downloaded and inspected; contract agreed |
| 2 | Cleaning, EDA, features; M4 dashboard on mock files |
| 3 | Baselines: M1 last month, M2 majority class and logistic regression, M3 k-means k=3 |
| 4 | Compare models on validation; final test once; save artifacts |
| 5 | Replace mock files; end-to-end test |
| 6 | Fix, freeze, rehearse; each member presents their part |

## Assumptions and limitations
- Stock is SIMULATED; shortage results demonstrate the method and are not real shortages.
- Thresholds (High < 1.0, Medium 1.0-1.2, Low > 1.2) are assumed.
- Distribution is capped by entitlement and supply. COVID-era schemes may distort 2020-22.
