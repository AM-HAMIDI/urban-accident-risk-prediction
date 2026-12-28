# Test harness: model comparison

Generated 2026-12-26T02:25:12+00:00. Latest run per model / target / horizon. Threshold (max F1) and risk-level cuts are chosen on validation (2024) and applied unchanged to test (2025). PR-AUC lift = PR-AUC / base rate (1.0 = no skill).

## Target `any`, horizon 1 h  (test base rate 0.3826)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stgcn | **0.6322** | 1.65 | 0.7432 | 0.1961 | 0.514 | 0.810 | 0.629 | 0.6266 ± 0.0089 | 0.744 | 1.94 | 0.195 | 900.14 |
| xgboost | **0.6308** | 1.65 | 0.7420 | 0.1964 | 0.510 | 0.818 | 0.628 | 0.6255 ± 0.0088 | 0.746 | 1.95 | 0.191 | 43.67 |
| tgcn | **0.6302** | 1.65 | 0.7417 | 0.1965 | 0.520 | 0.794 | 0.628 | 0.6243 ± 0.0080 | 0.750 | 1.96 | 0.185 | 242.02 |
| lstm | **0.6285** | 1.64 | 0.7409 | 0.1968 | 0.511 | 0.814 | 0.628 | 0.6227 ± 0.0088 | 0.744 | 1.94 | 0.191 | 990.09 |
| historical_rate | **0.6161** | 1.61 | 0.7331 | 0.1995 | 0.503 | 0.819 | 0.623 | 0.6146 ± 0.0067 | 0.721 | 1.88 | 0.188 | 0.08 |
| logistic_regression | **0.6155** | 1.61 | 0.7303 | 0.2001 | 0.504 | 0.808 | 0.621 | 0.6124 ± 0.0077 | 0.734 | 1.92 | 0.175 | 18.09 |
| district_rate | **0.4707** | 1.23 | 0.6049 | 0.2287 | 0.404 | 0.911 | 0.559 | 0.4789 ± 0.0038 | 0.538 | 1.41 | 0.128 | 0.03 |
| prior | **0.3826** | 1.00 | 0.5000 | 0.2362 | 0.383 | 1.000 | 0.553 | 0.3869 ± 0.0024 | – | – | 0.000 | 0.00 |

## Target `any`, horizon 3 h  (test base rate 0.6958)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stgcn | **0.8989** | 1.29 | 0.8018 | 0.1606 | 0.769 | 0.931 | 0.842 | 0.8977 ± 0.0037 | 0.976 | 1.40 | 0.137 | 617.36 |
| xgboost | **0.8988** | 1.29 | 0.8014 | 0.1606 | 0.770 | 0.929 | 0.842 | 0.8980 ± 0.0038 | 0.977 | 1.40 | 0.135 | 48.10 |
| tgcn | **0.8987** | 1.29 | 0.8012 | 0.1606 | 0.771 | 0.929 | 0.842 | 0.8979 ± 0.0043 | 0.977 | 1.40 | 0.136 | 263.06 |
| lstm | **0.8981** | 1.29 | 0.7999 | 0.1612 | 0.758 | 0.945 | 0.841 | 0.8972 ± 0.0039 | 0.979 | 1.41 | 0.130 | 437.00 |
| historical_rate | **0.8918** | 1.28 | 0.7932 | 0.1631 | 0.767 | 0.932 | 0.842 | 0.8933 ± 0.0033 | 0.964 | 1.39 | 0.138 | 0.10 |
| logistic_regression | **0.8876** | 1.28 | 0.7819 | 0.1675 | 0.754 | 0.939 | 0.836 | 0.8885 ± 0.0032 | 0.971 | 1.39 | 0.128 | 16.87 |
| district_rate | **0.7730** | 1.11 | 0.6150 | 0.2044 | 0.696 | 1.000 | 0.821 | 0.7834 ± 0.0012 | 0.839 | 1.21 | 0.110 | 0.02 |
| prior | **0.6958** | 1.00 | 0.5000 | 0.2117 | 0.696 | 1.000 | 0.821 | 0.7045 ± 0.0006 | – | – | 0.000 | 0.00 |

## Target `any`, horizon 24 h  (test base rate 0.9998)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_rate | **1.0000** | 1.00 | 0.8696 | 0.0002 | 1.000 | 1.000 | 1.000 | 0.9999 ± 0.0000 | – | – | 0.000 | 0.05 |
| district_rate | **1.0000** | 1.00 | 0.8529 | 0.0002 | 1.000 | 1.000 | 1.000 | 0.9999 ± 0.0000 | – | – | 0.000 | 0.02 |
| prior | **0.9998** | 1.00 | 0.5000 | 0.0002 | 1.000 | 1.000 | 1.000 | 0.9997 ± 0.0001 | – | – | 0.000 | 0.00 |

## Target `injury`, horizon 1 h  (test base rate 0.0865)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stgcn | **0.1632** | 1.89 | 0.6834 | 0.0764 | 0.167 | 0.401 | 0.236 | 0.1542 ± 0.0112 | 0.200 | 2.31 | 0.218 | 573.75 |
| tgcn | **0.1627** | 1.88 | 0.6820 | 0.0764 | 0.162 | 0.431 | 0.236 | 0.1536 ± 0.0117 | 0.199 | 2.31 | 0.196 | 154.50 |
| xgboost | **0.1623** | 1.88 | 0.6828 | 0.0764 | 0.162 | 0.434 | 0.236 | 0.1550 ± 0.0117 | 0.200 | 2.31 | 0.208 | 21.53 |
| lstm | **0.1604** | 1.85 | 0.6804 | 0.0764 | 0.166 | 0.386 | 0.232 | 0.1538 ± 0.0119 | 0.200 | 2.31 | 0.201 | 447.43 |
| logistic_regression | **0.1556** | 1.80 | 0.6725 | 0.0767 | 0.152 | 0.452 | 0.227 | 0.1494 ± 0.0117 | 0.194 | 2.24 | 0.193 | 16.44 |
| historical_rate | **0.1512** | 1.75 | 0.6670 | 0.0768 | 0.149 | 0.447 | 0.223 | 0.1437 ± 0.0115 | 0.182 | 2.10 | 0.209 | 0.07 |
| district_rate | **0.1133** | 1.31 | 0.5856 | 0.0785 | 0.108 | 0.566 | 0.181 | 0.1086 ± 0.0064 | 0.142 | 1.65 | 0.150 | 0.03 |
| prior | **0.0865** | 1.00 | 0.5000 | 0.0791 | 0.087 | 1.000 | 0.159 | 0.0829 ± 0.0045 | – | – | 0.000 | 0.00 |

## Target `injury`, horizon 3 h  (test base rate 0.2296)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| xgboost | **0.3889** | 1.69 | 0.6910 | 0.1628 | 0.335 | 0.666 | 0.446 | 0.3729 ± 0.0216 | 0.477 | 2.08 | 0.185 | 29.61 |
| tgcn | **0.3887** | 1.69 | 0.6905 | 0.1632 | 0.337 | 0.660 | 0.446 | 0.3710 ± 0.0220 | 0.478 | 2.08 | 0.170 | 144.87 |
| stgcn | **0.3881** | 1.69 | 0.6904 | 0.1631 | 0.328 | 0.696 | 0.446 | 0.3703 ± 0.0224 | 0.473 | 2.06 | 0.185 | 456.76 |
| lstm | **0.3866** | 1.68 | 0.6899 | 0.1631 | 0.329 | 0.688 | 0.445 | 0.3712 ± 0.0210 | 0.472 | 2.06 | 0.180 | 343.26 |
| logistic_regression | **0.3740** | 1.63 | 0.6775 | 0.1648 | 0.331 | 0.638 | 0.436 | 0.3609 ± 0.0216 | 0.461 | 2.01 | 0.169 | 16.62 |
| historical_rate | **0.3734** | 1.63 | 0.6797 | 0.1646 | 0.314 | 0.727 | 0.438 | 0.3590 ± 0.0210 | 0.449 | 1.96 | 0.196 | 0.06 |
| district_rate | **0.2915** | 1.27 | 0.5921 | 0.1738 | 0.247 | 0.881 | 0.386 | 0.2803 ± 0.0141 | 0.357 | 1.55 | 0.141 | 0.02 |
| prior | **0.2296** | 1.00 | 0.5000 | 0.1772 | 0.230 | 1.000 | 0.373 | 0.2217 ± 0.0101 | – | – | 0.000 | 0.00 |

## Target `injury`, horizon 24 h  (test base rate 0.8525)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_rate | **0.9189** | 1.08 | 0.6739 | 0.1200 | 0.852 | 1.000 | 0.920 | 0.9133 ± 0.0105 | 0.962 | 1.13 | 0.113 | 0.06 |
| district_rate | **0.9172** | 1.08 | 0.6740 | 0.1199 | 0.852 | 1.000 | 0.920 | 0.9092 ± 0.0104 | 0.974 | 1.14 | 0.104 | 0.02 |
| prior | **0.8525** | 1.00 | 0.5000 | 0.1265 | 0.852 | 1.000 | 0.920 | 0.8432 ± 0.0126 | – | – | 0.000 | 0.00 |

## Is the difference real?

Test PR-AUC minus that of `xgboost`, with a 95 % interval from a paired bootstrap over whole weeks (200 draws). If the interval contains 0, one test year cannot tell the two models apart.

| target | horizon | model | difference | 95 % interval |
|---|---:|---|---:|---:|
| any | 1 h | stgcn | +0.0014 | +0.0002 … +0.0032 |
| any | 1 h | tgcn | -0.0006 | -0.0018 … +0.0005 |
| any | 1 h | lstm | -0.0023 | -0.0031 … -0.0014 |
| any | 1 h | historical_rate | -0.0147 | -0.0189 … -0.0111 |
| any | 1 h | logistic_regression | -0.0153 | -0.0170 … -0.0139 |
| any | 1 h | district_rate | -0.1602 | -0.1640 … -0.1561 |
| any | 1 h | prior | -0.2482 | -0.2532 … -0.2434 |
| any | 3 h | stgcn | +0.0001 | -0.0004 … +0.0007 |
| any | 3 h | tgcn | -0.0001 | -0.0006 … +0.0004 |
| any | 3 h | lstm | -0.0007 | -0.0012 … -0.0002 |
| any | 3 h | historical_rate | -0.0069 | -0.0094 … -0.0047 |
| any | 3 h | logistic_regression | -0.0111 | -0.0122 … -0.0101 |
| any | 3 h | district_rate | -0.1258 | -0.1293 … -0.1226 |
| any | 3 h | prior | -0.2029 | -0.2075 … -0.1996 |
| injury | 1 h | stgcn | +0.0009 | -0.0003 … +0.0020 |
| injury | 1 h | tgcn | +0.0004 | -0.0011 … +0.0020 |
| injury | 1 h | lstm | -0.0019 | -0.0030 … -0.0010 |
| injury | 1 h | logistic_regression | -0.0067 | -0.0083 … -0.0053 |
| injury | 1 h | historical_rate | -0.0111 | -0.0137 … -0.0082 |
| injury | 1 h | district_rate | -0.0490 | -0.0518 … -0.0457 |
| injury | 1 h | prior | -0.0758 | -0.0800 … -0.0713 |
| injury | 3 h | tgcn | -0.0002 | -0.0021 … +0.0015 |
| injury | 3 h | stgcn | -0.0009 | -0.0027 … +0.0008 |
| injury | 3 h | lstm | -0.0023 | -0.0040 … -0.0006 |
| injury | 3 h | logistic_regression | -0.0149 | -0.0175 … -0.0120 |
| injury | 3 h | historical_rate | -0.0156 | -0.0203 … -0.0107 |
| injury | 3 h | district_rate | -0.0974 | -0.1025 … -0.0918 |
| injury | 3 h | prior | -0.1593 | -0.1665 … -0.1518 |

## Most important features

Mean absolute SHAP value (log-odds) on validation rows, top 10.

* **any, 1 h** (xgboost): `hour` 0.291, `hour_cos` 0.156, `crash_7d_mean` 0.128, `hour_sin` 0.079, `speed_typical` 0.075, `dow` 0.072, `taxi_pickups_lag1` 0.072, `road_km_residential` 0.060, `neighbour_crash_24h` 0.054, `road_major_road_share` 0.054
* **any, 3 h** (xgboost): `hour` 0.341, `hour_cos` 0.336, `crash_7d_mean` 0.196, `speed_typical` 0.111, `dow` 0.093, `taxi_pickups_lag1` 0.090, `neighbour_crash_24h` 0.083, `road_km_residential` 0.077, `road_major_road_share` 0.071, `w_temperature_2m` 0.066
* **injury, 1 h** (xgboost): `hour` 0.209, `hour_sin` 0.097, `crash_7d_mean` 0.087, `hour_cos` 0.077, `w_temperature_2m` 0.063, `dow` 0.055, `injury_7d_mean` 0.054, `road_km_tertiary` 0.043, `is_rush_hour` 0.040, `crash_lag1` 0.039
* **injury, 3 h** (xgboost): `hour` 0.191, `hour_cos` 0.151, `crash_7d_mean` 0.109, `w_temperature_2m` 0.077, `hour_sin` 0.064, `dow` 0.060, `injury_7d_mean` 0.049, `road_major_road_share` 0.048, `speed_typical` 0.048, `road_km_tertiary` 0.042

## Figures

![pr_curves_any_h1](figures/pr_curves_any_h1.png)
![risk_levels_any_h1](figures/risk_levels_any_h1.png)
![district_pr_auc_any_h1](figures/district_pr_auc_any_h1.png)
![reliability_any_h1](figures/reliability_any_h1.png)
![pr_curves_any_h3](figures/pr_curves_any_h3.png)
![risk_levels_any_h3](figures/risk_levels_any_h3.png)
![district_pr_auc_any_h3](figures/district_pr_auc_any_h3.png)
![reliability_any_h3](figures/reliability_any_h3.png)
![pr_curves_any_h24](figures/pr_curves_any_h24.png)
![risk_levels_any_h24](figures/risk_levels_any_h24.png)
![district_pr_auc_any_h24](figures/district_pr_auc_any_h24.png)
![pr_curves_injury_h1](figures/pr_curves_injury_h1.png)
![risk_levels_injury_h1](figures/risk_levels_injury_h1.png)
![district_pr_auc_injury_h1](figures/district_pr_auc_injury_h1.png)
![reliability_injury_h1](figures/reliability_injury_h1.png)
![pr_curves_injury_h3](figures/pr_curves_injury_h3.png)
![risk_levels_injury_h3](figures/risk_levels_injury_h3.png)
![district_pr_auc_injury_h3](figures/district_pr_auc_injury_h3.png)
![reliability_injury_h3](figures/reliability_injury_h3.png)
![pr_curves_injury_h24](figures/pr_curves_injury_h24.png)
![risk_levels_injury_h24](figures/risk_levels_injury_h24.png)
![district_pr_auc_injury_h24](figures/district_pr_auc_injury_h24.png)
