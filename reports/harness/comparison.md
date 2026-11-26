# Test harness: model comparison

Generated 2026-11-26T23:56:04+00:00. Latest run per model / target / horizon. Threshold (max F1) and risk-level cuts are chosen on validation (2024) and applied unchanged to test (2025). PR-AUC lift = PR-AUC / base rate (1.0 = no skill).

## Target `any`, horizon 1 h  (test base rate 0.3826)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_rate | **0.6161** | 1.61 | 0.7331 | 0.1995 | 0.503 | 0.819 | 0.623 | 0.6146 ± 0.0067 | 0.721 | 1.88 | 0.188 | 0.05 |
| district_rate | **0.4707** | 1.23 | 0.6049 | 0.2287 | 0.404 | 0.911 | 0.559 | 0.4789 ± 0.0038 | 0.538 | 1.41 | 0.128 | 0.04 |
| prior | **0.3826** | 1.00 | 0.5000 | 0.2362 | 0.383 | 1.000 | 0.553 | 0.3869 ± 0.0024 | – | – | 0.000 | 0.00 |

## Target `any`, horizon 3 h  (test base rate 0.6958)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_rate | **0.8918** | 1.28 | 0.7932 | 0.1631 | 0.767 | 0.932 | 0.842 | 0.8933 ± 0.0033 | 0.964 | 1.39 | 0.138 | 0.05 |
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
| historical_rate | **0.1512** | 1.75 | 0.6670 | 0.0768 | 0.149 | 0.447 | 0.223 | 0.1437 ± 0.0115 | 0.182 | 2.10 | 0.209 | 0.05 |
| district_rate | **0.1133** | 1.31 | 0.5856 | 0.0785 | 0.108 | 0.566 | 0.181 | 0.1086 ± 0.0064 | 0.142 | 1.65 | 0.150 | 0.01 |
| prior | **0.0865** | 1.00 | 0.5000 | 0.0791 | 0.087 | 1.000 | 0.159 | 0.0829 ± 0.0045 | – | – | 0.000 | 0.00 |

## Target `injury`, horizon 3 h  (test base rate 0.2296)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_rate | **0.3734** | 1.63 | 0.6797 | 0.1646 | 0.314 | 0.727 | 0.438 | 0.3590 ± 0.0210 | 0.449 | 1.96 | 0.196 | 0.07 |
| district_rate | **0.2915** | 1.27 | 0.5921 | 0.1738 | 0.247 | 0.881 | 0.386 | 0.2803 ± 0.0141 | 0.357 | 1.55 | 0.141 | 0.02 |
| prior | **0.2296** | 1.00 | 0.5000 | 0.1772 | 0.230 | 1.000 | 0.373 | 0.2217 ± 0.0101 | – | – | 0.000 | 0.00 |

## Target `injury`, horizon 24 h  (test base rate 0.8525)

| model | test PR-AUC | lift | ROC-AUC | Brier | P | R | F1 | folds PR-AUC | Critical rate | Critical lift | crashes in Critical | fit s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| historical_rate | **0.9189** | 1.08 | 0.6739 | 0.1200 | 0.852 | 1.000 | 0.920 | 0.9133 ± 0.0105 | 0.962 | 1.13 | 0.113 | 0.06 |
| district_rate | **0.9172** | 1.08 | 0.6740 | 0.1199 | 0.852 | 1.000 | 0.920 | 0.9092 ± 0.0104 | 0.974 | 1.14 | 0.104 | 0.02 |
| prior | **0.8525** | 1.00 | 0.5000 | 0.1265 | 0.852 | 1.000 | 0.920 | 0.8432 ± 0.0126 | – | – | 0.000 | 0.00 |

## Figures

![pr_curves_any_h1](figures/pr_curves_any_h1.png)
![risk_levels_any_h1](figures/risk_levels_any_h1.png)
![district_pr_auc_any_h1](figures/district_pr_auc_any_h1.png)
![pr_curves_any_h3](figures/pr_curves_any_h3.png)
![risk_levels_any_h3](figures/risk_levels_any_h3.png)
![district_pr_auc_any_h3](figures/district_pr_auc_any_h3.png)
![pr_curves_any_h24](figures/pr_curves_any_h24.png)
![risk_levels_any_h24](figures/risk_levels_any_h24.png)
![district_pr_auc_any_h24](figures/district_pr_auc_any_h24.png)
![pr_curves_injury_h1](figures/pr_curves_injury_h1.png)
![risk_levels_injury_h1](figures/risk_levels_injury_h1.png)
![district_pr_auc_injury_h1](figures/district_pr_auc_injury_h1.png)
![pr_curves_injury_h3](figures/pr_curves_injury_h3.png)
![risk_levels_injury_h3](figures/risk_levels_injury_h3.png)
![district_pr_auc_injury_h3](figures/district_pr_auc_injury_h3.png)
![pr_curves_injury_h24](figures/pr_curves_injury_h24.png)
![risk_levels_injury_h24](figures/risk_levels_injury_h24.png)
![district_pr_auc_injury_h24](figures/district_pr_auc_injury_h24.png)
