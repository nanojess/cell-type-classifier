
# 001_baseline — baseline

| | |
|---|---|
| **Run ID** | `001_baseline` |
| **Started** | 2026-06-18T14:11:28.423969Z |
| **Finished** | 2026-06-18T14:11:28.617176Z |
| **Duration** | 0.19s |
| **Model family** | `classification` |
| **Git** | `5e806028825c` on `fix/exp1-report` |
| **Seed** | 42 |
| **Config** | `experiments/001_baseline.yaml` |

Logistic-regression baseline: TCGA-BRCA tumor vs. normal.

## Metrics

| Key | Value |
|---|---|
| `accuracy` | 0.913043 |
| `log_loss` | 0.341773 |
| `n_classes` | 2 |
| `n_test` | 46 |
| `n_train` | 180 |
| `roc_auc` | 0.971645 |


## Figures


### Confusion Matrix

![confusion_matrix.png](figures/confusion_matrix.png)



## Configuration

- **Label:** `tumor_normal`
- **Features:** `ENSG00000110484.7`, `ENSG00000124935.4`, `ENSG00000134184.13`, `ENSG00000134240.12`, `ENSG00000153002.12`, `ENSG00000159763.4`, `ENSG00000160182.3`, `ENSG00000162896.6`, `ENSG00000166509.12`, `ENSG00000170099.6`, `ENSG00000171199.11`, `ENSG00000172551.11`, `ENSG00000174697.5`, `ENSG00000181092.10`, `ENSG00000184811.4`, `ENSG00000187288.12`, `ENSG00000196616.14`, `ENSG00000198650.11`, `ENSG00000213759.10`, `ENSG00000244468.1`
- **Model:** `logistic_regression`
- **Hyperparameters:**
- `C`: `1.0`
- `max_iter`: `1000`
- **Split:** `test_size=0.2`
## Environment

- **Python:** `3.14.2`
- **Platform:** `darwin-arm64`
- **Toolkit:** `cellclf` v`0.1.0`
- **uv.lock SHA-256:** `1b92d2b7cbc0…`
