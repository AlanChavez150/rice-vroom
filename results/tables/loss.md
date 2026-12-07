| Model | Cost k of a false "supported" | Remedy | Threshold | False-positive rate | Missed | Precision | Accuracy |
|---|---|---|---|---|---|---|---|
| GRU | 1 | plain, threshold 0.5 | 0.50 | 0.292 | 0.276 | 0.853 | 0.886 |
| GRU | 2 | raised threshold | 0.67 | 0.189 | 0.387 | 0.916 | 0.870 |
| GRU | 2 | weighted loss | 0.50 | 0.198 | 0.379 | 0.899 | 0.872 |
| GRU | 5 | raised threshold | 0.83 | 0.102 | 0.483 | 0.937 | 0.832 |
| GRU | 5 | weighted loss | 0.50 | 0.093 | 0.499 | 0.941 | 0.827 |
| GRU | 10 | raised threshold | 0.91 | 0.063 | 0.556 | 0.955 | 0.795 |
| GRU | 10 | weighted loss | 0.50 | 0.055 | 0.577 | 0.957 | 0.784 |
| 1D CNN | 1 | plain, threshold 0.5 | 0.50 | 0.288 | 0.283 | 0.859 | 0.886 |
| 1D CNN | 2 | raised threshold | 0.67 | 0.201 | 0.381 | 0.899 | 0.872 |
| 1D CNN | 2 | weighted loss | 0.50 | 0.200 | 0.387 | 0.905 | 0.870 |
| 1D CNN | 5 | raised threshold | 0.83 | 0.107 | 0.486 | 0.939 | 0.833 |
| 1D CNN | 5 | weighted loss | 0.50 | 0.107 | 0.492 | 0.938 | 0.830 |
| 1D CNN | 10 | raised threshold | 0.91 | 0.063 | 0.566 | 0.958 | 0.792 |
| 1D CNN | 10 | weighted loss | 0.50 | 0.059 | 0.569 | 0.958 | 0.789 |
