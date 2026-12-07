| Model | Inputs | Parameters | Accuracy [seed range] | AUROC |
|---|---|---|---|---|
| GRU | radio | 26 k | 0.886 [0.885, 0.888] | 0.913 |
| 1D CNN | radio | 27 k | 0.886 [0.885, 0.886] | 0.911 |
| XGBoost | radio | – | 0.882 [0.881, 0.882] | 0.902 |
| Logistic regression | radio | 2.9 k | 0.842 [0.842, 0.842] | 0.831 |
| GRU | radio + past throughput | 26 k | 0.906 [0.905, 0.907] | 0.947 |
| 1D CNN | radio + past throughput | 27 k | 0.905 [0.905, 0.905] | 0.947 |
| XGBoost | radio + past throughput | – | 0.905 [0.905, 0.905] | 0.945 |
| Persistence | past throughput | – | 0.832 [0.832, 0.832] | 0.721 |
