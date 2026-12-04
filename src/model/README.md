# Models

This folder trains and tests the models that predict, from the last 40 seconds of radio measurements (RSRP, RSRQ, SINR, RSSI), the probability that each of the 9 application-resolution labels in `data/labelled/` is 1: whether the link will support video streaming, video calling or remote piloting at 720p, 1080p or 4K for the next 20 seconds. There are two networks, a 1D CNN and a GRU, and three baselines. Everything reads `data/labelled/`, which `src/label/label_engine.py` writes; nothing here changes it.

```bash
# from the project root, once
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# train, test and plot the two networks (a few minutes each; uses CUDA or Apple MPS if there is one)
.venv/bin/python src/model/train.py -m gru -o runs/gru --track-test
.venv/bin/python src/model/train.py -m cnn -o runs/cnn --track-test
.venv/bin/python src/model/test.py runs/gru runs/cnn
.venv/bin/python src/model/plot_history.py runs/gru runs/cnn -o runs/loss_curves.png

# tests on small synthetic drives (about a minute)
.venv/bin/python -m pytest tests
```

Trained models, logs and plots go to `runs/`, which git ignores. Run any script with `--help` for all its options.

## Files

| File | What it does |
|---|---|
| `schema.py` | feature and label column names, datasets, test split settings |
| `dataset.py` | labelled CSVs -> train/validation/test drives -> input windows; run it to describe the datasets |
| `models.py` | `CNN1D`, `GRUNet` and the logistic regression baseline `LogReg` |
| `baselines.py` | XGBoost and the persistence baseline |
| `engine.py` | loss, training epoch, prediction, checkpoints |
| `metrics.py` | AUROC, Brier score, precision, calibration error, reliability diagrams |
| `train.py` | trains one model (`-m cnn`, `gru`, `logreg`, `xgb` or `persist`) |
| `test.py` | tests one or more trained models and prints them side by side |
| `plot_history.py` | train, validation and test loss per epoch |
| `experiments.py` | the experiments of the report, with several seeds each |
| `plot_results.py` | the report's figures, from the experiment tables |
| `bootstrap.py` | 95% interval for the difference between two models, resampling test drives |

## How the data is used

- **Datasets.** Training and testing default to **Salzburg and Berlin**. They are the only datasets that pushed the link to capacity, so their labels describe the link; in the other three, low throughput often means light traffic (see "Caveats" in `data/labelled/README.md`). Training on all five makes the Salzburg + Berlin results worse. Use `--datasets` to change this.
- **Unreliable labels.** Call and pilot labels of Irish and Vienna are read as unknown (`UNRELIABLE_LABELS` in `schema.py`), because the labelling README shows they are 0 for reasons unrelated to the radio link.
- **Test drives.** `data/labelled/` has no train/test split, so `dataset.py` takes a fixed 20% of each dataset's seconds as test drives (`TEST_FRACTION`, `TEST_SPLIT_SEED`). Drives that were logged at the same time (Berlin's cars, Vienna's phones) are kept together. Every run, and every relabelling of the same drives, gets the same test drives.
- **Validation drives** are 15% of the remaining drives, held out the same way. They choose the saved epoch and lower the learning rate. Test drives are never used to choose anything.
- **Windows.** Each drive is put on a 1 Hz grid. The window ending at second *t* is paired with the labels of row *t*. Missing values are 0 after scaling, with one extra input channel per feature saying whether it was measured. A second is used only if it has 60 s of history (`--warmup`), so models with different windows see the same seconds.
- **Unknown labels** (empty cells) are left out of the loss and of every metric.

## Models

| `-m` | Model |
|---|---|
| `gru` | 2-layer GRU, 96 units; classifies its last hidden state |
| `cnn` | 4 blocks of Conv1d (32-64-128-128 filters, kernel 5) -> BatchNorm -> ReLU -> MaxPool; average, max and last step pooled |
| `logreg` | logistic regression on the flattened window |
| `xgb` | one XGBoost classifier per label, on the flattened window |
| `persist` | "the next 20 s will be like the last 20 s": the label computed on the window's own last 20 s, turned into a probability on the training drives. It uses past throughput. |

The defaults of `train.py` are the settings that a random search over 16 settings per network chose by validation loss (`experiments.py tune`; the ones that differ per model are in `TUNED` in `train.py`). The main options:

| Option | Default | Meaning |
|---|---|---|
| `-i`/`--input` | `data/labelled/` | labelled data folder |
| `-o`/`--output` | `runs/<model>_<date>/` | run folder |
| `--datasets` | `salzburg berlin` | datasets to train on |
| `--features` | `radio` | `radio`, or `radio+dl` to add past downlink throughput |
| `--window` | 40 | seconds the model sees |
| `--input-noise` | 0.3 GRU, 0.15 CNN | std of Gaussian noise added to the scaled inputs while training |
| `--lr` | 1e-3 GRU, 3e-4 CNN | learning rate (AdamW; halved when validation stalls) |
| `--dropout` | 0.5 GRU, 0.3 CNN | |
| `--batch-size` | 512 | |
| `--epochs`, `--patience` | 40, 8 | training stops after `patience` epochs without a better validation loss |
| `--nested` | off | force P(720p) ≥ P(1080p) ≥ P(4K), as in the labels |
| `--init` | | start from the weights of another run (fine-tuning) |
| `--track-test` | off | also record the test loss of every epoch, for `plot_history.py` |
| `--seed` | 1000 | weights, batch order, augmentation |

A run folder holds `best.pt` (the weights with the lowest validation loss and everything needed to rebuild the model), `config.json`, `history.csv` (one row per epoch), `summary.json` and TensorBoard logs (`.venv/bin/tensorboard --logdir runs`). `test.py` adds `test_metrics.csv` (per label, for all test drives and per dataset), `test_predictions.npz` and `test_reliability.png`.

## Experiments

```bash
.venv/bin/python src/model/experiments.py compare     # networks against the baselines, with and without past throughput
.venv/bin/python src/model/experiments.py inputs      # input ablation: each radio indicator left out, throughput alone
.venv/bin/python src/model/experiments.py datasets    # which datasets to train on; pre-training on all five
.venv/bin/python src/model/experiments.py generalize  # train on each dataset, all five, all but one; test on every dataset
.venv/bin/python src/model/experiments.py windows     # how many seconds of history the models see
.venv/bin/python src/model/experiments.py procedure   # batch size, window stride, nested outputs
.venv/bin/python src/model/experiments.py lookahead   # labels covering 5, 10 or 20 s (relabels into runs/labels/)
.venv/bin/python src/model/experiments.py tune        # the random search the defaults came from
```

Each setting runs with seeds 1 and 2 (`--seeds`) and is tested on the Salzburg + Berlin test drives (`generalize`: on every dataset's test drives). Runs are kept in `runs/experiments/runs/` and reused, so an interrupted experiment resumes with the same command. Each experiment writes `runs/experiments/<experiment>.csv` and prints the mean over seeds. Add `--dry-run` to list the runs first. Then:

```bash
.venv/bin/python src/model/plot_results.py            # figures in results/figures/ (kept in git)
.venv/bin/python src/model/plot_history.py runs/experiments/runs/gru_s1 runs/experiments/runs/cnn_s1 \
    -o results/figures/loss_curves.png
.venv/bin/python src/model/bootstrap.py runs/experiments/runs/gru_s1 runs/experiments/runs/gru_s2 \
    --vs runs/experiments/runs/xgb_s1 runs/experiments/runs/xgb_s2   # is the GRU really better than XGBoost?
```

## Metrics

Each model outputs a probability for each of the 9 labels. They are scored on the test drives, label by label, and averaged over the labels:

| Metric | Question it answers | Range |
|---|---|---|
| **AUROC** | Can the model tell apart the times when the application will work from the times when it won't? Take one test second whose label is 1 (e.g. 4K streams without stalling for the next 20 s) and one whose label is 0 (it stalls), both picked at random. AUROC is the chance that the model gives the first a higher probability than the second. It does not depend on any threshold. | 0.5 = no better than guessing, 1 = always ranks them correctly |
| **Brier score** | How close are the probabilities to what happened? The mean of (probability − outcome)², where the outcome is 1 or 0. | 0 = perfect, lower is better |
| **Brier skill** | The Brier score compared with a model that ignores the inputs and always outputs the same probability: the share of test seconds whose label is 1. For example, if 4K streaming works in 70% of test seconds, that model always says 0.7. Brier skill = 1 − (model's Brier score ÷ that model's Brier score), pooled over the 9 labels, i.e. the fraction of the constant guess's error that the model removes. | 0 = no better than the constant guess, 1 = perfect, below 0 = worse |
| **Precision** | When the model says "supported" (probability ≥ 0.5), how often is it right? | 0 to 1 |
| **Calibration error** | When the model says 70%, is it right about 70% of the time? `test_reliability.png` shows this per label. | 0 = perfectly calibrated |

AUROC and the Brier score are the two to look at: AUROC says whether the model can tell the seconds labelled 1 from those labelled 0, the Brier score whether its probabilities can be trusted. Both are independent of a threshold, so models are ranked by them. Precision depends on the 0.5 threshold and on how common the label is; it is reported per label in "When the model says supported, is it right?".

## Results

Trained on Salzburg + Berlin, tested on their test drives, 20 s look-ahead; mean of seeds 1 and 2 (they differ by less than 0.01 AUROC). From `experiments.py compare`.

| Model | Inputs | AUROC | Brier skill | AUROC Salzburg | AUROC Berlin |
|---|---|---|---|---|---|
| Persistence | past throughput | 0.721 | 0.18 | 0.619 | 0.732 |
| Logistic regression | radio | 0.831 | 0.25 | 0.778 | 0.812 |
| XGBoost | radio | 0.902 | 0.42 | 0.856 | 0.839 |
| 1D CNN | radio | 0.913 | 0.44 | 0.881 | 0.815 |
| **GRU** | radio | **0.917** | **0.44** | **0.896** | **0.840** |
| XGBoost | radio + past DL throughput | 0.945 | 0.54 | 0.938 | 0.906 |
| 1D CNN | radio + past DL throughput | 0.946 | 0.54 | 0.935 | 0.887 |
| **GRU** | radio + past DL throughput | **0.947** | **0.54** | 0.935 | 0.900 |

- **From radio measurements alone, the GRU reaches AUROC 0.917 and Brier skill 0.44.** Logistic regression, which is linear in the inputs, is 0.07–0.09 AUROC below XGBoost and the networks, so the relation between the radio window and the label is non-linear.
- **The differences are not luck in the choice of test drives.** `bootstrap.py` (1,000 resamples of the test drives) gives these 95% intervals for the difference in AUROC: GRU − XGBoost +0.014 [+0.010, +0.023]; CNN − XGBoost +0.010 [+0.007, +0.017]; GRU − CNN +0.004 [+0.002, +0.008]. With past throughput, GRU − XGBoost is +0.002 [−0.001, +0.004], so no difference. The networks' lead comes from Salzburg (+0.040 [+0.020, +0.049]); Berlin's test drives form only 4 independent groups, too few to tell (+0.001 [−0.014, +0.014]).
- **A fixed rule on recent throughput predicts poorly.** "The next 20 s will be like the last 20 s" reaches only 0.721, but a network given the same throughput history does as well as one given radio (see "Which inputs matter").
- **Adding past throughput helps every model (+0.03 AUROC) but removes the networks' lead.** With it, XGBoost is as good as the GRU.
- **Berlin is harder than Salzburg.** GRU AUROC is 0.840 against 0.896, and Brier skill is 0.15 against 0.45 for every model (GRU, CNN, XGBoost). Berlin has 50 training drives against Salzburg's 403, and the two cities differ in environment (urban against highway); these experiments do not separate the two causes.
- **Learning curves.** The GRU's validation and test loss fall together and flatten after about 13 epochs. The CNN starts to overfit after about 6 epochs; early stopping keeps that epoch.

![AUROC and Brier skill of every model](../../results/figures/models.png)

![Loss per epoch of the GRU and the CNN](../../results/figures/loss_curves.png)

### By application and resolution

From the `compare` runs (`results/figures/applications.csv` has the numbers). Test AUROC on Salzburg + Berlin, radio inputs:

| Label | Share that are 1 | GRU | 1D CNN | XGBoost | Persistence | GRU Brier skill |
|---|---|---|---|---|---|---|
| `stream_720p` | 98% | **0.946** | 0.940 | 0.927 | 0.625 | 0.19 |
| `stream_1080p` | 94% | **0.946** | 0.945 | 0.937 | 0.696 | 0.39 |
| `stream_4k` | 72% | **0.919** | 0.912 | 0.898 | 0.743 | 0.53 |
| `call_720p` | 73% | **0.909** | 0.905 | 0.880 | 0.721 | 0.49 |
| `call_1080p` | 38% | **0.885** | 0.881 | 0.876 | 0.665 | 0.42 |
| `call_4k` | 6% | **0.909** | 0.901 | 0.881 | 0.767 | 0.09 |
| `pilot_720p` | 58% | **0.895** | 0.892 | 0.888 | 0.709 | 0.48 |
| `pilot_1080p` | 36% | **0.904** | **0.904** | 0.902 | 0.717 | 0.47 |
| `pilot_4k` | 8% | **0.939** | 0.936 | 0.934 | 0.847 | 0.37 |

![AUROC per application and resolution](../../results/figures/applications.png)

- **The GRU is best or tied on all nine labels**, so its lead does not come from one application.
- **The most useful predictions are for the labels that go either way**: 4K streaming, 720p calls and piloting up to 1080p (Brier skill 0.42–0.53). Where the answer is almost always yes (720p streaming, 98%) or almost always no (4K calls, 6%), the model ranks well but its probabilities add little over the base rate.
- **For the most demanding label, the throughput rule beats the radio model on Brier skill.** For 4K piloting (20 Mbps uplink, i.e. 100 Mbps downlink under the 20% rule, for 20 s straight), persistence has a Brier skill of 0.49 against the GRU's 0.37, although its AUROC is lower (0.847 against 0.939). So radio ranks these seconds better, but the recent throughput gives better-calibrated probabilities for this rare (8%) label. The datasets hold no cell-load information, so why throughput carries this extra information cannot be tested here.

### When the model says "supported", is it right?

A label counts as predicted "supported" when its probability is at least 0.5. **Precision** is the share of those predictions where the application then really worked for 20 s; **recall** is the share of the seconds where it worked that the model predicted as supported. Same `compare` runs, precision / recall:

| Label | Share that are 1 | GRU | 1D CNN | XGBoost | Logistic regression | Persistence | GRU + past DL throughput |
|---|---|---|---|---|---|---|---|
| `stream_720p` | 0.98 | 0.98 / 0.99 | 0.98 / 1.00 | 0.98 / 1.00 | 0.98 / 1.00 | 0.98 / 1.00 | 0.99 / 0.99 |
| `stream_1080p` | 0.94 | 0.96 / 0.98 | 0.96 / 0.99 | 0.96 / 0.99 | 0.94 / 1.00 | 0.94 / 1.00 | 0.97 / 0.98 |
| `stream_4k` | 0.72 | 0.90 / 0.92 | 0.89 / 0.93 | 0.87 / 0.94 | 0.85 / 0.90 | 0.83 / 0.87 | 0.91 / 0.95 |
| `call_720p` | 0.73 | 0.89 / 0.92 | 0.89 / 0.92 | 0.86 / 0.94 | 0.84 / 0.91 | 0.83 / 0.86 | 0.90 / 0.94 |
| `call_1080p` | 0.38 | 0.77 / 0.67 | 0.77 / 0.65 | 0.78 / 0.63 | 0.67 / 0.49 | 0.59 / 0.57 | 0.81 / 0.74 |
| `call_4k` | 0.06 | never ≥ 0.5 | never ≥ 0.5 | 0.70 / 0.02 | 0.48 / 0.00 | never ≥ 0.5 | never ≥ 0.5 |
| `pilot_720p` | 0.58 | 0.83 / 0.87 | 0.82 / 0.86 | 0.81 / 0.86 | 0.73 / 0.80 | 0.73 / 0.77 | 0.85 / 0.91 |
| `pilot_1080p` | 0.36 | 0.77 / 0.73 | 0.79 / 0.70 | 0.80 / 0.69 | 0.68 / 0.54 | 0.64 / 0.62 | 0.84 / 0.77 |
| `pilot_4k` | 0.08 | 0.71 / 0.39 | 0.71 / 0.39 | 0.77 / 0.29 | 0.50 / 0.21 | 0.73 / 0.72 | 0.73 / 0.36 |
| **mean of 8 (no `call_4k`)** | 0.60 | **0.85 / 0.81** | 0.85 / 0.81 | 0.85 / 0.79 | 0.77 / 0.73 | 0.78 / 0.80 | **0.88 / 0.83** |

- **When the networks predict "supported", they are right 85% of the time** (88% with past throughput). Predicting "supported" for every second would be right 60% of the time on average.
- **Precision has to be read against the share of 1s.** For 720p streaming every model, including "always yes", reaches 0.98. The gain over the share of 1s is large only for the labels that go either way, e.g. 1080p calls (0.77 against 0.38).
- **At one threshold, precision does not separate the GRU, the CNN and XGBoost** (all 0.85). The GRU's lead shows in recall (0.81 against 0.79), and XGBoost has slightly higher precision and lower recall on the rare labels. Precision and recall trade off through the threshold, which is why the models are ranked by AUROC (all thresholds) and Brier skill (the probabilities themselves).
- **0.5 is the wrong threshold for rare labels.** The networks never give `call_4k` (6% are 1) a probability of 0.5, and for `pilot_4k` (8%) the GRU's recall is 0.39 against persistence's 0.72, although the GRU's AUROC is higher (0.939 against 0.847). A deployment would pick a threshold per application: higher for remote piloting, where a wrong "supported" is the costly error (at 1080p, 23% of the GRU's "supported" are wrong; 16% with past throughput), lower where a missed opportunity costs more.

### Which inputs matter

`experiments.py inputs`. Test AUROC on Salzburg + Berlin:

| Inputs | GRU | CNN |
|---|---|---|
| RSRP, RSRQ, SINR, RSSI (default) | 0.917 | 0.913 |
| without RSSI | 0.911 | 0.911 |
| without SINR | 0.908 | 0.906 |
| without RSRP | 0.906 | 0.898 |
| without RSRQ | 0.904 | 0.897 |
| past downlink throughput only | 0.916 | 0.919 |
| radio + past downlink throughput | **0.947** | **0.946** |

![Input ablation](../../results/figures/inputs.png)

- **Leaving out one radio indicator costs 0.001–0.016 AUROC, and the cost follows how much the indicator duplicates the others.** Rank correlations between the indicators (Salzburg / Berlin): RSSI–RSRP 0.89 / 0.96, SINR–RSRP 0.72 / 0.72, RSRQ–RSRP 0.61 / 0.39. RSSI is nearly a copy of RSRP and costs least to remove (−0.006 GRU); RSRQ is the least correlated with the rest and costs most (−0.013 GRU, −0.016 CNN). RSSI is also missing in 46% of Salzburg's seconds and hidden in 30% of training windows (`--rssi-mask`).
- **Radio alone and past throughput alone reach the same AUROC (0.917 and 0.916, GRU); together they reach 0.947.** If the two inputs carried the same information, combining them would not help, so each carries information the other lacks. What that information is (for example, cell load in the throughput) is not measured in these datasets.

### Which data to train on

Always tested on the Salzburg + Berlin test drives (`experiments.py datasets`). Test AUROC:

| Trained on | GRU, Salzburg | GRU, Berlin | CNN, Salzburg | CNN, Berlin |
|---|---|---|---|---|
| Salzburg only | **0.908** | 0.754 | 0.873 | 0.715 |
| Berlin only | 0.735 | **0.852** | 0.719 | **0.827** |
| Salzburg + Berlin (default) | 0.896 | 0.840 | **0.881** | 0.815 |
| All five datasets | 0.868 | 0.843 | 0.847 | 0.836 |
| All five, then fine-tuned on Salzburg + Berlin | 0.894 | 0.841 | 0.875 | 0.819 |

- **Models do not transfer between the two cities**: a model trained on one loses 0.10–0.15 AUROC on the other. Most of the loss is in the call and pilot labels; for streaming, a Salzburg model still reaches 0.87 on Berlin (see below).
- **Training on both cities** costs about 0.01 against a model of each city's own, and gives one model that works on both.
- **Adding the other three datasets lowers Salzburg's AUROC** (0.896 → 0.868 for the GRU). "Across all five datasets" below measures why: in those datasets, throughput barely follows the radio signal.
- **Pre-training on all five and fine-tuning gives no measurable gain** (GRU 0.916 against 0.917 trained on Salzburg + Berlin alone; CNN 0.912 against 0.913).

### Across all five datasets

`experiments.py generalize` trains on each dataset alone, on all five, and on all but one, and tests on every dataset. Datasets are compared on the streaming labels, the only ones every dataset has. The figure below shows the full matrix; the diagonal (trained and tested on the same dataset) and `dataset.py`'s description of the datasets explain it:

| Dataset | GRU streaming AUROC, trained on itself | SINR–throughput correlation | 5G share | Median DL |
|---|---|---|---|---|
| Salzburg | 0.93 | 0.78 | 0% | 34 Mbps |
| Berlin | 0.90 | 0.61 | 0% | 39 Mbps |
| Irish | 0.61 | 0.03 | 66% | 0.6 Mbps |
| Vienna | 0.53 | 0.21 | 12% | 3.6 Mbps |
| NordicDat | 0.48 | 0.19 | 51% | 36 Mbps |

![Train on one dataset or a mix, test on each](../../results/figures/generalize.png)

![Learnability against SINR-throughput correlation](../../results/figures/learnability.png)

- **Irish, Vienna and NordicDat cannot be learned even on their own data** (streaming AUROC 0.48–0.61, against 0.90–0.93), and their in-dataset AUROC follows how closely throughput follows SINR (rank correlation 0.03–0.21, against 0.61–0.78; second figure below). The labels are computed from throughput, so where throughput does not follow the radio signal, no radio-based model can predict them. `dataset.py` measures two contributing causes:
  - *Throughput that is not capacity.* The data documentation (`data/unlabelled/README.md`) lists only Salzburg, Berlin's full-rate tests and the Irish download drives as saturating the link. Restricted to 4G seconds, where 5G plays no role, the correlation is still only 0.03 (Irish), 0.24 (Vienna) and 0.36 (NordicDat).
  - *5G.* The signal columns are always the LTE anchor's, while 5G throughput includes the NR link. On 5G seconds the correlation falls further: NordicDat 0.36 → 0.03 (4G → 5G), Vienna 0.24 → 0.16, Irish download drives 0.29 → 0.12.

  Neither cause fully explains Irish: its download drives, documented as saturating, still correlate only 0.16 (0.29 on 4G seconds).
- **What these datasets teach can be wrong, not just weak.** A Salzburg model scores 0.36–0.41 on NordicDat's streaming labels, below guessing (0.5): in NordicDat, the relation between radio and label runs partly opposite to Salzburg's. The cause is not identified.
- **Mixing them in damages transfer between the good datasets.** Trained on Salzburg alone, the GRU reaches 0.87 on Berlin's streaming labels; trained on Salzburg + Irish + NordicDat + Vienna, only 0.61.
- **They do benefit from the others.** Vienna's own model is near guessing (0.53), but a model trained on all five reaches 0.85 on Vienna, and 0.64 when Vienna's data is left out. So both the other datasets and Vienna's own data contribute. Vienna's 9 training drives were logged in parallel, so they contain few independent examples, which is consistent with its own model failing.
- **Each capacity dataset is needed for itself.** Against training on all five, leaving out Salzburg drops Salzburg from 0.91 to 0.64, and leaving out Berlin drops Berlin from 0.89 to 0.61.

### Why some datasets suit the task and others do not

Each point gives the measurement, then what it implies. Correlations are Spearman rank correlations between SINR and downlink throughput in the same second, over all drives of a dataset; AUROCs are the GRU's on streaming labels, trained and tested on the same dataset (different drives).

**1. A dataset is learnable only if throughput follows the radio signal.**

| | Salzburg | Berlin | Irish | Vienna | NordicDat |
|---|---|---|---|---|---|
| SINR–throughput correlation | 0.78 | 0.61 | 0.03 | 0.21 | 0.19 |
| In-dataset AUROC | 0.93 | 0.90 | 0.61 | 0.53 | 0.48 |

The two datasets with a high correlation are the two the model learns; the three with a low one score near guessing (0.5). The model predicts throughput from radio readings, so where throughput does not depend on them, there is nothing to learn.

**2. In Vienna, the upload phases cause the weak correlation.** Over all seconds it is 0.21; over the download-phase seconds only (download throughput ≥ upload, 58% of rows) it is 0.38. Same drives and phones, only the upload seconds removed. When the test is not downloading at full rate, low throughput says nothing about the link, so those labels describe the test schedule. Filtering does not rescue Vienna, though: a 20 s label needs 20 s of download phase, which only 3 of its 17 drives have, and their labels are 91–99% 1s (`runs/labels/vienna_download/`).

**3. In Irish and Vienna, most seconds carry almost no traffic.**

| Downlink throughput (Mbps) | Salzburg | Berlin | NordicDat | Irish | Vienna |
|---|---|---|---|---|---|
| Median | 34 | 39 | 36 | 0.6 | 3.7 |
| Mean | 41 | 50 | 60 | 13.5 | 45.5 |

In Salzburg and Berlin the median is close to the mean; in Irish and Vienna most seconds are near 0 with occasional bursts. There, a label of 0 usually means nothing was being downloaded, not that the link was bad.

**4. The relation is weaker on 5G.**

| Correlation | 4G seconds | 5G seconds |
|---|---|---|
| NordicDat | 0.36 | 0.03 |
| Vienna, download phases | 0.45 | 0.25 |
| Irish, download drives | 0.29 | 0.12 |

5G is weaker in all three datasets that have it; Salzburg and Berlin are 4G only. The results here therefore hold for 4G; whether radio readings predict 5G throughput is not answered by these data.

**5. In NordicDat, each drive has its own throughput level.** The spread of drive averages divided by the average spread within a drive is 1.80 in NordicDat and 0.34 in Salzburg. A NordicDat test drive often looks unlike any training drive, so even a good model generalises poorly to it.

**6. Adding the weak datasets to training hurts.**

| Trained on | Tested on | AUROC |
|---|---|---|
| Salzburg | Berlin | 0.87 |
| all except Berlin | Berlin | 0.61 |
| Salzburg + Berlin | Salzburg | 0.896 |
| all five | Salzburg | 0.868 |

They do not just add noise; they teach a different relation between signal and throughput. Datasets should be checked before they are combined.

**7. What does not explain the differences.** Label balance: the label variance p(1−p) is 0.12–0.18 in every dataset. Input variety: the spread of RSRP is 10.6–14.1 dB in every dataset. What differs is how the data were measured (full-rate tests or not, 4G or 5G), not how much or how varied it is.

**Conclusion.** Use datasets whose throughput was measured with full-rate tests and follows the radio signal: here Salzburg and Berlin. Checks 1, 3 and 5 take seconds on the raw data, before any training.

### How much history is needed

`experiments.py windows`: windows of 5 to 60 s, all tested on the same seconds (`--warmup 60`). Test AUROC (Brier skill):

| Window | GRU | CNN | GRU, Salzburg | GRU, Berlin |
|---|---|---|---|---|
| 5 s | 0.862 (0.30) | 0.867 (0.32) | 0.798 | 0.836 |
| 10 s | 0.882 (0.35) | 0.885 (0.37) | 0.823 | 0.850 |
| 20 s | 0.904 (0.41) | 0.904 (0.41) | 0.871 | 0.839 |
| 30 s | 0.914 (0.44) | 0.909 (0.43) | 0.882 | 0.834 |
| 40 s (default) | 0.917 (0.44) | **0.913** (0.44) | 0.896 | 0.840 |
| 60 s | **0.920** (0.45) | 0.910 (0.43) | 0.906 | 0.850 |

![AUROC against window length](../../results/figures/windows.png)

- **Longer history helps up to about 30–40 s, then levels off:** from 5 to 40 s, GRU AUROC rises by 0.055. Information about the next 20 s is therefore spread over the last half-minute of measurements, not contained in the latest few seconds.
- **The gain is all in Salzburg** (0.80 → 0.91); in Berlin, 5 s already gives 0.84 and more history adds nothing. This matches how fast the signal changes in each dataset: the correlation of SINR with itself 10 s later is 0.70 in Berlin but 0.47 in Salzburg (`dataset.py`). In Berlin the current signal already says much about the coming seconds; in Salzburg it changes faster, and a longer window gives the models more to go on. Which pattern in the longer window the models use is not identified.
- **Which architecture is better depends on the window length.** `bootstrap.py`, GRU − CNN, 95% intervals over the test drives:

  | Window | GRU − CNN AUROC | Better |
  |---|---|---|
  | 5 s | −0.005 [−0.009, −0.002] | CNN (also lower Brier score) |
  | 10 s | −0.003 [−0.013, +0.003] | neither |
  | 40 s | +0.004 [+0.002, +0.008] | GRU |
  | 60 s | +0.011 [+0.004, +0.022] | GRU (also lower Brier score) |

  The GRU's lead grows with the window, and the CNN stops improving after 40 s. The CNN does see the whole window (after its four conv + pool blocks each output covers about 68 s), but it halves the time resolution in every block and then averages over time, while the GRU updates one state second by second. That this loss of time order is why the CNN falls behind on long windows is a hypothesis these runs do not test. Either way the largest architecture gap (0.011) is smaller than what past throughput adds (+0.03), and with past throughput the two are equal (0.947 against 0.946).
- **The default stays at 40 s**, which the hyperparameter search chose on validation data; 60 s gains 0.003 for the GRU. Windows longer than 60 s would need a longer `--warmup`, which drops the first minute of every drive from the data.

### How the networks are trained

`experiments.py procedure`. Test AUROC on Salzburg + Berlin:

| Setting | GRU | CNN |
|---|---|---|
| Default (batch 512, every window, independent outputs) | 0.917 | 0.913 |
| Batch 128 / 2048 | 0.917 / 0.915 | 0.912 / 0.914 |
| Every 2nd / every 5th window | 0.918 / 0.918 | 0.910 / 0.910 |
| Nested outputs (`--nested`) | 0.915 | 0.915 |

None of these changes the result by more than 0.003, about the difference between two seeds, so the defaults stay. Batch size does not matter. Neighbouring windows overlap by 39 of 40 seconds, yet dropping half or four fifths of them does not change the result, so the overlap is not what limits the test loss. Every 2nd window (`--stride 2`) reached the GRU's result in about half the training time (3 min instead of 5–7), so it suits quick experiments. Nested outputs help the CNN and not the GRU.

### How far ahead the labels look

`experiments.py lookahead` relabels the drives with `label_engine.py --after-s 5` and `--after-s 10` (into `runs/labels/`, the same test drives) and trains on each. Test AUROC (Brier skill):

| Look-ahead | GRU | CNN | Persistence |
|---|---|---|---|
| 5 s | **0.934** (0.48) | 0.931 (0.47) | 0.812 (0.43) |
| 10 s | **0.927** (0.47) | 0.925 (0.47) | 0.763 (0.27) |
| 20 s (default) | **0.917** (0.44) | 0.913 (0.44) | 0.721 (0.18) |

![AUROC and Brier skill against look-ahead](../../results/figures/lookahead.png)

- **Shorter look-aheads give higher scores** (GRU AUROC 0.934 at 5 s, 0.917 at 20 s). Part of this comes from the labels themselves: a shorter stretch is more often good (e.g. 72% → 89% of `stream_4k` labels). The Brier skill, which is measured against each label set's own base rate, rises less (0.44 → 0.48).
- **The gap between the GRU and persistence grows with the look-ahead:** Brier skill 0.48 against 0.43 at 5 s, 0.44 against 0.18 at 20 s. The recent throughput predicts the next 5 s almost as well as the radio model, but not the next 20 s.

## Design choices

- **Plain cross-entropy without class weights.** Weighting the classes would distort the probabilities that the Brier score evaluates.
- **Input noise** is what keeps the networks from memorising the training drives. Neighbouring windows overlap by 39 of 40 seconds, so the training set holds far fewer independent examples than windows; without noise, validation loss starts rising after a few epochs.
- **RSSI masking:** 30% of training windows have RSSI hidden (`--rssi-mask`), because some datasets don't log it.
- **`radio+dl`, not both throughputs**: where `ul_tput` was not measured, the labelled files fill it with 0.2 × `dl_tput`, which is the labelling rule itself.
