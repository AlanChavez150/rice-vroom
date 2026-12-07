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
| `baselines.py` | XGBoost and the naive baseline (class `Persistence`) |
| `engine.py` | loss, training epoch, prediction, checkpoints |
| `metrics.py` | AUROC, Brier score, accuracy, precision, calibration error, reliability diagrams |
| `train.py` | trains one model (`-m cnn`, `gru`, `logreg`, `xgb` or `persist`) |
| `test.py` | tests one or more trained models and prints them side by side |
| `plot_history.py` | train, validation and test loss per epoch |
| `experiments.py` | the experiments of the report, with several seeds each |
| `plot_results.py` | the report's figures, from the experiment tables |
| `tables.py` | the result tables in `results/tables/`: models, CNN against GRU of the same size, hyperparameters |
| `loss_study.py` | cost-weighted loss against a raised threshold (`loss.md`, `loss.png`) |
| `plot_throughput.py` | downlink throughput of each dataset, per second and per drive (`throughput.png`) |
| `bootstrap.py` | 95% interval for the difference between two models, resampling test drives |
| `plot_networks.py` | diagrams of the two networks (`arch_gru`, `arch_cnn`, `arch_both`, as .png and .pdf): detailed in `results/figures/`, and for the poster in `results/figures/poster_column/` (large text, each network on two rows, about 9 in wide) |
| `poster.py` | poster versions of the figures in `results/figures/poster_column/`: one panel per figure, each one poster column wide (about 6.4 in) with large text, one value per model, and `models.png`, one accuracy bar per model; the README shows these |

## How the data is used

- **Datasets.** Training and testing default to **Salzburg and Berlin**. They are the only datasets that pushed the link to capacity, so their labels describe the link; in the other three, low throughput often means light traffic (see "Caveats" in `data/labelled/README.md`). Training on all five makes the Salzburg + Berlin results worse. Use `--datasets` to change this.
- **Unreliable labels.** Call and pilot labels of Irish and Vienna are read as unknown (`UNRELIABLE_LABELS` in `schema.py`), because the labelling README shows they are 0 for reasons unrelated to the radio link.
- **Test drives.** `data/labelled/` has no train/test split, so `dataset.py` takes a fixed 20% of each dataset's seconds as test drives (`TEST_FRACTION`, `TEST_SPLIT_SEED`). Drives that were logged at the same time (Berlin's cars, Vienna's phones) are kept together. Every run, and every relabelling of the same drives, gets the same test drives.
- **Validation drives** are 15% of the remaining drives, held out the same way. They choose the saved epoch, lower the learning rate and choose every default below. Test drives are never used to choose anything.
- **Windows.** Each drive is put on a 1 Hz grid. The window ending at second *t* is paired with the labels of row *t*. Missing values are 0 after scaling, with one extra input channel per feature saying whether it was measured. A second is used only if it has 60 s of history (`--warmup`), so models with different windows see the same seconds.
- **Unknown labels** (empty cells) are left out of the loss and of every metric.

## Models

| `-m` | Model |
|---|---|
| `gru` | 2-layer GRU, 48 units; classifies its last hidden state (26 k parameters) |
| `cnn` | 3 blocks of Conv1d (16-32-64 filters, kernel 5) -> BatchNorm -> ReLU -> MaxPool; average, max and last step pooled (27 k parameters) |
| `logreg` | logistic regression on the flattened window |
| `xgb` | one XGBoost classifier per label, on the flattened window |
| `persist` | the **naive** baseline, "the next 20 s will be like the last 20 s": the label computed on the window's own last 20 s, turned into a probability on the training drives. It uses past throughput. |

The two networks have about the same number of parameters on purpose, so that they can be compared like for like. 26 k is where accuracy stops growing with size for both (see "How big the networks need to be"); the earlier, bigger defaults (a 93 k GRU, a 160 k CNN) are no more accurate.

**The 1D CNN** (`CNN1D` in `models.py`, 27 k parameters). With the default 40 s window and radio inputs, one window enters as 8 channels × 40 time steps: the 4 standardised radio values, with gaps set to 0, and 4 flags that are 1 where the value was logged. The shape after each step, as channels × time steps:

| Step | Output | What it does |
|---|---|---|
| input | 8 × 40 | one value per channel per second |
| block 1: Conv1d(8→16, kernel 5) → BatchNorm → ReLU → MaxPool(2) | 16 × 20 | 16 filters, each sliding over 5 consecutive seconds of all 8 channels; padding keeps the length before the pooling |
| block 2: Conv1d(16→32, kernel 5) → … | 32 × 10 | |
| block 3: Conv1d(32→64, kernel 5) → … | 64 × 5 | |
| pooling over time | 192 | per filter: mean over the 5 steps, maximum over them, and the last step (64 × 3) |
| Linear(192→64) → ReLU → Dropout(0.3) | 64 | |
| Linear(64→9) → sigmoid | 9 | one probability per label |

- **Each block halves the time resolution**, so later filters see longer stretches: one output of block 1 depends on 6 s of input, of block 2 on 16 s and of block 3 on 36 s, nearly the whole window. The first block picks up short patterns (a drop in SINR over a few seconds); the last one combines them over the window.
- **BatchNorm** rescales each filter's output to mean 0 and variance 1 over the batch, then applies a learned scale and shift. It keeps the inputs of every block on the same scale while the earlier blocks change. At test time it uses running averages from training, so a prediction does not depend on the other windows in the batch. The convolutions have no bias, because BatchNorm would remove it. Without it, accuracy drops by 0.002.
- **Pooling over time** makes the head independent of the window length, so the same network works for windows of 5 to 60 s. Mean and maximum lose the order of the remaining steps; the last step keeps the most recent part of the window apart.

**The GRU** (`GRUNet`, 26 k parameters) reads the same 40 × 8 window one second at a time. Two stacked GRU layers of 48 units carry a hidden state from second to second, with dropout 0.5 between them. The second layer's state after the last second is passed to the same head as the CNN's: Linear(48→64) → ReLU → Dropout(0.5) → Linear(64→9). A GRU layer has 3 gates, each with input and hidden weights and two biases: layer 1 has 3 × 48 × (8 + 48) + 2 × 3 × 48 = 8,352 parameters, layer 2 3 × 48 × (48 + 48) + 288 = 14,112, the head 3,721; 26,185 in all.

<p><img src="../../results/figures/poster_column/arch_gru.png" alt="The GRU, with the shape after every layer" width="49%"> <img src="../../results/figures/poster_column/arch_cnn.png" alt="The 1D CNN, with the shape after every layer" width="49%"></p>

`plot_networks.py` draws this from the models themselves: the layer sizes, shapes and parameter counts are read from `GRUNet` and `CNN1D` built with the defaults. The number of sheets in each CNN feature map is only a picture; the size is printed under it. These are the poster versions; `results/figures/arch_both.png` also shows each block's layers separately, the input rows and the training noise.

The other defaults of `train.py` come from a random search over 16 settings per network, chosen by validation loss (`experiments.py tune`; the ones that differ per model are in `TUNED` in `train.py`), and were checked one at a time afterwards (see "Hyperparameters"). The main options:

| Option | Default | Meaning |
|---|---|---|
| `-i`/`--input` | `data/labelled/` | labelled data folder |
| `-o`/`--output` | `runs/<model>_<date>/` | run folder |
| `--datasets` | `salzburg berlin` | datasets to train on |
| `--features` | `radio` | `radio`, or `radio+dl` to add past downlink throughput |
| `--window` | 40 | seconds the model sees |
| `--hidden-size`, `--num-layers` | 48, 2 | GRU size |
| `--filters`, `--kernel-size` | 16 32 64, 5 | CNN filters per block and kernel length in seconds |
| `--input-noise` | 0.3 GRU, 0.15 CNN | std of Gaussian noise added to the scaled inputs while training |
| `--lr` | 1e-3 GRU, 3e-4 CNN | learning rate (AdamW; halved when validation stalls) |
| `--dropout` | 0.5 GRU, 0.3 CNN | |
| `--batch-size` | 512 | |
| `--epochs`, `--patience` | 40, 8 | training stops after `patience` epochs without a better validation loss |
| `--fp-cost` | 1 | weight of the windows labelled 0 in the loss: how many times worse a false "supported" is than a missed one |
| `--nested` | off | force P(720p) ≥ P(1080p) ≥ P(4K), as in the labels |
| `--init` | | start from the weights of another run (fine-tuning) |
| `--track-test` | off | also record the test loss of every epoch, for `plot_history.py` |
| `--seed` | 1000 | weights, batch order, augmentation |

A run folder holds `best.pt` (the weights with the lowest validation loss and everything needed to rebuild the model), `config.json`, `history.csv` (one row per epoch), `summary.json` and TensorBoard logs (`.venv/bin/tensorboard --logdir runs`). `test.py` adds `test_metrics.csv` (per label, for all test drives and per dataset), `test_predictions.npz` and `test_reliability.png`.

## Experiments

```bash
.venv/bin/python src/model/experiments.py compare     # networks against the baselines, with and without past throughput
.venv/bin/python src/model/experiments.py size_match  # GRU and CNN with the same number of parameters, 0.5 k to 94 k
.venv/bin/python src/model/experiments.py hyper       # one hyperparameter at a time (kernel, dropout, lr, BatchNorm, ...)
.venv/bin/python src/model/experiments.py inputs      # input ablation: each radio indicator left out, throughput alone
.venv/bin/python src/model/experiments.py datasets    # which datasets to train on; pre-training on all five
.venv/bin/python src/model/experiments.py generalize  # train on each dataset, all five, all but one; test on every dataset
.venv/bin/python src/model/experiments.py windows     # how many seconds of history the models see
.venv/bin/python src/model/experiments.py procedure   # batch size, window stride, nested outputs
.venv/bin/python src/model/experiments.py lookahead   # labels covering 5, 10 or 20 s (relabels into runs/labels/)
.venv/bin/python src/model/experiments.py loss        # cross-entropy that makes a false "supported" 2, 5 or 10 times worse
.venv/bin/python src/model/experiments.py tune        # the random search the defaults came from
```

Each setting runs with seeds 1 and 2 (`--seeds`) and is tested on the Salzburg + Berlin test drives (`generalize`: on every dataset's test drives). Runs are kept in `runs/experiments/runs/` and reused, so an interrupted experiment resumes with the same command. Each experiment writes `runs/experiments/<experiment>.csv` and prints the mean over seeds. Add `--dry-run` to list the runs first. Then:

```bash
.venv/bin/python src/model/plot_results.py            # figures in results/figures/ (kept in git)
.venv/bin/python src/model/tables.py                  # tables in results/tables/ (kept in git)
.venv/bin/python src/model/loss_study.py              # loss.md and loss.png
.venv/bin/python src/model/plot_throughput.py         # throughput.png
.venv/bin/python src/model/plot_networks.py           # arch_gru, arch_cnn, arch_both (.png and .pdf), also in poster_column/
.venv/bin/python src/model/poster.py                  # poster versions of the figures, in results/figures/poster_column/
.venv/bin/python src/model/bootstrap.py runs/experiments/runs/gru_s1 runs/experiments/runs/gru_s2 \
    --vs runs/experiments/runs/xgb_s1 runs/experiments/runs/xgb_s2   # is the GRU really better than XGBoost?

# learning curves with short epochs (20,000 windows each), so that the curves have enough points
.venv/bin/python src/model/train.py -m cnn --epochs 400 --windows-per-epoch 20000 --patience 80 --seed 1 \
    --track-test -o runs/short_epochs/cnn_3blocks_16
.venv/bin/python src/model/train.py -m gru --epochs 400 --windows-per-epoch 20000 --patience 80 --seed 1 \
    --track-test -o runs/short_epochs/gru_48units
.venv/bin/python src/model/plot_history.py runs/short_epochs/cnn_3blocks_16 runs/short_epochs/gru_48units \
    --titles "1D CNN, 16-32-64 filters" "GRU, 2 x 48 units" -o results/figures/loss_curves_26k.png
```

## Metrics

Each model outputs a probability for each of the 9 labels. They are scored on the test drives, label by label, and averaged over the labels:

| Metric | Question it answers | Range |
|---|---|---|
| **Accuracy** (main metric) | Of all test seconds, the share the model classifies right when each probability is cut at 0.5 ("supported" at 0.5 or more). | 0 to 1 |
| **AUROC** | Can the model tell apart the times when the application will work from the times when it won't? Take one test second whose label is 1 (e.g. 4K streams without stalling for the next 20 s) and one whose label is 0 (it stalls), both picked at random. AUROC is the chance that the model gives the first a higher probability than the second. It does not depend on any threshold. | 0.5 = no better than guessing, 1 = always ranks them correctly |
| **Brier score** | How close are the probabilities to what happened? The mean of (probability − outcome)², where the outcome is 1 or 0. | 0 = perfect, lower is better |
| **Precision / recall** | When the model says "supported", how often is it right? Of the seconds where the application worked, how many did it call "supported"? | 0 to 1 |
| **Calibration error** | When the model says 70%, is it right about 70% of the time? `test_reliability.png` shows this per label. | 0 = perfectly calibrated |

Models are compared by **accuracy**, which is the easiest to read. Two cautions go with it. First, accuracy depends on how common each label is: where 98% of the labels are 1, any model is about 98% right, so the differences between models come from the labels that go either way. Second, the datasets have different base rates, so accuracy is not compared across datasets; there (the cross-dataset sections) the comparison uses AUROC, which does not depend on the base rate. Differences are checked with `bootstrap.py`, which resamples the test drives (300–1,000 times) and gives a 95% interval; differences whose interval contains 0 are called ties.
## Conclusions

What the results below say about predicting application support from a moving phone's link:

1. **The data limits the accuracy, not the model.** Once a model is non-linear and large enough (13–26 k parameters), the GRU and the CNN tie, XGBoost is 0.005 behind, and no hyperparameter we varied gains more than 0.001. What moves accuracy is what the model is given: past throughput (+0.02), 40 s of history instead of 20 s (+0.009), and the right training data (adding unsuitable datasets costs Salzburg 0.04 AUROC).
2. **A small model is enough.** 26 k parameters match 93–160 k, and XGBoost is within 0.005 of the networks (equal once past throughput is an input). Which one to deploy can be decided by latency, memory and how easily it is retrained.
3. **The networks need plenty of data from one place to beat XGBoost.** Their lead comes from Salzburg (403 training drives); with Berlin's 50, XGBoost ranks as well or better.
4. **Learning pays off when the prediction has to hold for longer.** 5 s ahead, "the next seconds will be like the last" is already the most accurate; 20 s ahead it falls to 0.832 while the models stay at 0.886. Decisions made once for a longer stretch (a video resolution, a call quality, a piloting session) gain most.
5. **A dataset is only usable if its throughput follows the radio signal, and models do not travel.** Only full-rate 4G measurements (Salzburg, Berlin) can be learned; idle links and 5G throughput behind LTE radio readings teach a different relation and hurt when mixed in. A model trained in one city loses 0.13–0.16 accuracy in the other. A deployed system needs per-region training data, screened with simple checks (SINR–throughput correlation, throughput distribution, drive-to-drive spread) before training.
6. **The cost of an error belongs in the threshold, not in the loss.** Weighting false "supported" in the loss gives the same trade-off as raising the threshold of a plainly trained model. One model can serve every application, each with its own threshold: strict for remote piloting, loose for streaming.

In one sentence: from 40 s of 4G radio measurements, a 26 k-parameter model predicts whether an application will work for the next 20 s with 88.6% accuracy (90.6% with past throughput), 5.4 points better than assuming the last 20 s will repeat; what limits it is the information in the inputs and the quality and locality of the data.


## Results

Trained on Salzburg + Berlin, tested on their test drives, 20 s look-ahead; mean of seeds 1 and 2, with the range over the seeds in brackets. From `experiments.py compare` (`results/tables/models.md`).

| Model | Inputs | Parameters | Accuracy [seed range] | Accuracy Salzburg | Accuracy Berlin | AUROC |
|---|---|---|---|---|---|---|
| Naive | past throughput | – | 0.832 | 0.816 | **0.873** | 0.721 |
| Logistic regression | radio | 2.9 k | 0.842 | 0.848 | 0.832 | 0.831 |
| XGBoost | radio | – | 0.882 [0.881, 0.882] | 0.893 | 0.859 | 0.902 |
| 1D CNN | radio | 27 k | **0.886** [0.885, 0.886] | 0.897 | 0.862 | 0.911 |
| GRU | radio | 26 k | **0.886** [0.885, 0.888] | 0.898 | 0.863 | 0.913 |
| XGBoost | radio + past DL throughput | – | 0.905 | 0.913 | 0.890 | 0.945 |
| 1D CNN | radio + past DL throughput | 27 k | 0.905 | 0.913 | 0.890 | 0.947 |
| GRU | radio + past DL throughput | 26 k | **0.906** [0.905, 0.907] | 0.914 | 0.890 | 0.947 |

![Test accuracy of each model: naive rule (past throughput), logistic regression (radio), and XGBoost, 1D CNN and GRU with radio + past DL throughput](../../results/figures/poster_column/models.png)

The bars: the naive rule, logistic regression (radio), and the best XGBoost, 1D CNN and GRU (radio + past DL throughput), mean of the seeds.

- **From radio measurements alone, both networks are right 88.6% of the time.** Logistic regression, which is linear in the inputs, reaches 84.2%, so the relation between the radio window and the label is non-linear.
- **The two networks are tied.** `bootstrap.py`, GRU − CNN: accuracy +0.0008 [−0.0007, +0.0022], AUROC +0.0016 [−0.0004, +0.0054]. With about the same number of parameters, neither architecture is better (see "How big the networks need to be" for all sizes).
- **Both networks beat XGBoost, by a small margin.** GRU − XGBoost: accuracy +0.0047 [+0.0018, +0.0073], AUROC +0.011 [+0.007, +0.017]; CNN − XGBoost: accuracy +0.0039 [+0.0014, +0.0062]. The lead comes from Salzburg (403 training drives; GRU − XGBoost AUROC +0.032 [+0.009, +0.042]). In Berlin (50 training drives) XGBoost ranks as well or better: GRU − XGBoost AUROC −0.010 [−0.034, +0.004], CNN − XGBoost −0.023 [−0.046, −0.003]; on accuracy the networks are still level or slightly ahead (GRU +0.004 [+0.000, +0.008]).
- **A fixed rule on recent throughput predicts poorly 20 s ahead.** "The next 20 s will be like the last 20 s" is right 83.2% of the time, but a network given the same throughput history is right 88.2% (see "Which inputs matter"). In Berlin, where the link changes slowly, the rule (87.3%) beats every radio-only model (86.3%).
- **Adding past throughput helps every model (+0.02 accuracy, +0.035 AUROC) and removes the networks' lead.** With it, GRU − XGBoost is +0.0008 accuracy [−0.0006, +0.0023], a tie.
- **Berlin is harder than Salzburg** (86.3% against 89.8% for the GRU). Berlin has 50 training drives against Salzburg's 403, and the two cities differ in environment (urban against highway); these experiments do not separate the two causes.

### Learning curves

<p><img src="../../results/figures/poster_column/loss_curves_cnn.png" alt="Learning curves of the 1D CNN" width="49%"> <img src="../../results/figures/poster_column/loss_curves_gru.png" alt="Learning curves of the GRU" width="49%"></p>

Short epochs (20,000 windows each), seed 1. The loss is the cross-entropy the networks are trained on.

| | 1D CNN, 16-32-64 | GRU, 2 × 48 |
|---|---|---|
| saved (best validation) epoch | 132 | 153 |
| train loss at that epoch | 0.221 | 0.226 |
| validation / test loss | 0.265 / 0.272 | 0.261 / 0.269 |
| gap between test and train | 0.044 | 0.035 |
| rise of the validation loss after the saved epoch | 0.004 | 0.004 |

- **The networks overfit mildly, and early stopping contains it.** Train loss keeps falling after the saved epoch, while validation loss rises only by 0.004. The training windows overlap by 39 of 40 seconds, so the training set holds far fewer independent examples than windows; input noise is what keeps the gap small (without it the CNN loses 0.002 accuracy, see "Hyperparameters").
- **The validation loss is not monotonic.** It jumps from epoch to epoch by more than it improves late in training: each short epoch sees a different 20,000 windows, with dropout and input noise. Validation and test loss move together, so the saved epoch is a fair choice for the test drives too.

### How big the networks need to be

`experiments.py size_match` and `size_sweep`: GRU and CNN with about the same number of parameters (`results/tables/size_match.md`).

| Size | GRU | Accuracy | CNN filters | Accuracy | CNN − GRU |
|---|---|---|---|---|---|
| ~0.5 k | 2 × 4 units | 0.849 | 2-4-8 | 0.857 | +0.008 |
| ~1.6 k | 2 × 8 units | 0.857 | 4-8-16 | 0.865 | +0.008 |
| ~3.6 k | 2 × 16 units | 0.872 | 6-12-24 | 0.875 | +0.004 |
| ~7 k | 2 × 24 units | 0.878 | 8-16-32 | 0.881 | +0.003 |
| ~13 k | 2 × 32 units | 0.882 | 12-24-48 | 0.883 | +0.000 |
| **~26 k (default)** | **2 × 48 units** | **0.886** | **16-32-64** | **0.886** | −0.001 |
| ~94 k | 2 × 96 units | 0.887 | 36-72-144 | 0.884 | −0.003 |

![Accuracy against the number of parameters](../../results/figures/poster_column/sizes.png)

- **Accuracy grows with size up to about 13–26 k parameters, then stops.** From 0.5 k to 26 k the GRU gains 0.037; from 26 k to 93 k it gains 0.0005 [−0.0017, +0.0027], nothing. That is why the defaults are 26 k.
- **The CNN is better when the networks are small** (+0.008 [+0.006, +0.011] at 0.5 k, +0.003 [+0.000, +0.005] at 7 k), they tie from 13 k to 26 k, and only at 94 k is the GRU ahead (+0.003 [+0.001, +0.005]). The earlier finding that the GRU beats the CNN came from comparing a 93 k GRU with a 160 k CNN, both past the point where size helps.
- **Both networks pass XGBoost at about 13 k parameters.**

### Hyperparameters

`experiments.py hyper`: one setting changed at a time from the defaults, seeds 1 and 2. The full table, with the seed ranges and validation losses, is `results/tables/hyperparameters.md`; the defaults were chosen by validation loss, not by these test results.

| Network | Setting (**default**) | Accuracy for each value | Largest change |
|---|---|---|---|
| CNN | kernel 3 / **5** / 7 / 9 / 15 s | 0.885 / **0.886** / 0.886 / 0.886 / 0.885 | ±0.001 |
| CNN | dropout 0 / 0.1 / **0.3** / 0.5 | 0.885 / 0.885 / **0.886** / 0.885 | −0.001 |
| CNN | learning rate 1e-4 / **3e-4** / 1e-3 / 3e-3 | 0.884 / **0.886** / 0.887 / 0.886 | ±0.001 |
| CNN | input noise 0 / **0.15** / 0.3 | 0.884 / **0.886** / 0.886 | −0.001 |
| CNN | weight decay 1e-4 / **1e-3** / 1e-2 | 0.885 / **0.886** / 0.885 | −0.001 |
| CNN | BatchNorm **yes** / no | **0.886** / 0.883 | −0.002 |
| CNN | blocks: 1 (64) / 2 (32-64) / **3 (16-32-64)** / 4 (16-32-64-64) | 0.878 / 0.882 / **0.886** / 0.886 | −0.008 |
| GRU | dropout 0 / 0.1 / 0.3 / **0.5** | 0.887 / 0.887 / 0.887 / **0.886** | +0.001 |
| GRU | learning rate 3e-4 / **1e-3** / 3e-3 | 0.883 / **0.886** / 0.885 | −0.003 |
| GRU | layers 1 / **2** / 3 | 0.883 / **0.886** / 0.884 | −0.003 |
| GRU | input noise 0 / 0.15 / **0.3** / 0.5 | 0.885 / 0.886 / **0.886** / 0.884 | −0.002 |
| GRU | weight decay 1e-4 / **1e-3** / 1e-2 | 0.886 / **0.886** / 0.886 | 0.000 |
| GRU | output: **last step** / mean over time | **0.886** / 0.881 | −0.006 |
| both | batch 128 / **512** / 2048 (GRU; CNN) | 0.884 / **0.886** / 0.886; 0.886 / **0.886** / 0.884 | −0.002 |
| both | history 20 / **40** / 60 s (GRU; CNN) | 0.877 / **0.886** / 0.886; 0.878 / **0.886** / 0.884 | −0.009 |

- **No setting beats the defaults by more than 0.001**, which is within the difference between two seeds (up to 0.003). The networks are not limited by tuning.
- **What clearly matters:** the size of the network (up to 0.037), the length of the history (0.009), whether the GRU classifies its last state or averages over time (0.006), a GRU learning rate 3 times too low (0.003), a single GRU layer or a single CNN block (0.003–0.008), and BatchNorm in the CNN (0.002).

### By application and resolution

From the `compare` runs (`results/figures/accuracy_per_label.csv`). Test accuracy on Salzburg + Berlin, radio inputs (naive: past throughput):

| Label | Share that are 1 | GRU | 1D CNN | XGBoost | Naive |
|---|---|---|---|---|---|
| `stream_720p` | 98% | 0.978 | **0.980** | **0.980** | 0.978 |
| `stream_1080p` | 94% | **0.949** | **0.949** | **0.949** | 0.936 |
| `stream_4k` | 72% | **0.867** | 0.865 | 0.856 | 0.780 |
| `call_720p` | 73% | **0.862** | 0.860 | 0.843 | 0.769 |
| `call_1080p` | 38% | **0.800** | 0.798 | 0.797 | 0.689 |
| `call_4k` | 6% | 0.942 | 0.942 | **0.943** | 0.942 |
| `pilot_720p` | 58% | **0.816** | 0.813 | 0.805 | 0.699 |
| `pilot_1080p` | 36% | 0.823 | 0.824 | **0.830** | 0.743 |
| `pilot_4k` | 8% | 0.940 | 0.941 | 0.934 | **0.956** |

![Accuracy per application and resolution](../../results/figures/poster_column/accuracy_by_label.png)

- **Where the answer is almost always the same, accuracy cannot separate the models.** For 720p streaming (98% are 1) and 4K calls (6%), every model, the naive one included, is within 0.002 of the others: saying the common answer is already 94–98% right.
- **The models differ on the labels that go either way**: 4K streaming, 720p calls and 720p piloting, where the networks are 0.01–0.02 ahead of XGBoost and 0.09–0.12 ahead of the naive rule.
- **For 4K piloting, the naive rule is the most accurate** (0.956 against 0.940). For this rare label (8% are 1; 100 Mbps downlink for 20 s straight), the recent throughput says more than the radio readings. The datasets hold no cell-load information, so why throughput carries this extra information cannot be tested here.

### When the model says "supported", is it right?

A label counts as predicted "supported" when its probability is at least 0.5. **Precision** is the share of those predictions where the application then really worked for 20 s; **recall** is the share of the seconds where it worked that the model predicted as supported. Same `compare` runs, precision / recall:

| Label | Share that are 1 | GRU | 1D CNN | XGBoost | Logistic regression | Naive | GRU + past DL throughput |
|---|---|---|---|---|---|---|---|
| `stream_720p` | 0.98 | 0.98 / 1.00 | 0.98 / 1.00 | 0.98 / 1.00 | 0.98 / 1.00 | 0.98 / 1.00 | 0.99 / 0.99 |
| `stream_1080p` | 0.94 | 0.96 / 0.99 | 0.95 / 0.99 | 0.96 / 0.99 | 0.94 / 1.00 | 0.94 / 1.00 | 0.97 / 0.99 |
| `stream_4k` | 0.72 | 0.89 / 0.93 | 0.89 / 0.92 | 0.87 / 0.94 | 0.85 / 0.90 | 0.83 / 0.87 | 0.92 / 0.94 |
| `call_720p` | 0.73 | 0.89 / 0.92 | 0.89 / 0.92 | 0.86 / 0.94 | 0.84 / 0.91 | 0.83 / 0.86 | 0.91 / 0.93 |
| `call_1080p` | 0.38 | 0.77 / 0.66 | 0.77 / 0.66 | 0.78 / 0.63 | 0.67 / 0.49 | 0.59 / 0.57 | 0.80 / 0.76 |
| `call_4k` | 0.06 | never ≥ 0.5 | never ≥ 0.5 | 0.70 / 0.02 | 0.48 / 0.00 | never ≥ 0.5 | 0.76 / 0.12 (precision: one seed; the other never ≥ 0.5) |
| `pilot_720p` | 0.58 | 0.82 / 0.87 | 0.82 / 0.86 | 0.81 / 0.86 | 0.73 / 0.80 | 0.73 / 0.77 | 0.86 / 0.89 |
| `pilot_1080p` | 0.36 | 0.76 / 0.73 | 0.77 / 0.71 | 0.80 / 0.69 | 0.68 / 0.54 | 0.64 / 0.62 | 0.82 / 0.79 |
| `pilot_4k` | 0.08 | 0.75 / 0.42 | 0.79 / 0.38 | 0.77 / 0.29 | 0.50 / 0.21 | 0.73 / 0.72 | 0.73 / 0.42 |
| **mean of 8 (no `call_4k`)** | 0.60 | **0.85 / 0.81** | **0.86 / 0.81** | 0.85 / 0.79 | 0.77 / 0.73 | 0.78 / 0.80 | **0.87 / 0.84** |

- **When the networks predict "supported", they are right 85–86% of the time** (87% with past throughput). Predicting "supported" for every second would be right 60% of the time on average.
- **Precision has to be read against the share of 1s.** For 720p streaming every model, including "always yes", reaches 0.98. The gain over the share of 1s is large only for the labels that go either way, e.g. 1080p calls (0.77 against 0.38).
- **0.5 is the wrong threshold for rare labels.** The networks never give `call_4k` (6% are 1) a probability of 0.5, and for `pilot_4k` (8%) the GRU's recall is 0.42 against the naive rule's 0.72. For remote piloting at 1080p, 24% of the GRU's "supported" are wrong. "Making false 'supported' rarer" below compares two ways of fixing this.

### Making false "supported" rarer: weighted loss or raised threshold

A false "supported" (the model says the application will work, and it does not) is worse than a missed opportunity: a stalled video or a lost remote-piloting link against a lower resolution than possible. Plain cross-entropy weighs the two errors equally. `experiments.py loss` trains both networks with a cross-entropy in which the windows labelled 0 count k times (`--fp-cost k`, k = 2, 5, 10), and `loss_study.py` compares each with the plain model whose threshold is raised to k / (k + 1). Rates are averaged over the 9 labels (`results/tables/loss.md`); GRU, mean of 2 seeds:

| Cost k of a false "supported" | Remedy | Threshold | False "supported" (share of 0s) | Missed (share of 1s) | Precision | Accuracy |
|---|---|---|---|---|---|---|
| 1 | plain cross-entropy | 0.50 | 0.29 | 0.28 | 0.85 | **0.886** |
| 2 | raised threshold | 0.67 | 0.19 | 0.39 | 0.92 | 0.870 |
| 2 | weighted loss | 0.50 | 0.20 | 0.38 | 0.90 | 0.872 |
| 5 | raised threshold | 0.83 | 0.10 | 0.48 | 0.94 | 0.832 |
| 5 | weighted loss | 0.50 | 0.09 | 0.50 | 0.94 | 0.827 |
| 10 | raised threshold | 0.91 | 0.06 | 0.56 | 0.96 | 0.795 |
| 10 | weighted loss | 0.50 | 0.06 | 0.58 | 0.96 | 0.784 |

The CNN gives the same picture (k = 5: 0.107 false "supported" for both remedies).

<p><img src="../../results/figures/poster_column/loss_gru.png" alt="GRU: false supported against missed" width="49%"> <img src="../../results/figures/poster_column/loss_cnn.png" alt="1D CNN: false supported against missed" width="49%"></p>

- **The weighted loss gives nothing that a raised threshold does not.** Every model trained with cost k lands on the plain model's trade-off curve, next to the point the threshold k / (k + 1) gives. This is what theory predicts when the probabilities are calibrated: weighting the 0s by k turns a probability p into p / (p + k (1 − p)), which crosses 0.5 exactly where p crosses k / (k + 1). Plain cross-entropy already learns usable probabilities, so the cost of an error belongs in the threshold, not in the training.
- **The threshold is the better place for it.** It needs no retraining, one model serves every application with its own threshold (strict for remote piloting, loose for streaming), and the probabilities stay calibrated.
- **Fewer false "supported" cost missed opportunities.** Cutting them from 29% to 6% (k = 10) raises the missed share from 28% to 56% and precision from 0.85 to 0.96, and lowers accuracy from 0.886 to 0.795. Which k is right depends on the application, not on the data. Once the two errors cost differently, accuracy is no longer the measure to maximise.
- The 29% at threshold 0.5 includes labels that are almost always 1 (720p streaming: 98%), whose few 0s are the hardest to catch.

### Which inputs matter

`experiments.py inputs`. Test accuracy on Salzburg + Berlin, with AUROC (all test drives, then Salzburg / Berlin) for the GRU:

| Inputs | GRU | CNN | GRU AUROC | GRU AUROC Salzburg / Berlin |
|---|---|---|---|---|
| RSRP, RSRQ, SINR, RSSI (default) | 0.886 | 0.886 | 0.913 | 0.888 / 0.829 |
| without RSSI | 0.883 | 0.883 | 0.908 | 0.884 / 0.819 |
| without SINR | 0.879 | 0.878 | 0.901 | 0.868 / 0.827 |
| without RSRP | 0.877 | 0.878 | 0.898 | 0.853 / 0.838 |
| without RSRQ | 0.877 | 0.877 | 0.896 | 0.873 / 0.796 |
| past downlink throughput only | 0.882 | 0.885 | 0.915 | 0.899 / 0.874 |
| radio + past downlink throughput | **0.906** | **0.905** | **0.947** | **0.938 / 0.905** |
| *XGBoost, radio* | 0.882 | | 0.902 | |
| *naive (rule on past throughput)* | 0.832 | | 0.721 | |

![Input ablation](../../results/figures/poster_column/inputs.png)

- **Leaving out one radio indicator costs 0.003–0.009 accuracy, and the cost follows how much the indicator duplicates the others.** Rank correlations between the indicators (Salzburg / Berlin): RSSI–RSRP 0.89 / 0.96, SINR–RSRP 0.72 / 0.72, RSRQ–RSRP 0.61 / 0.39. RSSI is nearly a copy of RSRP and costs least to remove (−0.003); RSRP, RSRQ and SINR each cost about 0.008. RSSI is also missing in 46% of Salzburg's seconds and hidden in 30% of training windows (`--rssi-mask`).
- **Radio alone and past throughput alone reach about the same accuracy (0.886 and 0.882, GRU); together they reach 0.906.** If the two inputs carried the same information, combining them would not help, so each carries information the other lacks. What that information is (for example, cell load in the throughput) is not measured in these datasets.
- **Past throughput is not useful as a rule, only as an input.** The rule "the next 20 s will be like the last 20 s" is right 83.2% of the time; a network reading the same throughput history is right 88.2–88.5%. The information is in the history, but it takes a learned model to read it.
- **In Berlin, past throughput says more than radio** (GRU AUROC 0.874 against 0.829); in Salzburg the two are close (0.899 against 0.888). Where the link is harder to read from the radio values, recent throughput fills the gap.

### Which data to train on

Always tested on the Salzburg + Berlin test drives (`experiments.py datasets`). Test accuracy:

| Trained on | GRU, Salzburg | GRU, Berlin | CNN, Salzburg | CNN, Berlin |
|---|---|---|---|---|
| Salzburg only | **0.900** | 0.739 | **0.900** | 0.717 |
| Berlin only | 0.753 | **0.866** | 0.740 | **0.868** |
| Salzburg + Berlin (default) | 0.898 | 0.863 | 0.897 | 0.862 |
| All five datasets | 0.887 | 0.861 | 0.879 | 0.837 |
| All five, then fine-tuned on Salzburg + Berlin | 0.896 | 0.862 | 0.896 | 0.861 |

- **Models do not transfer between the two cities**: a model trained on one loses 0.13–0.16 accuracy on the other (AUROC: 0.11–0.17). Most of the loss is in the call and pilot labels; for streaming, a Salzburg model still reaches AUROC 0.85 on Berlin (see below).
- **Training on both cities** costs 0.002–0.006 against a model of each city's own, and gives one model that works on both.
- **Adding the other three datasets lowers Salzburg's results** (GRU accuracy 0.898 → 0.887, AUROC 0.888 → 0.848; CNN accuracy 0.897 → 0.879). "Across all five datasets" below measures why: in those datasets, throughput barely follows the radio signal.
- **Pre-training on all five and fine-tuning gives no gain** (GRU 0.885 against 0.886 trained on Salzburg + Berlin alone; CNN 0.885 against 0.886).

### Across all five datasets

`experiments.py generalize` trains on each dataset alone, on all five, and on all but one, and tests on every dataset. Datasets are compared on the streaming labels, the only ones every dataset has, and by AUROC, because their base rates differ. The figure below shows the full matrix; the diagonal (trained and tested on the same dataset) and `dataset.py`'s description of the datasets explain it:

| Dataset | Drives | Hours | Streaming AUROC, trained on itself (GRU / CNN) | SINR–throughput correlation | 5G share | Median DL |
|---|---|---|---|---|---|---|
| Salzburg | 501 | 74 | 0.93 / 0.93 | 0.78 | 0% | 34 Mbps |
| Berlin | 58 (17 with DL throughput) | 58 | 0.91 / 0.89 | 0.61 | 0% | 39 Mbps |
| Irish | 59 | 23 | 0.55 / 0.67 | 0.03 | 66% | 0.6 Mbps |
| Vienna | 17 | 57 | 0.53 / 0.53 | 0.21 | 12% | 3.6 Mbps |
| NordicDat | 129 | 25 | 0.46 / 0.63 | 0.19 | 51% | 36 Mbps |

<p><img src="../../results/figures/poster_column/generalize_gru.png" alt="GRU: train on one dataset or a mix, test on each" width="49%"> <img src="../../results/figures/poster_column/generalize_cnn.png" alt="1D CNN: train on one dataset or a mix, test on each" width="49%"></p>

![Learnability against SINR-throughput correlation](../../results/figures/poster_column/learnability.png)

- **Irish, Vienna and NordicDat cannot be learned even on their own data** (streaming AUROC 0.46–0.67, against 0.89–0.93), and their in-dataset AUROC follows how closely throughput follows SINR (rank correlation 0.03–0.21, against 0.61–0.78; second figure). The labels are computed from throughput, so where throughput does not follow the radio signal, no radio-based model can predict them. `dataset.py` measures two contributing causes:
  - *Throughput that is not capacity.* The data documentation (`data/unlabelled/README.md`) lists only Salzburg, Berlin's full-rate tests and the Irish download drives as saturating the link. Restricted to 4G seconds, where 5G plays no role, the correlation is still only 0.03 (Irish), 0.24 (Vienna) and 0.36 (NordicDat).
  - *5G.* The signal columns are always the LTE anchor's, while 5G throughput includes the NR link. On 5G seconds the correlation falls further: NordicDat 0.36 → 0.03 (4G → 5G), Vienna 0.24 → 0.16, Irish download drives 0.29 → 0.12.

  Neither cause fully explains Irish: its download drives, documented as saturating, still correlate only 0.16 (0.29 on 4G seconds).
- **What these datasets teach can be wrong, not just weak.** Salzburg and Berlin models score 0.37–0.45 on NordicDat's streaming labels, below guessing (0.5): in NordicDat, the relation between radio and label runs partly opposite to Salzburg's. The cause is not identified.
- **Mixing them in damages transfer between the good datasets.** Trained on Salzburg alone, the GRU reaches 0.85 on Berlin's streaming labels; trained on Salzburg + Irish + NordicDat + Vienna, only 0.68 (CNN: 0.84 and 0.63).
- **They do benefit from the others.** Vienna's own model is near guessing (0.53), but a model trained on all five reaches 0.85 on Vienna, and 0.62–0.65 when Vienna's data is left out. So both the other datasets and Vienna's own data contribute. Vienna has 57 hours but only 17 drives, logged in parallel on several phones, so it contains few independent examples, which is consistent with its own model failing.
- **Each capacity dataset is needed for itself.** Against training on all five, leaving out Salzburg drops Salzburg from 0.90 to 0.63 (GRU), and leaving out Berlin drops Berlin from 0.88 to 0.68.

### How the throughput differs between the datasets

`plot_throughput.py`: downlink throughput per second (left) and the median of each drive (right).

<p><img src="../../results/figures/poster_column/throughput_per_second.png" alt="Downlink throughput per second" width="49%"> <img src="../../results/figures/poster_column/throughput_per_drive.png" alt="Median downlink throughput per drive" width="49%"></p>

- **In Irish and Vienna the link was mostly not loaded.** Half of Irish's seconds are below 0.6 Mbps (a third are idle) and half of Vienna's below 3.7 Mbps, against about 35 Mbps in Salzburg, Berlin and NordicDat. There, a label of 0 usually means nothing was being downloaded, not that the link was bad: these measurements are not stress tests.
- **Salzburg's drives are alike, NordicDat's are not.** Salzburg's 501 drive medians sit in a narrow band around 30 Mbps; NordicDat's 129 spread over three orders of magnitude, from below 0.1 to 200 Mbps. A NordicDat test drive often looks unlike any training drive.
- **Hours are not drives.** Vienna has 57 hours in only 17 drives; Berlin's 58 hours hold 17 drives with a downlink measurement (the other 41 have none), and no uplink measurement at all (`ul_tput` is filled as 0.2 × `dl_tput`). The number of independent drives, not the hours, limits what a model can learn.
- The datasets hold no GPS positions, so their spatial diversity cannot be measured here; the drive-to-drive spread above and the spread of RSRP (10.6–14.1 dB in every dataset) are the closest proxies.

### Why some datasets suit the task and others do not

Each point gives the measurement, then what it implies. Correlations are Spearman rank correlations between SINR and downlink throughput in the same second, over all drives of a dataset; AUROCs are the GRU's on streaming labels, trained and tested on the same dataset (different drives).

**1. A dataset is learnable only if throughput follows the radio signal.**

| | Salzburg | Berlin | Irish | Vienna | NordicDat |
|---|---|---|---|---|---|
| SINR–throughput correlation | 0.78 | 0.61 | 0.03 | 0.21 | 0.19 |
| In-dataset AUROC | 0.93 | 0.91 | 0.55 | 0.53 | 0.46 |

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
| Salzburg | Berlin | 0.85 |
| all except Berlin | Berlin | 0.68 |
| Salzburg + Berlin | Salzburg | 0.888 |
| all five | Salzburg | 0.848 |

They do not just add noise; they teach a different relation between signal and throughput. Datasets should be checked before they are combined.

**7. What does not explain the differences.** Label balance: the label variance p(1−p) is 0.12–0.18 in every dataset. Input variety: the spread of RSRP is 10.6–14.1 dB in every dataset. What differs is how the data were measured (full-rate tests or not, 4G or 5G), not how much or how varied it is.

**Conclusion.** Use datasets whose throughput was measured with full-rate tests and follows the radio signal: here Salzburg and Berlin. Checks 1, 3 and 5 take seconds on the raw data, before any training.


### How much history is needed

`experiments.py windows`: windows of 5 to 60 s, all tested on the same seconds (`--warmup 60`). Test accuracy:

| Window | GRU | CNN | XGBoost | GRU, Salzburg | GRU, Berlin |
|---|---|---|---|---|---|
| 5 s | 0.854 | 0.857 | **0.861** | 0.854 | 0.858 |
| 10 s | 0.864 | 0.866 | **0.867** | 0.865 | 0.865 |
| 20 s | 0.877 | **0.878** | 0.875 | 0.883 | 0.866 |
| 30 s | **0.883** | 0.882 | 0.880 | 0.893 | 0.860 |
| 40 s (default) | **0.886** | **0.886** | 0.882 | 0.898 | 0.863 |
| 60 s | **0.886** | 0.884 | 0.885 | 0.896 | 0.865 |

The naive rule, which does not depend on the window, is right 0.832.

![Accuracy against window length](../../results/figures/poster_column/windows.png)

- **Longer history helps up to about 40 s, then levels off:** from 5 to 40 s, GRU accuracy rises by 0.032. Information about the next 20 s is therefore spread over the last half-minute of measurements, not contained in the latest few seconds.
- **The gain is all in Salzburg** (0.854 → 0.898); in Berlin, 5 s already gives 0.858 and more history adds nothing. This matches how fast the signal changes in each dataset: the correlation of SINR with itself 10 s later is 0.70 in Berlin but 0.47 in Salzburg (`dataset.py`). In Berlin the current signal already says much about the coming seconds; in Salzburg it changes faster, and a longer window gives the models more to go on.
- **With little history, XGBoost is best; the networks need about 20 s to pull ahead.** At 5 s, XGBoost − GRU is +0.007 accuracy [+0.000, +0.013] and +0.013 AUROC [+0.006, +0.022]. From 20 s on, the networks are ahead.
- **Between the two networks, the window barely matters.** The CNN is slightly better at 5 s (+0.003 accuracy [0.000, +0.006], +0.005 AUROC [+0.001, +0.009]) and slightly worse at 60 s (−0.002 [−0.004, −0.000]; AUROC tied). These differences are smaller than what 20 s more history or past throughput adds.
- **The default stays at 40 s**, which the hyperparameter search chose on validation data. Windows longer than 60 s would need a longer `--warmup`, which drops the first minute of every drive from the data.

### How the networks are trained

`experiments.py procedure`. Test accuracy on Salzburg + Berlin:

| Setting | GRU | CNN |
|---|---|---|
| Default (batch 512, every window, independent outputs) | 0.886 | 0.886 |
| Batch 128 / 2048 | 0.884 / 0.886 | 0.886 / 0.884 |
| Every 2nd / every 5th window | 0.886 / 0.885 | 0.883 / 0.883 |
| Nested outputs (`--nested`) | 0.886 | 0.885 |

None of these changes the GRU by more than 0.002, about the difference between two seeds, so the defaults stay. Neighbouring windows overlap by 39 of 40 seconds, yet dropping half or four fifths of them costs the GRU nothing and the CNN 0.003, so the overlap is not what limits the test loss.

### How far ahead the labels look

`experiments.py lookahead` relabels the drives with `label_engine.py --after-s 5` and `--after-s 10` (into `runs/labels/`, the same test drives) and trains on each. Test accuracy (AUROC):

| Look-ahead | GRU | CNN | XGBoost | Naive |
|---|---|---|---|---|
| 5 s | 0.904 (0.931) | 0.905 (0.931) | 0.905 (0.928) | **0.910** (0.812) |
| 10 s | 0.894 (0.921) | 0.894 (0.921) | **0.895** (0.916) | 0.865 (0.763) |
| 20 s (default) | **0.886** (0.913) | **0.886** (0.911) | 0.882 (0.902) | 0.832 (0.721) |

<p><img src="../../results/figures/poster_column/lookahead_accuracy.png" alt="Accuracy against look-ahead" width="49%"> <img src="../../results/figures/poster_column/lookahead_auroc.png" alt="AUROC against look-ahead" width="49%"></p>

- **Shorter look-aheads give higher scores** (GRU accuracy 0.904 at 5 s, 0.886 at 20 s). Part of this comes from the labels themselves: a shorter stretch is more often good (e.g. 72% → 89% of `stream_4k` labels).
- **5 s ahead, the naive rule is the most accurate** (0.910 against 0.905), although it ranks worse (AUROC 0.81 against 0.93): the next 5 s are usually like the last 5 s. By 10 s it falls 0.03 behind the models, and by 20 s 0.054. The learned models pay off when the prediction has to hold for longer.
- **The networks' lead over XGBoost appears only at 20 s** (0.886 against 0.882); at 5 and 10 s the three are equal.

## Design choices

- **Plain cross-entropy without class weights.** Weighting the classes, or the errors, would distort the probabilities, and "Making false 'supported' rarer" shows it gives nothing that a raised threshold does not.
- **Input noise** is what keeps the networks from memorising the training drives. Neighbouring windows overlap by 39 of 40 seconds, so the training set holds far fewer independent examples than windows; without noise, validation loss starts rising after a few epochs.
- **RSSI masking:** 30% of training windows have RSSI hidden (`--rssi-mask`), because some datasets don't log it.
- **`radio+dl`, not both throughputs**: where `ul_tput` was not measured (all of Berlin), the labelled files fill it with 0.2 × `dl_tput`, which is the labelling rule itself.
- **Networks of 26 k parameters**: the smallest size at which accuracy stops growing, and the same for both networks, so the architectures are compared like for like.
