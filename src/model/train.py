"""Train the 1D CNN, the GRU or a baseline on the train drives of data/labelled/.

    python src/model/train.py --model gru -o runs/gru
    python src/model/train.py --model cnn -o runs/cnn

Defaults are the settings chosen by the hyperparameter search (experiments.py tune), on Salzburg + Berlin.
Writes to the run folder:

    best.pt       weights with the lowest validation loss, plus everything needed to rebuild the model
                  (xgb: best.json and one .ubj file per output; persist: persistence.json)
    config.json   settings of the run
    history.csv   losses and validation metrics of each epoch
    summary.json  best validation loss, epochs, sizes; written last
    TensorBoard logs (tensorboard --logdir runs)

Validation drives are held out of the train drives and pick the best epoch. With --track-test, the loss on the
test drives is also recorded each epoch, for learning curves (plot_history.py); it is never used to choose anything.
"""

import argparse
import json
import logging
import math
import time
from datetime import datetime
from pathlib import Path

import coloredlogs
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from baselines import Persistence, XGBBaseline, ensure_openmp
from dataset import (
    LABELLED_ROOT, LOG_FORMAT, PROJECT_ROOT, Drive, Scaler, WindowDataset, load_drives, make_loader, split_validation,
)
from engine import constant_loss, load_checkpoint, pick_device, predict, save_checkpoint, set_seed, train_epoch
from metrics import evaluate
from models import MODELS, build_model, count_parameters
from schema import DATASETS, FEATURE_SETS, LABELS, MAIN_DATASETS

BASELINES = ["xgb", "persist"]  # not trained by gradient descent
# Settings chosen by the hyperparameter search that differ between the models; a flag overrides them.
TUNED = {
    "cnn": {"lr": 3e-4, "dropout": 0.3, "input_noise": 0.15},
    "gru": {"lr": 1e-3, "dropout": 0.5, "input_noise": 0.3},
    "logreg": {"lr": 1e-3, "dropout": 0.0, "input_noise": 0.0},
    "xgb": {"lr": 0.1, "dropout": 0.0, "input_noise": 0.0},
    "persist": {"lr": 0.0, "dropout": 0.0, "input_noise": 0.0},
}

log = logging.getLogger("train")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-m", "--model", choices=[*MODELS, *BASELINES], required=True)
    parser.add_argument("-i", "--input", type=Path, default=LABELLED_ROOT, help="labelled data folder")
    parser.add_argument("-o", "--output", type=Path, help="run folder (default: runs/<model>_<date>)")
    parser.add_argument(
        "--init",
        type=Path,
        help="start from the weights of this run (fine-tuning); its architecture, inputs and scaling are kept"
    )

    data = parser.add_argument_group("data")
    data.add_argument("--features", choices=list(FEATURE_SETS), default="radio", help="inputs (default: radio)")
    data.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=MAIN_DATASETS,
        help="train on these (default: salzburg berlin)"
    )
    data.add_argument("--window", type=int, default=40, help="observation window T in seconds (default: 40)")
    data.add_argument(
        "--warmup",
        type=int,
        default=60,
        help="seconds of history a sample needs; keep it fixed when comparing windows (default: 60)"
    )
    data.add_argument("--stride", type=int, default=1, help="use every n-th training window (default: 1)")
    data.add_argument("--val-fraction", type=float, default=0.15, help="share of train held out (default: 0.15)")
    data.add_argument("--split-seed", type=int, default=1000, help="which drives are held out (default: 1000)")
    data.add_argument("--rssi-mask", type=float, default=0.3, help="chance of hiding RSSI (default: 0.3)")
    data.add_argument("--input-noise", type=float, help="std of noise on the scaled inputs (default: per model)")
    data.add_argument("--track-test", action="store_true", help="record the test loss of every epoch (curves only)")

    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--epochs", type=int, default=40)
    optim.add_argument("--batch-size", type=int, default=512)
    optim.add_argument("--lr", type=float, help="learning rate (default: per model)")
    optim.add_argument("--weight-decay", type=float, default=1e-3)
    optim.add_argument("--windows-per-epoch", type=int,
                       help="random training windows per epoch, a new draw each epoch (default: all of them)")
    optim.add_argument("--first-epoch-steps", type=int, help="also record the losses every n updates of epoch 1")
    optim.add_argument("--fp-cost", type=float, default=1.0,
                       help="networks: weight of the windows labelled 0 in the loss, i.e. how many times worse a false "
                            "\"supported\" is than a missed one (default: 1, plain cross-entropy)")
    optim.add_argument("--patience", type=int, default=8, help="epochs without improvement before stopping")
    optim.add_argument("--seed", type=int, default=1000, help="weights, batch order and augmentation")
    optim.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")

    arch = parser.add_argument_group("architecture")
    arch.add_argument("--dropout", type=float, help="(default: per model)")
    arch.add_argument("--fc-hidden", type=int, default=64)
    arch.add_argument("--nested", action="store_true", help="force P(720p) >= P(1080p) >= P(4k)")
    arch.add_argument("--filters", type=int, nargs="+", default=[16, 32, 64], help="cnn: filters per block (default: 16 32 64)")
    arch.add_argument("--kernel-size", type=int, default=5, help="cnn: kernel length in seconds")
    arch.add_argument("--no-batchnorm", action="store_true", help="cnn: no BatchNorm after the conv layers")
    arch.add_argument("--pool-every", type=int, default=1, help="cnn: MaxPool after every n-th conv layer (default: 1)")
    arch.add_argument("--pool-blocks", type=int, help="cnn: how many of the first blocks end with MaxPool (default: all)")
    arch.add_argument("--hidden-size", type=int, default=48, help="gru: hidden state size (default: 48)")
    arch.add_argument("--num-layers", type=int, default=2, help="gru: stacked layers")
    arch.add_argument("--pool", help="cnn: avgmaxlast (default), avgmax, last or flatten; gru: last (default) or mean")
    arch.add_argument("--max-depth", type=int, default=6, help="xgb: tree depth")
    arch.add_argument("--rounds", type=int, default=500, help="xgb: maximum number of trees per output")

    args = parser.parse_args(argv)
    for key, value in TUNED[args.model].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def model_kwargs(args: argparse.Namespace) -> dict:
    """Constructor arguments of the chosen model."""
    if args.model == "xgb":
        return {"max_depth": args.max_depth, "rounds": args.rounds, "learning_rate": args.lr, "seed": args.seed}
    if args.model == "persist":
        return {"after_s": look_ahead(args.input)}
    in_channels = 2 * len(FEATURE_SETS[args.features])  # values + observed flags
    if args.model == "logreg":
        return {"in_channels": in_channels, "window": args.window}

    kwargs = {"in_channels": in_channels, "fc_hidden": args.fc_hidden, "dropout": args.dropout, "nested": args.nested}
    if args.pool:
        kwargs["pool"] = args.pool
    if args.model == "cnn":
        kwargs.update(filters=list(args.filters), kernel_size=args.kernel_size)
        if args.no_batchnorm:
            kwargs["batchnorm"] = False
        if args.pool_every != 1:
            kwargs["pool_every"] = args.pool_every
        if args.pool_blocks is not None:
            kwargs["pool_blocks"] = args.pool_blocks
        if args.pool == "flatten":
            kwargs["window"] = args.window
    else:
        kwargs.update(hidden_size=args.hidden_size, num_layers=args.num_layers)
    return kwargs


def look_ahead(input_dir: Path) -> int:
    """Seconds that each label covers, from the params.json that label_engine.py writes."""
    params = input_dir / "params.json"
    return json.loads(params.read_text())["after_s"] if params.exists() else 20


def train(args: argparse.Namespace, drives: list[Drive] | None = None) -> Path:
    """Train one model and return its run folder. drives: the train drives, if they are already in memory."""
    started = time.time()
    run_dir = args.output or PROJECT_ROOT / "runs" / f"{args.model}_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    if (run_dir / "summary.json").exists():
        raise FileExistsError(f"{run_dir} already holds a trained model; choose another --output")

    set_seed(args.seed)
    device = pick_device(args.device)
    kwargs, init = model_kwargs(args), None
    if args.init:
        init = json.loads((args.init / "config.json").read_text())
        if init["model"] != args.model:
            raise ValueError(f"--init {args.init} is a {init['model']} run, not {args.model}")
        args.features, args.window, kwargs = init["args"]["features"], init["window"], init["model_kwargs"]
    features = FEATURE_SETS[args.features]

    # 1) Data
    if drives is None:
        drives = load_drives(args.input, "train", features, args.datasets)
    train_drives, val_drives = split_validation(drives, args.val_fraction, args.split_seed)
    if not train_drives or not val_drives:
        raise ValueError("not enough train drives to hold out validation data; adjust --val-fraction")
    scaler = Scaler(**init["scaler"]) if init else Scaler.fit(train_drives)  # the weights expect their scaling
    shape = dict(features=features, window=args.window, warmup=args.warmup)
    train_set = WindowDataset(
        train_drives, scaler, stride=args.stride, rssi_mask_prob=args.rssi_mask, input_noise=args.input_noise, **shape
    )
    val_set = WindowDataset(val_drives, scaler, **shape)
    base_rates = train_set.base_rates()
    log.info(f"train: {len(train_drives)} drives, {len(train_set):,} windows")
    log.info(f"val:   {len(val_drives)} drives, {len(val_set):,} windows")

    config = {
        "model": args.model,
        "model_kwargs": kwargs,
        "features": features,
        "datasets": args.datasets,
        "window": args.window,
        "warmup": args.warmup,
        "scaler": {"mean": scaler.mean, "std": scaler.std},
        "labels": LABELS,
        "base_rates": base_rates,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "val_drives": [f"{drive.dataset}/{drive.name}" for drive in val_drives],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    # 2) Train
    if args.model in BASELINES:
        model = XGBBaseline(**kwargs) if args.model == "xgb" else Persistence(**kwargs)
        result = {"best_val_loss": model.fit(train_set, val_set)}
        model.save(run_dir)
    else:
        curves = {}
        if args.track_test:
            test_drives = load_drives(args.input, "test", features, args.datasets)
            curves["test"] = make_loader(WindowDataset(test_drives, scaler, **shape), args.batch_size)
            # The training loss of an epoch is averaged while the weights change, with dropout and augmentation
            # on. This one is measured after the epoch like the others, on about 50,000 training windows.
            step = max(args.stride, len(train_set) * args.stride // 50_000)
            train_eval = WindowDataset(train_drives, scaler, stride=step, **shape)
            curves["train_eval"] = make_loader(train_eval, args.batch_size)
            log.info(f"test:  {len(test_drives)} drives, {len(curves['test'].dataset):,} windows (curves only)")
        train_loader = make_loader(train_set, args.batch_size, shuffle=True, seed=args.seed,
                                   samples=args.windows_per_epoch)
        val_loader = make_loader(val_set, args.batch_size)
        result = train_network(args, run_dir, config, train_loader, val_loader, device, curves)

    result.update(
        constant_val_loss=constant_loss(val_set.target_labels(), base_rates),
        train_windows=len(train_set),
        val_windows=len(val_set),
        seconds=round(time.time() - started, 1),
    )
    (run_dir / "summary.json").write_text(json.dumps(result, indent=2))
    log.info(
        f"val loss {result['best_val_loss']:.4f} (always predicting the base rates: "
        f"{result['constant_val_loss']:.4f}), saved to {run_dir}"
    )
    return run_dir


def train_network(
    args: argparse.Namespace,
    run_dir: Path,
    config: dict,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    curves: dict[str, DataLoader],
) -> dict:
    """Training loop with early stopping on the validation loss. Returns the summary of the run.

    curves: extra loaders ("test", "train_eval") whose loss is recorded each epoch and not used otherwise.
    """
    if args.init:
        model = load_checkpoint(args.init / "best.pt", device)[0]
    else:
        model = build_model(args.model, **config["model_kwargs"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=max(1, args.patience // 4))
    log.info(f"{args.model}: {count_parameters(model):,} parameters on {device}")

    history, best_loss, best_epoch = [], math.inf, 0
    first_epoch, after_step = [], None
    if args.first_epoch_steps:
        # Within epoch 1 the losses fall fastest; record them every n updates (and before the first one) in
        # first_epoch.csv, with the epoch as a fraction, for plot_history.py.
        def after_step(step: int) -> None:
            if step % args.first_epoch_steps and step != len(train_loader):
                return
            losses = {f"{name}_loss": predict(model, loader, device, args.fp_cost)[1] for name, loader in {"val": val_loader, **curves}.items()}
            first_epoch.append({"epoch": step / len(train_loader), **losses})
            pd.DataFrame(first_epoch).to_csv(run_dir / "first_epoch.csv", index=False)

        after_step(0)
    with SummaryWriter(str(run_dir)) as writer:
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, device, after_step=after_step if epoch == 1 else None,
                                     fp_cost=args.fp_cost)
            probs, val_loss = predict(model, val_loader, device, args.fp_cost)
            macro = evaluate(val_loader.dataset.target_labels(), probs).loc["macro"]
            extra = {f"{name}_loss": predict(model, loader, device, args.fp_cost)[1] for name, loader in curves.items()}
            lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_loss)

            history.append({
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_brier": macro["brier"],
                "val_auroc": macro["auroc"],
                **extra,
            })
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
            writer.add_scalars("loss", {"train": train_loss, "val": val_loss, **extra}, epoch)
            writer.add_scalar("val_auroc", macro["auroc"], epoch)

            improved = val_loss < best_loss
            log.info(
                f"epoch {epoch:3d}  train {train_loss:.4f}  val {val_loss:.4f}  auroc {macro['auroc']:.3f}"
                + "".join(f"  {name[:-5]} {value:.4f}" for name, value in extra.items())
                + ("  *" if improved else "")
            )
            if not math.isfinite(val_loss):
                raise RuntimeError("the validation loss is not finite; try a lower --lr")
            if improved:
                best_loss, best_epoch = val_loss, epoch
                save_checkpoint(run_dir / "best.pt", model, config)
            elif epoch - best_epoch >= args.patience:
                log.info(f"no improvement for {args.patience} epochs, stopping")
                break

    return {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_val_loss": best_loss,
        "parameters": count_parameters(model),
    }


def main() -> None:
    args = parse_args()
    if args.model == "xgb":
        ensure_openmp()
    coloredlogs.install(level="INFO", fmt=LOG_FORMAT)
    train(args)


if __name__ == "__main__":
    main()
