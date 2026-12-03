"""Column names and dataset choices shared by the models, the metrics and the experiments.

This is the only file to change if the labelling engine uses different label column names.
"""

# ---------------------------------------------------------------- inputs

RADIO_FEATURES = ["RSRP", "RSRQ", "SINR", "RSSI"]
TPUT_FEATURES = ["dl_tput", "ul_tput"]
FEATURE_SETS = {
    "radio": RADIO_FEATURES,
    # Past downlink throughput as well. ul_tput is left out: where it was not measured, the labelled files fill
    # it with 0.2 x dl_tput, which is the labelling rule itself.
    "radio+dl": RADIO_FEATURES + ["dl_tput"],
    "dl": ["dl_tput"],
    # Input ablation: the radio indicators without one of them ("radio-SINR" etc.).
    **{f"radio-{left_out}": [f for f in RADIO_FEATURES if f != left_out] for left_out in RADIO_FEATURES},
}

# Readings below this are "no value" placeholders or modem glitches (see data/unlabelled/README.md).
MIN_RSRP_DBM = -140.0

# --------------------------------------------------------------- outputs

APPS = ["stream", "call", "pilot"]  # streaming, video calling, remote piloting (src/label/label_engine.py)
QOS_LEVELS = ["720p", "1080p", "4k"]  # in rising order of the throughput they need
LABELS = [f"{app}_{qos}" for app in APPS for qos in QOS_LEVELS]

# Labels that data/labelled/README.md says are not about the link, so they are read as unknown:
# Irish ul_tput is streaming-app traffic, and Vienna alternates DL and UL phases, so every call and pilot
# label there is 0 whatever the radio conditions.
UNRELIABLE_LABELS = {
    "irish": [label for label in LABELS if not label.startswith("stream_")],
    "vienna": [label for label in LABELS if not label.startswith("stream_")],
}

# ----------------------------------------------------------------- files

DATASETS = ["salzburg", "irish", "nordicdat", "berlin", "vienna"]
# Only these two pushed the link to capacity, so their labels describe the link and not the traffic
# (see "Caveats" in data/labelled/README.md). They are the default training and test sets.
MAIN_DATASETS = ["salzburg", "berlin"]
DRIVE_GLOB = "[0-9][0-9][0-9][0-9]_*.csv"

# data/labelled/ has no train/test split, so this share of each dataset's seconds is the test set: whole groups
# of parallel drives, picked with a fixed seed so that every run sees the same test drives.
TEST_FRACTION = 0.2
TEST_SPLIT_SEED = 576
