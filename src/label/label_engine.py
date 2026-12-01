"""Unlabelled drives -> train and test cases in data/labelled/

Source: data/unlabelled/<dataset>/NNNN_<drive>.csv, written by the scripts in src/intake/

- Each drive is labelled.
- The labelled drives are split into train and test cases.
"""

import argparse
import logging
from pathlib import Path

import coloredlogs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNLABELLED_ROOT = PROJECT_ROOT / "data" / "unlabelled"
LABELLED_ROOT = PROJECT_ROOT / "data" / "labelled"
LOG_FORMAT = "%(asctime)s %(name)s %(levelname)s %(message)s"


class LabelEngine:
    """Label the unlabelled drives and split them into train and test cases."""

    def __init__(self, in_dir: Path | None = None, out_dir: Path | None = None) -> None:
        self.in_dir = UNLABELLED_ROOT
        if in_dir is not None:
            self.in_dir = Path(in_dir)

        self.out_dir = LABELLED_ROOT
        if out_dir is not None:
            self.out_dir = Path(out_dir)

        self.log = logging.getLogger("label")

    def run(self) -> None:
        """Label the drives in in_dir and write the train and test cases to out_dir."""
        self.log.info(f"reading {self.in_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="unlabelled data folder (default: data/unlabelled/)"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="output folder (default: data/labelled/)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="show debug logs"
    )
    args = parser.parse_args()
    coloredlogs.install(level="DEBUG" if args.debug else "INFO", fmt=LOG_FORMAT)
    label_engine = LabelEngine(args.input, args.output)
    label_engine.run()


if __name__ == "__main__":
    main()
