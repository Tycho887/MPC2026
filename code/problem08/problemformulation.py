"""Problem 8. Single-horizon predictions for the unconstrained mpc design."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.mpc_experiment import prediction_figure


def main():
    prediction_figure(8, "unconstrained_mpc")


if __name__ == "__main__":
    main()
