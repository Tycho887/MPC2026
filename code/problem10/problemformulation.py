"""Problem 10. Single-horizon predictions for the soft constrained mpc design."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.mpc_experiment import prediction_figure


def main():
    prediction_figure(10, "soft_constrained_mpc")


if __name__ == "__main__":
    main()
