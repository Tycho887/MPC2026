"""Publish selected Python outputs as report figure snapshots."""
from pathlib import Path
import shutil

CODE = Path(__file__).resolve().parents[1]
REPORT_RESULTS = CODE.parent/"tex"/"chapters"/"results"


def publish(problem, source, *, name=None):
    """Copy one completed artifact into a chapter's committed report directory."""
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(f"Cannot publish missing artifact: {source}")
    destination = REPORT_RESULTS/f"problem{problem:02d}"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination/(name or source.name)
    shutil.copy2(source, target)
    return target
