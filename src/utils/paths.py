from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_ROOT = REPO_ROOT / "outputs"


@dataclass(frozen=True)
class ExperimentPaths:
    name: str
    root: Path
    data: Path
    samples: Path
    images: Path
    figures: Path
    checkpoints: Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_experiment_paths(name: str, output_dir: str | Path | None = None) -> ExperimentPaths:
    root = Path(output_dir) if output_dir is not None else OUTPUTS_ROOT / name
    root = ensure_dir(root)
    return ExperimentPaths(
        name=name,
        root=root,
        data=ensure_dir(root / "data"),
        samples=ensure_dir(root / "samples"),
        images=ensure_dir(root / "images"),
        figures=ensure_dir(root / "figures"),
        checkpoints=ensure_dir(root / "checkpoints"),
    )
