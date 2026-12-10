"""Model artifacts on disk: `experiments/models/<model_id>.json` (small, human-readable, hash-verified on every load)."""
from __future__ import annotations

from pathlib import Path

from ..predictions.artifact import ArtifactError, ModelArtifact


def artifact_path(root: Path, model_id: str) -> Path:
    return Path(root) / f"{model_id}.json"


def save_artifact(root: Path, art: ModelArtifact) -> Path:
    if not art.verify():
        raise ArtifactError("refusing to save an artifact whose id does not match its content")
    p = artifact_path(root, art.model_id)
    text = art.to_json()
    if p.exists():
        if p.read_text() != text:
            raise ArtifactError(f"{p} exists with different content; artifacts are immutable")
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def load_artifact(root: Path, model_id: str) -> ModelArtifact:
    p = artifact_path(root, model_id)
    if not p.is_file():
        raise ArtifactError(f"no artifact {model_id} under {root}")
    art = ModelArtifact.from_json(p.read_text())
    if art.model_id != model_id:
        raise ArtifactError(f"{p} holds {art.model_id}")
    return art


def list_artifacts(root: Path) -> list[str]:
    return sorted(p.stem for p in Path(root).glob("mdl-*.json")) if Path(root).is_dir() else []
