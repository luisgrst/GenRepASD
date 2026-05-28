from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
KNOWN_MACHINES = ("ToyCar", "ToyConveyor", "fan", "pump", "slider", "valve")


def _norm_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def resolve_dcase2020_roots(root: str | Path) -> tuple[list[Path], str]:
    """Resolve a requested DCASE2020 root without modifying dataset folders."""
    requested = Path(root)
    requested_abs = _norm_path(requested)
    if requested_abs.exists():
        return [requested_abs], "requested"

    database_root = (PROJECT_ROOT.parent / "database" / "dcase2020t2").resolve()
    downloads_root = (PROJECT_ROOT.parent / "downloads" / "2020").resolve()
    extra_train_roots = sorted(downloads_root.glob("eval_data_train_*")) if downloads_root.exists() else []
    if database_root.exists():
        return [database_root, *extra_train_roots], f"fallback_missing_requested:{requested_abs}"

    fallback_candidates = [
        PROJECT_ROOT.parent / "downloads" / "2020",
        database_root,
        PROJECT_ROOT.parent / "data" / "dcase2020",
    ]
    for candidate in fallback_candidates:
        candidate = candidate.resolve()
        if candidate.exists():
            return [candidate], f"fallback_missing_requested:{requested_abs}"
    return [requested_abs], "missing"


def _load_eval_metadata() -> dict[tuple[str, str], int]:
    csv_path = PROJECT_ROOT / "src" / "datasets" / "preprocessed_eval_data_list.csv"
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    return {
        (str(row["machine"]), str(row["file_name"])): int(row["label"])
        for _, row in df.iterrows()
    }


def _machine_id_from_name(name: str) -> str | None:
    m = re.search(r"id_[0-9][0-9]", name)
    return m.group(0) if m else None


def _label_from_path(path: Path, machine_type: str, eval_labels: dict[tuple[str, str], int]) -> tuple[str, str]:
    name = path.name
    lower = name.lower()
    if "normal" in lower:
        return "normal", "filename"
    if "anomaly" in lower:
        return "anomaly", "filename"
    label = eval_labels.get((machine_type, name))
    if label is not None:
        return ("anomaly" if int(label) == 1 else "normal"), "metadata"
    return "unknown", "unknown"


def _split_from_path(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    if "train" in parts:
        return "train"
    if "test" in parts:
        return "test"
    return "unknown"


def _machine_type_from_path(path: Path) -> str | None:
    lower_to_name = {m.lower(): m for m in KNOWN_MACHINES}
    for part in path.parts:
        if part.lower() in lower_to_name:
            return lower_to_name[part.lower()]
        lower = part.lower()
        for machine in KNOWN_MACHINES:
            suffix = f"_{machine.lower()}"
            if lower.endswith(suffix):
                return machine
    return None


def _source_folder(path: Path) -> str:
    lower_parts = [p.lower() for p in path.parts]
    markers = [
        "dev_data_toycar",
        "eval_data_train_toycar",
        "eval_data_test_toycar",
        "train_data",
        "eval_data",
    ]
    for marker in markers:
        if marker in lower_parts:
            return marker
    return ""


def build_file_index(root: str | Path, machine_types: Iterable[str] | None = None) -> pd.DataFrame:
    roots, resolution = resolve_dcase2020_roots(root)
    eval_labels = _load_eval_metadata()
    allowed = set(machine_types) if machine_types is not None else None
    rows = []
    seen = set()

    for resolved_root in roots:
        for path in sorted(resolved_root.rglob("*.wav")):
            machine_type = _machine_type_from_path(path)
            if machine_type is None:
                continue
            if allowed is not None and machine_type not in allowed:
                continue
            machine_id = _machine_id_from_name(path.name)
            if machine_id is None:
                continue
            split = _split_from_path(path)
            label, label_source = _label_from_path(path, machine_type, eval_labels)
            key = (str(path.resolve()), split)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "file_path": str(path.resolve()),
                    "dataset": "dcase2020",
                    "machine_type": machine_type,
                    "machine_id": machine_id,
                    "split": split,
                    "label": label,
                    "domain": "single",
                    "section_id": machine_id,
                    "label_source": label_source,
                    "source_folder": _source_folder(path),
                    "requested_root": str(Path(root)),
                    "resolved_root": str(resolved_root),
                    "root_resolution": resolution,
                }
            )

    columns = [
        "file_path",
        "dataset",
        "machine_type",
        "machine_id",
        "split",
        "label",
        "domain",
        "section_id",
        "label_source",
        "source_folder",
        "requested_root",
        "resolved_root",
        "root_resolution",
    ]
    df = pd.DataFrame(rows, columns=columns)
    if len(df):
        df = df.sort_values(["machine_type", "machine_id", "split", "label", "file_path"]).reset_index(drop=True)
    return df


def build_toycar_file_index(root: str | Path) -> pd.DataFrame:
    return build_file_index(root, machine_types=["ToyCar"])


def machine_groups(index: pd.DataFrame) -> list[tuple[str, str]]:
    if index.empty:
        return []
    groups = index[["machine_type", "machine_id"]].drop_duplicates()
    return sorted([tuple(x) for x in groups.to_numpy().tolist()])


def toycar_machine_ids(index: pd.DataFrame) -> list[str]:
    if index.empty:
        return []
    return sorted(index["machine_id"].dropna().unique().tolist())


def sanity_check_index(index: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    if index.empty:
        return ["No DCASE2020 wav files found."]
    train = index[index["split"] == "train"]
    test = index[index["split"] == "test"]
    train_anom = train[train["label"] == "anomaly"]
    if len(train_anom):
        warnings.append(f"Training split contains {len(train_anom)} anomaly-labelled clips; they will not be used.")
    if not len(train[train["label"] == "normal"]):
        warnings.append("Training split has no normal clips.")
    if not len(test[test["label"] == "normal"]):
        warnings.append("Test split has no normal clips.")
    if not len(test[test["label"] == "anomaly"]):
        warnings.append("Test split has no anomaly clips.")
    for machine_type, machine_id in machine_groups(index):
        m_train = train[
            (train["machine_type"] == machine_type)
            & (train["machine_id"] == machine_id)
            & (train["label"] == "normal")
        ]
        m_test = test[
            (test["machine_type"] == machine_type)
            & (test["machine_id"] == machine_id)
            & (test["label"].isin(["normal", "anomaly"]))
        ]
        if not len(m_train):
            warnings.append(f"{machine_type}/{machine_id} has no train normal clips.")
        if not len(m_test):
            warnings.append(f"{machine_type}/{machine_id} has no labelled test clips.")
    return warnings


def sanity_check_toycar_index(index: pd.DataFrame) -> list[str]:
    return sanity_check_index(index)


def summarize_patterns(paths: Iterable[str], max_patterns: int = 12) -> list[str]:
    patterns = []
    for p in paths:
        path = Path(p)
        try:
            rel = path.relative_to(path.anchor)
        except ValueError:
            rel = path
        parent = str(rel.parent)
        name = re.sub(r"[0-9]{8}", "########", path.name)
        name = re.sub(r"id_[0-9][0-9]", "id_##", name)
        pattern = str(Path(parent) / name)
        patterns.append(pattern)
    return sorted(pd.Series(patterns).drop_duplicates().head(max_patterns).tolist())


def audio_info(paths: Iterable[str]) -> pd.DataFrame:
    rows = []
    try:
        import soundfile as sf
    except Exception:
        sf = None
    for file_path in paths:
        row = {"file_path": file_path, "sample_rate": np.nan, "duration_sec": np.nan}
        if sf is not None:
            try:
                info = sf.info(file_path)
                row["sample_rate"] = int(info.samplerate)
                row["duration_sec"] = float(info.frames) / float(info.samplerate)
            except Exception:
                pass
        rows.append(row)
    return pd.DataFrame(rows)
