import json
import random
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

BODY_JOINTS = 18
JOINT_SETS = {
    "all": list(range(18)),
    "upper_hips": [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 14, 15, 16, 17],
    "upper_clean": [0, 1, 2, 3, 4, 5, 6, 7, 14, 15, 16, 17],
    "arms_only": [1, 2, 3, 4, 5, 6, 7],
}
BODY_EDGES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 5),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (1, 11),
    (11, 12),
    (12, 13),
    (0, 14),
    (14, 16),
    (0, 15),
    (15, 17),
]


def _load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_path(project_root: Path, maybe_rel: str) -> Path:
    path = Path(maybe_rel)
    if path.is_absolute():
        return path
    return project_root / path


def _load_annotations(annotation_paths: Sequence[Path], deduplicate: bool) -> List[Dict]:
    samples: List[Dict] = []
    seen = set()
    for ann_path in annotation_paths:
        rows = _load_json(ann_path)
        if not isinstance(rows, list):
            raise ValueError(f"Annotation file must be a list: {ann_path}")
        for row in rows:
            required = {"video_id", "segment_id", "skeleton_path", "label", "label_name"}
            if not required.issubset(row.keys()):
                continue
            key = (str(row["video_id"]), str(row["segment_id"]), str(row["skeleton_path"]))
            if deduplicate and key in seen:
                continue
            seen.add(key)
            samples.append(
                {
                    "video_id": str(row["video_id"]),
                    "segment_id": str(row["segment_id"]),
                    "skeleton_path": str(row["skeleton_path"]),
                    "label": int(row["label"]),
                    "label_name": str(row["label_name"]),
                }
            )
    if not samples:
        raise ValueError("No valid samples loaded from annotation files")
    return samples


def _load_val_video_ids(plan_path: Optional[Path], val_ids: Optional[Iterable[str]]) -> List[str]:
    ids = set()
    if plan_path is not None and plan_path.exists():
        payload = _load_json(plan_path)
        for vid in payload.get("video_ids", []):
            ids.add(str(vid))
    if val_ids is not None:
        for vid in val_ids:
            ids.add(str(vid))
    if not ids:
        raise ValueError("Validation video IDs are empty. Provide plan file or explicit IDs.")
    return sorted(ids)


def _safe_root_xy(body: np.ndarray, conf_th: float) -> np.ndarray:
    # Prefer neck (1), otherwise shoulders average, finally all valid joints average.
    neck = body[1]
    if neck[2] >= conf_th:
        return neck[:2]

    shoulders = []
    for idx in (2, 5):
        if body[idx, 2] >= conf_th:
            shoulders.append(body[idx, :2])
    if shoulders:
        return np.mean(np.stack(shoulders, axis=0), axis=0)

    valid = body[body[:, 2] >= conf_th]
    if len(valid) > 0:
        return np.mean(valid[:, :2], axis=0)
    return np.array([0.0, 0.0], dtype=np.float32)


def _safe_scale(body: np.ndarray, conf_th: float) -> float:
    # Scale from shoulder width or hip width; fallback to bbox of valid points.
    candidates: List[float] = []
    pairs = [(2, 5), (8, 11), (1, 8), (1, 11)]
    for a, b in pairs:
        if body[a, 2] >= conf_th and body[b, 2] >= conf_th:
            dist = float(np.linalg.norm(body[a, :2] - body[b, :2]))
            if dist > 1e-3:
                candidates.append(dist)
    if candidates:
        return max(candidates)

    valid = body[body[:, 2] >= conf_th]
    if len(valid) >= 2:
        min_xy = np.min(valid[:, :2], axis=0)
        max_xy = np.max(valid[:, :2], axis=0)
        diag = float(np.linalg.norm(max_xy - min_xy))
        if diag > 1e-3:
            return diag
    return 1.0


def joint_indices_for_set(joint_set: str) -> List[int]:
    key = joint_set.lower().strip()
    if key not in JOINT_SETS:
        raise ValueError(f"Unknown joint_set='{joint_set}'. Supported: {', '.join(sorted(JOINT_SETS))}")
    return list(JOINT_SETS[key])


def list_joint_sets() -> List[str]:
    return sorted(JOINT_SETS.keys())


def _parse_body_sequence(skeleton_path: Path, conf_th: float, joint_indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    payload = _load_json(skeleton_path)
    frames = payload.get("frames", [])
    out_joints = len(joint_indices)
    seq = np.zeros((len(frames), out_joints, 3), dtype=np.float32)
    valid_t = np.zeros((len(frames),), dtype=np.float32)

    for t, frame in enumerate(frames):
        body = frame.get("body", [])
        if not body:
            continue
        arr = np.array(body, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 3:
            continue
        j = min(BODY_JOINTS, arr.shape[0])
        arr = arr[:j]

        root = _safe_root_xy(arr, conf_th=conf_th)
        scale = _safe_scale(arr, conf_th=conf_th)

        coords = arr[:, :2]
        conf = arr[:, 2:3]
        mask = (conf >= conf_th).astype(np.float32)

        # Relative and scale-normalized coordinates.
        coords = (coords - root[None, :]) / scale
        coords = coords * mask

        for out_idx, src_idx in enumerate(joint_indices):
            if src_idx < j:
                seq[t, out_idx, :2] = coords[src_idx]
                seq[t, out_idx, 2:3] = np.clip(conf[src_idx], 0.0, 1.0)

        if float(mask.sum()) > 0:
            valid_t[t] = 1.0

    return seq, valid_t


def _temporal_slice_indices(length: int, seq_len: int, is_train: bool, rng: random.Random) -> Tuple[int, int]:
    if length <= seq_len:
        return 0, length
    if is_train:
        start = rng.randint(0, length - seq_len)
    else:
        start = (length - seq_len) // 2
    return start, start + seq_len


class SkeletonActionDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict],
        project_root: Path,
        seq_len: int = 48,
        conf_threshold: float = 0.2,
        is_train: bool = True,
        seed: int = 42,
        joint_set: str = "all",
    ) -> None:
        self.samples = list(samples)
        self.project_root = Path(project_root)
        self.seq_len = int(seq_len)
        self.conf_threshold = float(conf_threshold)
        self.is_train = bool(is_train)
        self.rng = random.Random(seed)
        self.joint_set = joint_set.lower().strip()
        self.joint_indices = joint_indices_for_set(self.joint_set)
        self.num_joints = len(self.joint_indices)

        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict:
        row = self.samples[index]
        skeleton_path = _resolve_path(self.project_root, row["skeleton_path"])
        try:
            seq, valid_t = _parse_body_sequence(
                skeleton_path,
                conf_th=self.conf_threshold,
                joint_indices=self.joint_indices,
            )
        except FileNotFoundError:
            # Keep training robust when a tiny number of broken annotations exist.
            seq = np.zeros((0, self.num_joints, 3), dtype=np.float32)
            valid_t = np.zeros((0,), dtype=np.float32)
        except json.JSONDecodeError:
            seq = np.zeros((0, self.num_joints, 3), dtype=np.float32)
            valid_t = np.zeros((0,), dtype=np.float32)
        t = seq.shape[0]
        start, end = _temporal_slice_indices(
            length=t,
            seq_len=self.seq_len,
            is_train=self.is_train,
            rng=self.rng,
        )
        seq = seq[start:end]
        valid_t = valid_t[start:end]

        out = np.zeros((self.seq_len, self.num_joints, 3), dtype=np.float32)
        out_mask = np.zeros((self.seq_len,), dtype=np.float32)

        copy_len = min(seq.shape[0], self.seq_len)
        if copy_len > 0:
            out[:copy_len] = seq[:copy_len]
            out_mask[:copy_len] = valid_t[:copy_len]

        return {
            "x": torch.from_numpy(out),              # [T, J, C]
            "mask": torch.from_numpy(out_mask),      # [T]
            "label": torch.tensor(row["label"], dtype=torch.long),
            "video_id": row["video_id"],
            "segment_id": row["segment_id"],
            "skeleton_path": row["skeleton_path"],
        }


def collate_skeleton_batch(batch: List[Dict]) -> Dict:
    x = torch.stack([b["x"] for b in batch], dim=0)       # [B, T, J, C]
    mask = torch.stack([b["mask"] for b in batch], dim=0) # [B, T]
    label = torch.stack([b["label"] for b in batch], dim=0)
    return {
        "x": x,
        "mask": mask,
        "label": label,
        "video_id": [b["video_id"] for b in batch],
        "segment_id": [b["segment_id"] for b in batch],
        "skeleton_path": [b["skeleton_path"] for b in batch],
    }


def split_samples_by_video_ids(samples: Sequence[Dict], val_video_ids: Sequence[str]) -> Tuple[List[Dict], List[Dict]]:
    val_set = set(str(v) for v in val_video_ids)
    train_samples: List[Dict] = []
    val_samples: List[Dict] = []
    for row in samples:
        if str(row["video_id"]) in val_set:
            val_samples.append(row)
        else:
            train_samples.append(row)
    if not train_samples or not val_samples:
        raise ValueError(
            f"Invalid split: train={len(train_samples)}, val={len(val_samples)}. Check fixed val video IDs."
        )
    return train_samples, val_samples


def _validate_non_empty_split(train_samples: Sequence[Dict], val_samples: Sequence[Dict], split_method: str) -> None:
    if not train_samples or not val_samples:
        raise ValueError(
            f"Invalid split for split_method='{split_method}': train={len(train_samples)}, val={len(val_samples)}"
        )


def split_samples_random(samples: Sequence[Dict], val_ratio: float, seed: int) -> Tuple[List[Dict], List[Dict]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")
    idx = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(idx)

    n_val = max(1, int(round(len(samples) * val_ratio)))
    n_val = min(n_val, len(samples) - 1)
    val_idx = set(idx[:n_val])

    train_samples = [samples[i] for i in range(len(samples)) if i not in val_idx]
    val_samples = [samples[i] for i in range(len(samples)) if i in val_idx]
    _validate_non_empty_split(train_samples, val_samples, "random")
    return train_samples, val_samples


def split_samples_stratified(samples: Sequence[Dict], val_ratio: float, seed: int) -> Tuple[List[Dict], List[Dict]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")

    by_label: Dict[int, List[Dict]] = {}
    for row in samples:
        by_label.setdefault(int(row["label"]), []).append(row)

    train_samples: List[Dict] = []
    val_samples: List[Dict] = []
    rng = random.Random(seed)

    for label, group in sorted(by_label.items(), key=lambda x: x[0]):
        local = list(group)
        rng.shuffle(local)
        if len(local) <= 1:
            train_samples.extend(local)
            continue
        n_val = int(round(len(local) * val_ratio))
        n_val = max(1, min(n_val, len(local) - 1))
        val_samples.extend(local[:n_val])
        train_samples.extend(local[n_val:])

    _validate_non_empty_split(train_samples, val_samples, "stratified")
    return train_samples, val_samples


def split_samples_group_random(
    samples: Sequence[Dict],
    val_ratio: float,
    seed: int,
    group_key: str = "video_id",
) -> Tuple[List[Dict], List[Dict]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")

    groups: Dict[str, List[Dict]] = {}
    for row in samples:
        key = str(row[group_key])
        groups.setdefault(key, []).append(row)

    group_ids = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_ids)

    n_val_groups = int(round(len(group_ids) * val_ratio))
    n_val_groups = max(1, min(n_val_groups, len(group_ids) - 1))
    val_group_set = set(group_ids[:n_val_groups])

    train_samples: List[Dict] = []
    val_samples: List[Dict] = []
    for gid in group_ids:
        if gid in val_group_set:
            val_samples.extend(groups[gid])
        else:
            train_samples.extend(groups[gid])

    _validate_non_empty_split(train_samples, val_samples, "group_random")
    return train_samples, val_samples


def split_samples_group_kfold(
    samples: Sequence[Dict],
    n_splits: int,
    fold_index: int,
    seed: int,
    group_key: str = "video_id",
) -> Tuple[List[Dict], List[Dict]]:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if fold_index < 0 or fold_index >= n_splits:
        raise ValueError("fold_index must be in [0, n_splits)")

    groups: Dict[str, List[Dict]] = {}
    for row in samples:
        key = str(row[group_key])
        groups.setdefault(key, []).append(row)

    group_ids = sorted(groups.keys())
    if len(group_ids) < n_splits:
        raise ValueError(f"Not enough groups for KFold: groups={len(group_ids)}, n_splits={n_splits}")

    rng = random.Random(seed)
    rng.shuffle(group_ids)

    fold_sizes = [len(group_ids) // n_splits] * n_splits
    for i in range(len(group_ids) % n_splits):
        fold_sizes[i] += 1

    start = 0
    fold_group_ids: List[List[str]] = []
    for size in fold_sizes:
        fold_group_ids.append(group_ids[start:start + size])
        start += size

    val_group_set = set(fold_group_ids[fold_index])

    train_samples: List[Dict] = []
    val_samples: List[Dict] = []
    for gid in group_ids:
        if gid in val_group_set:
            val_samples.extend(groups[gid])
        else:
            train_samples.extend(groups[gid])

    _validate_non_empty_split(train_samples, val_samples, "group_kfold")
    return train_samples, val_samples


def _build_label_groups(samples: Sequence[Dict], group_key: str) -> Dict[int, Dict[str, List[Dict]]]:
    groups: Dict[str, List[Dict]] = {}
    for row in samples:
        key = str(row[group_key])
        groups.setdefault(key, []).append(row)

    by_label: Dict[int, Dict[str, List[Dict]]] = {}
    for gid, rows in groups.items():
        labels = {int(row["label"]) for row in rows}
        if len(labels) != 1:
            raise ValueError(
                f"stratified group split requires one label per group. "
                f"group_key='{group_key}' group='{gid}' has labels={sorted(labels)}"
            )
        label = next(iter(labels))
        by_label.setdefault(label, {})[gid] = rows
    return by_label


def _choose_groups_closest_to_target(
    group_items: Sequence[Tuple[str, List[Dict]]],
    target_count: int,
    target_group_count: int,
) -> List[str]:
    if len(group_items) <= 1:
        return []

    states: Dict[int, Tuple[List[str], int]] = {0: ([], 0)}
    for gid, rows in group_items:
        count = len(rows)
        for current_sum, (current_groups, current_count) in list(states.items()):
            new_sum = current_sum + count
            if new_sum not in states:
                states[new_sum] = (current_groups + [gid], current_count + 1)

    total_count = sum(len(rows) for _, rows in group_items)
    best_groups: List[str] = []
    best_score: Optional[Tuple[int, int, int]] = None
    for sample_count, (group_ids, group_count) in states.items():
        if group_count == 0 or group_count == len(group_items):
            continue
        score = (
            abs(sample_count - target_count),
            abs(group_count - target_group_count),
            abs((total_count - sample_count) - target_count),
        )
        if best_score is None or score < best_score:
            best_score = score
            best_groups = group_ids
    return best_groups


def split_samples_stratified_group(
    samples: Sequence[Dict],
    val_ratio: float,
    seed: int,
    group_key: str = "video_id",
) -> Tuple[List[Dict], List[Dict], List[str]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")

    by_label = _build_label_groups(samples=samples, group_key=group_key)
    rng = random.Random(seed)
    val_group_set = set()

    for label, groups in sorted(by_label.items()):
        group_items = sorted(groups.items())
        rng.shuffle(group_items)
        target_count = int(round(sum(len(rows) for _, rows in group_items) * val_ratio))
        target_group_count = max(1, int(round(len(group_items) * val_ratio)))
        selected = _choose_groups_closest_to_target(
            group_items=group_items,
            target_count=target_count,
            target_group_count=target_group_count,
        )
        if not selected and len(group_items) > 1:
            selected = [min(group_items, key=lambda item: abs(len(item[1]) - target_count))[0]]
        val_group_set.update(selected)

    train_samples: List[Dict] = []
    val_samples: List[Dict] = []
    for row in samples:
        if str(row[group_key]) in val_group_set:
            val_samples.append(row)
        else:
            train_samples.append(row)

    _validate_non_empty_split(train_samples, val_samples, "stratified_group")
    return train_samples, val_samples, sorted(val_group_set)


def split_samples_stratified_group_kfold(
    samples: Sequence[Dict],
    n_splits: int,
    fold_index: int,
    seed: int,
    group_key: str = "video_id",
) -> Tuple[List[Dict], List[Dict], List[str]]:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if fold_index < 0 or fold_index >= n_splits:
        raise ValueError("fold_index must be in [0, n_splits)")

    by_label = _build_label_groups(samples=samples, group_key=group_key)
    total_groups = sum(len(groups) for groups in by_label.values())
    if total_groups < n_splits:
        raise ValueError(f"Not enough groups for KFold: groups={total_groups}, n_splits={n_splits}")

    rng = random.Random(seed)
    fold_group_ids: List[List[str]] = [[] for _ in range(n_splits)]
    fold_label_counts: List[Counter] = [Counter() for _ in range(n_splits)]
    fold_total_counts = [0 for _ in range(n_splits)]

    for label, groups in sorted(by_label.items()):
        group_items = sorted(groups.items())
        rng.shuffle(group_items)
        group_items.sort(key=lambda item: len(item[1]), reverse=True)

        for gid, rows in group_items:
            fold = min(
                range(n_splits),
                key=lambda idx: (
                    fold_label_counts[idx][label],
                    fold_total_counts[idx],
                    len(fold_group_ids[idx]),
                    idx,
                ),
            )
            fold_group_ids[fold].append(gid)
            fold_label_counts[fold][label] += len(rows)
            fold_total_counts[fold] += len(rows)

    val_group_set = set(fold_group_ids[fold_index])
    train_samples: List[Dict] = []
    val_samples: List[Dict] = []
    for row in samples:
        if str(row[group_key]) in val_group_set:
            val_samples.append(row)
        else:
            train_samples.append(row)

    _validate_non_empty_split(train_samples, val_samples, "stratified_group_kfold")
    return train_samples, val_samples, sorted(val_group_set)


def split_samples(
    samples: Sequence[Dict],
    split_method: str,
    seed: int,
    val_ratio: float,
    val_video_ids: Optional[Sequence[str]] = None,
    n_splits: int = 5,
    fold_index: int = 0,
    group_key: str = "video_id",
) -> Tuple[List[Dict], List[Dict], Dict]:
    method = split_method.lower().strip()

    if method == "fixed_videos":
        if not val_video_ids:
            raise ValueError("split_method='fixed_videos' requires val_video_ids")
        train_samples, val_samples = split_samples_by_video_ids(samples=samples, val_video_ids=val_video_ids)
        _validate_non_empty_split(train_samples, val_samples, "fixed_videos")
        return train_samples, val_samples, {"split_method": method, "val_video_ids": list(val_video_ids)}

    if method == "random":
        train_samples, val_samples = split_samples_random(samples=samples, val_ratio=val_ratio, seed=seed)
        return train_samples, val_samples, {"split_method": method, "val_ratio": val_ratio, "seed": seed}

    if method == "stratified":
        train_samples, val_samples = split_samples_stratified(samples=samples, val_ratio=val_ratio, seed=seed)
        return train_samples, val_samples, {"split_method": method, "val_ratio": val_ratio, "seed": seed}

    if method == "group_random":
        train_samples, val_samples = split_samples_group_random(
            samples=samples,
            val_ratio=val_ratio,
            seed=seed,
            group_key=group_key,
        )
        return train_samples, val_samples, {
            "split_method": method,
            "val_ratio": val_ratio,
            "seed": seed,
            "group_key": group_key,
        }

    if method == "group_kfold":
        train_samples, val_samples = split_samples_group_kfold(
            samples=samples,
            n_splits=n_splits,
            fold_index=fold_index,
            seed=seed,
            group_key=group_key,
        )
        return train_samples, val_samples, {
            "split_method": method,
            "n_splits": n_splits,
            "fold_index": fold_index,
            "seed": seed,
            "group_key": group_key,
        }

    if method == "stratified_group":
        train_samples, val_samples, val_group_ids = split_samples_stratified_group(
            samples=samples,
            val_ratio=val_ratio,
            seed=seed,
            group_key=group_key,
        )
        return train_samples, val_samples, {
            "split_method": method,
            "val_ratio": val_ratio,
            "seed": seed,
            "group_key": group_key,
            "val_group_ids": val_group_ids,
        }

    if method == "stratified_group_kfold":
        train_samples, val_samples, val_group_ids = split_samples_stratified_group_kfold(
            samples=samples,
            n_splits=n_splits,
            fold_index=fold_index,
            seed=seed,
            group_key=group_key,
        )
        return train_samples, val_samples, {
            "split_method": method,
            "n_splits": n_splits,
            "fold_index": fold_index,
            "seed": seed,
            "group_key": group_key,
            "val_group_ids": val_group_ids,
        }

    raise ValueError(
        f"Unsupported split_method='{split_method}'. Supported: {', '.join(list_split_methods())}"
    )


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    counts = Counter(int(x) for x in labels)
    weights = np.ones((num_classes,), dtype=np.float32)
    for c in range(num_classes):
        n = float(counts.get(c, 0))
        weights[c] = 0.0 if n <= 0 else 1.0 / n
    total = weights.sum()
    if total > 0:
        weights = weights / total * num_classes
    return torch.tensor(weights, dtype=torch.float32)


def summarize_label_hist(samples: Sequence[Dict]) -> Dict[int, int]:
    hist = Counter(int(x["label"]) for x in samples)
    return {k: hist[k] for k in sorted(hist.keys())}


def build_train_val_datasets(
    project_root: Path,
    annotation_paths: Sequence[Path],
    val_plan_path: Optional[Path],
    seq_len: int,
    conf_threshold: float,
    deduplicate: bool = True,
    seed: int = 42,
    explicit_val_video_ids: Optional[Sequence[str]] = None,
    split_method: str = "fixed_videos",
    val_ratio: float = 0.2,
    n_splits: int = 5,
    fold_index: int = 0,
    group_key: str = "video_id",
    joint_set: str = "all",
) -> Tuple[SkeletonActionDataset, SkeletonActionDataset, Dict]:
    samples = _load_annotations(annotation_paths=annotation_paths, deduplicate=deduplicate)

    val_ids: Optional[List[str]] = None
    if split_method.lower().strip() == "fixed_videos":
        val_ids = _load_val_video_ids(plan_path=val_plan_path, val_ids=explicit_val_video_ids)

    train_samples, val_samples, split_meta = split_samples(
        samples=samples,
        split_method=split_method,
        seed=seed,
        val_ratio=val_ratio,
        val_video_ids=val_ids,
        n_splits=n_splits,
        fold_index=fold_index,
        group_key=group_key,
    )

    train_ds = SkeletonActionDataset(
        samples=train_samples,
        project_root=project_root,
        seq_len=seq_len,
        conf_threshold=conf_threshold,
        is_train=True,
        seed=seed,
        joint_set=joint_set,
    )
    val_ds = SkeletonActionDataset(
        samples=val_samples,
        project_root=project_root,
        seq_len=seq_len,
        conf_threshold=conf_threshold,
        is_train=False,
        seed=seed,
        joint_set=joint_set,
    )

    num_classes = max(int(x["label"]) for x in samples) + 1
    class_weights = compute_class_weights(
        labels=[int(x["label"]) for x in train_samples],
        num_classes=num_classes,
    )

    meta_val_ids = val_ids or []
    if not meta_val_ids and group_key == "video_id" and "val_group_ids" in split_meta:
        meta_val_ids = list(split_meta["val_group_ids"])

    meta = {
        "num_classes": num_classes,
        "val_video_ids": meta_val_ids,
        "split": split_meta,
        "train_size": len(train_samples),
        "val_size": len(val_samples),
        "train_hist": summarize_label_hist(train_samples),
        "val_hist": summarize_label_hist(val_samples),
        "joint_set": train_ds.joint_set,
        "joint_indices": train_ds.joint_indices,
        "num_joints": train_ds.num_joints,
    }
    return train_ds, val_ds, {"class_weights": class_weights, "meta": meta, "samples": samples}


def list_split_methods() -> List[str]:
    return [
        "fixed_videos",
        "random",
        "stratified",
        "group_random",
        "group_kfold",
        "stratified_group",
        "stratified_group_kfold",
    ]
