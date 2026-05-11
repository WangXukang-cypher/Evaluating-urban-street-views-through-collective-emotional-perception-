from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple


def _group_indices_by_id(main_ids: Sequence[str]) -> Dict[str, List[int]]:
    grouped: Dict[str, List[int]] = defaultdict(list)
    for index, main_id in enumerate(main_ids):
        grouped[main_id].append(index)
    return grouped


def build_group_splits(
    main_ids: Sequence[str],
    seed: int,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[int], List[int], List[int]]:
    grouped = _group_indices_by_id(main_ids)
    unique_ids = list(grouped)
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    total = len(unique_ids)
    val_count = max(1, int(total * val_ratio))
    test_count = max(1, int(total * test_ratio))
    train_count = max(1, total - val_count - test_count)

    train_ids = unique_ids[:train_count]
    val_ids = unique_ids[train_count : train_count + val_count]
    test_ids = unique_ids[train_count + val_count :]
    if not test_ids:
        test_ids = val_ids[-1:]
        val_ids = val_ids[:-1]

    return _flatten(grouped, train_ids), _flatten(grouped, val_ids), _flatten(grouped, test_ids)


def build_group_kfold_splits(
    main_ids: Sequence[str],
    num_folds: int,
    seed: int,
) -> List[Tuple[List[int], List[int], List[int]]]:
    if num_folds < 2:
        raise ValueError("num_folds must be >= 2")

    grouped = _group_indices_by_id(main_ids)
    unique_ids = list(grouped)
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    fold_sizes = [len(unique_ids) // num_folds] * num_folds
    for index in range(len(unique_ids) % num_folds):
        fold_sizes[index] += 1

    folds: List[List[str]] = []
    start = 0
    for size in fold_sizes:
        folds.append(unique_ids[start : start + size])
        start += size

    outputs: List[Tuple[List[int], List[int], List[int]]] = []
    for fold_index in range(num_folds):
        val_ids = folds[fold_index]
        test_ids = folds[(fold_index + 1) % num_folds]
        train_ids = [
            item
            for inner_index, fold in enumerate(folds)
            if inner_index not in {fold_index, (fold_index + 1) % num_folds}
            for item in fold
        ]
        outputs.append(
            (_flatten(grouped, train_ids), _flatten(grouped, val_ids), _flatten(grouped, test_ids))
        )
    return outputs


def build_leave_one_category_out_split(
    main_ids: Sequence[str],
    categories: Sequence[str | None],
    held_out_category: str,
    seed: int,
    val_ratio: float,
) -> Tuple[List[int], List[int], List[int]]:
    grouped = _group_indices_by_id(main_ids)
    id_to_category: Dict[str, str | None] = {}
    for main_id, category in zip(main_ids, categories):
        if main_id not in id_to_category:
            id_to_category[main_id] = category
        elif id_to_category[main_id] != category:
            raise ValueError(f"Inconsistent category metadata for main_id={main_id}")

    train_val_ids = [main_id for main_id in grouped if id_to_category.get(main_id) != held_out_category]
    test_ids = [main_id for main_id in grouped if id_to_category.get(main_id) == held_out_category]
    if not test_ids:
        raise ValueError(f"Held-out category '{held_out_category}' was not found in the metadata.")
    if len(train_val_ids) < 2:
        raise ValueError("Need at least two training groups outside the held-out category.")

    rng = random.Random(seed)
    rng.shuffle(train_val_ids)
    val_count = max(1, int(len(train_val_ids) * val_ratio))
    val_count = min(val_count, len(train_val_ids) - 1)
    val_ids = train_val_ids[:val_count]
    train_ids = train_val_ids[val_count:]
    return _flatten(grouped, train_ids), _flatten(grouped, val_ids), _flatten(grouped, test_ids)


def _flatten(grouped: Dict[str, List[int]], keys: Iterable[str]) -> List[int]:
    return [index for key in keys for index in grouped[key]]
