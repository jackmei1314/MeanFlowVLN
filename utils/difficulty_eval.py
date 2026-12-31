"""Difficulty-stratified evaluation (Easy / Medium / Hard) for MeanFlowVLN.

Implements the paper-aligned difficulty partitioning criterion:
  - Metric axis: `endpoint_same_ratio`, defined per instruction as the ratio
    of target-class (`des_object_cls`) objects to all annotated objects whose
    centres fall inside the ground-truth destination FoV polygon
    (`gt_path_corners[-1]`).
  - Partitioning: instructions are sorted in ascending order of
    `(endpoint_same_ratio, instr_id)` and split into three balanced contiguous
    tiers (`easy`, `medium`, `hard`) minimizing L1 distance to `N / 3`.
"""

import json
import math
import os
from collections import OrderedDict
from PIL import Image


TIER_NAMES = ('easy', 'medium', 'hard')
METRIC_KEYS = ('lengths', 'sr', 'oracle_sr', 'spl', 'gp', 'oracle_gp', 'gt_length', 'iou')


def _load_label_entries(label_path):
    """Parse YOLO label file into a list of (class_id, x_norm, y_norm)."""
    entries = []
    try:
        with open(label_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    entries.append((int(float(parts[0])), float(parts[1]), float(parts[2])))
                except ValueError:
                    continue
    except FileNotFoundError:
        return None
    return entries


def _get_image_size(image_path):
    """Return (width, height) for a map image, or None if unavailable."""
    if not os.path.isfile(image_path):
        return None
    try:
        with Image.open(image_path) as im:
            return im.size
    except Exception:
        return None


def _point_in_polygon(point, polygon):
    """Ray-casting point-in-polygon test."""
    x, y = point
    inside = False
    prev_x, prev_y = polygon[-1]
    for curr_x, curr_y in polygon:
        if ((prev_y > y) != (curr_y > y)) and (
            x < (curr_x - prev_x) * (y - prev_y) / (curr_y - prev_y) + prev_x
        ):
            inside = not inside
        prev_x, prev_y = curr_x, curr_y
    return inside


def _endpoint_polygon_normalized(item, corners, image_size):
    """Convert GPS endpoint FoV corners to normalized image coordinates."""
    gps_botm_left = item['gps_botm_left']
    gps_top_right = item['gps_top_right']
    width, height = image_size
    polygon = []
    for lat, lon in corners:
        x = (lon - gps_botm_left[1]) / item['lng_ratio']
        y = (gps_top_right[0] - lat) / item['lat_ratio']
        polygon.append((x / width, y / height))
    return polygon


def compute_endpoint_same_ratios(anno_file, label_dir, image_dir):
    """Compute `endpoint_same_ratio` for every instruction in `anno_file`.

    Returns:
        dict[str, float]: mapping `instr_id` (`<map_name>__<route_index>`) to
        `same_class_count / total_endpoint_objects` (0.0 when no objects fall
        inside the endpoint polygon).
    """
    with open(anno_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    entries_cache = {}
    size_cache = {}
    missing_labels = set()
    missing_images = set()
    ratios = {}

    for item in data:
        map_name = str(item.get('map_name'))
        instr_id = f'{map_name}__{item.get("route_index")}'
        gt_corners = item.get('gt_path_corners') or []

        if map_name not in entries_cache:
            entries_cache[map_name] = _load_label_entries(
                os.path.join(label_dir, f'{map_name}.txt')
            )
        entries = entries_cache[map_name]
        if entries is None:
            missing_labels.add(map_name)
            continue

        if map_name not in size_cache:
            size_cache[map_name] = _get_image_size(
                os.path.join(image_dir, f'{map_name}.tif')
            )
        size = size_cache[map_name]
        if size is None:
            missing_images.add(map_name)
            continue

        ep = 0
        same = 0
        if len(gt_corners) >= 1 and len(gt_corners[-1]) >= 3:
            polygon = _endpoint_polygon_normalized(item, gt_corners[-1], size)
            try:
                target_cls = int(item.get('des_object_cls'))
            except (TypeError, ValueError):
                target_cls = None
            xs = [p[0] for p in polygon]
            ys = [p[1] for p in polygon]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            for cls, px, py in entries:
                if px < x0 or px > x1 or py < y0 or py > y1:
                    continue
                if _point_in_polygon((px, py), polygon):
                    ep += 1
                    if target_cls is not None and cls == target_cls:
                        same += 1

        ratios[instr_id] = (same / ep) if ep > 0 else 0.0

    if missing_labels:
        raise FileNotFoundError(
            f'Missing label file(s) under {label_dir}: {", ".join(sorted(missing_labels))}'
        )
    if missing_images:
        raise FileNotFoundError(
            f'Missing map image(s) under {image_dir}: {", ".join(sorted(missing_images))}'
        )
    return ratios


def _balanced_cuts(n):
    """Return cut indices (i, j) splitting n unit-weight items into 3 balanced groups."""
    third = n / 3.0
    best = None
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            s1 = i
            s2 = j - i
            s3 = n - j
            cost = abs(s1 - third) + abs(s2 - third) + abs(s3 - third)
            key = (round(cost, 6), i, j)
            if best is None or key < best:
                best = key
    return best[1], best[2]


def assign_difficulty_tiers(ratios):
    """Assign each instruction to `easy`, `medium`, or `hard`.

    Instructions are sorted by `(ratio, instr_id)` and split into three
    contiguous balanced groups (`sample` mode at instruction granularity).
    """
    if not ratios:
        raise ValueError('No instruction ratios available to build difficulty tiers.')

    ordered = sorted(ratios.items(), key=lambda kv: (kv[1], kv[0]))
    n = len(ordered)
    tiers = {}
    if n < 3:
        for instr_id, _ in ordered:
            tiers[instr_id] = 'medium'
    else:
        cut1, cut2 = _balanced_cuts(n)
        for idx, (instr_id, _) in enumerate(ordered):
            if idx < cut1:
                tiers[instr_id] = 'easy'
            elif idx < cut2:
                tiers[instr_id] = 'medium'
            else:
                tiers[instr_id] = 'hard'

    tier_meta = OrderedDict()
    for tier in TIER_NAMES:
        members = sorted(
            [k for k, t in tiers.items() if t == tier],
            key=lambda k: (ratios[k], str(k)),
        )
        vals = [ratios[k] for k in members]
        tier_meta[tier] = OrderedDict([
            ('num_instructions', len(members)),
            ('num_scenes', len({k.split('__')[0] for k in members})),
            ('ratio_min', float(min(vals)) if vals else None),
            ('ratio_max', float(max(vals)) if vals else None),
        ])
    return tiers, tier_meta


def evaluate_by_difficulty(env, pred_results, anno_file, label_dir, image_dir):
    """Evaluate overall and difficulty-stratified (`easy`/`medium`/`hard`) metrics.

    Returns:
        dict with keys `tier_meta` and `groups` (`all`, `easy`, `medium`, `hard`).
    """
    ratios = compute_endpoint_same_ratios(anno_file, label_dir, image_dir)
    tiers, tier_meta = assign_difficulty_tiers(ratios)

    groups = OrderedDict()
    groups['all'] = list(pred_results.keys())
    for tier in TIER_NAMES:
        groups[tier] = [k for k in pred_results if tiers.get(k) == tier]

    results = OrderedDict()
    for name, keys in groups.items():
        if not keys:
            results[name] = OrderedDict([('n', 0), ('metrics', OrderedDict())])
            continue
        summary, _ = env.eval_metrics({k: pred_results[k] for k in keys})
        metrics = OrderedDict(
            (k, float(summary[k])) for k in METRIC_KEYS if k in summary
        )
        results[name] = OrderedDict([('n', len(keys)), ('metrics', metrics)])

    return OrderedDict([
        ('criterion', 'endpoint_same_ratio'),
        ('tier_meta', tier_meta),
        ('groups', results),
    ])


def format_difficulty_table(split_name, eval_result):
    """Format overall + difficulty-stratified results as a readable ASCII table."""
    lines = [
        f'=== {split_name} (Overall & Difficulty-Stratified: endpoint_same_ratio) ===',
        f'{"Group":<8} {"N":>6} {"SPL":>7} {"SR":>7} {"OSR":>7} {"GP":>9} {"OGP":>9} {"TrajLen":>9} {"GTLen":>8} {"IoU":>7}',
        '-' * 85,
    ]
    groups = eval_result['groups']
    for name in ('all',) + TIER_NAMES:
        g = groups.get(name)
        if not g or not g['metrics']:
            lines.append(f'{name:<8} {0:>6}' + '      -' * 8)
            continue
        m = g['metrics']
        lines.append(
            f'{name:<8} {g["n"]:>6d} '
            f'{m.get("spl", math.nan):>7.2f} '
            f'{m.get("sr", math.nan):>7.2f} '
            f'{m.get("oracle_sr", math.nan):>7.2f} '
            f'{m.get("gp", math.nan):>9.2f} '
            f'{m.get("oracle_gp", math.nan):>9.2f} '
            f'{m.get("lengths", math.nan):>9.2f} '
            f'{m.get("gt_length", math.nan):>8.2f} '
            f'{m.get("iou", math.nan):>7.3f}'
        )
    return '\n'.join(lines)
