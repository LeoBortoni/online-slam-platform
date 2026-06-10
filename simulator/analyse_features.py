import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional

def load_json(filepath: Path) -> Any:
    with open(filepath, "r") as f:
        return json.load(f)

def build_gt_map(gt_data: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    return {frame["frame_id"]: frame["observations"] for frame in gt_data}

def find_closest_gt_id(
    x: float, y: float, gt_obs: List[Dict[str, Any]], threshold: float
) -> Optional[int]:
    min_dist = float("inf")
    best_id = None

    for obs in gt_obs:
        dist = math.hypot(x - obs["u"], y - obs["v"])
        if dist < min_dist:
            min_dist = dist
            best_id = obs["id"]

    if min_dist <= threshold:
        return best_id
    return None

def evaluate_detections(
    detections_filepath: Path, gt_map: Dict[int, List[Dict[str, Any]]], px_threshold: float
) -> None:
    det_data = load_json(detections_filepath)
    total_gt = 0
    total_det = 0
    total_tp = 0

    print(f"{'Frame':<6} | {'GT Count':<10} | {'Detected':<10} | {'TP':<6} | {'FP':<6} | {'FN':<6} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 85)

    for frame_data in det_data:
        frame_id = frame_data["frame_id"]
        if frame_id not in gt_map:
            continue

        gt_obs = gt_map[frame_id]
        detected_pts = frame_data["keypoints"]

        tp_set = set()
        fp = 0

        for pt in detected_pts:
            gt_id = find_closest_gt_id(pt["x"], pt["y"], gt_obs, px_threshold)
            if gt_id is not None and gt_id not in tp_set:
                tp_set.add(gt_id)
            else:
                fp += 1

        tp = len(tp_set)
        fn = len(gt_obs) - tp

        precision = (tp / len(detected_pts)) * 100.0 if detected_pts else 0.0
        recall = (tp / len(gt_obs)) * 100.0 if gt_obs else 0.0

        total_gt += len(gt_obs)
        total_det += len(detected_pts)
        total_tp += tp

        print(f"{frame_id:<6} | {len(gt_obs):<10} | {len(detected_pts):<10} | {tp:<6} | {fp:<6} | {fn:<6} | {precision:<9.2f}% | {recall:<9.2f}%")

    print("-" * 85)
    global_precision = (total_tp / total_det) * 100.0 if total_det > 0 else 0.0
    global_recall = (total_tp / total_gt) * 100.0 if total_gt > 0 else 0.0
    print("\nGLOBAL DETECTION STATISTICS:")
    print(f"Total Expected Features : {total_gt}")
    print(f"Total Detected Features : {total_det}")
    print(f"Total True Positives    : {total_tp}")
    print(f"Global Precision        : {global_precision:.2f}%")
    print(f"Global Recall           : {global_recall:.2f}%\n")


def calculate_expected_matches(
    query_obs: List[Dict[str, Any]], train_obs: List[Dict[str, Any]]
) -> int:
    query_ids = {obs["id"] for obs in query_obs}
    train_ids = {obs["id"] for obs in train_obs}
    return len(query_ids.intersection(train_ids))

def evaluate_matches(
    matches_filepath: Path, gt_map: Dict[int, List[Dict[str, Any]]], px_threshold: float
) -> None:
    matches_data = load_json(matches_filepath)

    total_expected = 0
    total_proposed = 0
    total_true_positives = 0

    print(f"{'Query':<6} | {'Train':<6} | {'Expected':<10} | {'Proposed':<10} | {'TP':<6} | {'FP':<6} | {'Precision':<10} | {'Recall':<10}")
    print("-" * 85)

    for pair in matches_data:
        query_id = pair["query_frame"]
        train_id = pair["train_frame"]

        if query_id not in gt_map or train_id not in gt_map:
            continue

        query_obs = gt_map[query_id]
        train_obs = gt_map[train_id]

        expected_count = calculate_expected_matches(query_obs, train_obs)
        proposed_count = len(pair["matches"])

        true_positives = 0
        false_positives = 0

        for match in pair["matches"]:
            qx = match["query"]["x"]
            qy = match["query"]["y"]
            tx = match["train"]["x"]
            ty = match["train"]["y"]

            q_gt_id = find_closest_gt_id(qx, qy, query_obs, px_threshold)
            t_gt_id = find_closest_gt_id(tx, ty, train_obs, px_threshold)

            if q_gt_id is not None and t_gt_id is not None and q_gt_id == t_gt_id:
                true_positives += 1
            else:
                false_positives += 1

        precision = (true_positives / proposed_count) * 100.0 if proposed_count > 0 else 0.0
        recall = (true_positives / expected_count) * 100.0 if expected_count > 0 else 0.0

        total_expected += expected_count
        total_proposed += proposed_count
        total_true_positives += true_positives

        print(f"{query_id:<6} | {train_id:<6} | {expected_count:<10} | {proposed_count:<10} | {true_positives:<6} | {false_positives:<6} | {precision:<9.2f}% | {recall:<9.2f}%")

    print("-" * 85)

    global_precision = (total_true_positives / total_proposed) * 100.0 if total_proposed > 0 else 0.0
    global_recall = (total_true_positives / total_expected) * 100.0 if total_expected > 0 else 0.0

    print("\nGLOBAL MATCH STATISTICS:")
    print(f"Total Expected Matches : {total_expected}")
    print(f"Total Proposed Matches : {total_proposed}")
    print(f"Total True Positives   : {total_true_positives}")
    print(f"Global Precision       : {global_precision:.2f}%")
    print(f"Global Recall          : {global_recall:.2f}%\n")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent / "out"
    matches_file = out_dir / "matchs_result.json"
    detections_file = out_dir / "detected_features.json"
    gt_file = out_dir / "perfect_tracks.json"

    if not gt_file.exists():
        print(f"Error: Ground truth file missing at {gt_file}")
        exit(1)

    gt_map = build_gt_map(load_json(gt_file))
    threshold = 12.0

    if detections_file.exists():
        print("\n" + "="*85)
        print("EVALUATING DETECTIONS")
        print("="*85)
        evaluate_detections(detections_file, gt_map, threshold)
    else:
        print(f"Warning: Detections file missing at {detections_file}. Skipping detection evaluation.")

    if matches_file.exists():
        print("\n" + "="*85)
        print("EVALUATING MATCHES")
        print("="*85)
        evaluate_matches(matches_file, gt_map, threshold)
    else:
        print(f"Warning: Match file missing at {matches_file}. Skipping match evaluation.")