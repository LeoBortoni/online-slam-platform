import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

def load_json(filepath: Path) -> Any:
    with open(filepath, "r") as f:
        return json.load(f)

def compute_fundamental_matrix(K: np.ndarray, R_q: np.ndarray, t_q: np.ndarray, R_t: np.ndarray, t_t: np.ndarray) -> np.ndarray:
    R_rel = R_t @ R_q.T
    t_rel = t_t - R_rel @ t_q
    t_x = np.array([
        [0.0, -t_rel[2, 0], t_rel[1, 0]],
        [t_rel[2, 0], 0.0, -t_rel[0, 0]],
        [-t_rel[1, 0], t_rel[0, 0], 0.0]
    ])
    E = t_x @ R_rel
    K_inv = np.linalg.inv(K)
    F = K_inv.T @ E @ K_inv
    return F

def compute_symmetric_epipolar_distance(F: np.ndarray, pt1: np.ndarray, pt2: np.ndarray) -> float:
    l2 = F @ pt1
    l1 = F.T @ pt2
    
    d2_den = np.linalg.norm(l2[:2])
    d2 = np.abs(np.dot(pt2, l2)) / d2_den if d2_den > 1e-8 else 0.0
    
    d1_den = np.linalg.norm(l1[:2])
    d1 = np.abs(np.dot(pt1, l1)) / d1_den if d1_den > 1e-8 else 0.0
    
    return (d1 + d2) / 2.0

def evaluate_matches(intrinsics_path: Path, matches_path: Path, threshold: float) -> None:
    intrinsics_data = load_json(intrinsics_path)
    matches_data = load_json(matches_path)
    
    K = np.array([
        [intrinsics_data["fx"], 0.0, intrinsics_data["cx"]],
        [0.0, intrinsics_data["fy"], intrinsics_data["cy"]],
        [0.0, 0.0, 1.0]
    ])
    
    trajectory = {}
    for node in intrinsics_data["trajectory"]:
        trajectory[node["frame_id"]] = {
            "R": np.array(node["R_cw"]),
            "t": np.array(node["t_cw"]).reshape(3, 1)
        }
        
    pair_stats = []
    global_errors = []
    global_total = 0
    global_inliers = 0
    
    print(f"{'Query':<6} | {'Train':<6} | {'Total':<6} | {'Inliers':<8} | {'Precision':<10} | {'Median Err':<10}")
    print("-" * 65)
    
    for pair in matches_data:
        q_id = pair["query_frame"]
        t_id = pair["train_frame"]
        
        if q_id not in trajectory or t_id not in trajectory:
            continue
            
        R_q = trajectory[q_id]["R"]
        t_q = trajectory[q_id]["t"]
        R_t = trajectory[t_id]["R"]
        t_t = trajectory[t_id]["t"]
        
        F = compute_fundamental_matrix(K, R_q, t_q, R_t, t_t)
        
        total_matches = len(pair["matches"])
        if total_matches == 0:
            continue
            
        errors = []
        for match in pair["matches"]:
            pt1 = np.array([match["query"]["x"], match["query"]["y"], 1.0])
            pt2 = np.array([match["train"]["x"], match["train"]["y"], 1.0])
            err = compute_symmetric_epipolar_distance(F, pt1, pt2)
            errors.append(err)
            
        global_errors.extend(errors)
        errors_arr = np.array(errors)
        inliers_count = np.sum(errors_arr <= threshold)
        precision = (inliers_count / total_matches) * 100.0
        median_err = np.median(errors_arr)
        
        global_total += total_matches
        global_inliers += inliers_count
        pair_stats.append({
            "total": total_matches,
            "precision": precision,
            "median": median_err
        })
        
        print(f"{q_id:<6} | {t_id:<6} | {total_matches:<6} | {inliers_count:<8} | {precision:<9.2f}% | {median_err:<9.4f} px")
        
    print("-" * 65)
    
    if not pair_stats:
        print("No valid pairs evaluated.")
        return
        
    avg_matches_per_pair = np.mean([s["total"] for s in pair_stats])
    avg_precision = np.mean([s["precision"] for s in pair_stats])
    global_precision = (global_inliers / global_total) * 100.0 if global_total > 0 else 0.0
    
    global_errors_arr = np.array(global_errors)
    global_mean = np.mean(global_errors_arr)
    global_median = np.median(global_errors_arr)
    global_max = np.max(global_errors_arr)
    global_std = np.std(global_errors_arr)
    
    print("\nGLOBAL STATISTICS:")
    print(f"Epipolar Threshold       : {threshold} px")
    print(f"Total Frame Pairs        : {len(pair_stats)}")
    print(f"Average Matches / Pair   : {avg_matches_per_pair:.2f}")
    print(f"Average Precision / Pair : {avg_precision:.2f}%")
    print(f"Global Inlier Precision  : {global_precision:.2f}%")
    print(f"Total Proposed Matches   : {global_total}")
    print(f"Total True Positives     : {global_inliers}")
    print("-" * 65)
    print(f"Global Mean Error        : {global_mean:.4f} px")
    print(f"Global Median Error      : {global_median:.4f} px")
    print(f"Global Max Error         : {global_max:.4f} px")
    print(f"Global Std Deviation     : {global_std:.4f} px")

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent / "out"
    evaluate_matches(base_dir / "camera_intrinsics.json", base_dir / "matchs_result.json", 1.2)