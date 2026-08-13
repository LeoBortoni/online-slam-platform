import json
import cv2
import numpy as np
from pathlib import Path

def main() -> None:
    out_dir = Path(__file__).resolve().parent / "out"
    intrinsics_path = out_dir / "camera_intrinsics.json"
    json_path = out_dir / "f_obs" / "frames_observations0.json"
    output_path = out_dir / "f_obs" / "observations_video0.mp4"
    fps = 30

    with open(intrinsics_path, "r") as f:
        intrinsics = json.load(f)
        
    width = int(intrinsics["width"])
    height = int(intrinsics["height"])

    with open(json_path, "r") as f:
        frames_data = json.load(f)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(str(output_path), fourcc, float(fps), (width, height))

    for frame_item in frames_data:
        frame_image = np.zeros((height, width, 3), dtype=np.uint8)
        observations = frame_item.get("observations", [])
        
        feature_dict = {}
        for obs in observations:
            fid = obs["feature_id"]
            if fid not in feature_dict:
                feature_dict[fid] = []
            feature_dict[fid].append((int(obs["x"]), int(obs["y"])))

        for fid, pts in feature_dict.items():
            if len(pts) == 4:
                pts_array = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame_image, [pts_array], True, (255, 255, 255), 1)
                
                for pt in pts:
                    cv2.circle(frame_image, pt, 2, (255, 255, 255), -1)

        video_writer.write(frame_image)

    video_writer.release()

if __name__ == "__main__":
    main()