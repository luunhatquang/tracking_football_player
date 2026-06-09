import json
from pathlib import Path
import cv2
import numpy as np
from sncalib.camera import Camera

def camera_to_homography(camera_json_path):
    camera = Camera()
    with open(camera_json_path, 'r') as f:
        camera.from_json_parameters(json.load(f))
    
    pitch_length = 105.0
    pitch_width = 68.0
    
    world_corners = [
        [-pitch_length/2.0, -pitch_width/2.0, 0.0],
        [pitch_length/2.0, -pitch_width/2.0, 0.0],
        [pitch_length/2.0, pitch_width/2.0, 0.0],
        [-pitch_length/2.0, pitch_width/2.0, 0.0]
    ]
    
    dst_points = [
        [0.0, 0.0],
        [pitch_length, 0.0],
        [pitch_length, pitch_width],
        [0.0, pitch_width]
    ]
    
    src_points = []
    valid_dst_points = []
    
    for pt3d, dst in zip(world_corners, dst_points):
        projected = camera.project_point(np.array(pt3d))
        if projected[2] != 0.0:
            src_points.append(projected[:2])
            valid_dst_points.append(dst)
            
    if len(src_points) < 4:
        src_points = []
        valid_dst_points = []
        xs = np.linspace(-pitch_length/2.0, pitch_length/2.0, 11)
        ys = np.linspace(-pitch_width/2.0, pitch_width/2.0, 11)
        for x in xs:
            for y in ys:
                pt3d = np.array([x, y, 0.0])
                projected = camera.project_point(pt3d)
                if projected[2] != 0.0:
                    src_points.append(projected[:2])
                    valid_dst_points.append([x + pitch_length/2.0, y + pitch_width/2.0])
                    
    if len(src_points) >= 4:
        src_points = np.array(src_points, dtype=np.float32)
        valid_dst_points = np.array(valid_dst_points, dtype=np.float32)
        H, _ = cv2.findHomography(src_points, valid_dst_points)
        return H
    else:
        raise ValueError(f"Could not find at least 4 valid projected points for {camera_json_path}")

def convert_all_cams(cams_dir, out_dir):
    cams_dir = Path(cams_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    camera_files = sorted(cams_dir.glob("camera_*.json"))
    if not camera_files:
        print(f"No camera json files found in {cams_dir}")
        return
        
    print(f"Found {len(camera_files)} camera json files. Processing...")
    
    for cam_path in camera_files:
        try:
            H = camera_to_homography(cam_path)
            h_filename = cam_path.name.replace("camera_", "H_").replace(".json", ".npy")
            h_path = out_dir / h_filename
            np.save(h_path, H)
            print(f"Saved homography to {h_path}")
        except Exception as e:
            print(f"Failed to process {cam_path}: {e}")

if __name__ == "__main__":
    convert_all_cams(
        cams_dir="/kaggle/working/external/cams_out/test",
        out_dir="/kaggle/working/external/cams_out/test"
    )