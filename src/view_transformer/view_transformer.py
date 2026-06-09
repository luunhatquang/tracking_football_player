import numpy as np 
import cv2
from pathlib import Path

class ViewTransformer():
    def __init__(self, homography_dir=None):
        self.homography_dir = Path(homography_dir) if homography_dir else None
        self.homographies = {}
        self.homography_cache = {}
        
        # Load all available homographies in directory
        if self.homography_dir and self.homography_dir.exists():
            for f in self.homography_dir.glob("H_*.npy"):
                try:
                    # extract number from H_00001.npy -> 1
                    num = int(f.stem.split('_')[1])
                    self.homographies[num] = f
                except (IndexError, ValueError):
                    pass
            if self.homographies:
                print(f"Loaded {len(self.homographies)} homography templates from {self.homography_dir}")
        
        # Fallback static parameters
        court_width = 68
        court_length = 23.32

        self.pixel_vertices = np.array([[110, 1035], 
                               [265, 275], 
                               [910, 260], 
                               [1640, 915]])
        
        self.target_vertices = np.array([
            [0, court_width],
            [0, 0],
            [court_length, 0],
            [court_length, court_width]
        ])

        self.pixel_vertices = self.pixel_vertices.astype(np.float32)
        self.target_vertices = self.target_vertices.astype(np.float32)

        self.persepctive_trasnformer = cv2.getPerspectiveTransform(self.pixel_vertices, self.target_vertices)

    def get_homography_for_frame(self, frame_num):
        target_num = frame_num + 1
        if not self.homographies:
            return None
            
        closest_key = min(self.homographies.keys(), key=lambda k: abs(k - target_num))
        if closest_key not in self.homography_cache:
            H_path = self.homographies[closest_key]
            self.homography_cache[closest_key] = np.load(H_path)
            
        return self.homography_cache[closest_key]

    def transform_point(self, point, frame_num=None):
        H = None
        if frame_num is not None:
            H = self.get_homography_for_frame(frame_num)
            
        if H is None:
            p = (int(point[0]), int(point[1]))
            is_inside = cv2.pointPolygonTest(self.pixel_vertices, p, False) >= 0 
            if not is_inside:
                return None

            reshaped_point = point.reshape(-1, 1, 2).astype(np.float32)
            transformed_point = cv2.perspectiveTransform(reshaped_point, self.persepctive_trasnformer)
            return transformed_point.reshape(-1, 2)
            
        # Verify denominator w to avoid division by zero or points behind camera
        u, v = point[0], point[1]
        w = H[2, 0] * u + H[2, 1] * v + H[2, 2]
        if abs(w) <= 1e-5:
            return None
            
        reshaped_point = point.reshape(-1, 1, 2).astype(np.float32)
        transformed_point = cv2.perspectiveTransform(reshaped_point, H)
        return transformed_point.reshape(-1, 2)

    def add_transformed_position_to_tracks(self, tracks):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    position = track_info['position_adjusted']
                    position = np.array(position)
                    position_transformed = self.transform_point(position, frame_num=frame_num)
                    if position_transformed is not None:
                        position_transformed = position_transformed.squeeze().tolist()
                    tracks[object][frame_num][track_id]['position_transformed'] = position_transformed