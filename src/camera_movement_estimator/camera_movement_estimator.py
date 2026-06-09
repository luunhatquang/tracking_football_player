import pickle
import cv2
import numpy as np
import sys
sys.path.append(".../")
from utils import measure_distance, measure_xy_distance
import os

class CameraMovementEstimator:
    def __init__(self, frame):
        self.minimun_distance = 5
        first_frame_grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask_features = np.zeros_like(first_frame_grayscale)
        mask_features[:,0:20] = 1
        mask_features[:, 900: 1050] = 1
        
        self.lk_params = dict(
            winSize = (15, 15),
            maxLevel = 2,
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        self.features = dict(
            maxCorners = 100,
            qualityLevel = 0.3,
            minDistance = 3,
            blockSize = 7,
            mask = mask_features,
        )
    
    def get_camera_movement(self, frames, read_from_stub = False, stub_path = None):
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path,'rb') as f:
                camera_movement = pickle.load(f)
            return camera_movement
        camera_movement = [[0,0]]*len(frames)
        old_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        old_features = cv2.goodFeaturesToTrack(old_gray, **self.features)
        
        cumulative_x, cumulative_y = 0, 0
        
        for frame_num in range(1, len(frames)):
            frame_gray = cv2.cvtColor(frames[frame_num], cv2.COLOR_BGR2GRAY)
            new_features, _, _ = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, old_features, None, **self.lk_params)
            
            max_distance = 0
            camera_movement_x, camera_movement_y = 0, 0
            for i, (new, old) in enumerate(zip(new_features,old_features)):
                new_features_point = new.ravel()
                old_features_point = old.ravel()
                
                distance = measure_distance(new_features_point, old_features_point)
                if(distance > max_distance):
                    max_distance = distance
                    camera_movement_x, camera_movement_y = measure_xy_distance(old_features_point, new_features_point)
            
            if max_distance > self.minimun_distance:
                cumulative_x += camera_movement_x
                cumulative_y += camera_movement_y
                old_features = cv2.goodFeaturesToTrack(frame_gray, **self.features)
            
            camera_movement[frame_num] = [cumulative_x, cumulative_y]
            old_gray = frame_gray.copy()
        
        if stub_path is not None:
            with open(stub_path,'wb') as f:
                pickle.dump(camera_movement, f)
        
        return camera_movement
    
    def adjust_positions_to_tracks(self, tracks, camera_movement_estimator_per_frame):
        for object, object_tracks in tracks.items():
            for frame_num, track in enumerate(object_tracks):
                for track_id, track_info in track.items():
                    bbox = track_info['bbox']
                    # Tính foot position: điểm chạm mặt sân (tâm cạnh dưới bbox)
                    position = ((bbox[0] + bbox[2]) / 2, bbox[3])
                    camera_movement = camera_movement_estimator_per_frame[frame_num]
                    position_adjusted = (position[0] - camera_movement[0], position[1] - camera_movement[1])
                    tracks[object][frame_num][track_id]['position_adjusted'] = position_adjusted

    def draw_camera_movement(self, frames, camera_movement_per_frames):
        output_frame = []
        
        for frame_num, frame in enumerate(frames):
            frame = frame.copy()
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (500, 100), (255, 255, 255), -1)
            alpha = 0.5
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            
            movement_x, movement_y = camera_movement_per_frames[frame_num]
            
            frame = cv2.putText(frame, f"Camera movement: ({movement_x}, {movement_y})", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            
            output_frame.append(frame)
        
        return output_frame
            
        
                
            
            
        