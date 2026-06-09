import cv2
import sys
sys.path.append('../')
from utils import measure_distance, get_foot_position

class SpeedDistanceEstimator:
    def __init__(self,):
        self.frame_window = 5
        self.frame_rate = 24

    def add_speed_and_distance_to_tracks(self, tracks):
        total_distance={}

        for object, object_tracks in tracks.items():
            if object == "ball" or object == "referees":
                continue
            number_of_frame = len(object_tracks)
            for frame_num in range(0,number_of_frame,self.frame_window):
                last_frame = min(frame_num + self.frame_window, number_of_frame - 1)
                for track_id, _ in object_tracks[frame_num].items():
                    if(track_id not in object_tracks[last_frame]):
                        continue

                    start_position = object_tracks[frame_num][track_id]["position_transformed"]
                    end_position = object_tracks[last_frame][track_id]["position_transformed"]

                    if start_position is None or end_position is None:
                        continue
                    distance = measure_distance(start_position, end_position)
                    time_elapsed = (last_frame - frame_num) / self.frame_rate
                    if time_elapsed == 0:
                        continue
                    speed = (distance / time_elapsed) * 3.6
                    if object not in total_distance:
                        total_distance[object] = {}
                    if track_id not in total_distance[object]:
                        total_distance[object][track_id] = 0
                    total_distance[object][track_id] += distance
                    
                    for frame_num_batch in range(frame_num, last_frame + 1):
                        if track_id not in object_tracks[frame_num_batch]:
                            continue
                        tracks[object][frame_num_batch][track_id]["speed"] = speed
                        tracks[object][frame_num_batch][track_id]["distance"] = total_distance[object][track_id]
                     
    def draw_speed_and_distance(self, video_frames, tracks):
        output_frame =[]
        for frame_num, frame in enumerate(video_frames):
            for object, object_tracks in tracks.items():
                if object == "ball" or object == "referees":
                    continue
                for track_id, track_info in object_tracks[frame_num].items():
                    if 'speed' not in track_info:
                        continue
                    speed = track_info.get("speed", None)
                    distance = track_info.get("distance", None)
                    if speed is None or distance is None:
                        continue
                    bbox = track_info['bbox']
                    position = get_foot_position(bbox)
                    position = list(position)
                    position[1] += 40
                    position = tuple(map(int, position))
                    cv2.putText(frame, f"{speed:.2f} km/h", position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.putText(frame, f"{distance:.1f} m", (position[0], position[1] + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)

            output_frame.append(frame)
        return output_frame