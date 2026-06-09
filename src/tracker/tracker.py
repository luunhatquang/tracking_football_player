from ultralytics import YOLO
import supervision as sv
import pickle
import os
import sys
import cv2
import numpy as np

sys.path.append(".../")
from utils import get_center_of_bbox, get_bbox_width

class Tracker:
    # Khai báo loại mô hình và loại tracker
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
    # Nội suy vị trí bóng bằng phương pháp tuyến tính (linear interpolation)
    def interpolate_ball_positions(self, ball_positions, camera_movement=None):
        # Trích xuất bboxes
        bboxes = []
        for frame_idx, frame_ball in enumerate(ball_positions):
            if 1 in frame_ball and frame_ball[1].get("bbox") is not None:
                x1, y1, x2, y2 = frame_ball[1]["bbox"]
                if camera_movement is not None:
                    # Chuyển về hệ tọa độ tĩnh của frame đầu tiên bằng cách trừ đi chuyển động camera
                    dx, dy = camera_movement[frame_idx]
                    x1, y1, x2, y2 = x1 - dx, y1 - dy, x2 - dx, y2 - dy
                bboxes.append([x1, y1, x2, y2])
            else:
                bboxes.append(None)
        
        # Nếu không tìm thấy bóng ở bất kỳ frame nào
        first_valid = next((idx for idx, bbox in enumerate(bboxes) if bbox is not None), None)
        if first_valid is None:
            return ball_positions
            
        valid_indices = [idx for idx, bbox in enumerate(bboxes) if bbox is not None]
        interpolated_bboxes = bboxes.copy()
        
        # Thực hiện nội suy tuyến tính giữa các điểm phát hiện được
        for i in range(len(valid_indices) - 1):
            start_idx = valid_indices[i]
            end_idx = valid_indices[i+1]
            
            start_bbox = bboxes[start_idx]
            end_bbox = bboxes[end_idx]
            
            num_frames = end_idx - start_idx
            for j in range(1, num_frames):
                curr_idx = start_idx + j
                t = j / num_frames
                
                x1 = start_bbox[0] + t * (end_bbox[0] - start_bbox[0])
                y1 = start_bbox[1] + t * (end_bbox[1] - start_bbox[1])
                x2 = start_bbox[2] + t * (end_bbox[2] - start_bbox[2])
                y2 = start_bbox[3] + t * (end_bbox[3] - start_bbox[3])
                
                interpolated_bboxes[curr_idx] = [x1, y1, x2, y2]
                
        # Ghi đè ngược lại và chuyển về tọa độ camera động nếu cần để vẽ
        smoothed_ball_positions = []
        for frame_idx, bbox in enumerate(interpolated_bboxes):
            if frame_idx < first_valid:
                smoothed_ball_positions.append({})
            else:
                if bbox is not None:
                    final_bbox = bbox.copy()
                    if camera_movement is not None:
                        # Khôi phục về hệ tọa độ camera động hiện tại để vẽ
                        dx, dy = camera_movement[frame_idx]
                        final_bbox = [final_bbox[0] + dx, final_bbox[1] + dy, final_bbox[2] + dx, final_bbox[3] + dy]
                    smoothed_ball_positions.append({1: {"bbox": final_bbox}})
                else:
                    # Forward-fill cho các frame ở cuối sau valid detection cuối cùng
                    last_valid_idx = valid_indices[-1]
                    last_bbox = bboxes[last_valid_idx].copy()
                    if camera_movement is not None:
                        dx, dy = camera_movement[frame_idx]
                        last_bbox = [last_bbox[0] + dx, last_bbox[1] + dy, last_bbox[2] + dx, last_bbox[3] + dy]
                    smoothed_ball_positions.append({1: {"bbox": last_bbox}})

        return smoothed_ball_positions
    
    #Detect object
    def detect_frames(self, frames):
        batch_size = 40
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size], conf = 0.1, device = [0,1], max_det = 50, imgsz = 1024)
            detections += detections_batch
        return detections 
    
    #Theo dõi đối tượng
    def get_object_track(self, frames, read_from_stub = False, stub_path = None):
        #Check xem video đã được tính toán từ trước chưa
        if read_from_stub and stub_path is not None and os.path.exists(stub_path):
            with open(stub_path,'rb') as f:
                tracks = pickle.load(f)
            return tracks
        
        detections = self.detect_frames(frames)
        
        tracks = {
            "players" : [],
            "referees" : [],
            "ball" : []
        }
        for frame_num, detection in enumerate(detections):
            cls_name = detection.names
            cls_name_inv = {v: k for k, v in cls_name.items()}
            
            #Chuyển sang format superviosn
            detection_supervision = sv.Detections.from_ultralytics(detection)
            
            #Chuyển goalkeeper -> player 
            
            for object_ind, class_id in enumerate(detection_supervision.class_id):
                if cls_name[class_id] == "goalkeeper":
                    detection_supervision.class_id[object_ind] = cls_name_inv["player"]
                    
            #Track objects
            detection_with_track = self.tracker.update_with_detections(detection_supervision)
            tracks["players"].append({})
            tracks["referees"].append({})
            tracks["ball"].append({})
            
            #Đánh track_id-bbox cho players, refeeres
            for frame_detection in detection_with_track:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                track_id = frame_detection[4]
                
                if cls_id == cls_name_inv["player"]:
                    tracks["players"][frame_num][track_id] = {"bbox" : bbox}
                
                if cls_id == cls_name_inv["referee"]:
                    tracks["referees"][frame_num][track_id] = {"bbox" : bbox}

            #Đánh nhãn + bbox cho ball 
            prev_ball_position = None
            for j in range(frame_num - 1, max(frame_num - 10, -1), -1):
                if 1 in tracks["ball"][j]:
                    prev_bbox = tracks["ball"][j][1]["bbox"]
                    prev_ball_position = get_center_of_bbox(prev_bbox)
                    break

            if (frame_num > 0 and 1 in tracks["ball"][frame_num - 1]):
                prev_ball_position = tracks["ball"][frame_num - 1][1]['bbox']
                prev_ball_position = get_center_of_bbox(prev_ball_position)
            
            ball_detections = []
            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                conf = float(frame_detection[2])
                
                if cls_id == cls_name_inv["ball"]:
                    ball_detections.append((bbox, conf))
            
            if (len(ball_detections) == 1):
                bbox = ball_detections[0][0]
                if (prev_ball_position is not None):
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                    
                    dist = ((cx - prev_ball_position[0])**2 + (cy - prev_ball_position[1])**2)**0.5
                    if dist < 75:
                        tracks["ball"][frame_num][1] = {"bbox" : ball_detections[0][0], "conf": ball_detections[0][1]}
                else:
                    tracks["ball"][frame_num][1] = {"bbox" : ball_detections[0][0], "conf": ball_detections[0][1]}    
            elif len(ball_detections) > 1:
                if (prev_ball_position is not None):
                    best = min(ball_detections, key=lambda d: (
                        ((d[0][0] + d[0][2])/2 - prev_ball_position[0]) ** 2 +
                        ((d[0][1] + d[0][3])/2 - prev_ball_position[1]) ** 2
                    ))
                else:
                    best = max(ball_detections, key=lambda d: d[1])

                tracks["ball"][frame_num][1] = {"bbox": best[0]}

                    
        if stub_path is not None:
            with open(stub_path,'wb') as f:
                pickle.dump(tracks, f)
        
        return tracks
            
    def draw_ellipse(self, frame, bbox, color, track_id=None):
        y2 = int(bbox[3])
        x_center, _ = get_center_of_bbox(bbox)
        width = get_bbox_width(bbox)
        cv2.ellipse(frame,
                    center = (x_center, y2),
                    axes = (int(width), int(width * 0.35)),
                    angle = 0,
                    startAngle = -45, 
                    endAngle = 235,
                    color = color,
                    thickness = 2, 
                    lineType = cv2.LINE_4,
                    )
        rectangle_width = 40
        rectangle_height = 20
        x1_rectangle = x_center - rectangle_width // 2
        x2_rectangle = x_center + rectangle_width // 2
        y1_rectangle = (y2 - width // 2) + 15
        y2_rectangle = (y2 + width // 2) + 15
        
        if (track_id is not None):
            cv2.rectangle(frame, 
                          (int(x1_rectangle), int(y1_rectangle)),
                          (int(x2_rectangle), int(y2_rectangle)),
                          color,
                          -1,)
            x1_text = x1_rectangle + 12
            y1_text = y1_rectangle + 15
            if track_id > 99:
                x1_text -= 10
            
            cv2.putText(
                frame,
                f"{track_id}",
                (int(x1_text), int(y1_text)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
            )
            
        
        return frame
    
    def draw_traingle(self, frame, bbox, color):
        y = int(bbox[1])
        x, _ = get_center_of_bbox(bbox)

        triangle_points = np.array([
            [x, y],           
            [x - 12, y - 20], 
            [x + 12, y - 20], 
        ])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0, 0, 0), 2)
        
        return frame
    
    def draw_team_ball_control(self, frame, frame_num, team_ball_control):
        overlay = frame.copy()
        cv2.rectangle(overlay, (1350, 850), (1900, 970), (255, 255, 255), -1)
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        team_ball_control_till_frame = team_ball_control[:frame_num + 1]
        
        team_1_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 1].shape[0]
        team_2_num_frames = team_ball_control_till_frame[team_ball_control_till_frame == 2].shape[0]
        total_control_frames = team_1_num_frames + team_2_num_frames
        if total_control_frames == 0:
            team_1 = 0
            team_2 = 0
        else:
            team_1 = team_1_num_frames / total_control_frames
            team_2 = team_2_num_frames / total_control_frames
        
        cv2.putText(frame,
                    f"Team 1 Ball Control: {team_1:.2%}",
                    (1400, 900),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 0),
                    2,
        )
        cv2.putText(frame,
                    f"Team 2 Ball Control: {team_2:.2%}",
                    (1400, 950),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 0),
                    2,
        )
        return frame

    def draw_annotations(self, video_frames, tracks, team_ball_control):
        output_video_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame = frame.copy()
            
            player_dict = tracks["players"][frame_num]
            ball_dict = tracks["ball"][frame_num]
            referee_dict = tracks["referees"][frame_num]
            
            #Vẽ bbox cho player dựa trên màu áo
            for track_id, player in player_dict.items():
                color =player.get("team_color", (0, 0, 255))
                frame = self.draw_ellipse(frame, player["bbox"], color, track_id)
                if player.get("has_ball", False):
                    frame = self.draw_traingle(frame, player["bbox"], (255, 255, 0))
                
            #Vẽ bbox cho referee 
            for _, referee in referee_dict.items():
                frame = self.draw_ellipse(frame, referee["bbox"], (0, 255, 255))
                
            # Vẽ bbox cho ball
            for track_id, ball in ball_dict.items():
                if isinstance(ball, dict):
                    bbox = ball.get("bbox")
                else:
                    bbox = ball  

                if bbox is not None:
                    frame = self.draw_traingle(frame, bbox, (255, 0, 0))
            
            # Vẽ team-control 
            frame = self.draw_team_ball_control(frame, frame_num, team_ball_control)
            
            output_video_frames.append(frame)
            
        return output_video_frames
                
        
        