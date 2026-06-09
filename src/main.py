import cv2
import numpy as np
import sys
import os

REPO_PATH = "/kaggle/working/tracking_football_player"
sys.path.append(REPO_PATH)

from utils import read_video, save_video
from tracker import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import Player_ball_assigner
from camera_movement_estimator import CameraMovementEstimator
from view_transformer import ViewTransformer
from speed_distance_estimator import SpeedDistanceEstimator

def main():
    input_video_path = "/kaggle/working/tracking_football_player/src/input_videos/08fd33_4.mp4" 
    model_path = "/kaggle/working/tracking_football_player/src/models/best (2).pt"
    stub_path = ""
    output_video_path = "/kaggle/working/output_3.mp4"

    video_frames = read_video(input_video_path)
    
    tracker = Tracker(model_path)
    tracks = tracker.get_object_track(video_frames, 
                                      read_from_stub=False, 
                                      stub_path=stub_path)
    
    # Ước tính và bù trừ chuyển động camera
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frame = camera_movement_estimator.get_camera_movement(
        video_frames,
        read_from_stub=False,
        stub_path=None
    )
    camera_movement_estimator.adjust_positions_to_tracks(tracks, camera_movement_per_frame)
    
    # Nội suy vị trí bóng (lấp frame trống bằng vị trí gần nhất)
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])
    
    # Ước tính tọa độ thực tế bằng ViewTransformer
    homography_dir = "/kaggle/working/external/cams_out/test"
    if not os.path.exists(homography_dir):
        homography_dir = "external/cams_out/test"
    if not os.path.exists(homography_dir):
        homography_dir = "src/external/cams_out/test"
    if not os.path.exists(homography_dir):
        # default to local project directory
        homography_dir = "./src/external/soccersegcal/cams_out/test"
        
    view_transformer = ViewTransformer(homography_dir=homography_dir)
    view_transformer.add_transformed_position_to_tracks(tracks)
    
    # Ước tính vận tốc và quãng đường chạy
    speed_distance_estimator = SpeedDistanceEstimator()
    speed_distance_estimator.add_speed_and_distance_to_tracks(tracks)
    
    team_assigner = TeamAssigner()
    team_assigner.assign_team_color(video_frames[0], tracks["players"][0])
    
    team_ball_control = []
    
    for frame_num, player_track in enumerate(tracks["players"]):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num], 
                                                 track["bbox"],
                                                 player_id)
            tracks["players"][frame_num][player_id]["team"] = team
            tracks["players"][frame_num][player_id]["team_color"] = team_assigner.team_colors[team]
            
    player_assigner = Player_ball_assigner()
    for frame_num, player_track in enumerate(tracks["players"]):
        if 1 in tracks['ball'][frame_num]:
            ball_bbox = tracks['ball'][frame_num][1]['bbox']
            assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)
            
            if assigned_player != -1:
                tracks["players"][frame_num][assigned_player]["has_ball"] = True
                team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
            else:
                team_ball_control.append(team_ball_control[-1] if team_ball_control else None)
        else:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else None)
            
    team_ball_control = np.array(team_ball_control)

    # Vẽ annotations lên video
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
    
    # Vẽ thông tin chuyển động camera lên video
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames, camera_movement_per_frame)
    
    # Vẽ thông tin tốc độ và quãng đường chạy lên video
    output_video_frames = speed_distance_estimator.draw_speed_and_distance(output_video_frames, tracks)
    
    save_video(output_video_frames, output_video_path)
    
if __name__ == "__main__":
    main()