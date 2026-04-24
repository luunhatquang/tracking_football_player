import cv2
import numpy as np
import sys
sys.path.append(".../")
from utils import read_video, save_video
from tracker import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import Player_ball_assigner
from camera_movement_estimator import CameraMovementEstimator



def main():
    # Read video
    video_frames = read_video("/Users/luuquang/Desktop/CV/src/input_videos/B1606b0e6_1 (33).mp4")
    
    tracker = Tracker('/Users/luuquang/Desktop/CV/src/models/best (2).pt')
    tracks = tracker.get_object_track(video_frames, read_from_stub = True, 
                                      stub_path = "/Users/luuquang/Desktop/CV/src/input_videos/tracks.pkl")
    
    camera_movement_estimator = CameraMovementEstimator(video_frames[0])
    camera_movement_per_frames = camera_movement_estimator.get_camera_movement(video_frames, 
                                                                               read_from_stub = False, 
                                                                                stub_path = "/Users/luuquang/Desktop/CV/src/input_videos/camera_movement.pkl")
    
    tracks["ball"] = tracker.interpolate_ball_positions(tracks["ball"])
    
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
        ball_track = tracks['ball'][frame_num][1]['bbox']
        assigned_player = player_assigner.assign_ball_to_player(player_track, ball_track)
        
        if assigned_player != -1:
            tracks["players"][frame_num][assigned_player]["has_ball"] = True
            team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
        else:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else None)
            
    team_ball_control = np.array(team_ball_control)
   
            
        
    #Draw tracks on video frames
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
    
    #Draw camera movement on already-annotated frames
    output_video_frames = camera_movement_estimator.draw_camera_movement(output_video_frames, camera_movement_per_frames)
    #Save video
    save_video(output_video_frames, "/Users/luuquang/Desktop/CV/src/output_videos/08fd33_4_output.mp4")
    
    
if __name__ == "__main__":
    main()