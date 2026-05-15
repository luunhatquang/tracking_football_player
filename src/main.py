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
        if 1 in tracks['ball'][frame_num]:
            ball_track = tracks['ball'][frame_num][1]['bbox']
            assigned_player = player_assigner.assign_ball_to_player(player_track, ball_track)
            
            if assigned_player != -1:
                tracks["players"][frame_num][assigned_player]["has_ball"] = True
                team_ball_control.append(tracks['players'][frame_num][assigned_player]['team'])
            else:
                team_ball_control.append(team_ball_control[-1] if team_ball_control else None)
        else:
            team_ball_control.append(team_ball_control[-1] if team_ball_control else None)
            
    team_ball_control = np.array(team_ball_control)
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
    save_video(output_video_frames, output_video_path)
    
if __name__ == "__main__":
    main()