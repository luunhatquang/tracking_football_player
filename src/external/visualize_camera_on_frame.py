import json
from pathlib import Path
import cv2
from sncalib.camera import Camera

class visualize_camera_on_frame():
    def draw_camera(frame_path, camera_json_path, out_path):
        image = cv2.imread(frame_path)
        camera = Camera()
        camera.from_json_parameters(json.load(open(camera_json_path)))
        camera.draw_picth(image, out_path)
        cv2.imwrite(out_path, image)

    if __name__ == "__main__":
        visualize_camera_on_frame.draw_camera(
            frame_path="/kaggle/working/src/frames/00001.jpg",
            camera_json_path="/kaggle/working/src/external/cams_out/test/camera_1.json",
            out_path="/kaggle/working/src/external/cams_out/test/camera_1_on_frame.jpg",
        )