import argparse

import cv2
from ultralytics import YOLO


def parse_arguments():
    parser = argparse.ArgumentParser(description="Render detections of a trained YOLO model into a video.")

    parser.add_argument("-m", "--model", type=str, required=True, help="Path to the trained YOLO model (best.pt).")
    parser.add_argument("-v", "--video", type=str, required=True, help="Path to the input video file.")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to the output video file.")

    return parser.parse_args()


def render_video(model: YOLO, video_path: str, output_path: str) -> None:
    # TODO: Read the input video frame by frame, run the model on every frame,
    #       draw the detections (bounding box, class name and confidence)
    #       and write the frames into the output video.
    #       The output video should have the same resolution and frame rate as the input video.
    pass


def main():
    args = parse_arguments()

    model = ... # TODO: Load your model

    render_video(
        model=model,
        video_path=args.video,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
