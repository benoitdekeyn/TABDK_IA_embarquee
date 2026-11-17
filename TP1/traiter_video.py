from pathlib import Path

import cv2 as cv

from traiter_image import traiter_frame


VIDEO_PATH = Path(__file__).resolve().parent / "assets" / "video-balle-tennis_2Mo.mp4"
FRAME_SIZE = (192, 320)


def main():
    cap = cv.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Impossible d'ouvrir la video : {VIDEO_PATH}")

    video_fps = cap.get(cv.CAP_PROP_FPS)
    if video_fps <= 0:
        cap.release()
        raise RuntimeError("Impossible de determiner la frequence de la video.")

    frame_delay_ms = max(1, int(round(1000 / video_fps)))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv.resize(frame, FRAME_SIZE, interpolation=cv.INTER_AREA)
            processed_frame = traiter_frame(frame)
            cv.imshow("Detection de balle - video", processed_frame)
            if cv.waitKey(frame_delay_ms) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()
