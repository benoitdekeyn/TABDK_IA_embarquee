# -*- coding: utf-8 -*-
"""
TP 2 - Détection d'objet en direct avec un modèle YOLOv8 entraîné.

Réutilise les lecteurs du TP1 (`player_video.py` et `player_live_camera.py`)
pour lancer l'inférence soit sur une vidéo locale, soit sur le flux caméra IP.

Exemples d'utilisation :
    python TP2/utilisation_du_modele.py
    python TP2/utilisation_du_modele.py --source video
    python TP2/utilisation_du_modele.py --source camera
"""

import argparse
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent # dossier TP2
REPO_DIR = BASE_DIR.parent
TP1_SCRIPTS_DIR = REPO_DIR / "TP1" / "scripts_python"

if str(TP1_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(TP1_SCRIPTS_DIR))

import player_live_camera as camera
import player_video as video

# --- Configuration générale ---
SOURCE = "video"  # "video" ou "camera"
MODEL_PATH = BASE_DIR / "runs" / "detect" / "train-6" / "weights" / "best.pt"
IMGSZ = [224, 224]
CONF_THRESHOLD = 0.5

# --- Paramètres source vidéo ---
VIDEO_PATH = str(REPO_DIR / "TP1" / "assets" / "video-balle-tennis.mp4")
FRAME_SIZE = (405, 720)
FRAME_RATE = 24
TIME_INTERVAL = [0, 30]

# --- Paramètres source caméra IP ---
CAMERA_IP = "192.168.220.187"
CAMERA_PORT = 6767
CAMERA_USER = "tabdk"
CAMERA_PASSWORD = "ThibaultBenoit67"
CAMERA_HTTPS = True


def traiter_une_frame(frame, model):
    """Exécute la prédiction YOLOv8 sur `frame` et retourne l'image annotée."""
    results = model.predict(frame, imgsz=IMGSZ, conf=CONF_THRESHOLD, verbose=False)

    res_plotted = frame
    if len(results) > 0:
        for r in results:
            res_plotted = r.plot()
            box = r.boxes.cpu()
            box_sz = box.xyxy.numpy()
            if box_sz.size != 0:
                # cv2.circle(res_plotted, (x, y), 4, (0, 0, 255), -1)  # centre de l'objet
                # cv2.line(res_plotted, (x, y), (xim, yim), (255, 0, 0), 2)  # vecteur vers le centre
                pass
            break

    return res_plotted


def lancer_sur_video(model):
    """Exécute la détection YOLOv8 sur la vidéo configurée via `player_video`."""
    video.charger_video(VIDEO_PATH, FRAME_SIZE, FRAME_RATE, TIME_INTERVAL)
    try:
        while video.video_player_step():
            ret, frame = video.get_frame()
            if ret:
                frame_annotee = traiter_une_frame(frame, model)
                if not video.update_window(frame_annotee):
                    break
    finally:
        video.fermer_video()


def lancer_sur_camera(model):
    """Exécute la détection YOLOv8 en direct sur la caméra IP via `player_live_camera`."""
    camera.charger_camera(
        CAMERA_IP,
        CAMERA_PORT,
        CAMERA_USER,
        CAMERA_PASSWORD,
        https=CAMERA_HTTPS,
    )
    try:
        while True:
            ret, frame = camera.get_frame()
            if not ret:
                break
            frame_annotee = traiter_une_frame(frame, model)
            if not camera.update_window(frame_annotee):
                break
    finally:
        camera.fermer_camera()


def main():
    parser = argparse.ArgumentParser(description="Détection YOLOv8 sur vidéo ou caméra IP.")
    parser.add_argument(
        "--source",
        choices=("video", "camera"),
        default=SOURCE,
        help="Source vidéo à utiliser : 'video' ou 'camera' (défaut : %(default)s).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="Chemin vers le modèle YOLOv8 (.pt).",
    )
    args = parser.parse_args()

    model = YOLO(str(args.model), task="detect")

    if args.source == "video":
        lancer_sur_video(model)
    elif args.source == "camera":
        lancer_sur_camera(model)


if __name__ == "__main__":
    main()
