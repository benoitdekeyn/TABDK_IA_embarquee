"""
Script exécutable : détection YOLOv8 d'une balle de tennis et tracé de la consigne
de centrage (flèche du centre de l'image vers le centre de la bounding box détectée)
sur vidéo locale ou flux caméra IP.

Modules utilisés :
- fonctions_detection_yolo (detecter_boxes)
- fonctions_annotation_frame (tracer_vecteurs_centres)
- players.player_video / players.player_live_camera
"""

import sys
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent  # dossier TP2
REPO_DIR = BASE_DIR.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from fonctions_annotation_frame import tracer_vecteurs_centres
from fonctions_detection_yolo import detecter_boxes
from players import player_live_camera as camera
from players import player_video as video

# --- Configuration générale ---
SOURCE = "video"  # "video" ou "camera"
MODEL_PATH = f"{BASE_DIR}/runs/detect/train-15/weights/best.pt"
IMGSZ = [224, 224]
CONF_THRESHOLD = 0.6

# --- Paramètres d'annotation ---
COULEUR_CENTRE = (255, 0, 0)    # Bleu (BGR)
COULEUR_VECTEUR = (0, 255, 0)   # Vert (BGR)
EPAISSEUR_VECTEUR = 2

# --- Paramètres source vidéo ---
VIDEO_PATH = f"{REPO_DIR}/videos/video-balle-tennis.mp4"
FRAME_SIZE = (405, 720)
FRAME_RATE = 24
TIME_INTERVAL = [0, 30]

# --- Paramètres source caméra IP ---
CAMERA_IP = "192.168.0.101"
CAMERA_PORT = 6767
CAMERA_USER = "tabdk"
CAMERA_PASSWORD = "ThibaultBenoit67"
CAMERA_HTTPS = True


def traiter_une_frame(frame, model):
    """Détecte la balle avec YOLOv8 puis trace le vecteur de centrage."""
    frame_annotee, boxes = detecter_boxes(model, frame, IMGSZ, CONF_THRESHOLD)
    frame_annotee = tracer_vecteurs_centres(
        frame_annotee,
        boxes,
        COULEUR_CENTRE,
        COULEUR_VECTEUR,
        EPAISSEUR_VECTEUR,
    )
    return frame_annotee


def lancer_sur_video(model):
    """Exécute la détection et le centrage sur la vidéo configurée."""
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
    """Exécute la détection et le centrage en direct sur le flux MJPEG de la caméra IP."""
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
    """Point d'entrée : sélectionne la source (`video` ou `camera`) selon `SOURCE`."""
    model = YOLO(MODEL_PATH, task="detect")

    if SOURCE == "video":
        lancer_sur_video(model)
    elif SOURCE == "camera":
        lancer_sur_camera(model)
    else:
        raise ValueError(f"SOURCE invalide : {SOURCE!r} (attendu 'video' ou 'camera').")


if __name__ == "__main__":
    main()
