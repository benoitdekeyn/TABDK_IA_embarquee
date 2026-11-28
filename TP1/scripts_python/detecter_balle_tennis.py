"""
Script de détection et d'évaluation d'une balle de tennis sur vidéo locale
ou flux caméra IP en direct, utilisant :
- fonctions_detection_zones (detecter_zones)
- evaluation_detection (evaluer_detection_masques)
- fonctions_annotation_frame (dessiner_zones_fausses, dessiner_pourcentages, tracer_contours)
- player_video / player_live_camera
"""

import numpy as np

from fonctions_evaluation_detection import evaluer_detection_masque
from fonctions_annotation_frame import (
    dessiner_pourcentages,
    dessiner_zones_fausses,
    tracer_contours,
    tracer_vecteurs_centres
)
from fonctions_detection_zones import detecter_zones
import player_live_camera as camera
import player_video as video

# --- Paramètres de détection (balle de tennis) ---
NB_ZONES = 1
LOWER_BALLE_TENNIS = np.array([18, 150, 75])
UPPER_BALLE_TENNIS = np.array([35, 255, 255])
FILTRE_BALLE_TENNIS = (LOWER_BALLE_TENNIS, UPPER_BALLE_TENNIS)
MOTS_CLES_BALLE_TENNIS = ("tennis ball", "yellow ball", "sports ball", "ball", "yellow sphere")
BLUR_BALLE_TENNIS = (15, 15)
FILTRE_BRUIT_BALLE_TENNIS = (20, 20)

COULEUR_CONTOUR = (255, 255, 0)  # Cyan (BGR)
EPAISSEUR_CONTOUR = 1

# --- Configuration générale ---
SOURCE = "video"  # "video" ou "camera"
ACTIVER_EVALUATION = True
ANNOTER_POURCENTAGES = True

# --- Paramètres source vidéo ---
VIDEO_PATH = "TP1/assets/video-balle-tennis.mp4"
FRAME_SIZE = (405, 720)
FRAME_RATE = 24
TIME_INTERVAL = [0, 20]

# --- Paramètres source caméra IP ---
CAMERA_IP = "192.168.0.101"
CAMERA_PORT = 6767
CAMERA_USER = "tabdk"
CAMERA_PASSWORD = "ThibaultBenoit67"
CAMERA_HTTPS = True


def traiter_une_frame(frame, frame_size):
    """Détecte puis annote la zone, puis évalue et annote l'évaluation si activée."""
    frame_annotee = frame.copy()

    # 1. Détection de la zone + annotations (contours et vecteur)
    masque, contours = detecter_zones(NB_ZONES, FILTRE_BALLE_TENNIS, frame, BLUR_BALLE_TENNIS, FILTRE_BRUIT_BALLE_TENNIS)
    frame_annotee = tracer_contours(
        frame_annotee,
        contours,
        COULEUR_CONTOUR,
        EPAISSEUR_CONTOUR,
    )
    frame_annotee = tracer_vecteurs_centres(frame_annotee, contours)

    # 2. Évaluation de la détection + annotations (zones FP/FN et pourcentages)
    if ACTIVER_EVALUATION:
        pourcentages, comparaison = evaluer_detection_masque(
            masque,
            frame,
            frame_size,
            MOTS_CLES_BALLE_TENNIS,
        )
        frame_annotee = dessiner_zones_fausses(
            frame_annotee,
            comparaison.masque_fp,
            comparaison.masque_fn,
        )
        if ANNOTER_POURCENTAGES:
            frame_annotee = dessiner_pourcentages(frame_annotee, pourcentages)

    return frame_annotee


def lancer_sur_video():
    video.charger_video(VIDEO_PATH, FRAME_SIZE, FRAME_RATE, TIME_INTERVAL)
    try:
        while video.video_player_step():
            ret, frame = video.get_frame()
            if ret:
                frame_annotee = traiter_une_frame(frame, FRAME_SIZE)
                video.update_window(frame_annotee)
    finally:
        video.fermer_video()


def lancer_sur_camera():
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
            frame_size = (frame.shape[1], frame.shape[0])
            frame_annotee = traiter_une_frame(frame, frame_size)
            if not camera.update_window(frame_annotee):
                break
    finally:
        camera.fermer_camera()


def main():
    if SOURCE == "video":
        lancer_sur_video()
    elif SOURCE == "camera":
        lancer_sur_camera()
    else:
        raise ValueError(f"SOURCE invalide : {SOURCE!r} (attendu 'video' ou 'camera').")


if __name__ == "__main__":
    main()
