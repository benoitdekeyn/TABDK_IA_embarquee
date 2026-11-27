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
    tracer_contours
)
from fonctions_detection_zones import detecter_zones
import player_live_camera as camera
import player_video as video

# --- Configuration générale ---
SOURCE = "video"  # "video" ou "camera"
ACTIVER_EVALUATION = False
ANNOTER_POURCENTAGES = True

# --- Paramètres de détection ---

NB_ZONES_LIGNES = 3
BLUR_LIGNES = (15, 15)
FILTRE_BRUIT_LIGNES = (7, 7)
LOWER_LIGNES = np.array([15, 90, 150])
UPPER_LIGNES = np.array([26, 220, 255])
FILTRE_LIGNES = (LOWER_LIGNES, UPPER_LIGNES)
MOTS_CLES_LIGNES = ("yellow strips that delimit road")
EPAISSEUR_CONTOURS_LIGNES = 2
COULEUR_CONTOURS_LIGNES = (255, 0, 0)  # BGR

NB_ZONES_ROUTE = 1
BLUR_ROUTE = (5, 5)
FILTRE_BRUIT_ROUTE = (5, 5)
AIRE_MIN_TROUS_ROUTE = 200
LOWER_ROUTE = np.array([0, 0, 50])
UPPER_ROUTE = np.array([180, 90, 180])
FILTRE_ROUTE = (LOWER_ROUTE, UPPER_ROUTE)
MOTS_CLES_ROUTE = ("black of the road")
EPAISSEUR_CONTOURS_ROUTE = 1
COULEUR_CONTOURS_ROUTE = (255, 0, 255)  # BGR

# --- Paramètres source vidéo ---
VIDEO_PATH = "TP1/assets/video_miniville.mp4"
FRAME_SIZE = (1280, 720)
FRAME_RATE = 25
TIME_INTERVAL = [0, 39]

# --- Paramètres source caméra IP ---
CAMERA_IP = "192.168.0.101"
CAMERA_PORT = 6767
CAMERA_USER = "tabdk"
CAMERA_PASSWORD = "ThibaultBenoit67"
CAMERA_HTTPS = True


def traiter_une_frame(frame, frame_size):
    """Détecte puis annote la zone, puis évalue et annote l'évaluation si activée."""
    frame_annotee = frame.copy()

    # Détection des lignes jaunes + annotations
    masque_lignes, contours_lignes = detecter_zones(
        NB_ZONES_LIGNES,
        FILTRE_LIGNES,
        frame,
        BLUR_LIGNES,
        FILTRE_BRUIT_LIGNES,
    )
    frame_annotee = tracer_contours(
        frame_annotee,
        contours_lignes,
        COULEUR_CONTOURS_LIGNES,
        EPAISSEUR_CONTOURS_LIGNES,
    )
    
    # Détection de la route + annotations
    masque_route, contours_route = detecter_zones(
        NB_ZONES_ROUTE,
        FILTRE_ROUTE,
        frame,
        BLUR_ROUTE,
        FILTRE_BRUIT_ROUTE,
        exclure_trous=True,
        aire_min_trous=AIRE_MIN_TROUS_ROUTE,
    )
    frame_annotee = tracer_contours(
        frame_annotee,
        contours_route,
        COULEUR_CONTOURS_ROUTE,
        EPAISSEUR_CONTOURS_ROUTE,
    )
  
    # Évaluation de la détection + annotations (zones FP/FN et pourcentages)
    if ACTIVER_EVALUATION:
        pourcentages, comparaison = evaluer_detection_masque(
            masque_lignes,
            frame,
            frame_size,
            MOTS_CLES_LIGNES,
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
