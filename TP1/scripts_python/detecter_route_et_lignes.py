"""
Module de détection et d'annotation de la route et des lignes jaunes (miniville).

Fonction exposée :
- detecter_route_lignes(frame, frame_size) -> (frame_annotee, [masque_route, masque_lignes], (contours_route, contours_lignes))
"""

import numpy as np

from fonctions_annotation_frame import (
    dessiner_pourcentages,
    dessiner_zones_fausses,
    surligner_masque,
    tracer_contours,
)
from fonctions_detection_zones import detecter_zones
from fonctions_evaluation_detection import evaluer_detection_masque
import player_live_camera as camera
import player_video as video

# --- Paramètres de détection des lignes jaunes ---
NB_ZONES_LIGNES = 3
BLUR_LIGNES = (15, 15)
FILTRE_BRUIT_LIGNES = (7, 7)
LOWER_LIGNES = np.array([15, 90, 150])
UPPER_LIGNES = np.array([26, 220, 255])
FILTRE_LIGNES = (LOWER_LIGNES, UPPER_LIGNES)
MOTS_CLES_LIGNES = ("yellow strips that delimit road")

# --- Paramètres de détection de la route ---
NB_ZONES_ROUTE = 1
BLUR_ROUTE = (5, 5)
FILTRE_BRUIT_ROUTE = (5, 5)
AIRE_MIN_TROUS_ROUTE = 200
LOWER_ROUTE = np.array([0, 0, 50])
UPPER_ROUTE = np.array([180, 90, 180])
FILTRE_ROUTE = (LOWER_ROUTE, UPPER_ROUTE)
MOTS_CLES_ROUTE = ("black of the road")

# --- Paramètres d'annotation ---
EPAISSEUR_CONTOURS_ROUTE = 1
COULEUR_CONTOURS_ROUTE = (255, 0, 255)  # BGR
EPAISSEUR_CONTOURS_LIGNES = 2
COULEUR_CONTOURS_LIGNES = (0, 150, 255)  # BGR
COULEUR_MASQUE_GLOBAL = (0, 0, 0)  # BGR
ALPHA_MASQUE_GLOBAL = 1
COULEUR_MASQUE_ROUTE = (255, 0, 255)  # BGR
ALPHA_MASQUE_ROUTE = 0.05

# --- Configuration du player vidéo ou caméra IP ---
SOURCE = "video"  # "video" ou "camera"
VIDEO_PATH = "TP1/assets/video_miniville.mp4"
FRAME_SIZE = (1280, 720)
FRAME_RATE = 25
TIME_INTERVAL = [0, 39]

CAMERA_IP = "192.168.0.101"
CAMERA_PORT = 6767
CAMERA_USER = "tabdk"
CAMERA_PASSWORD = "ThibaultBenoit67"
CAMERA_HTTPS = True

# --- Configuration de l'évaluation ---
ACTIVER_EVALUATION = False
ANNOTER_POURCENTAGES = True


def detecter_route_lignes(frame, frame_size, annoter=True):
    """
    Détecte les lignes jaunes et la route, annote leurs contours si `annoter=True` (et l'évaluation si activée),
    puis retourne `(frame_annotee, [masque_route, masque_lignes], (contours_route, contours_lignes))`.
    """
    frame_annotee = frame.copy()

    # 1. Détection des lignes jaunes + annotation
    masque_lignes, contours_lignes = detecter_zones(
        NB_ZONES_LIGNES,
        FILTRE_LIGNES,
        frame,
        BLUR_LIGNES,
        FILTRE_BRUIT_LIGNES,
    )

    # 2. Détection de la route + annotation
    masque_route, contours_route = detecter_zones(
        NB_ZONES_ROUTE,
        FILTRE_ROUTE,
        frame,
        BLUR_ROUTE,
        FILTRE_BRUIT_ROUTE,
        exclure_trous=True,
        aire_min_trous=AIRE_MIN_TROUS_ROUTE,
    )

    # 3. Surlignage des masques et tracé des contours (uniquement si `annoter=True`)
    if annoter:
        masque_global = masque_route | masque_lignes
        frame_annotee = surligner_masque(
            frame_annotee,
            masque_global,
            COULEUR_MASQUE_GLOBAL,
            alpha=ALPHA_MASQUE_GLOBAL,
            inverser=True,
        )
        frame_annotee = surligner_masque(
            frame_annotee,
            masque_route,
            COULEUR_MASQUE_ROUTE,
            alpha=ALPHA_MASQUE_ROUTE,
            inverser=False,
        )
        frame_annotee = tracer_contours(
            frame_annotee,
            contours_lignes,
            COULEUR_CONTOURS_LIGNES,
            EPAISSEUR_CONTOURS_LIGNES,
        )
        frame_annotee = tracer_contours(
            frame_annotee,
            contours_route,
            COULEUR_CONTOURS_ROUTE,
            EPAISSEUR_CONTOURS_ROUTE,
        )

    # 4. Évaluation de la détection + annotations (si activée)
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

    return frame_annotee, [masque_route, masque_lignes], (contours_route, contours_lignes)

# Partie exécution (video ou camera)

def lancer_sur_video():
    video.charger_video(VIDEO_PATH, FRAME_SIZE, FRAME_RATE, TIME_INTERVAL)
    try:
        while video.video_player_step():
            ret, frame = video.get_frame()
            if ret:
                frame_annotee, _, _ = detecter_route_lignes(frame, FRAME_SIZE)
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
            frame_annotee, _, _ = detecter_route_lignes(frame, frame_size)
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
