"""
Script exécutable principal (pipeline complet mini-ville) : lecture vidéo ou caméra IP,
détection route + lignes jaunes, puis calcul sans mémoire inter-frame et annotation
de la consigne de navigation (angle en degrés et flèche verte).

Référence rapport : Section V (détection) et Section VI (modélisation géométrique et
consigne de navigation ; paramètres résumés dans le Tableau III).
"""

import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from detecter_route_et_lignes import detecter_route_lignes
from fonctions_annotation_frame import annoter_vecteur_direction
from fonctions_geometriques import calculer_vecteur_direction
from players import player_live_camera as camera
from players import player_video as video

# --- Configuration générale ---
SOURCE = "video"                           # "video" ou "camera"
AFFICHER_ANNOTATIONS_DETAIL = True         # False = affiche uniquement la consigne pure (flèche verte + angle)

# --- Paramètres de calcul de consigne ---
PCTG_MARGE_HAUT_LOIN = 0.30                # Écart min entre rouge et orange en % de la hauteur restante au-dessus du proche
PCTG_HAUTEUR_PROCHE_MIN = 0.35             # Plafond du point proche en % de la hauteur depuis le haut (0 = haut, 1 = bas)
PCTG_HAUTEUR_DETECTION_REPULSION = 0.65    # Portée de détection répulsion / coupure en % de la hauteur depuis le bas
ANGLE_MAX_RECENTRAGE = 20.0                # Correction max (deg) pour recentrer sur le point proche (écart normalisé = ±1)
COEF_MARGE_REPULSION = 0.14                # Marge latérale de répulsion en bas (fraction de la largeur w, réduite en montant)
PCTG_LARGEUR_ROUTE_MAX_HAUT = 0.62         # Largeur max d'une route en haut en % de la largeur w (0 à 1)
PCTG_LARGEUR_MAX_VISEE_LOIN = 0.78         # Longueur max d'une porte de sortie bleue en % de la largeur w (0 à 1)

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
    """Appelle la détection route/lignes, puis calcule et annote la consigne de direction."""
    frame_annotee, masques, _ = detecter_route_lignes(
        frame, frame_size, annoter=AFFICHER_ANNOTATIONS_DETAIL
    )
    masque_route, masque_lignes = masques

    consigne = calculer_vecteur_direction(
        masque_lignes,
        masque_route=masque_route,
        pctg_hauteur_proche_min=PCTG_HAUTEUR_PROCHE_MIN,
        pctg_marge_haut_loin=PCTG_MARGE_HAUT_LOIN,
        angle_max_recentrage=ANGLE_MAX_RECENTRAGE,
        pctg_hauteur_detection_repulsion=PCTG_HAUTEUR_DETECTION_REPULSION,
        coef_marge_repulsion=COEF_MARGE_REPULSION,
        pctg_largeur_route_max_haut=PCTG_LARGEUR_ROUTE_MAX_HAUT,
        pctg_largeur_max_visee_loin=PCTG_LARGEUR_MAX_VISEE_LOIN,
    )
    frame_annotee = annoter_vecteur_direction(
        frame_annotee,
        consigne,
        afficher_segment=AFFICHER_ANNOTATIONS_DETAIL,
        afficher_distances=AFFICHER_ANNOTATIONS_DETAIL,
        afficher_consigne=True,
        afficher_details=AFFICHER_ANNOTATIONS_DETAIL,
    )
    return frame_annotee, consigne


def lancer_sur_video():
    """Exécute le pipeline complet (détection + consigne) sur la vidéo configurée."""
    video.charger_video(VIDEO_PATH, FRAME_SIZE, FRAME_RATE, TIME_INTERVAL)
    try:
        while video.video_player_step():
            ret, frame = video.get_frame()
            if ret:
                frame_annotee, _ = traiter_une_frame(frame, FRAME_SIZE)
                video.update_window(frame_annotee)
    finally:
        video.fermer_video()


def lancer_sur_camera():
    """Exécute le pipeline complet en direct sur le flux MJPEG de la caméra IP."""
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
            frame_annotee, _ = traiter_une_frame(frame, frame_size)
            if not camera.update_window(frame_annotee):
                break
    finally:
        camera.fermer_camera()


def main():
    """Point d'entrée : sélectionne la source (`video` ou `camera`) selon `SOURCE`."""
    if SOURCE == "video":
        lancer_sur_video()
    elif SOURCE == "camera":
        lancer_sur_camera()
    else:
        raise ValueError(f"SOURCE invalide : {SOURCE!r} (attendu 'video' ou 'camera').")


if __name__ == "__main__":
    main()
