"""
Point d'entrée principal : lecture vidéo ou caméra IP, détection route + lignes,
puis calcul sans mémoire inter-frame et annotation de la consigne de direction.
"""

from detecter_route_et_lignes import detecter_route_lignes
from fonctions_annotation_frame import annoter_vecteur_direction
from fonctions_geometriques import calculer_vecteur_direction
import player_live_camera as camera
import player_video as video

# --- Configuration générale ---
SOURCE = "video"  # "video" ou "camera"

# --- Paramètres de calcul de consigne (100 % stateless, sans mémoire inter-frame) ---
HAUTEUR_VISEE_BAS = 0.95              # Borne basse du point proche (descend jusqu'en bas de l'écran)
HAUTEUR_VISEE_HAUT = 0.35             # Borne haute du point proche (évite de se coller au point rouge en haut)
MARGE_HAUT_LOIN = 0.30                # Écart min (30 % de la hauteur restante) au-dessus du proche (ou <= 30 % si absent)
PAS_BALAYAGE_PX = 10                  # Écart (px) entre deux lignes testées
DEMI_BANDE_LECTURE = 25               # Bande verticale (~7 % de 720p) pour tangentes haute/basse (la plus verticale)
PART_ROUTE_MIN = 0.5                  # Part minimale de route pour valider une visée
RATIO_DEMI_VOIE_BANDE = 10.5          # Demi-largeur de voie = 10.5 * e_perp (si aucune ligne 2-bords sur la frame)
GAIN_LATERAL_DEG = 20.0               # Correction (deg) pour recentrer (écart normalisé = ±1)
MARGE_REPULSION_PX = 180.0            # Marge de répulsion en bas d'écran (réduite avec la hauteur en perspective)
LONGUEUR_REPULSION = 0.65             # Portée (fraction de h) sur laquelle on projette la consigne pour la répulsion
GAIN_REPULSION_DEG = 25.0             # Angle max de répulsion (plus fort en cas de coupure directe)
ANGLE_BORD_DROIT_MAX = 65.0           # Inclinaison max (deg vs verticale) pour un bord convergent droit
SEUIL_COURBURE_DEG = 6.0              # Variation max (deg) de la tangente sur ±20 px pour un tronçon droit
LARGEUR_ROUTE_MAX_HAUT_PX = 800.0     # Largeur max de route (px) en haut de la frame (écarte les portes aberrantes)
LARGEUR_ROUTE_MAX_BAS_PX = 1250.0     # Largeur max de route (px) en bas de la frame
LARGEUR_PORTE_MAX_PX = 1000.0         # Longueur max (px) d'une porte de sortie bleue (toutes orientations)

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
    frame_annotee, masques, _ = detecter_route_lignes(frame, frame_size)
    masque_route, masque_lignes = masques

    consigne = calculer_vecteur_direction(
        masque_lignes,
        masque_route=masque_route,
        hauteur_bas=HAUTEUR_VISEE_BAS,
        hauteur_haut=HAUTEUR_VISEE_HAUT,
        marge_haut_loin=MARGE_HAUT_LOIN,
        pas_px=PAS_BALAYAGE_PX,
        demi_bande=DEMI_BANDE_LECTURE,
        part_route_min=PART_ROUTE_MIN,
        ratio_demi_voie_bande=RATIO_DEMI_VOIE_BANDE,
        gain_lateral_deg=GAIN_LATERAL_DEG,
        marge_repulsion_px=MARGE_REPULSION_PX,
        gain_repulsion_deg=GAIN_REPULSION_DEG,
        longueur_repulsion=LONGUEUR_REPULSION,
        angle_bord_droit_max=ANGLE_BORD_DROIT_MAX,
        seuil_courbure_deg=SEUIL_COURBURE_DEG,
        largeur_route_max_haut_px=LARGEUR_ROUTE_MAX_HAUT_PX,
        largeur_route_max_bas_px=LARGEUR_ROUTE_MAX_BAS_PX,
        largeur_porte_max_px=LARGEUR_PORTE_MAX_PX,
    )
    frame_annotee = annoter_vecteur_direction(
        frame_annotee,
        consigne,
        afficher_segment=True,
        afficher_distances=True,
        afficher_consigne=True,
    )
    return frame_annotee, consigne


def lancer_sur_video():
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
    if SOURCE == "video":
        lancer_sur_video()
    elif SOURCE == "camera":
        lancer_sur_camera()
    else:
        raise ValueError(f"SOURCE invalide : {SOURCE!r} (attendu 'video' ou 'camera').")


if __name__ == "__main__":
    main()
