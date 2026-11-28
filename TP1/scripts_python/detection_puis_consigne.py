"""
Point d'entrée principal : lecture vidéo ou caméra IP, détection route + lignes,
puis calculs géométriques et annotations de consigne.
"""

from detecter_route_et_lignes import detecter_route_lignes
from fonctions_annotation_frame import annoter_courbes_lignes, annoter_vecteur_direction
from fonctions_geometriques import calculer_vecteur_direction, equations_bords_lignes
import player_live_camera as camera
import player_video as video

# --- Configuration générale ---
SOURCE = "video"  # "video" ou "camera"

# --- Paramètres d'annotations géométriques / consigne ---
DEGRE_COURBE_LIGNES = 2                 # 1 = droite, 2 = parabole
COULEUR_COURBE_INT = (0, 255, 0)        # Vert (BGR)
COULEUR_COURBE_EXT = (255, 255, 0)      # Cyan (BGR)
EPAISSEUR_COURBES = 0
AFFICHER_EQUATIONS = True
HAUTEUR_VISEE = 0.4                    # Ligne de visée à x % de la hauteur (0 = tout enhaut, 1 = bas)
DEMI_BANDE_LECTURE = 5                 # Bords lus sur 2 * 5 + 1 = 11 lignes de pixels autour de la visée, puis moyennés
PART_ROUTE_MIN = 0.5                   # Part minimale de route entre les deux bords pour accepter la direction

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
    """Appelle la détection route/lignes, puis calcule et annote les courbes."""
    # 1. Détection route + lignes (retourne la frame déjà annotée + [masque_route, masque_lignes] + contours)
    frame_annotee, masques, contours = detecter_route_lignes(frame, frame_size)
    contours_route, contours_lignes = contours

    # 2. Équations et tracé des courbes intérieure / extérieure
    courbes_lignes = equations_bords_lignes(contours_lignes, frame.shape, degre=DEGRE_COURBE_LIGNES)
    frame_annotee = annoter_courbes_lignes(
        frame_annotee,
        courbes_lignes,
        couleur_int=COULEUR_COURBE_INT,
        couleur_ext=COULEUR_COURBE_EXT,
        epaisseur=EPAISSEUR_COURBES,
        afficher_equations=AFFICHER_EQUATIONS,
    )

    # 3. Vecteur directionnel à suivre (cas ligne droite : 2 lignes visibles).
    #    On vise le milieu des bords intérieurs des deux lignes sur une ligne horizontale
    #    placée à HAUTEUR_VISEE ; `direction` vaut None si ce n'est pas possible.
    #    Les bords sont lus directement dans le masque des lignes (pas dans les polynômes,
    #    qui ne servent plus qu'à l'affichage).
    #    Le masque route sert à rejeter les cas où l'espace entre les deux bords
    #    n'est pas de la route (ex. : les deux bordures d'un îlot vert).
    masque_route, masque_lignes = masques
    direction = calculer_vecteur_direction(
        masque_lignes,
        masque_route=masque_route,
        hauteur_visee=HAUTEUR_VISEE,
        demi_bande=DEMI_BANDE_LECTURE,
        part_route_min=PART_ROUTE_MIN,
    )
    frame_annotee = annoter_vecteur_direction(
        frame_annotee,
        direction,
        afficher_segment=True,      # pointillés entre les deux bords (False pour masquer)
        afficher_distances=True,    # distances point visé <-> bords (False pour masquer)
        afficher_robot=True,        # point indiquant la position supposée du robot (False pour masquer)
    )

    # On renvoie aussi `direction` (vecteur unitaire + angle) pour pouvoir,
    # plus tard, l'envoyer au robot ou l'enregistrer.
    return frame_annotee, direction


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
