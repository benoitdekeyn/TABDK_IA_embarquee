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
HAUTEUR_VISEE_BAS = 0.8               # On ne lit pas en dessous (0 = tout en haut, 1 = bas)
HAUTEUR_SEPARATION = 0.45             # Limite partie basse (visée proche) / partie haute (visée lointaine)
HAUTEUR_VISEE_HAUT = 0.1              # Seuil max : on ne lit pas au-dessus
PAS_BALAYAGE_PX = 10                  # Écart (px) entre deux lignes de pixels testées
GAIN_LATERAL_DEG = 20.0               # Correction (deg) ajoutée quand le robot est collé à un bord (écart = ±1)
DEMI_BANDE_LECTURE = 5                 # Bords lus sur 2 * 5 + 1 = 11 lignes de pixels autour de la visée, puis moyennés
PART_ROUTE_MIN = 0.5                   # Part minimale de route entre les deux bords pour accepter la direction
MODELE_LARGEUR_INITIAL = None          # (a, b) de largeur(y) = a*y + b avant la 1re mesure (None = attendre)
LISSAGE_MODELE = 0.3                   # Part d'une nouvelle mesure dans le modèle mémorisé (0 = figé, 1 = remplacé)

# Modèle de largeur de voie en fonction de la hauteur, mémorisé d'une frame à l'autre :
# réajusté quand les 2 lignes sont visibles, réutilisé quand une seule l'est (virage).
_modele_largeur_memorise = MODELE_LARGEUR_INITIAL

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

    # 3. Consigne de direction avec deux visées (l'image est coupée à HAUTEUR_SEPARATION) :
    #    - visée PROCHE (partie basse) : 1re ligne exploitable en partant du bas
    #      -> décalage du robot dans sa voie (pour rester au milieu)
    #    - visée LOINTAINE (partie haute) : 1re ligne exploitable en partant de HAUTEUR_VISEE_HAUT
    #      -> angle vers la voie plus loin (pour anticiper les virages)
    #    Sur chaque ligne : 2 lignes visibles -> milieu ; 1 seule -> ce bord décalé de la
    #    demi-largeur de voie À CETTE HAUTEUR, donnée par le modèle largeur(hauteur) mémorisé.
    #    Consigne = angle lointain + GAIN_LATERAL_DEG x décalage normalisé.
    #    Le masque route sert à rejeter les cas où l'on viserait hors de la route
    #    (ex. : les deux bordures d'un îlot vert).
    global _modele_largeur_memorise
    masque_route, masque_lignes = masques
    consigne, _modele_largeur_memorise = calculer_vecteur_direction(
        masque_lignes,
        masque_route=masque_route,
        hauteur_bas=HAUTEUR_VISEE_BAS,
        hauteur_separation=HAUTEUR_SEPARATION,
        hauteur_haut=HAUTEUR_VISEE_HAUT,
        pas_px=PAS_BALAYAGE_PX,
        demi_bande=DEMI_BANDE_LECTURE,
        part_route_min=PART_ROUTE_MIN,
        modele_largeur=_modele_largeur_memorise,
        lissage_modele=LISSAGE_MODELE,
        gain_lateral_deg=GAIN_LATERAL_DEG,
    )
    frame_annotee = annoter_vecteur_direction(
        frame_annotee,
        consigne,
        afficher_segment=True,      # pointillés entre le(s) bord(s) et le point visé (False pour masquer)
        afficher_distances=True,    # distances point visé <-> bords (False pour masquer)
        afficher_consigne=True,     # flèche + angle de consigne finale (False pour masquer)
    )

    # On renvoie aussi `consigne` (angle + vecteur unitaire) pour pouvoir,
    # plus tard, l'envoyer au robot ou l'enregistrer.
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
