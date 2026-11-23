import cv2 as cv
import numpy as np

from evaluation_detection import evaluer_detection

# Activer ou desactiver l'evaluation pixel a pixel (filtre rouge + VP/FP/VN/FN + logs)
ACTIVER_EVALUATION = True

LOWER_balle_tennis = np.array([20, 80, 100])
UPPER_balle_tennis = np.array([80, 255, 255])
MOTS_CLES_balle_tennis = ("tennis ball", "yellow ball", "sports ball")

LOWER_stabilo_rose = np.array([0, 150, 100])
UPPER_stabilo_rose = np.array([10, 255, 255])
MOTS_CLES_stabilo_rose = ("pink highlighter", "pink marker")

ZONE_A_DETECTEE = (LOWER_balle_tennis, UPPER_balle_tennis)
MOTS_CLES_A_DETECTER = MOTS_CLES_balle_tennis


def dessiner_vecteur_centres(frame, centre_balle):
    """
    Dessine un vecteur (une ligne fléchée) entre le centre de la frame
    et le centre de la balle détectée.
    """
    # Calcul du centre de la frame
    h, w = frame.shape[:2]
    centre_frame = (int(w / 2), int(h / 2))

    # Dessiner le centre de la frame en bleu
    cv.circle(frame, centre_frame, 5, (255, 0, 0), -1)

    # Dessiner une ligne fléchée (vecteur) du centre de la frame vers le centre de la balle
    cv.arrowedLine(frame, centre_frame, centre_balle, (0, 255, 0), 2, tipLength=0.15)
    return frame


def dessiner_contour_balle(frame, centre_balle, contour):
    """
    Dessine le contour de la balle et son centre sur la frame.
    """
    # Tracer le contour de la zone en cyan
    cv.drawContours(frame, [contour], -1, (255, 255, 0), 2)
    # Marquer le centre de la balle en magenta
    # cv.circle(frame, centre_balle, 5, (255, 0, 255), -1)

    # Ajouter une etiquette a cote du centre
    cv.putText(frame, "center", (centre_balle[0] - 20, centre_balle[1] - 20),
               cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return frame


def garder_les_plus_grands_contours(contours, n=1):
    """
    Garde les n plus grands contours en termes de surface.
    """
    if not contours:
        return []
    # Trier les contours par surface décroissante
    contours = sorted(contours, key=cv.contourArea, reverse=True)
    return contours[:n]


def contours_to_center(contour):
    """
    Convertit un contour OpenCV en coordonnées du centre de gravité (cX, cY).
    """
    # Calculer les moments geometriques du contour
    Moments = cv.moments(contour)
    if Moments["m00"] != 0:
        # Deriver les coordonnees du centre de gravite
        cX = int(Moments["m10"] / Moments["m00"])
        cY = int(Moments["m01"] / Moments["m00"])
        return cX, cY
    return None, None


def generer_masque(frame):
    """
    Génère le masque binaire (uint8, valeurs 0 ou 255, taille HxW) correspondant
    à la couleur de la zone à détecter dans une frame donnée.
    """
    # Convertir l'image en HSV pour isoler la couleur de la zone
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # Definir les bornes de couleur utilisees pour creer le masque
    lower, upper = ZONE_A_DETECTEE
    mask = cv.inRange(hsv, lower, upper)

    # Nettoyer le masque en supprimant les petits bruits
    kernel = np.ones((7, 7), np.uint8)
    opened_mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    return opened_mask


def detecter_zones(mask):
    """
    Extrait les contours externes des zones conservées dans un masque binaire.
    """
    contours, _ = cv.findContours(
        mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    return contours


def traiter_frame(frame):
    """
    Retourne une copie de la frame originale avec les détections superposées.
    """
    # Copier la frame pour conserver l'image originale
    annotated_frame = frame.copy()

    # Lisser l'image pour réduire le bruit avant la détection
    formated_frame = cv.blur(frame, (15, 15))

    # Generer le masque binaire correspondant a la couleur de la zone
    mask = generer_masque(formated_frame)

    # Evaluer la detection si l'option est activee
    if ACTIVER_EVALUATION:
        annotated_frame = evaluer_detection(annotated_frame, mask, MOTS_CLES_A_DETECTER)

    # Detecter les contours a partir du masque
    contours = detecter_zones(mask)
    contours = garder_les_plus_grands_contours(contours, n=1)

    for contour in contours:
        # Calculer le centre de chaque contour et ignorer les contours invalides
        center_x, center_y = contours_to_center(contour)
        if center_x is None or center_y is None:
            continue

        centre_balle = (center_x, center_y)

        # Dessiner le contour de la zone à partir du masque et du centre
        annotated_frame = dessiner_contour_balle(
            annotated_frame, centre_balle, contour
        )

        # Dessiner le vecteur reliant le centre de la balle au centre de l'image
        annotated_frame = dessiner_vecteur_centres(annotated_frame, centre_balle)

    # Retourner la frame avec les annotations
    return annotated_frame
