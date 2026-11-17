import cv2 as cv
import numpy as np

LOWER_balle_tennis = np.array([20, 80, 100])
UPPER_balle_tennis = np.array([80, 255, 255])

LOWER_stabilo_rose = np.array([0, 150, 100])
UPPER_stabilo_rose = np.array([10, 255, 255])

ZONE_A_DETECTEE = (LOWER_stabilo_rose, UPPER_stabilo_rose)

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
    # Tracer le contour detecte et marquer le centre de la balle
    cv.drawContours(frame, [contour], -1, (255, 255, 0), 2)
    cv.circle(frame, centre_balle, 7, (255, 0, 255), -1)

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

def cv_to_center(contour):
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

def detecter_zones(frame):
    """
    Détecte les zones correspondant à la couleur de la zone dans une frame donnée et retourne leurs contours.
    """
    # Convertir l'image en HSV pour isoler la couleur de la zone
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)

    # Definir les bornes de couleur utilisees pour creer le masque
    lower, upper = ZONE_A_DETECTEE
    mask = cv.inRange(hsv, lower, upper)

    # Nettoyer le masque en supprimant les petits bruits
    kernel = np.ones((7, 7), np.uint8)
    opened_mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)

    # Rechercher les contours externes des zones conservees
    contours, _ = cv.findContours(
        opened_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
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

    # Detecter les contours correspondant a la couleur de la zone
    contours = detecter_zones(formated_frame)
    contours = garder_les_plus_grands_contours(contours, n=1)

    for contour in contours:
        # Calculer le centre de chaque contour et ignorer les contours invalides
        center_x, center_y = cv_to_center(contour)
        if center_x is None or center_y is None:
            continue

        centre_balle = (center_x, center_y)

        # Annoter la balle et tracer le vecteur depuis le centre de l'image
        annotated_frame = dessiner_contour_balle(
            annotated_frame, centre_balle, contour
        )
        annotated_frame = dessiner_vecteur_centres(annotated_frame, centre_balle)

    # Retourner la frame avec les annotations
    return annotated_frame