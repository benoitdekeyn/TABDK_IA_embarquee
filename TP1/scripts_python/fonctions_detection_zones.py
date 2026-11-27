"""
Détection multi-zones par filtrage HSV (sans annotation sur frame).

Fonction exposée :
- detecter_zones(n, filtre_hsv, frame, frame_size) -> (masques, contours)
"""

import cv2 as cv
import numpy as np


def detecter_zones(n, filtre_hsv, frame, frame_size):
    """
    Détecte les `n` plus grandes zones correspondant au filtre HSV `(lower, upper)`
    dans `frame` (déjà de taille `frame_size`).

    Si moins de `n` zones sont détectées, retourne deux listes vides `([], [])`.
    Sinon retourne `(masques, contours)` triés par surface décroissante.
    """
    lower, upper = filtre_hsv

    frame_lissee = cv.blur(frame, (15, 15))
    hsv = cv.cvtColor(frame_lissee, cv.COLOR_BGR2HSV)
    masque_brut = cv.inRange(hsv, lower, upper)

    kernel = np.ones((7, 7), np.uint8)
    masque_nettoye = cv.morphologyEx(masque_brut, cv.MORPH_OPEN, kernel)

    contours, _ = cv.findContours(
        masque_nettoye, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    if len(contours) < n:
        return [], []

    contours_gardes = sorted(contours, key=cv.contourArea, reverse=True)[:n]

    w, h = frame_size
    masques = []
    for contour in contours_gardes:
        masque_zone = np.zeros((h, w), dtype=np.uint8)
        cv.drawContours(masque_zone, [contour], -1, 255, thickness=cv.FILLED)
        masques.append(masque_zone)

    return masques, list(contours_gardes)


def contour_vers_centre(contour):
    """Retourne les coordonnées `(cX, cY)` du centre de gravité d'un contour, ou `(None, None)`."""
    moments = cv.moments(contour)
    if moments["m00"] != 0:
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
    return None, None
