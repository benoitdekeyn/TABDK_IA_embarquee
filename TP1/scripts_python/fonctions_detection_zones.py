"""
Détection multi-zones par filtrage HSV (sans annotation sur frame).

Fonction exposée :
- detecter_zones(n, filtre_hsv, frame, frame_size) -> (masques, contours)
"""

import cv2 as cv
import numpy as np


def detecter_zones(n, filtre_hsv, frame, frame_size, blur_size=(15, 15), morph_size=(7, 7)):
    """
    Détecte jusqu'à `n` plus grandes zones correspondant au filtre HSV `(lower, upper)`
    dans `frame` (déjà de taille `frame_size`).

    Retourne toujours `(masques, contours)` de longueur exacte `n`, triés par surface
    décroissante ; les emplacements manquants (si moins de `n` zones sont trouvées)
    contiennent `None`.
    """
    lower, upper = filtre_hsv

    frame_lissee = cv.blur(frame, blur_size) if blur_size else frame
    hsv = cv.cvtColor(frame_lissee, cv.COLOR_BGR2HSV)
    masque_brut = cv.inRange(hsv, lower, upper)

    if morph_size:
        kernel = np.ones(morph_size, np.uint8)
        masque_nettoye = cv.morphologyEx(masque_brut, cv.MORPH_OPEN, kernel)
    else:
        masque_nettoye = masque_brut

    contours, _ = cv.findContours(
        masque_nettoye, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
    )
    contours_gardes = sorted(contours, key=cv.contourArea, reverse=True)[:n]

    w, h = frame_size
    masques = []
    contours_resultat = []
    for contour in contours_gardes:
        masque_zone = np.zeros((h, w), dtype=np.uint8)
        cv.drawContours(masque_zone, [contour], -1, 255, thickness=cv.FILLED)
        masques.append(masque_zone)
        contours_resultat.append(contour)

    # Compléter jusqu'à n avec None pour les zones non trouvées
    while len(contours_resultat) < n:
        masques.append(None)
        contours_resultat.append(None)

    return masques, contours_resultat


def contour_vers_centre(contour):
    """Retourne les coordonnées `(cX, cY)` du centre de gravité d'un contour, ou `(None, None)`."""
    moments = cv.moments(contour)
    if moments["m00"] != 0:
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
    return None, None
