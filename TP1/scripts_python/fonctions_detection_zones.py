"""
Détection multi-zones par filtrage HSV (sans annotation sur frame).

Fonction exposée :
- detecter_zones(n, filtre_hsv, frame, frame_size) -> (masques, contours)
"""

import cv2 as cv
import numpy as np


def detecter_zones(
    n,
    filtre_hsv,
    frame,
    frame_size,
    blur_size=(15, 15),
    morph_size=(7, 7),
    exclure_trous=False,
    aire_min_trous=0,
):
    """
    Reprend les étapes du notebook TP1 (blur -> BGR2HSV -> inRange -> MORPH_OPEN -> findContours).

    - `exclure_trous=False` (défaut, identique au notebook) : utilise `RETR_EXTERNAL`
      et retourne `(masques, contours)` de longueur exacte `n` (complétés avec `None`).
    - `exclure_trous=True` : utilise `RETR_CCOMP` pour exclure les trous internes d'aire
      >= `aire_min_trous` (en pixels²) des masques et inclure leurs contours dans `contours`.
      Les trous plus petits que `aire_min_trous` sont ignorés et rebouchés dans le masque.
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

    w, h = frame_size
    masques = []
    contours_resultat = []

    if not exclure_trous:
        contours, _ = cv.findContours(
            masque_nettoye, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE
        )
        contours_gardes = sorted(contours, key=cv.contourArea, reverse=True)[:n]

        for contour in contours_gardes:
            masque_zone = np.zeros((h, w), dtype=np.uint8)
            cv.drawContours(masque_zone, [contour], -1, 255, thickness=cv.FILLED)
            masques.append(masque_zone)
            contours_resultat.append(contour)

        while len(contours_resultat) < n:
            masques.append(None)
            contours_resultat.append(None)
        return masques, contours_resultat

    # Mode exclure_trous=True : RETR_CCOMP (contours externes + trous enfants)
    contours, hierarchy = cv.findContours(
        masque_nettoye, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is not None:
        h_arr = hierarchy[0]
        indices_externes = [i for i in range(len(contours)) if h_arr[i][3] == -1]
        indices_gardes = sorted(
            indices_externes, key=lambda i: cv.contourArea(contours[i]), reverse=True
        )[:n]

        for idx in indices_gardes:
            masque_zone = np.zeros((h, w), dtype=np.uint8)
            cv.drawContours(masque_zone, [contours[idx]], -1, 255, thickness=cv.FILLED)

            # Ajouter le contour externe puis uniquement les trous internes >= aire_min_trous
            contours_resultat.append(contours[idx])
            enfant = h_arr[idx][2]
            while enfant != -1:
                if cv.contourArea(contours[enfant]) >= aire_min_trous:
                    cv.drawContours(masque_zone, [contours[enfant]], -1, 0, thickness=cv.FILLED)
                    contours_resultat.append(contours[enfant])
                enfant = h_arr[enfant][0]

            masques.append(masque_zone)

    while len(masques) < n:
        masques.append(None)
    while len(contours_resultat) < n:
        contours_resultat.append(None)

    return masques, contours_resultat


def contour_vers_centre(contour):
    """Retourne les coordonnées `(cX, cY)` du centre de gravité d'un contour, ou `(None, None)`."""
    moments = cv.moments(contour)
    if moments["m00"] != 0:
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
    return None, None
