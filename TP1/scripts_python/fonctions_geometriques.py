"""
Fonctions géométriques sur les contours des lignes :
- equations_bords_lignes(contours_lignes, frame_shape, degre=2) -> dict d'équations y = P(x)
"""

import cv2 as cv
import numpy as np


def _ajuster_bords_contour(contour, frame_shape, degre):
    """
    Extrait les bords gauche et droit d'un contour dans le repère orthonormé :
    - Origine O : coin bas-droit de la vidéo (px_x = w - 1, px_y = h - 1)
    - Axe des abscisses X : bord droit de la vidéo vers le haut -> X = (h - 1) - px_y
    - Axe des ordonnées Y : bord bas de la vidéo vers la gauche -> Y = (w - 1) - px_x

    Ajuste les polynômes Y = P(X) de degré `degre` (1 = droite, 2 = parabole).
    Retourne `(coeffs_bord_gauche, coeffs_bord_droit, x_min, x_max)`.
    """
    h, w = frame_shape[:2]
    masque_tmp = np.zeros((h, w), dtype=np.uint8)
    cv.drawContours(masque_tmp, [contour], -1, 255, thickness=cv.FILLED)

    px_ys_tous, px_xs_tous = np.where(masque_tmp > 0)
    if len(px_ys_tous) == 0:
        return None, None, None, None

    # Pour chaque ligne px_y, récupérer px_x_min (bord gauche) et px_x_max (bord droit)
    px_ys_uniques, idx_debut = np.unique(px_ys_tous, return_index=True)
    x_repere = (h - 1) - px_ys_uniques
    x_min = int(x_repere.min())
    x_max = int(x_repere.max())

    if len(px_ys_uniques) <= degre:
        return None, None, x_min, x_max

    idx_fin = np.append(idx_debut[1:] - 1, len(px_xs_tous) - 1)
    y_bord_gauche = (w - 1) - px_xs_tous[idx_debut]
    y_bord_droit = (w - 1) - px_xs_tous[idx_fin]

    coeffs_gauche = np.polyfit(x_repere, y_bord_gauche, degre)
    coeffs_droit = np.polyfit(x_repere, y_bord_droit, degre)
    return coeffs_gauche, coeffs_droit, x_min, x_max


def equations_bords_lignes(contours_lignes, frame_shape, degre=2):
    """
    À partir des contours des lignes jaunes, calcule les équations Y = P(X)
    des courbes intérieure (côté route) et extérieure de la ligne de gauche et
    de la ligne de droite dans le repère orthonormé :
    - Origine : coin bas-droit
    - Abscisse X : bord droit vers le haut
    - Ordonnée Y : bord bas vers la gauche

    Retourne un dictionnaire :
    {
        "gauche": {"exterieure": coeffs, "interieure": coeffs, "x_min": int, "x_max": int},
        "droite": {"interieure": coeffs, "exterieure": coeffs, "x_min": int, "x_max": int},
    }
    """
    w = frame_shape[1]
    milieu_x = w / 2.0

    contours_valides = [c for c in contours_lignes if c is not None]
    contours_gauche = []
    contours_droite = []
    for c in contours_valides:
        cx = float(c[:, 0, 0].mean())
        if cx < milieu_x:
            contours_gauche.append(c)
        else:
            contours_droite.append(c)

    resultat = {
        "gauche": {"exterieure": None, "interieure": None, "x_min": None, "x_max": None},
        "droite": {"interieure": None, "exterieure": None, "x_min": None, "x_max": None},
    }

    if contours_gauche:
        c_g = max(contours_gauche, key=cv.contourArea)
        ext_g, int_g, x_min, x_max = _ajuster_bords_contour(c_g, frame_shape, degre)
        resultat["gauche"] = {
            "exterieure": ext_g,
            "interieure": int_g,
            "x_min": x_min,
            "x_max": x_max,
        }

    if contours_droite:
        c_d = max(contours_droite, key=cv.contourArea)
        int_d, ext_d, x_min, x_max = _ajuster_bords_contour(c_d, frame_shape, degre)
        resultat["droite"] = {
            "interieure": int_d,
            "exterieure": ext_d,
            "x_min": x_min,
            "x_max": x_max,
        }

    return resultat
