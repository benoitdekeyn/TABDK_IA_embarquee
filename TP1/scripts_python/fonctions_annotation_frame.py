"""
Fonctions d'annotation sur une frame OpenCV à partir de données calculées en amont :
- tracer_contours(frame, contours, couleur, epaisseur)
- tracer_vecteurs_centres(frame, contours, ...)
- dessiner_zones_fausses(frame, masque_fp, masque_fn, alpha=0.45)
- dessiner_pourcentages(frame, pourcentages)
"""

import cv2 as cv
import numpy as np


def tracer_contours(frame, contours, couleur, epaisseur):
    """Trace les contours non nuls de `contours` sur une copie de `frame`."""
    sortie = frame.copy()
    contours_valides = [c for c in contours if c is not None]
    if contours_valides:
        cv.drawContours(sortie, contours_valides, -1, couleur, epaisseur)
    return sortie


def tracer_vecteurs_centres(
    frame,
    contours,
    couleur_centre=(255, 0, 0),
    couleur_vecteur=(0, 255, 0),
    epaisseur=2,
):
    """
    Dessine sur une copie de `frame` le centre de l'image et un vecteur (flèche)
    allant du centre de la frame vers le centre de gravité de chaque contour non nul.
    """
    sortie = frame.copy()
    contours_valides = [c for c in contours if c is not None]
    if not contours_valides:
        return sortie

    h, w = sortie.shape[:2]
    centre_frame = (int(w / 2), int(h / 2))
    cv.circle(sortie, centre_frame, 5, couleur_centre, -1)

    for contour in contours_valides:
        moments = cv.moments(contour)
        if moments["m00"] == 0:
            continue
        centre_objet = (int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"]))
        cv.arrowedLine(sortie, centre_frame, centre_objet, couleur_vecteur, epaisseur, tipLength=0.15)

    return sortie


def dessiner_zones_fausses(
    frame,
    masque_fp,
    masque_fn,
    alpha=0.45,
    couleur_fp_bgr=(0, 0, 255),
    couleur_fn_bgr=(0, 255, 0),
):
    """
    Applique un filtre translucide pixel à pixel sur une copie de `frame` :
    - rouge sur `masque_fp` (Faux Positifs)
    - vert sur `masque_fn` (Faux Négatifs)
    """
    sortie = frame.copy()

    for masque, couleur_bgr in ((masque_fp, couleur_fp_bgr), (masque_fn, couleur_fn_bgr)):
        pixels = masque > 0
        if np.any(pixels):
            couleur = np.array(couleur_bgr, dtype=np.float32)
            sortie[pixels] = np.clip(
                sortie[pixels].astype(np.float32) * (1.0 - alpha) + couleur * alpha,
                0,
                255,
            ).astype(np.uint8)

    return sortie


def dessiner_pourcentages(frame, pourcentages):
    """
    Affiche sur une copie de `frame` les 2 pourcentages `[pct_fn, pct_fp]` :
    - !Pos = pct_fp
    - !Neg = pct_fn
    """
    pct_fn, pct_fp = pourcentages
    txt_faux_pos = f"{pct_fp:.2f}%" if pct_fp is not None else "N/A"
    txt_faux_neg = f"{pct_fn:.2f}%" if pct_fn is not None else "N/A"

    sortie = frame.copy()
    h, w = sortie.shape[:2]

    echelle = max(0.35, min(0.8, min(h, w) / 480.0))
    epaisseur = 1 if echelle < 0.6 else 2
    police = cv.FONT_HERSHEY_SIMPLEX

    lignes = [
        f"!Pos: {txt_faux_pos}",
        f"!Neg: {txt_faux_neg}",
    ]

    marge = 6
    espacement = 4
    tailles = [cv.getTextSize(ligne, police, echelle, epaisseur)[0] for ligne in lignes]
    largeur_boite = max(t[0] for t in tailles) + 2 * marge
    hauteur_ligne = max(t[1] for t in tailles)
    hauteur_boite = len(lignes) * hauteur_ligne + (len(lignes) - 1) * espacement + 2 * marge

    x0, y0 = 6, 6
    x1 = min(w, x0 + largeur_boite)
    y1 = min(h, y0 + hauteur_boite)

    zone = sortie[y0:y1, x0:x1]
    fond = np.zeros_like(zone)
    sortie[y0:y1, x0:x1] = cv.addWeighted(zone, 0.35, fond, 0.65, 0)

    y_texte = y0 + marge + hauteur_ligne
    for ligne in lignes:
        cv.putText(
            sortie,
            ligne,
            (x0 + marge, y_texte),
            police,
            echelle,
            (255, 255, 255),
            epaisseur,
            cv.LINE_AA,
        )
        y_texte += hauteur_ligne + espacement

    return sortie
