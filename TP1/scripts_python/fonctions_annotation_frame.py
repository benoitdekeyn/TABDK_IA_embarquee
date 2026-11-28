"""
Fonctions d'annotation sur une frame OpenCV à partir de données calculées en amont :
- tracer_contours(frame, contours, couleur, epaisseur)
- tracer_vecteurs_centres(frame, contours, ...)
- annoter_courbes_lignes(frame, courbes, ...)
- surligner_masque(frame, masque, couleur_bgr, alpha=0.4, inverser=False)
- dessiner_zones_fausses(frame, masque_fp, masque_fn, alpha=0.45)
- dessiner_pourcentages(frame, pourcentages)
- annoter_vecteur_direction(frame, direction, ...)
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


def _formater_equation(coeffs):
    """Formate un polynôme y = P(x) dans le repère (O=bas-droit, x=haut, y=gauche)."""
    if len(coeffs) == 2:
        a, b = coeffs
        return f"y = {a:+.2f}x {b:+.0f}"
    if len(coeffs) == 3:
        a, b, c = coeffs
        return f"y = {a:+.4f}x^2 {b:+.2f}x {c:+.0f}"
    return "y = " + " ".join(f"{c:+.2f}x^{len(coeffs) - 1 - i}" for i, c in enumerate(coeffs))


def annoter_courbes_lignes(
    frame,
    courbes,
    couleur_int=(0, 255, 0),
    couleur_ext=(255, 255, 0),
    epaisseur=2,
    afficher_equations=True,
):
    """
    Trace sur une copie de `frame` les courbes intérieure et extérieure des lignes
    gauche et droite calculées par `equations_bords_lignes` dans le repère
    (O = coin bas-droit, X = bord droit vers le haut, Y = bord bas vers la gauche),
    et affiche leurs équations y = P(x).
    """
    sortie = frame.copy()
    h, w = sortie.shape[:2]
    lignes_texte = []

    for cote, etiquette in (("gauche", "G"), ("droite", "D")):
        infos = courbes[cote]
        x_min, x_max = infos["x_min"], infos["x_max"]
        if x_min is None or x_max is None:
            continue

        xs_repere = np.linspace(x_min, x_max, num=max(2, x_max - x_min + 1))
        px_ys = (h - 1) - xs_repere
        for cle, nom_court, couleur in (
            ("interieure", "int", couleur_int),
            ("exterieure", "ext", couleur_ext),
        ):
            coeffs = infos[cle]
            if coeffs is None:
                continue
            ys_repere = np.polyval(coeffs, xs_repere)
            px_xs = (w - 1) - ys_repere
            pts = np.column_stack((np.round(px_xs), np.round(px_ys))).astype(np.int32).reshape((-1, 1, 2))
            cv.polylines(sortie, [pts], isClosed=False, color=couleur, thickness=epaisseur, lineType=cv.LINE_AA)
            lignes_texte.append((f"{etiquette} {nom_court}: {_formater_equation(coeffs)}", couleur))

    if afficher_equations and lignes_texte:
        police = cv.FONT_HERSHEY_SIMPLEX
        echelle = 0.45
        ep_txt = 1
        marge = 6
        espacement = 4

        tailles = [cv.getTextSize(txt, police, echelle, ep_txt)[0] for txt, _ in lignes_texte]
        largeur_boite = max(t[0] for t in tailles) + 2 * marge
        hauteur_ligne = max(t[1] for t in tailles)
        hauteur_boite = len(lignes_texte) * hauteur_ligne + (len(lignes_texte) - 1) * espacement + 2 * marge

        x0 = max(0, w - largeur_boite - 6)
        y0 = 6
        x1 = min(w, x0 + largeur_boite)
        y1 = min(h, y0 + hauteur_boite)

        zone = sortie[y0:y1, x0:x1]
        sortie[y0:y1, x0:x1] = cv.addWeighted(zone, 0.35, np.zeros_like(zone), 0.65, 0)

        y_txt = y0 + marge + hauteur_ligne
        for txt, couleur in lignes_texte:
            cv.putText(sortie, txt, (x0 + marge, y_txt), police, echelle, couleur, ep_txt, cv.LINE_AA)
            y_txt += hauteur_ligne + espacement

    return sortie


def surligner_masque(frame, masque, couleur_bgr, alpha=0.4, inverser=False):
    """
    Surligne sur une copie de `frame` tous les pixels du masque avec `couleur_bgr`
    et une opacité `alpha` dans [0, 1] :
    - `inverser=False` : surligne les pixels actifs (`masque > 0`)
    - `inverser=True`  : surligne les pixels à zéro (`masque == 0`)
    """
    sortie = frame.copy()
    pixels = (masque == 0) if inverser else (masque > 0)
    if np.any(pixels):
        couleur = np.array(couleur_bgr, dtype=np.float32)
        sortie[pixels] = np.clip(
            sortie[pixels].astype(np.float32) * (1.0 - alpha) + couleur * alpha,
            0,
            255,
        ).astype(np.uint8)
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
    sortie = surligner_masque(frame, masque_fp, couleur_fp_bgr, alpha=alpha)
    sortie = surligner_masque(sortie, masque_fn, couleur_fn_bgr, alpha=alpha)
    return sortie


def dessiner_pourcentages(frame, metriques):
    """
    Affiche sur une copie de `frame` la sensibilité et la spécificité
    `[sensibilite, specificite]` (ratios à 3 décimales).
    """
    sensibilite, specificite = metriques
    txt_sens = f"{sensibilite:.3f}" if sensibilite is not None else "N/A"
    txt_spec = f"{specificite:.3f}" if specificite is not None else "N/A"

    sortie = frame.copy()
    h, w = sortie.shape[:2]

    echelle = max(0.35, min(0.8, min(h, w) / 480.0))
    epaisseur = 1 if echelle < 0.6 else 2
    police = cv.FONT_HERSHEY_SIMPLEX

    lignes = [
        f"Sens: {txt_sens}",
        f"Spec: {txt_spec}",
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


def _repere_vers_pixel(point_repere, h, w):
    """
    Convertit un point (X, Y) du repère géométrique (O = coin bas-droit,
    X vers le haut, Y vers la gauche) en coordonnées pixel (px_x, px_y) OpenCV.
    """
    x_repere, y_repere = point_repere
    return int(round((w - 1) - y_repere)), int(round((h - 1) - x_repere))


def _tracer_pointilles(image, p1, p2, couleur, epaisseur, longueur_tiret=12, longueur_espace=8):
    """OpenCV ne sait pas tracer de pointillés : on découpe le segment p1 -> p2 en petits tirets."""
    p1, p2 = np.array(p1, dtype=float), np.array(p2, dtype=float)
    longueur = float(np.linalg.norm(p2 - p1))
    if longueur == 0:
        return
    direction = (p2 - p1) / longueur
    pas = longueur_tiret + longueur_espace
    for debut in np.arange(0.0, longueur, pas):
        fin = min(debut + longueur_tiret, longueur)
        a = tuple(np.round(p1 + direction * debut).astype(int))
        b = tuple(np.round(p1 + direction * fin).astype(int))
        cv.line(image, a, b, couleur, epaisseur, cv.LINE_AA)


def annoter_vecteur_direction(
    frame,
    direction,
    couleur=(0, 0, 255),
    epaisseur=6,
    couleur_segment=(255, 255, 255),
    opacite_segment=0.5,
    afficher_segment=True,
    afficher_distances=True,
    afficher_robot=True,
    couleur_robot=(255, 120, 0),
):
    """
    Dessine sur une copie de `frame` le vecteur directionnel calculé par
    `calculer_vecteur_direction` :
    - (si `afficher_segment`) le segment entre les bords intérieurs des deux lignes
      (pointillés semi-transparents), dont le milieu est le point visé ;
    - (si `afficher_distances`) la distance en pixels entre le point visé et chaque bord ;
    - la flèche du bas-centre (robot) vers ce point visé ;
    - l'angle à suivre (ou "indisponible" si `direction` vaut None) ;
    - (si `afficher_robot`) la position supposée du robot (bas-centre), affichée même sans direction.
    """
    sortie = frame.copy()
    h, w = sortie.shape[:2]

    # Position supposée du robot : caméra centrée sur le robot -> milieu du bas de l'image.
    # Le point est remonté de son rayon pour être entièrement visible.
    rayon_robot = 12
    robot_px = (w // 2, h - 1 - rayon_robot)

    if direction is None:
        texte = "Direction : indisponible"
    else:
        # Passage du repère géométrique aux pixels pour pouvoir dessiner.
        cible_px = _repere_vers_pixel(direction["cible"], h, w)
        bord_g_px = _repere_vers_pixel(direction["bord_gauche"], h, w)
        bord_d_px = _repere_vers_pixel(direction["bord_droit"], h, w)

        # 1. Segment bord gauche <-> bord droit, discret à l'œil : tracé en pointillés
        #    sur un calque, puis mélangé à l'image avec une opacité réduite.
        if afficher_segment:
            calque = sortie.copy()
            _tracer_pointilles(calque, bord_g_px, bord_d_px, couleur_segment, 2)
            for bord in (bord_g_px, bord_d_px):
                cv.circle(calque, bord, 5, couleur_segment, -1, cv.LINE_AA)
            sortie = cv.addWeighted(calque, opacite_segment, sortie, 1 - opacite_segment, 0)

        # 1 bis. Distances point visé <-> bords, écrites au milieu de chaque demi-segment,
        #        juste au-dessus de la ligne de visée.
        if afficher_distances:
            for bord_px, distance in (
                (bord_g_px, direction["distance_gauche"]),
                (bord_d_px, direction["distance_droite"]),
            ):
                texte_dist = f"{distance:.0f} px"
                (tw_d, _), _ = cv.getTextSize(texte_dist, cv.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                milieu_x = (bord_px[0] + cible_px[0]) // 2
                position = (milieu_x - tw_d // 2, cible_px[1] - 12)
                cv.putText(sortie, texte_dist, position, cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv.LINE_AA)
                cv.putText(sortie, texte_dist, position, cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv.LINE_AA)

        # 2. Vecteur directionnel : flèche épaisse du robot (bas-centre) vers le milieu du segment.
        cv.arrowedLine(sortie, robot_px, cible_px, couleur, epaisseur, cv.LINE_AA, tipLength=0.12)
        cv.circle(sortie, cible_px, 10, couleur, -1, cv.LINE_AA)

        texte = f"Direction : angle = {direction['angle_deg']:+.1f} deg"

    # 2 bis. Point "robot", dessiné après la flèche pour rester par-dessus.
    if afficher_robot:
        cv.circle(sortie, robot_px, rayon_robot, couleur_robot, -1, cv.LINE_AA)
        cv.circle(sortie, robot_px, rayon_robot, (255, 255, 255), 2, cv.LINE_AA)
        cv.putText(sortie, "Robot", (robot_px[0] + rayon_robot + 6, robot_px[1] + 6),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(sortie, "Robot", (robot_px[0] + rayon_robot + 6, robot_px[1] + 6),
                   cv.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv.LINE_AA)

    # 3. Cartouche de texte en bas à gauche (fond sombre semi-transparent pour la lisibilité).
    police = cv.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv.getTextSize(texte, police, 0.6, 2)
    x0, y0, x1, y1 = 6, h - th - 18, 6 + tw + 12, h - 6
    sortie[y0:y1, x0:x1] = cv.addWeighted(sortie[y0:y1, x0:x1], 0.35, np.zeros_like(sortie[y0:y1, x0:x1]), 0.65, 0)
    cv.putText(sortie, texte, (x0 + 6, y1 - 6), police, 0.6, (255, 255, 255), 2, cv.LINE_AA)

    return sortie
