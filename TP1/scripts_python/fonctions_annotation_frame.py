"""
Fonctions d'annotation sur une frame OpenCV à partir de données calculées en amont :
- tracer_contours(frame, contours, couleur, epaisseur)
- tracer_vecteurs_centres(frame, contours, ...)
- annoter_courbes_lignes(frame, courbes, ...)
- surligner_masque(frame, masque, couleur_bgr, alpha=0.4, inverser=False)
- dessiner_zones_fausses(frame, masque_fp, masque_fn, alpha=0.45)
- dessiner_pourcentages(frame, pourcentages)
- annoter_vecteur_direction(frame, consigne, ...)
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


def _dessiner_visee(sortie, visee, couleur_point, couleur_segment, opacite_segment, afficher_segment, afficher_distances):
    """Dessine une visée (proche ou lointaine) : pointillés bord(s) <-> cible, distances, point visé."""
    h, w = sortie.shape[:2]
    # En mode "bord gauche" / "bord droit", l'un des deux bords vaut None.
    cible_px = _repere_vers_pixel(visee["cible"], h, w)
    bords = [
        (_repere_vers_pixel(visee[cle_bord], h, w), visee[cle_dist])
        for cle_bord, cle_dist in (("bord_gauche", "distance_gauche"), ("bord_droit", "distance_droite"))
        if visee[cle_bord] is not None
    ]

    # Segment(s) bord <-> point visé :
    # - en mode "porte sortie" : segment bleu clair reliant les 2 bornes sur le périmètre de la frame
    # - sinon : pointillés blancs + tangente locale (cyan) et épaisseur perpendiculaire (magenta).
    if afficher_segment:
        est_porte = visee.get("mode") == "porte sortie"
        col_seg = (255, 220, 100) if est_porte else couleur_segment
        opacite = 0.85 if est_porte else opacite_segment
        calque = sortie.copy()
        for bord_px, _ in bords:
            _tracer_pointilles(calque, bord_px, cible_px, col_seg, 3 if est_porte else 2)
            cv.circle(calque, bord_px, 7 if est_porte else 5, col_seg, -1, cv.LINE_AA)
        sortie = cv.addWeighted(calque, opacite, sortie, 1 - opacite, 0)

        for bande in visee.get("bandes_mesurees", []):
            # Tangente locale au bord jaune (trait plein cyan)
            if bande.get("tangente_p1") is not None and bande.get("tangente_p2") is not None:
                cv.line(sortie, bande["tangente_p1"], bande["tangente_p2"], (255, 255, 0), 2, cv.LINE_AA)
            # Épaisseur perpendiculaire mesurée à travers la bande jaune (trait plein magenta)
            if bande.get("epaisseur_p1") is not None and bande.get("epaisseur_p2") is not None:
                cv.line(sortie, bande["epaisseur_p1"], bande["epaisseur_p2"], (255, 0, 255), 3, cv.LINE_AA)

    # Distances courtes uniquement (minimum de chiffres à l'écran)
    if afficher_distances:
        for bord_px, distance in bords:
            texte_dist = f"{distance:.0f} px"
            (tw_d, _), _ = cv.getTextSize(texte_dist, cv.FONT_HERSHEY_SIMPLEX, 0.48, 2)
            milieu_x = (bord_px[0] + cible_px[0]) // 2
            milieu_y = (bord_px[1] + cible_px[1]) // 2
            pos_x = max(6, min(w - tw_d - 6, milieu_x - tw_d // 2))
            position = (pos_x, max(20, milieu_y - 10))
            cv.putText(sortie, texte_dist, position, cv.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 4, cv.LINE_AA)
            cv.putText(sortie, texte_dist, position, cv.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv.LINE_AA)

    cv.circle(sortie, cible_px, 10, couleur_point, -1, cv.LINE_AA)
    cv.circle(sortie, cible_px, 10, (255, 255, 255), 2, cv.LINE_AA)
    return sortie


def _point_bout_vecteur(origine_px, angle_deg, longueur_px):
    """Calcule l'extrémité pixel d'un vecteur partant de `origine_px` selon `angle_deg` (> 0 = gauche)."""
    theta = np.radians(angle_deg)
    return (
        int(round(origine_px[0] - longueur_px * np.sin(theta))),
        int(round(origine_px[1] - longueur_px * np.cos(theta))),
    )


def annoter_vecteur_direction(
    frame,
    consigne,
    couleur=(0, 255, 0),
    couleur_loin=(0, 0, 255),
    couleur_proche=(0, 165, 255),
    epaisseur=6,
    longueur_fleche=0.4,
    couleur_segment=(255, 255, 255),
    opacite_segment=0.5,
    afficher_segment=True,
    afficher_distances=True,
    afficher_consigne=True,
):
    """
    Dessine sur une copie de `frame` la consigne calculée par `calculer_vecteur_direction` :
    - pour chaque visée (lointaine en rouge, proche en orange) : le point visé et,
      (si `afficher_segment`) les pointillés bord(s) <-> point visé,
      (si `afficher_distances`) les distances point visé <-> bords ;
    - (si `afficher_consigne`) :
      * les 2 vecteurs composants en pointillés depuis le robot (rouge = angle loin,
        orange = correction proche) + un arc orange reliant le vecteur rouge au vecteur
        vert pour montrer visuellement que vert = rouge + orange ;
      * la flèche de consigne finale en vert (`angle_deg`), de longueur fixe ;
    - un cartouche détaillant la somme `Consigne = Loin + Proche`.
    """
    sortie = frame.copy()
    h, w = sortie.shape[:2]

    if consigne is None:
        lignes = [("Consigne : indisponible" if afficher_consigne else "Visees : indisponibles", (255, 255, 255))]
    else:
        # 0. Fines lignes (épaisseur 1) pour chaque tangente d'essai :
        #    vert pâle = tronçon droit stable (`est_droit`), blanc pâle = arrondi / évasement
        tangentes_essai = consigne.get("tangentes_essai", [])
        if afficher_segment and tangentes_essai:
            calque_tang = sortie.copy()
            for p1, p2, est_droit in tangentes_essai:
                col_t = (100, 255, 100) if est_droit else (220, 220, 220)
                cv.line(calque_tang, p1, p2, col_t, 1, cv.LINE_AA)
            sortie = cv.addWeighted(calque_tang, 0.55, sortie, 0.45, 0)

        # 1. Les deux visées (la proche est dessinée en dernier pour rester visible en bas).
        for visee, couleur_point in ((consigne["loin"], couleur_loin), (consigne["proche"], couleur_proche)):
            if visee is not None:
                sortie = _dessiner_visee(
                    sortie, visee, couleur_point, couleur_segment, opacite_segment,
                    afficher_segment, afficher_distances,
                )

        loin, proche = consigne["loin"], consigne["proche"]
        angle_final = consigne["angle_deg"]
        angle_loin = loin["angle_deg"] if loin is not None else 0.0
        repulsion_deg = consigne.get("repulsion_deg", 0.0)
        angle_proche = angle_final - angle_loin - repulsion_deg

        # 2. Ligne de référence verticale (axe du robot, perpendiculaire au bas),
        #    droites pointillées vers le point rouge (loin) et le point orange (proche),
        #    arc orange (verticale -> point orange), arc de correction (rouge -> vert),
        #    puis flèche verte finale.
        if afficher_consigne:
            robot_px = (w // 2, h - 1)
            longueur = longueur_fleche * h

            # Ligne de référence verticale (0 deg, perpendiculaire au bord bas)
            haut_ref = (robot_px[0], max(0, int(round(robot_px[1] - longueur * 1.15))))
            _tracer_pointilles(sortie, robot_px, haut_ref, (200, 200, 200), 2, longueur_tiret=8, longueur_espace=8)

            # Droite pointillée rouge : robot -> point rouge (visée lointaine)
            if loin is not None:
                cible_loin_px = _repere_vers_pixel(loin["cible"], h, w)
                _tracer_pointilles(sortie, robot_px, cible_loin_px, couleur_loin, 2)

            # Droite pointillée orange : robot -> point orange (visée proche)
            # + petit arc entre la verticale (0 deg) et cette droite
            if proche is not None:
                cible_proche_px = _repere_vers_pixel(proche["cible"], h, w)
                _tracer_pointilles(sortie, robot_px, cible_proche_px, couleur_proche, 2)

                angle_geom_proche = proche["angle_deg"]
                if abs(angle_geom_proche) >= 0.5:
                    rayon_ref = int(round(longueur * 0.30))
                    a_vert = -90.0
                    a_p = -90.0 - angle_geom_proche
                    cv.ellipse(
                        sortie,
                        robot_px,
                        (rayon_ref, rayon_ref),
                        0.0,
                        min(a_vert, a_p),
                        max(a_vert, a_p),
                        couleur_proche,
                        2,
                        cv.LINE_AA,
                    )

            # Arc orange (proportionnel au décalage proche) entre la droite rouge et la flèche verte
            if loin is not None and proche is not None and abs(angle_proche) >= 0.5:
                rayon_arc = int(round(longueur * 0.60))
                a1 = -90.0 - angle_loin
                a2 = -90.0 - angle_final
                cv.ellipse(
                    sortie,
                    robot_px,
                    (rayon_arc, rayon_arc),
                    0.0,
                    min(a1, a2),
                    max(a1, a2),
                    couleur_proche,
                    3,
                    cv.LINE_AA,
                )

            # Alerte visuelle de répulsion / coupure de ligne jaune si active
            info_rep = consigne.get("info_repulsion")
            if info_rep is not None and abs(repulsion_deg) >= 0.5:
                p_fl = info_rep["point_fleche"]
                p_lg = info_rep["point_ligne"]
                col_alerte = (0, 0, 255) if info_rep["coupure"] else (0, 215, 255)
                if p_fl != p_lg:
                    cv.line(sortie, p_fl, p_lg, col_alerte, 3, cv.LINE_AA)
                cv.circle(sortie, p_lg, 14, col_alerte, 3, cv.LINE_AA)
                cv.circle(sortie, p_lg, 6, (255, 255, 255), -1, cv.LINE_AA)
                if info_rep["coupure"]:
                    cv.line(sortie, (p_lg[0] - 10, p_lg[1] - 10), (p_lg[0] + 10, p_lg[1] + 10), col_alerte, 3, cv.LINE_AA)
                    cv.line(sortie, (p_lg[0] - 10, p_lg[1] + 10), (p_lg[0] + 10, p_lg[1] - 10), col_alerte, 3, cv.LINE_AA)

            # Flèche verte finale : somme des deux contributions
            bout_px = _point_bout_vecteur(robot_px, angle_final, longueur)
            cv.arrowedLine(sortie, robot_px, bout_px, couleur, epaisseur, cv.LINE_AA, tipLength=0.15)

        # 3. Cartouche dans le coin supérieur gauche : modes en cours (consigne, loin, proche)
        lignes = []
        if afficher_consigne:
            if abs(repulsion_deg) >= 0.5:
                motif = "Repulsion COUPURE" if consigne.get("coupure_ligne") else "Repulsion PROXIMITE"
                mode_consigne = f"{motif} ({repulsion_deg:+.1f} deg)"
            elif loin is not None and proche is not None:
                mode_consigne = "Loin + Proche"
            elif loin is not None:
                mode_consigne = "Loin seul"
            else:
                mode_consigne = "Proche seul"
            lignes.append((f"Consigne : {angle_final:+.1f} deg [{mode_consigne}]", couleur))

        lignes.append((
            f"Loin   : {loin['mode']}" if loin is not None else "Loin   : indisponible",
            couleur_loin if loin is not None else (200, 200, 200),
        ))
        lignes.append((
            f"Proche : {proche['mode']}" if proche is not None else "Proche : indisponible",
            couleur_proche if proche is not None else (200, 200, 200),
        ))
        lignes.append(("Vert: droit | Blanc: courbe | Cyan: retenue | Bleu: porte", (220, 220, 220)))

    # 4. Cartouche de texte en haut à gauche (fond sombre semi-transparent pour la lisibilité).
    police, echelle, ep = cv.FONT_HERSHEY_SIMPLEX, 0.55, 2
    tailles = [cv.getTextSize(txt, police, echelle, ep)[0] for txt, _ in lignes]
    hauteur_ligne = max(t[1] for t in tailles) + 8
    x0, y0 = 8, 8
    x1 = min(w - 4, x0 + max(t[0] for t in tailles) + 14)
    y1 = min(h - 4, y0 + hauteur_ligne * len(lignes) + 8)
    sortie[y0:y1, x0:x1] = cv.addWeighted(sortie[y0:y1, x0:x1], 0.35, np.zeros_like(sortie[y0:y1, x0:x1]), 0.65, 0)
    for i, (txt, col_txt) in enumerate(lignes):
        cv.putText(sortie, txt, (x0 + 7, y0 + 6 + hauteur_ligne * (i + 1) - 6), police, echelle, col_txt, ep, cv.LINE_AA)

    return sortie
