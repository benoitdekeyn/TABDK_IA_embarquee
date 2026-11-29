"""
Fonctions géométriques sans mémoire inter-frame (100 % stateless) pour calculer
la consigne de direction du robot à partir des masques lignes et route :
- calculer_vecteur_direction(masque_lignes, masque_route=None, ...) -> consigne ou None
"""

import cv2 as cv
import numpy as np


def _centre_route_sur_ligne(masque_route, px_y, w):
    """
    Retourne le milieu horizontal de la route sur la ligne `px_y`,
    ou `w // 2` si `masque_route` est absent / vide.
    """
    if masque_route is None:
        return w // 2
    cols_route = np.flatnonzero(masque_route[px_y])
    if cols_route.size == 0:
        return w // 2
    return int((cols_route[0] + cols_route[-1]) // 2)


def _bord_gauche(ligne_pixels, x_ref):
    """Retourne la colonne du bord intérieur gauche de la ligne jaune à gauche de `x_ref`, ou `None`."""
    cols = np.flatnonzero(ligne_pixels[:x_ref])
    return int(cols[-1]) if cols.size else None


def _bord_droit(ligne_pixels, x_ref):
    """Retourne la colonne du bord intérieur droit de la ligne jaune à droite de `x_ref`, ou `None`."""
    cols = np.flatnonzero(ligne_pixels[x_ref:])
    return x_ref + int(cols[0]) if cols.size else None


def _construire_info_bord(px_y, ys, bords, demi_longueur_tangente=28):
    """
    Sur la bande verticale autour de `px_y`, ajuste 2 tangentes locales (moitié haute et
    moitié basse), retient la plus verticale (`|dx/dy|` minimal) pour prolonger la portion
    droite de la route, et évalue le point de bord prolongé `px` à `y = px_y`.
    """
    ys_arr = np.asarray(ys, dtype=float)
    bords_arr = np.asarray(bords, dtype=float)

    candidats = []
    for masque_moitie in (ys_arr <= px_y, ys_arr >= px_y):
        ym, bm = ys_arr[masque_moitie], bords_arr[masque_moitie]
        if ym.size >= 2 and (ym.max() - ym.min()) > 0:
            a, b = np.polyfit(ym, bm, 1)  # x = a * y + b
            candidats.append((float(a), float(b)))

    if candidats:
        pente, ordonnee = min(candidats, key=lambda ab: abs(ab[0]))
        px_bord = pente * px_y + ordonnee
    elif ys_arr.size >= 2 and (ys_arr.max() - ys_arr.min()) > 0:
        a, b = np.polyfit(ys_arr, bords_arr, 1)
        pente = float(a)
        px_bord = float(a * px_y + b)
    else:
        pente = 0.0
        px_bord = float(np.median(bords_arr))

    # Garde-fou : le point prolongé ne doit pas s'écarter démesurément de la médiane brute
    med_brute = float(np.median(bords_arr))
    px_bord = float(np.clip(px_bord, med_brute - 25.0, med_brute + 25.0))

    norme = float(np.hypot(1.0, pente))
    tx, ty = pente / norme, 1.0 / norme  # tangente unitaire vers le bas
    tang_p1 = (
        int(round(px_bord - demi_longueur_tangente * tx)),
        int(round(px_y - demi_longueur_tangente * ty)),
    )
    tang_p2 = (
        int(round(px_bord + demi_longueur_tangente * tx)),
        int(round(px_y + demi_longueur_tangente * ty)),
    )

    return {
        "px": px_bord,
        "angle_deg": float(np.degrees(np.arctan(pente))),
        "tangente_p1": tang_p1,
        "tangente_p2": tang_p2,
    }


def _lire_bords_masque(masque_lignes, px_y, demi_bande, masque_route=None):
    """
    Lit les bords intérieurs gauche et droit sur `[px_y - demi_bande, px_y + demi_bande]`
    en partant du milieu de la route, et calcule pour chaque bord sa tangente locale.
    Retourne `(info_gauche, info_droite)` où chaque élément est un dict ou `None`.
    """
    h, w = masque_lignes.shape[:2]
    y_debut, y_fin = max(0, px_y - demi_bande), min(h, px_y + demi_bande + 1)

    ys_g, bords_g = [], []
    ys_d, bords_d = [], []
    for y in range(y_debut, y_fin):
        ligne = masque_lignes[y]
        x_ref = _centre_route_sur_ligne(masque_route, y, w)
        if ligne[x_ref] > 0:
            continue

        bg = _bord_gauche(ligne, x_ref)
        if bg is not None:
            ys_g.append(y)
            bords_g.append(bg)

        bd = _bord_droit(ligne, x_ref)
        if bd is not None:
            ys_d.append(y)
            bords_d.append(bd)

    nb_min = (y_fin - y_debut) / 2.0
    info_g = _construire_info_bord(px_y, ys_g, bords_g) if len(bords_g) >= nb_min else None
    info_d = _construire_info_bord(px_y, ys_d, bords_d) if len(bords_d) >= nb_min else None
    return info_g, info_d


def _est_route_segment(masque_route, p1_px, p2_px, part_route_min, nb_echantillons=40):
    """Vrai si le segment `p1_px -> p2_px` contient au moins `part_route_min` de pixels de route."""
    if masque_route is None:
        return True
    h, w = masque_route.shape[:2]
    xs = np.clip(np.round(np.linspace(p1_px[0], p2_px[0], nb_echantillons)).astype(int), 0, w - 1)
    ys = np.clip(np.round(np.linspace(p1_px[1], p2_px[1], nb_echantillons)).astype(int), 0, h - 1)
    return float(np.mean(masque_route[ys, xs] > 0)) >= part_route_min


def _trajet_coupe_ligne(masque_lignes, p1_px, p2_px, nb_echantillons=40):
    """Retourne True si le segment `p1_px -> p2_px` traverse un pixel de `masque_lignes`."""
    h, w = masque_lignes.shape[:2]
    xs = np.linspace(p1_px[0], p2_px[0], nb_echantillons)
    ys = np.linspace(p1_px[1], p2_px[1], nb_echantillons)
    # Ignorer les tout premiers pixels (bord inférieur) et les tout derniers (sur la cible)
    xs_i = np.clip(np.round(xs[2:-1]).astype(int), 0, w - 1)
    ys_i = np.clip(np.round(ys[2:-1]).astype(int), 0, h - 1)
    return bool(np.any(masque_lignes[ys_i, xs_i] > 0))


def _visee_deux_lignes(px_y, info_g, info_d, masque_route, part_route_min, h, w):
    """Calcule le point cible au milieu horizontal des deux bords jaunes sur la ligne `px_y`."""
    px_gauche = info_g["px"]
    px_droit = info_d["px"]
    demi_voie = (px_droit - px_gauche) / 2.0
    if demi_voie <= 0 or not (0 <= px_y < h - 5):
        return None
    if not _est_route_segment(masque_route, (px_gauche, px_y), (px_droit, px_y), part_route_min):
        return None

    px_cible_x = (px_gauche + px_droit) / 2.0
    # Passage pixels -> repère (O = coin bas-droit, X vers le haut, Y vers la gauche)
    x_visee = float((h - 1) - px_y)
    y_robot = (w - 1) / 2.0
    y_cible = (w - 1) - px_cible_x
    y_gauche = (w - 1) - px_gauche
    y_droite = (w - 1) - px_droit
    ecart = y_cible - y_robot

    return {
        "mode": "2 lignes",
        "hauteur_visee": px_y / (h - 1),
        "px_cible": (int(round(px_cible_x)), int(px_y)),
        "angle_deg": float(np.degrees(np.arctan2(ecart, x_visee))),
        "ecart_lateral_px": float(ecart),
        "cible": (x_visee, float(y_cible)),
        "bord_gauche": (x_visee, float(y_gauche)),
        "bord_droit": (x_visee, float(y_droite)),
        "demi_voie_px": float(demi_voie),
        "bandes_mesurees": [info_g, info_d],
    }


def _evaluer_trajet_repulsion(masque_lignes, robot_px, angle_deg, longueur_px, marge_bas_px):
    """
    Évalue le rayon `robot -> bout` selon `angle_deg` sur `longueur_px` :
    - retourne `("coupure", 1.0, 0.0, info)` si un pixel touche `masque_lignes` ;
    - retourne `("proximite", ratio, sens, info)` si un point passe dans la marge latérale
      `marge_bas_px * (0.4 + 0.6 * y_rel)` ;
    - retourne `(None, 0.0, 0.0, None)` si le trajet est entièrement hors de la marge.
    """
    h, w = masque_lignes.shape[:2]
    theta = np.radians(angle_deg)
    bout_x = robot_px[0] - longueur_px * np.sin(theta)
    bout_y = robot_px[1] - longueur_px * np.cos(theta)

    xs = np.linspace(robot_px[0], bout_x, 30)[3:]
    ys = np.linspace(robot_px[1], bout_y, 30)[3:]

    meilleur_ratio = 0.0
    meilleur_sens = 0.0
    info_prox = None

    for x_f, y_f in zip(xs, ys):
        px_x = int(np.clip(round(x_f), 0, w - 1))
        px_y = int(np.clip(round(y_f), 0, h - 1))
        ligne = masque_lignes[px_y]

        if ligne[px_x] > 0:
            return (
                "coupure",
                1.0,
                0.0,
                {"point_fleche": (px_x, px_y), "point_ligne": (px_x, px_y), "coupure": True},
            )

        y_rel = px_y / max(1, h - 1)
        marge = marge_bas_px * (0.4 + 0.6 * y_rel)

        bg = _bord_gauche(ligne, px_x)
        if bg is not None:
            dist_g = px_x - bg
            if dist_g < marge:
                ratio = 1.0 - dist_g / marge
                if ratio > meilleur_ratio:
                    meilleur_ratio = ratio
                    meilleur_sens = -1.0  # trop près à gauche -> repousser à droite
                    info_prox = {
                        "point_fleche": (px_x, px_y),
                        "point_ligne": (bg, px_y),
                        "coupure": False,
                    }

        bd = _bord_droit(ligne, px_x)
        if bd is not None:
            dist_d = bd - px_x
            if dist_d < marge:
                ratio = 1.0 - dist_d / marge
                if ratio > meilleur_ratio:
                    meilleur_ratio = ratio
                    meilleur_sens = +1.0  # trop près à droite -> repousser à gauche
                    info_prox = {
                        "point_fleche": (px_x, px_y),
                        "point_ligne": (bd, px_y),
                        "coupure": False,
                    }

    if meilleur_ratio > 0.0:
        return "proximite", meilleur_ratio, meilleur_sens, info_prox
    return None, 0.0, 0.0, None


def _calculer_repulsion(
    masque_lignes,
    masque_route,
    robot_px,
    angle_deg,
    pctg_hauteur_detection_repulsion,
    marge_bas_px,
    gain_proximite_deg=20.0,
    angle_max_deg=85.0,
    pas_increment_deg=2.0,
):
    """
    Vérifie la projection du trajet `robot -> bout` (sur `pctg_hauteur_detection_repulsion * h`) :
    - En cas de **coupure** directe d'une ligne jaune : incrémente l'angle par pas de `pas_increment_deg`
      jusqu'à sortir complètement de la marge de répulsion, en testant d'abord le côté qui contient
      le plus de pixels de route sous la hauteur `pctg_hauteur_detection_repulsion`, puis l'autre côté.
    - En cas de **proximité** simple : correction proportionnelle à la proximité.

    Retourne `(repulsion_deg, coupure_detectee, info_repulsion)`.
    """
    h, w = masque_lignes.shape[:2]
    longueur_px = pctg_hauteur_detection_repulsion * h

    danger, ratio_prox, sens_prox, info_init = _evaluer_trajet_repulsion(
        masque_lignes, robot_px, angle_deg, longueur_px, marge_bas_px
    )
    if danger is None:
        return 0.0, False, None

    if danger == "proximite":
        return float(sens_prox * ratio_prox * gain_proximite_deg), False, info_init

    # Cas "coupure" : déterminer quel côté contient le plus de route sous `pctg_hauteur_detection_repulsion`
    if masque_route is not None:
        y_min_zone = max(0, int(round((1.0 - pctg_hauteur_detection_repulsion) * h)))
        zone = masque_route[y_min_zone:, :] > 0
        route_g = int(np.count_nonzero(zone[:, : w // 2]))
        route_d = int(np.count_nonzero(zone[:, w // 2 :]))
        ordre_sens = (+1.0, -1.0) if route_g >= route_d else (-1.0, +1.0)
    else:
        ordre_sens = (+1.0, -1.0)

    # Incrémenter l'angle vers le côté prioritaire puis l'autre jusqu'à sortir de la marge
    repli_sans_coupure = None
    for sens in ordre_sens:
        delta = pas_increment_deg
        while True:
            angle_test = angle_deg + sens * delta
            if abs(angle_test) > angle_max_deg:
                break
            d_test, _, _, _ = _evaluer_trajet_repulsion(
                masque_lignes, robot_px, angle_test, longueur_px, marge_bas_px
            )
            if d_test is None:
                return float(angle_test - angle_deg), True, info_init
            if d_test == "proximite" and repli_sans_coupure is None:
                repli_sans_coupure = float(angle_test - angle_deg)
            delta += pas_increment_deg

    if repli_sans_coupure is not None:
        return repli_sans_coupure, True, info_init
    return float(ordre_sens[0] * angle_max_deg - angle_deg), True, info_init


def _rabattre_porte_sur_ilot(masque_lignes, ax, ay, bx, by, max_iter=3):
    """
    Si le segment `A -> B` de la porte de sortie traverse un îlot jaune (`masque_lignes > 0`),
    rabat la borne la plus proche sur le sommet de l'îlot qui dépasse le plus vers le côté
    ouvert (`cross < 0`), afin que la porte épouse le goulet le plus resserré sans couper de jaune.
    """
    h, w = masque_lignes.shape[:2]
    labels = None

    for _ in range(max_iter):
        xs_s = np.clip(np.round(np.linspace(ax, bx, 60)).astype(int), 0, w - 1)
        ys_s = np.clip(np.round(np.linspace(ay, by, 60)).astype(int), 0, h - 1)
        touches = np.flatnonzero(masque_lignes[ys_s[3:-3], xs_s[3:-3]] > 0)
        if touches.size == 0:
            break

        if labels is None:
            _, labels = cv.connectedComponents(masque_lignes)

        idx_t = int(touches[touches.size // 2]) + 3
        label_ilot = int(labels[ys_s[idx_t], xs_s[idx_t]])
        if label_ilot == 0:
            break

        iy, ix = np.nonzero(labels == label_ilot)
        abx, aby = bx - ax, by - ay
        cross = abx * (iy - ay) - aby * (ix - ax)
        masque_saillant = cross < 0
        if not np.any(masque_saillant):
            break

        idx_min = int(np.argmin(cross[masque_saillant]))
        px_sommet = float(ix[masque_saillant][idx_min])
        py_sommet = float(iy[masque_saillant][idx_min])

        if np.hypot(px_sommet - ax, py_sommet - ay) < np.hypot(px_sommet - bx, py_sommet - by):
            ax, ay = px_sommet, py_sommet
        else:
            bx, by = px_sommet, py_sommet

    return ax, ay, bx, by


def _visee_porte_sortie(
    masque_lignes,
    masque_route,
    robot_px,
    h,
    w,
    px_y_max=None,
    largeur_porte_max_px=1000.0,
    largeur_route_max_haut_px=800.0,
    marge_bord=4,
    min_ouverture_px=30,
):
    """
    Visée lointaine par « porte de sortie » sur le périmètre de la frame
    (bord gauche de bas en haut -> bord haut de gauche à droite -> bord droit de haut en bas) :
    - comble les trous intérieurs de `masque_route` et les encoches sans jaune sur le périmètre 1D,
    - teste les ouvertures par ordre décroissant de taille, rabat sur les îlots jaunes qui dépassent,
    - applique la limite `largeur_porte_max_px` (et `largeur_route_max_haut/bas` si horizontale),
    - interdit toute cible sous `px_y_max` (point orange) ou dont le trajet coupe une ligne jaune.
    """
    if masque_route is not None:
        masque_plein = np.zeros((h, w), dtype=np.uint8)
        contours, _ = cv.findContours(masque_route, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        if contours:
            cv.drawContours(masque_plein, contours, -1, 255, cv.FILLED)
        masque_libre = (masque_plein > 0) & (masque_lignes == 0)
    else:
        masque_libre = masque_lignes == 0

    m = min(marge_bord, h // 4, w // 4)
    ys_g = np.arange(h - 1 - m, m - 1, -1)
    xs_g = np.full_like(ys_g, m)
    xs_h = np.arange(m, w - m)
    ys_h = np.full_like(xs_h, m)
    ys_d = np.arange(m, h - m)
    xs_d = np.full_like(ys_d, w - 1 - m)

    xs = np.concatenate([xs_g, xs_h, xs_d])
    ys = np.concatenate([ys_g, ys_h, ys_d])
    libre = masque_libre[ys, xs].copy()
    jaune = masque_lignes[ys, xs] > 0

    # Combler sur le périmètre 1D toute encoche `libre == False` encadrée de route et SANS jaune
    trans_trous = np.diff(np.concatenate(([1], libre.astype(np.int8), [1])))
    deb_trous = np.flatnonzero(trans_trous == -1)
    fin_trous = np.flatnonzero(trans_trous == 1)
    for d, f in zip(deb_trous, fin_trous):
        if d > 0 and f < libre.size and not np.any(jaune[d:f]):
            libre[d:f] = True

    if not np.any(libre):
        return None

    transitions = np.diff(np.concatenate(([0], libre.astype(np.int8), [0])))
    debuts = np.flatnonzero(transitions == 1)
    fins = np.flatnonzero(transitions == -1)
    longueurs = fins - debuts

    for idx in np.argsort(longueurs)[::-1]:
        if longueurs[idx] < min_ouverture_px:
            break

        i0, i1 = int(debuts[idx]), int(fins[idx] - 1)
        ax, ay = float(xs[i0]), float(ys[i0])
        bx, by = float(xs[i1]), float(ys[i1])

        ax, ay, bx, by = _rabattre_porte_sur_ilot(masque_lignes, ax, ay, bx, by)

        px_cible_x = (ax + bx) / 2.0
        px_cible_y = (ay + by) / 2.0
        if not (0.0 <= px_cible_y < h - 5):
            continue
        if px_y_max is not None and px_cible_y >= px_y_max:
            continue

        largeur_porte = float(np.hypot(bx - ax, by - ay))
        if largeur_porte > largeur_porte_max_px:
            continue

        if abs(ay - by) <= 20.0:
            y_rel = px_cible_y / (h - 1)
            larg_max = largeur_route_max_haut_px + y_rel * (w - largeur_route_max_haut_px)
            if largeur_porte > larg_max:
                continue

        px_cible = (int(round(px_cible_x)), int(round(px_cible_y)))
        if _trajet_coupe_ligne(masque_lignes, robot_px, px_cible):
            continue

        x_visee = float((h - 1) - px_cible_y)
        y_robot = (w - 1) / 2.0
        y_cible = (w - 1) - px_cible_x
        ecart = y_cible - y_robot

        x_a, y_a = float((h - 1) - ay), float((w - 1) - ax)
        x_b, y_b = float((h - 1) - by), float((w - 1) - bx)
        demi_porte = largeur_porte / 2.0

        return {
            "mode": "porte sortie",
            "hauteur_visee": px_cible_y / (h - 1),
            "px_cible": px_cible,
            "angle_deg": float(np.degrees(np.arctan2(ecart, x_visee))),
            "ecart_lateral_px": float(ecart),
            "cible": (x_visee, float(y_cible)),
            "bord_gauche": (x_a, y_a),
            "bord_droit": (x_b, y_b),
            "demi_voie_px": demi_porte,
            "bandes_mesurees": [],
        }

    return None


def _marquer_segments_droits(lectures, angle_bord_droit_max, seuil_courbure_deg, pas_voisins=2):
    """
    Pour chaque bord détecté (gauche et droit) dans `lectures`, calcule sa courbure locale
    `|angle(i + pas) - angle(i - pas)|` (en deg) et renseigne `bon_sens` et `est_droit`
    (tangente stable et orientée dans le sens convergent d'une route droite).
    """
    n = len(lectures)
    for idx_cote, est_gauche in ((1, True), (2, False)):
        for i in range(n):
            info = lectures[i][idx_cote]
            if info is None:
                continue

            ang = info["angle_deg"]
            bon_sens = (
                (-angle_bord_droit_max <= ang <= 5.0)
                if est_gauche
                else (-5.0 <= ang <= angle_bord_droit_max)
            )

            i_bas = max(0, i - pas_voisins)
            i_haut = min(n - 1, i + pas_voisins)
            info_bas = lectures[i_bas][idx_cote] if i_bas != i else None
            info_haut = lectures[i_haut][idx_cote] if i_haut != i else None

            if info_bas is not None and info_haut is not None:
                courbure = abs(info_haut["angle_deg"] - info_bas["angle_deg"])
            elif info_haut is not None:
                courbure = abs(info_haut["angle_deg"] - ang)
            elif info_bas is not None:
                courbure = abs(ang - info_bas["angle_deg"])
            else:
                courbure = 999.0

            info["bon_sens"] = bon_sens
            info["est_droit"] = bool(bon_sens and courbure <= seuil_courbure_deg)


def calculer_vecteur_direction(
    masque_lignes,
    masque_route=None,
    pctg_hauteur_proche_min=0.35,
    pctg_marge_haut_loin=0.30,
    angle_max_recentrage=20.0,
    pctg_hauteur_detection_repulsion=0.65,
    coef_marge_repulsion=0.14,
    pctg_largeur_route_max_haut=0.62,
    pctg_largeur_max_visee_loin=0.78,
    angle_bord_droit_max=65.0,
    seuil_courbure_deg=6.0,
    angle_max_deg=85.0,
):
    """
    Calcule la consigne de direction 100 % sur la frame courante (aucune mémoire inter-frame,
    paramètres indépendants de la résolution en fractions de `w` / `h`) :
    - Visée PROCHE (orange, dans `[pctg_hauteur_proche_min, 0.95]`) :
      ligne 2-bords `est_droit` la plus basse (repli sur les tangentes les plus verticales).
    - Visée LOINTAINE (rouge) par ordre de priorité (trajet libre sans couper de jaune) :
      1. `2 lignes (haut)` : 2 bords jaunes tout en haut de la frame (`px_y <= 20`) ;
      2. `2 lignes (droit)` / `2 lignes (resserree)` : au moins `pctg_marge_haut_loin` (30 %)
         de la hauteur restante au-dessus du proche (ou `<= 30 %` si proche absent) ;
      3. `porte sortie` : plus grande ouverture de route sur le périmètre au-dessus du proche,
         rabattue sur les coins d'îlots et plafonnée à `PCTG_LARGEUR_MAX_VISEE_LOIN * w`.
    - Répulsion de sécurité sur `pctg_hauteur_detection_repulsion * h` :
      en cas de coupure, incrémente l'angle jusqu'à sortir de la marge `coef_marge_repulsion * w`
      en testant d'abord le côté contenant le plus de route.

    Retourne `None` si aucune visée n'est possible, sinon le dict `consigne`.
    """
    h, w = masque_lignes.shape[:2]
    robot_px = (w // 2, h - 1)

    pas_px = max(4, h // 72)
    demi_bande = max(8, int(round(0.035 * h)))
    part_route_min = 0.5
    marge_repulsion_px = coef_marge_repulsion * w
    largeur_route_max_haut_px = pctg_largeur_route_max_haut * w
    largeur_porte_max_px = pctg_largeur_max_visee_loin * w

    px_y_bas = int(round(0.95 * (h - 1)))
    px_y_haut_proche = int(round(pctg_hauteur_proche_min * (h - 1)))
    px_y_bord_haut = 5

    # 1. Lecture des bords de `px_y_bas` jusqu'au bord supérieur de la frame (`px_y_bord_haut`)
    ys_scan = list(range(px_y_bas, px_y_bord_haut - 1, -pas_px))
    if ys_scan[-1] != px_y_bord_haut:
        ys_scan.append(px_y_bord_haut)

    lectures = [
        (px_y, *_lire_bords_masque(masque_lignes, px_y, demi_bande, masque_route=masque_route))
        for px_y in ys_scan
    ]
    _marquer_segments_droits(lectures, angle_bord_droit_max, seuil_courbure_deg)

    def _largeur_valide(visee):
        if visee is None:
            return False
        y_rel = visee["hauteur_visee"]
        larg_max = largeur_route_max_haut_px + y_rel * (w - largeur_route_max_haut_px)
        return (2.0 * visee["demi_voie_px"]) <= larg_max

    # 2. Visée PROCHE (orange) : ligne 2-bords `est_droit` la plus basse dans [35 %, 95 %]
    proche = None
    repli_proche = None
    meilleur_score_repli = None
    for px_y, info_g, info_d in lectures:
        if px_y < px_y_haut_proche or info_g is None or info_d is None:
            continue
        v = _visee_deux_lignes(px_y, info_g, info_d, masque_route, part_route_min, h, w)
        if not _largeur_valide(v):
            continue
        if info_g["est_droit"] and info_d["est_droit"]:
            proche = v
            break
        score = (
            0 if (info_g["bon_sens"] and info_d["bon_sens"]) else 1,
            max(abs(info_g["angle_deg"]), abs(info_d["angle_deg"])),
        )
        if meilleur_score_repli is None or score < meilleur_score_repli:
            meilleur_score_repli = score
            repli_proche = v
    if proche is None:
        proche = repli_proche

    # 3. Visée LOINTAINE (rouge) :
    #    Priorité 1 : 2 bords jaunes tout en haut de l'écran (<= 20 px)
    loin = None
    for px_y, info_g, info_d in reversed(lectures):
        if px_y > 20:
            break
        if info_g is not None and info_d is not None:
            v = _visee_deux_lignes(px_y, info_g, info_d, masque_route, part_route_min, h, w)
            if _largeur_valide(v) and not _trajet_coupe_ligne(masque_lignes, robot_px, v["px_cible"]):
                v["mode"] = "2 lignes (haut)"
                loin = v
                break

    #    Priorité 2 : 2 bords jaunes au-dessus du proche (droit le plus haut, sinon plus resserré)
    if loin is None:
        y_max_loin = (
            proche["hauteur_visee"] * (1.0 - pctg_marge_haut_loin)
            if proche is not None
            else pctg_marge_haut_loin
        )
        px_y_max_loin = int(round(y_max_loin * (h - 1)))

        repli_resserre = None
        meilleure_largeur = None
        for px_y, info_g, info_d in reversed(lectures):
            if px_y > px_y_max_loin:
                break
            if info_g is None or info_d is None:
                continue
            v = _visee_deux_lignes(px_y, info_g, info_d, masque_route, part_route_min, h, w)
            if not (_largeur_valide(v) and not _trajet_coupe_ligne(masque_lignes, robot_px, v["px_cible"])):
                continue
            if info_g["est_droit"] and info_d["est_droit"]:
                v["mode"] = "2 lignes (droit)"
                loin = v
                break
            if meilleure_largeur is None or v["demi_voie_px"] < meilleure_largeur:
                meilleure_largeur = v["demi_voie_px"]
                v["mode"] = "2 lignes (resserree)"
                repli_resserre = v
        if loin is None:
            loin = repli_resserre

    #    Priorité 3 : porte de sortie sur le périmètre (au-dessus du proche, trajet libre, <= 1000 px)
    if loin is None:
        loin = _visee_porte_sortie(
            masque_lignes,
            masque_route,
            robot_px,
            h,
            w,
            px_y_max=proche["px_cible"][1] if proche is not None else None,
            largeur_porte_max_px=largeur_porte_max_px,
            largeur_route_max_haut_px=largeur_route_max_haut_px,
        )

    if proche is None and loin is None:
        return None

    # 4. Combinaison anticipation (loin) + centrage latéral (proche, borné à [-1, +1])
    ecart_normalise = None
    if proche is not None and proche["demi_voie_px"] > 0:
        ecart_normalise = float(np.clip(proche["ecart_lateral_px"] / proche["demi_voie_px"], -1.0, 1.0))

    angle = 0.0
    if loin is not None:
        angle += loin["angle_deg"]
    if ecart_normalise is not None:
        angle += angle_max_recentrage * ecart_normalise

    # 5. Répulsion sur la projection de la consigne
    repulsion_deg, coupure, info_repulsion = _calculer_repulsion(
        masque_lignes,
        masque_route,
        robot_px,
        angle,
        pctg_hauteur_detection_repulsion,
        marge_repulsion_px,
        angle_max_deg=angle_max_deg,
    )
    angle_final = float(np.clip(angle + repulsion_deg, -angle_max_deg, angle_max_deg))

    tangentes_essai = [
        (info["tangente_p1"], info["tangente_p2"], info["est_droit"])
        for _, info_g, info_d in lectures
        for info in (info_g, info_d)
        if info is not None
    ]

    theta = np.radians(angle_final)
    return {
        "angle_deg": float(angle_final),
        "vecteur": (float(np.cos(theta)), float(np.sin(theta))),
        "ecart_normalise": None if ecart_normalise is None else float(ecart_normalise),
        "repulsion_deg": float(repulsion_deg),
        "coupure_ligne": coupure,
        "info_repulsion": info_repulsion,
        "tangentes_essai": tangentes_essai,
        "proche": proche,
        "loin": loin,
    }
