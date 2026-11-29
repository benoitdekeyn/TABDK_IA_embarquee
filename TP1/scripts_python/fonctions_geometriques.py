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


def _mesurer_bande_gauche(ligne_pixels, x_ref):
    """
    Retourne `(bord_interieur_gauche, largeur_bande_gauche, coupee_bord_ecran)` à gauche de `x_ref`,
    ou `(None, None, False)` si aucune bande n'est trouvée.
    `coupee_bord_ecran` vaut True si la bande touche le bord gauche de l'image (`x == 0`).
    """
    cols = np.flatnonzero(ligne_pixels[:x_ref])
    if cols.size == 0:
        return None, None, False
    bord_int = int(cols[-1])
    zeros = np.flatnonzero(ligne_pixels[:bord_int] == 0)
    if zeros.size == 0:
        return bord_int, bord_int + 1, True
    bord_ext = int(zeros[-1]) + 1
    return bord_int, bord_int - bord_ext + 1, False


def _mesurer_bande_droite(ligne_pixels, x_ref):
    """
    Retourne `(bord_interieur_droit, largeur_bande_droite, coupee_bord_ecran)` à droite de `x_ref`,
    ou `(None, None, False)` si aucune bande n'est trouvée.
    `coupee_bord_ecran` vaut True si la bande touche le bord droit de l'image (`x == w - 1`).
    """
    w = ligne_pixels.size
    cols = np.flatnonzero(ligne_pixels[x_ref:])
    if cols.size == 0:
        return None, None, False
    bord_int = x_ref + int(cols[0])
    zeros = np.flatnonzero(ligne_pixels[bord_int:] == 0)
    if zeros.size == 0:
        return bord_int, w - bord_int, True
    bord_ext = bord_int + int(zeros[0]) - 1
    return bord_int, bord_ext - bord_int + 1, False


def _mesurer_epaisseur_normale(masque_lignes, px_bord, px_y, nx, ny, max_dist=150):
    """
    Mesure directement l'épaisseur perpendiculaire réelle `e_perp` de la bande jaune en avançant
    pixel par pixel le long de `-n` (perpendiculairement à la tangente locale, vers l'extérieur
    de la route) à partir de `(px_bord, px_y)`.

    Retourne `(e_perp, coupee_bord_ecran, p_int_px, p_ext_px)`.
    """
    h, w = masque_lignes.shape[:2]
    debut = None
    fin = None
    coupee = False

    for step in range(max_dist):
        xf = px_bord - step * nx
        yf = px_y - step * ny
        xi = int(round(xf))
        yi = int(round(yf))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            coupee = True
            fin = step
            break
        if masque_lignes[yi, xi] > 0:
            if debut is None:
                debut = step
        else:
            if debut is not None:
                fin = step
                break
            if step > 3:
                return 0.0, False, None, None

    if debut is None or fin is None or fin <= debut:
        return 0.0, coupee, None, None

    e_perp = float(fin - debut)
    p_int = (int(round(px_bord - debut * nx)), int(round(px_y - debut * ny)))
    p_ext = (int(round(px_bord - fin * nx)), int(round(px_y - fin * ny)))
    return e_perp, coupee, p_int, p_ext


def _construire_info_bande(masque_lignes, px_y, ys, bords, cote, demi_longueur_tangente=28):
    """
    Sur la bande verticale autour de `px_y` (~5 à 10 % de la hauteur d'image), calcule
    2 tangentes locales :
    - celle de la moitié haute (`y <= px_y`)
    - celle de la moitié basse (`y >= px_y`)
    Retient la plus verticale des deux (`|dx/dy|` minimal) pour prolonger la portion droite
    de la route et éviter de dériver dans les arrondis de carrefour.
    Évalue le point de bord prolongé `px_bord` sur cette tangente à `y = px_y`.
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
        # Tangente la plus verticale = celle dont |dx/dy| est minimal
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
    if cote == "gauche":
        nx, ny = 1.0 / norme, -pente / norme   # normale vers la droite (intérieur route)
    else:
        nx, ny = -1.0 / norme, pente / norme   # normale vers la gauche (intérieur route)

    e_perp, coupee, p_int, p_ext = _mesurer_epaisseur_normale(masque_lignes, px_bord, px_y, nx, ny)
    angle_deg = float(np.degrees(np.arctan(pente)))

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
        "e_perp": e_perp,
        "pente": pente,
        "nx": nx,
        "ny": ny,
        "angle_deg": angle_deg,
        "coupee": coupee,
        "tangente_p1": tang_p1,
        "tangente_p2": tang_p2,
        "epaisseur_p1": p_int,
        "epaisseur_p2": p_ext,
    }


def _lire_bords_masque(masque_lignes, px_y, demi_bande, masque_route=None):
    """
    Lit les bords intérieurs des bandes jaunes gauche et droite sur `[px_y - demi_bande, px_y + demi_bande]`,
    en partant du milieu de la route, puis calcule pour chaque bord sa tangente locale, sa normale
    vers la route et son épaisseur perpendiculaire réelle `e_perp`.

    Retourne `(info_gauche, info_droite)` où chaque info est un dict ou `None`.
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

        bg, _, _ = _mesurer_bande_gauche(ligne, x_ref)
        if bg is not None:
            ys_g.append(y)
            bords_g.append(bg)

        bd, _, _ = _mesurer_bande_droite(ligne, x_ref)
        if bd is not None:
            ys_d.append(y)
            bords_d.append(bd)

    nb_min = (y_fin - y_debut) / 2.0
    info_g = (
        _construire_info_bande(masque_lignes, px_y, ys_g, bords_g, "gauche")
        if len(bords_g) >= nb_min
        else None
    )
    info_d = (
        _construire_info_bande(masque_lignes, px_y, ys_d, bords_d, "droite")
        if len(bords_d) >= nb_min
        else None
    )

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


def _direction_sur_ligne(
    px_y,
    info_g,
    info_d,
    ratio_demi_voie_bande,
    masque_route,
    part_route_min,
    h,
    w,
):
    """
    Calcule le point cible à partir de la ligne `px_y` (sans aucune mémoire inter-frame) :
    1. `"2 lignes"`    : cible = milieu horizontal des deux bords (même si un bord touche l'écran).
    2. `"bord gauche"` : si la bande n'est pas tronquée par le bord de l'écran, cible décalée de
       `ratio_demi_voie_bande * e_perp` selon la normale à la bande vers l'intérieur de la route.
    3. `"bord droit"`  : idem depuis le bord droit.
    """
    px_gauche = info_g["px"] if info_g is not None else None
    px_droit = info_d["px"] if info_d is not None else None
    px_cible_y = float(px_y)

    if px_gauche is not None and px_droit is not None:
        mode = "2 lignes"
        px_cible_x = (px_gauche + px_droit) / 2.0
        demi_voie = (px_droit - px_gauche) / 2.0
    elif info_g is not None and not info_g["coupee"] and info_g["e_perp"] > 0:
        mode = "bord gauche (tangente)"
        demi_voie = ratio_demi_voie_bande * info_g["e_perp"]
        if abs(info_g["angle_deg"]) > 50.0:
            px_cible_x = px_gauche + demi_voie * info_g["nx"]
            px_cible_y = px_y + demi_voie * info_g["ny"]
        else:
            px_cible_x = px_gauche + demi_voie
    elif info_d is not None and not info_d["coupee"] and info_d["e_perp"] > 0:
        mode = "bord droit (tangente)"
        demi_voie = ratio_demi_voie_bande * info_d["e_perp"]
        if abs(info_d["angle_deg"]) > 50.0:
            px_cible_x = px_droit + demi_voie * info_d["nx"]
            px_cible_y = px_y + demi_voie * info_d["ny"]
        else:
            px_cible_x = px_droit - demi_voie
    else:
        return None

    # La cible doit rester au-dessus du robot et dans une zone majoritairement sur la route
    if not (0.0 <= px_cible_y < h - 5):
        return None

    if mode == "2 lignes":
        if not _est_route_segment(masque_route, (px_gauche, px_y), (px_droit, px_y), part_route_min):
            return None
    else:
        px_bord = px_gauche if info_g is not None and mode.startswith("bord gauche") else px_droit
        if not _est_route_segment(masque_route, (px_bord, px_y), (px_cible_x, px_cible_y), part_route_min):
            return None

    # Passage pixels -> repère (O = coin bas-droit, X vers le haut, Y vers la gauche)
    x_bord = float((h - 1) - px_y)
    x_visee = float((h - 1) - px_cible_y)
    y_robot = (w - 1) / 2.0
    y_cible = (w - 1) - px_cible_x
    y_gauche = (w - 1) - px_gauche if px_gauche is not None else None
    y_droite = (w - 1) - px_droit if px_droit is not None else None
    ecart = y_cible - y_robot

    return {
        "mode": mode,
        "hauteur_visee": px_y / (h - 1),
        "px_cible": (int(round(px_cible_x)), int(round(px_cible_y))),
        "angle_deg": float(np.degrees(np.arctan2(ecart, x_visee))),
        "ecart_lateral_px": float(ecart),
        "cible": (x_visee, float(y_cible)),
        "bord_gauche": (x_bord, float(y_gauche)) if y_gauche is not None else None,
        "bord_droit": (x_bord, float(y_droite)) if y_droite is not None else None,
        "distance_gauche": float(np.hypot(x_bord - x_visee, y_gauche - y_cible)) if y_gauche is not None else None,
        "distance_droite": float(np.hypot(x_bord - x_visee, y_cible - y_droite)) if y_droite is not None else None,
        "demi_voie_px": float(demi_voie),
        "bandes_mesurees": [b for b in (info_g, info_d) if b is not None],
    }


def _calculer_repulsion(
    masque_lignes,
    masque_route,
    robot_px,
    angle_deg,
    longueur_px,
    marge_repulsion_px,
    gain_repulsion_deg,
):
    """
    Vérifie la projection du trajet `robot -> bout` (au-delà de la flèche affichée) vis-à-vis
    des lignes jaunes :
    - Coupure directe (le segment touche `masque_lignes`) : forte répulsion (`gain_repulsion_deg`)
      vers le côté de la route disponible.
    - Proximité : marge latérale proportionnelle à la hauteur `y` (plus petite en pixels en haut
      de l'écran qu'en bas, pour compenser la perspective : `marge = marge_bas * (0.4 + 0.6 * y_rel)`).

    Retourne `(repulsion_deg, coupure_detectee, info_repulsion)`.
    """
    h, w = masque_lignes.shape[:2]
    theta = np.radians(angle_deg)
    bout_x = robot_px[0] - longueur_px * np.sin(theta)
    bout_y = robot_px[1] - longueur_px * np.cos(theta)

    xs = np.linspace(robot_px[0], bout_x, 30)[3:]
    ys = np.linspace(robot_px[1], bout_y, 30)[3:]

    meilleure_repulsion = 0.0
    coupure = False
    info_repulsion = None

    for x_f, y_f in zip(xs, ys):
        px_x = int(np.clip(round(x_f), 0, w - 1))
        px_y = int(np.clip(round(y_f), 0, h - 1))
        ligne = masque_lignes[px_y]

        # Cas 1 (prioritaire / grave) : coupure directe d'une ligne jaune
        if ligne[px_x] > 0:
            x_route = _centre_route_sur_ligne(masque_route, px_y, w)
            # Repousser vers le centre de la route (+ = gauche, - = droite)
            sens = 1.0 if x_route < px_x else -1.0
            rep = sens * gain_repulsion_deg
            if not coupure or abs(rep) > abs(meilleure_repulsion):
                meilleure_repulsion = rep
                coupure = True
                info_repulsion = {
                    "point_fleche": (px_x, px_y),
                    "point_ligne": (px_x, px_y),
                    "coupure": True,
                }
            continue

        if coupure:
            continue

        # Cas 2 : proximité à une ligne jaune, marge proportionnelle à la hauteur (perspective)
        y_rel = px_y / max(1, h - 1)
        marge = marge_repulsion_px * (0.4 + 0.6 * y_rel)

        bg, lg, _ = _mesurer_bande_gauche(ligne, px_x)
        if bg is not None and lg > 0:
            dist_g = px_x - bg
            if dist_g < marge:
                # Trop près du bord gauche -> repousser vers la droite (négatif)
                rep = -((1.0 - dist_g / marge) * gain_repulsion_deg * 0.7)
                if abs(rep) > abs(meilleure_repulsion):
                    meilleure_repulsion = rep
                    info_repulsion = {
                        "point_fleche": (px_x, px_y),
                        "point_ligne": (bg, px_y),
                        "coupure": False,
                    }

        bd, ld, _ = _mesurer_bande_droite(ligne, px_x)
        if bd is not None and ld > 0:
            dist_d = bd - px_x
            if dist_d < marge:
                # Trop près du bord droit -> repousser vers la gauche (positif)
                rep = +((1.0 - dist_d / marge) * gain_repulsion_deg * 0.7)
                if abs(rep) > abs(meilleure_repulsion):
                    meilleure_repulsion = rep
                    info_repulsion = {
                        "point_fleche": (px_x, px_y),
                        "point_ligne": (bd, px_y),
                        "coupure": False,
                    }

    return float(meilleure_repulsion), coupure, info_repulsion


def _estimer_ratio_frame(lectures, ratio_defaut, ratio_min=6.0, ratio_max=15.0):
    """
    Calibration 100 % sur la frame courante (aucune mémoire inter-frame) :
    si au moins une ligne de la frame voit les 2 bords jaunes avec une bande entière
    (non tronquée par le bord de l'écran), estime le ratio réel `demi_voie / e_perp`
    par la médiane sur ces lignes ; sinon retourne `ratio_defaut`.
    """
    ratios = []
    for _, info_g, info_d in lectures:
        if info_g is None or info_d is None:
            continue
        demi_voie = (info_d["px"] - info_g["px"]) / 2.0
        if demi_voie <= 0:
            continue
        for info in (info_g, info_d):
            if not info["coupee"] and info["e_perp"] > 0:
                ratios.append(demi_voie / info["e_perp"])
    if not ratios:
        return ratio_defaut
    return float(np.clip(np.median(ratios), ratio_min, ratio_max))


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
        # Ignorer les 3 pixels d'extrémité qui touchent déjà le bord jaune en A ou B
        touches = np.flatnonzero(masque_lignes[ys_s[3:-3], xs_s[3:-3]] > 0)
        if touches.size == 0:
            break

        if labels is None:
            _, labels = cv.connectedComponents(masque_lignes)

        # Composante connexe de l'îlot jaune traversé
        idx_t = int(touches[touches.size // 2]) + 3
        label_ilot = int(labels[ys_s[idx_t], xs_s[idx_t]])
        if label_ilot == 0:
            break

        iy, ix = np.nonzero(labels == label_ilot)
        abx, aby = bx - ax, by - ay
        # Côté ouvert (vers le périmètre) = cross < 0
        cross = abx * (iy - ay) - aby * (ix - ax)
        masque_saillant = cross < 0
        if not np.any(masque_saillant):
            break

        idx_min = int(np.argmin(cross[masque_saillant]))
        px_sommet = float(ix[masque_saillant][idx_min])
        py_sommet = float(iy[masque_saillant][idx_min])

        # Remplacer la borne (A ou B) la plus proche du sommet de l'îlot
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
    largeur_route_max_bas_px=1250.0,
    marge_bord=4,
    min_ouverture_px=30,
):
    """
    Visée lointaine par « porte de sortie » sur le périmètre de la frame
    (bord gauche de bas en haut -> bord haut de gauche à droite -> bord droit de haut en bas) :
    - comble les trous intérieurs de `masque_route` et les encoches sans jaune sur le périmètre 1D,
    - teste les ouvertures par ordre décroissant de taille, rabat sur les îlots jaunes qui dépassent,
    - applique la limite `largeur_porte_max_px` (et `largeur_route_max_haut/bas` si horizontale),
    - exige que le segment `robot -> cible` ne traverse pas de ligne jaune (évite les sorties
      situées derrière un îlot central).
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
    # 1. Bord gauche (bas -> haut)
    ys_g = np.arange(h - 1 - m, m - 1, -1)
    xs_g = np.full_like(ys_g, m)
    # 2. Bord haut (gauche -> droite)
    xs_h = np.arange(m, w - m)
    ys_h = np.full_like(xs_h, m)
    # 3. Bord droit (haut -> bas)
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

    # Tester les ouvertures de la plus grande à la plus petite
    for idx in np.argsort(longueurs)[::-1]:
        if longueurs[idx] < min_ouverture_px:
            break

        i0, i1 = int(debuts[idx]), int(fins[idx] - 1)
        ax, ay = float(xs[i0]), float(ys[i0])
        bx, by = float(xs[i1]), float(ys[i1])

        # Resserrer la porte sur les coins d'îlots jaunes qui dépassent dans l'ouverture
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

        # Si la porte est horizontale, appliquer aussi la limite de largeur de route à cette hauteur
        if abs(ay - by) <= 20.0:
            y_rel = px_cible_y / (h - 1)
            larg_max = largeur_route_max_haut_px + y_rel * (largeur_route_max_bas_px - largeur_route_max_haut_px)
            if largeur_porte > larg_max:
                continue

        px_cible = (int(round(px_cible_x)), int(round(px_cible_y)))
        # Rejeter toute porte située derrière une ligne jaune / un îlot central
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
            "distance_gauche": demi_porte,
            "distance_droite": demi_porte,
            "demi_voie_px": demi_porte,
            "bandes_mesurees": [],
        }

    return None


def _marquer_segments_droits(lectures, angle_bord_droit_max, seuil_courbure_deg, pas_voisins=2):
    """
    Pour chaque bord détecté (gauche et droit) dans `lectures`, calcule sa courbure locale
    `|angle(i + pas) - angle(i - pas)|` (en deg) et renseigne :
    - `info["courbure_deg"]`
    - `info["est_droit"]` : True si la tangente est stable (`courbure <= seuil_courbure_deg`)
      ET dans le sens convergent d'une route droite (ni plat horizontal, ni évasement).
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

            # Voisin en dessous (i_bas < i) et au-dessus (i_haut > i)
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

            info["courbure_deg"] = float(courbure)
            info["bon_sens"] = bon_sens
            info["est_droit"] = bool(bon_sens and courbure <= seuil_courbure_deg)


def calculer_vecteur_direction(
    masque_lignes,
    masque_route=None,
    hauteur_bas=0.95,
    hauteur_haut=0.35,
    marge_haut_loin=0.30,
    pas_px=10,
    demi_bande=25,
    part_route_min=0.5,
    ratio_demi_voie_bande=10.5,
    gain_lateral_deg=20.0,
    marge_repulsion_px=180.0,
    gain_repulsion_deg=25.0,
    longueur_repulsion=0.65,
    angle_bord_droit_max=65.0,
    seuil_courbure_deg=6.0,
    largeur_route_max_haut_px=800.0,
    largeur_route_max_bas_px=1250.0,
    largeur_porte_max_px=1000.0,
    angle_max_deg=85.0,
):
    """
    Calcule la consigne de direction 100 % sur la frame courante (aucune mémoire inter-frame) :
    - Classe chaque bord détecté comme `est_droit` (courbure locale <= `seuil_courbure_deg`
      ET orienté dans le sens convergent de la route).
    - Visée PROCHE (orange, dans `[hauteur_haut, hauteur_bas]`) :
      ligne 2-bords `est_droit` la PLUS BASSE (repli sur courbure minimale si bords convergents).
    - Visée LOINTAINE (rouge), symétrique vers le haut :
      1. `2 lignes (droit)` : ligne 2-bords `est_droit` la PLUS HAUTE (au moins `marge_haut_loin`
         de la hauteur restante au-dessus du proche, trajet libre sans couper de jaune) ;
      2. `porte sortie` : milieu de la plus grande ouverture sur le périmètre de la frame
         (rabattue sur les coins d'îlots, largeur plafonnée uniquement si horizontale).
    - Répulsion de sécurité : corrige la consigne si la projection coupe ou frôle une ligne jaune.

    Retourne `None` si aucune visée n'est possible, sinon le dict `consigne`.
    """
    h, w = masque_lignes.shape[:2]
    robot_px = (w // 2, h - 1)

    px_y_bas = int(round(hauteur_bas * (h - 1)))
    px_y_haut_proche = int(round(hauteur_haut * (h - 1)))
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
    ratio_effectif = _estimer_ratio_frame(lectures, ratio_demi_voie_bande)

    def _largeur_valide(visee):
        """Vrai si la largeur mesurée (2 * demi_voie_px) ne dépasse pas le max autorisé à cette hauteur."""
        if visee is None:
            return False
        y_rel = visee["hauteur_visee"]
        larg_max = largeur_route_max_haut_px + y_rel * (largeur_route_max_bas_px - largeur_route_max_haut_px)
        return (2.0 * visee["demi_voie_px"]) <= larg_max

    # 2. Visée PROCHE (orange) : ligne 2-bords `est_droit` la PLUS BASSE dans [35 %, 95 %]
    #    (repli sur la ligne 2-bords valide aux tangentes les plus verticales si aucun tronçon
    #    parfaitement droit n'est trouvé dans cette zone)
    proche = None
    repli_proche = None
    meilleur_score_repli = None
    for px_y, info_g, info_d in lectures:
        if px_y < px_y_haut_proche or info_g is None or info_d is None:
            continue
        v = _direction_sur_ligne(
            px_y, info_g, info_d, ratio_effectif, masque_route, part_route_min, h, w
        )
        if not _largeur_valide(v):
            continue
        if info_g["est_droit"] and info_d["est_droit"]:
            proche = v
            break
        # Préférer un repli dans le bon sens convergent, puis l'angle max le plus vertical
        score = (0 if (info_g["bon_sens"] and info_d["bon_sens"]) else 1, max(abs(info_g["angle_deg"]), abs(info_d["angle_deg"])))
        if meilleur_score_repli is None or score < meilleur_score_repli:
            meilleur_score_repli = score
            repli_proche = v
    if proche is None:
        proche = repli_proche

    # 3. Visée LOINTAINE (rouge) :
    #    Priorité 1 : 2 bords jaunes tout en haut de l'écran (<= 20 px), sous la limite de largeur
    #    et trajet libre sans couper de jaune
    loin = None
    for px_y, info_g, info_d in reversed(lectures):
        if px_y > 20:
            break
        if info_g is not None and info_d is not None:
            v = _direction_sur_ligne(
                px_y, info_g, info_d, ratio_effectif, masque_route, part_route_min, h, w
            )
            if _largeur_valide(v) and not _trajet_coupe_ligne(masque_lignes, robot_px, v["px_cible"]):
                v["mode"] = "2 lignes (haut)"
                loin = v
                break

    #    Priorité 2 : 2 bords jaunes au-dessus du proche (trajet libre + largeur valide),
    #    sans jamais annuler la consigne rouge à cause d'un arrondi :
    #    - si une ligne `est_droit` existe au-dessus du proche, on prend la plus haute ;
    #    - sinon on prend la ligne 2-bords la plus resserrée (même dans un arrondi).
    if loin is None:
        if proche is not None:
            y_max_loin = proche["hauteur_visee"] * (1.0 - marge_haut_loin)
        else:
            y_max_loin = marge_haut_loin
        px_y_max_loin = int(round(y_max_loin * (h - 1)))

        repli_resserre = None
        meilleure_largeur = None
        for px_y, info_g, info_d in reversed(lectures):
            if px_y > px_y_max_loin:
                break
            if info_g is None or info_d is None:
                continue
            v = _direction_sur_ligne(
                px_y, info_g, info_d, ratio_effectif, masque_route, part_route_min, h, w
            )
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

    #    Priorité 3 : porte de sortie sur le périmètre (jamais sous le point orange + trajet libre + <= 1000 px)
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
            largeur_route_max_bas_px=largeur_route_max_bas_px,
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
        angle += gain_lateral_deg * ecart_normalise

    # 5. Répulsion sur la projection de la consigne (jusqu'à `longueur_repulsion * h`)
    repulsion_deg, coupure, info_repulsion = _calculer_repulsion(
        masque_lignes,
        masque_route,
        robot_px,
        angle,
        longueur_repulsion * h,
        marge_repulsion_px,
        gain_repulsion_deg,
    )
    angle_final = float(np.clip(angle + repulsion_deg, -angle_max_deg, angle_max_deg))

    tangentes_essai = [
        (info["tangente_p1"], info["tangente_p2"], info["est_droit"])
        for _, info_g, info_d in lectures
        for info in (info_g, info_d)
        if info is not None and info.get("tangente_p1") is not None and info.get("tangente_p2") is not None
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
