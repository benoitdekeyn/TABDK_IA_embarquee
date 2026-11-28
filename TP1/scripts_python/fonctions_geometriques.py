"""
Fonctions géométriques sur les contours des lignes :
- equations_bords_lignes(contours_lignes, frame_shape, degre=2) -> dict d'équations y = P(x)
- calculer_vecteur_direction(masque_lignes, masque_route=None, ...) -> (consigne ou None, modele_largeur)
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


def _lire_bords_masque(masque_lignes, px_y, demi_bande):
    """
    Lecture directe des bords intérieurs des lignes dans le masque binaire,
    moyennée sur une bande de lignes de pixels [px_y - demi_bande, px_y + demi_bande].

    Pour chaque ligne de pixels de la bande, on part du centre de l'image :
    - vers la gauche : le premier pixel de ligne rencontré = bord intérieur gauche
    - vers la droite : le premier pixel de ligne rencontré = bord intérieur droit

    Retourne `(px_x_gauche, px_x_droit)` en pixels (float), chacun pouvant valoir None.
    """
    h, w = masque_lignes.shape[:2]
    centre = w // 2
    y_debut, y_fin = max(0, px_y - demi_bande), min(h, px_y + demi_bande + 1)

    bords_gauche, bords_droit = [], []
    for y in range(y_debut, y_fin):
        ligne_pixels = masque_lignes[y]
        # Côté gauche : on garde le DERNIER pixel non nul avant le centre,
        # c'est-à-dire le plus proche du centre = le bord côté route (intérieur).
        cols_gauche = np.flatnonzero(ligne_pixels[:centre])
        if cols_gauche.size:
            bords_gauche.append(cols_gauche[-1])
        # Côté droit : le PREMIER pixel non nul après le centre.
        cols_droite = np.flatnonzero(ligne_pixels[centre:])
        if cols_droite.size:
            bords_droit.append(centre + cols_droite[0])

    # Un bord n'est retenu que s'il est trouvé sur au moins la moitié de la bande :
    # sinon c'est sans doute le bout d'une ligne ou un parasite -> considéré absent.
    nb_min = (y_fin - y_debut) / 2.0
    px_gauche = float(np.mean(bords_gauche)) if len(bords_gauche) >= nb_min else None
    px_droit = float(np.mean(bords_droit)) if len(bords_droit) >= nb_min else None
    return px_gauche, px_droit


def _est_route(masque_route, px_y, px_x1, px_x2, part_route_min):
    """
    Vrai si, sur la ligne de pixels `px_y`, le segment [px_x1, px_x2] est majoritairement
    de la route (au moins `part_route_min`). Toujours vrai si `masque_route` vaut None.
    Seuil < 100 % car passages piétons et flèches sont exclus du masque route.
    """
    if masque_route is None:
        return True
    w = masque_route.shape[1]
    debut = int(np.clip(round(min(px_x1, px_x2)), 0, w - 1))
    fin = int(np.clip(round(max(px_x1, px_x2)), 0, w - 1))
    segment = masque_route[px_y, debut:fin + 1]
    return segment.size > 0 and np.mean(segment > 0) >= part_route_min


def _ajuster_modele_largeur(
    lectures, masque_route, part_route_min, h, px_y_haut, nb_min=5, ecart_y_min=40, fuite_max_hauteurs=3.0
):
    """
    Ajuste la largeur de voie (px) en fonction de la hauteur : largeur(px_y) = a * px_y + b,
    sur les lignes de pixels où les DEUX bords sont lus et délimitent bien de la route.

    Pourquoi une droite : à cause de la perspective, la voie paraît plus large en bas
    de l'image qu'en haut ; pour un sol plat, cette largeur varie linéairement avec la hauteur
    et s'annule au point de fuite (là où les deux bords se rejoignent).

    Retourne `(a, b)` ou None si les mesures sont insuffisantes ou incohérentes.
    """
    ys, largeurs = [], []
    for px_y, px_gauche, px_droit in lectures:
        if px_gauche is None or px_droit is None:
            continue
        if not _est_route(masque_route, px_y, px_gauche, px_droit, part_route_min):
            continue
        ys.append(px_y)
        largeurs.append(px_droit - px_gauche)

    # Il faut assez de mesures, réparties sur une hauteur suffisante, pour que la pente ait un sens.
    if len(ys) < nb_min or max(ys) - min(ys) < ecart_y_min:
        return None

    a, b = np.polyfit(ys, largeurs, 1)
    # Contrôle de cohérence n°1 : la voie DOIT s'élargir vers le bas (a > 0).
    if a <= 0:
        return None
    # Contrôle de cohérence n°2 : le point de fuite (largeur nulle, px_y = -b / a) doit être
    # au-dessus de la zone lue, mais pas "à l'infini". Une largeur presque constante (a ~ 0)
    # repousse le point de fuite très loin : c'est typiquement un bord d'îlot arrondi pris
    # pour une ligne au carrefour -> mesure rejetée, on garde l'ancien modèle.
    y_fuite = -b / a
    if not (-fuite_max_hauteurs * h <= y_fuite <= px_y_haut):
        return None
    return float(a), float(b)


def _direction_sur_ligne(px_y, px_gauche, px_droit, modele_largeur, masque_route, part_route_min, h, w):
    """
    Applique les règles de visée sur UNE ligne de pixels `px_y` (bords déjà lus) :
    1. "2 lignes"     : les deux bords sont lus -> cible = leur milieu
    2. "bord gauche"  : seul le bord gauche     -> cible = bord gauche + largeur(px_y) / 2
    3. "bord droit"   : seul le bord droit      -> cible = bord droit  - largeur(px_y) / 2
    puis vérifie que la zone entre le(s) bord(s) et la cible est majoritairement de la route.

    Retourne None si aucune règle ne s'applique, sinon :
    {
        "mode": str,                        # "2 lignes", "bord gauche" ou "bord droit"
        "hauteur_visee": float,             # hauteur de la ligne (0 = haut, 1 = bas)
        "angle_deg": float,                 # angle robot -> cible (> 0 = à gauche)
        "ecart_lateral_px": float,          # décalage cible / axe du robot (> 0 = cible à gauche)
        "cible": (X, Y),                    # point visé dans le repère
        "bord_gauche": (X, Y) | None,
        "bord_droit": (X, Y) | None,
        "distance_gauche": float | None,    # distance (px) point visé <-> bord gauche
        "distance_droite": float | None,    # distance (px) point visé <-> bord droit
        "demi_voie_px": float,              # demi-largeur de voie à cette hauteur
    }
    """
    if px_gauche is not None and px_droit is not None:
        mode = "2 lignes"
        px_cible = (px_gauche + px_droit) / 2.0
        demi_voie = (px_droit - px_gauche) / 2.0
    elif modele_largeur is not None and (px_gauche is not None or px_droit is not None):
        # Un seul bord : demi-largeur donnée par le modèle À CETTE HAUTEUR (perspective).
        a, b = modele_largeur
        demi_voie = (a * px_y + b) / 2.0
        if px_gauche is not None:
            mode, px_cible = "bord gauche", px_gauche + demi_voie
        else:
            mode, px_cible = "bord droit", px_droit - demi_voie
    else:
        return None

    # On ne vise pas hors de la route (ex. : bordures d'un îlot).
    points = [p for p in (px_gauche, px_droit, px_cible) if p is not None]
    if not _est_route(masque_route, px_y, min(points), max(points), part_route_min):
        return None

    # Passage pixels -> repère (X vers le haut, Y vers la gauche).
    x_visee = float((h - 1) - px_y)
    y_robot = (w - 1) / 2.0     # robot = milieu du bas de l'image (caméra centrée)
    y_cible = (w - 1) - px_cible
    y_gauche = (w - 1) - px_gauche if px_gauche is not None else None
    y_droite = (w - 1) - px_droit if px_droit is not None else None
    ecart = y_cible - y_robot

    return {
        "mode": mode,
        "hauteur_visee": px_y / (h - 1),
        "angle_deg": float(np.degrees(np.arctan2(ecart, x_visee))),
        "ecart_lateral_px": float(ecart),
        "cible": (x_visee, float(y_cible)),
        "bord_gauche": (x_visee, float(y_gauche)) if y_gauche is not None else None,
        "bord_droit": (x_visee, float(y_droite)) if y_droite is not None else None,
        "distance_gauche": float(abs(y_gauche - y_cible)) if y_gauche is not None else None,
        "distance_droite": float(abs(y_cible - y_droite)) if y_droite is not None else None,
        "demi_voie_px": float(demi_voie),
    }


def calculer_vecteur_direction(
    masque_lignes,
    masque_route=None,
    hauteur_bas=0.9,
    hauteur_separation=0.65,
    hauteur_haut=0.35,
    pas_px=10,
    demi_bande=5,
    part_route_min=0.5,
    modele_largeur=None,
    lissage_modele=0.3,
    gain_lateral_deg=20.0,
):
    """
    Calcule la consigne de direction du robot avec deux visées, dans le même repère
    que `equations_bords_lignes` (O = coin bas-droit, X vers le haut, Y vers la gauche).
    Hauteurs exprimées en fraction de l'image (0 = haut, 1 = bas).

    - Visée PROCHE (partie basse, de `hauteur_bas` à `hauteur_separation`) : 1re ligne
      exploitable en partant du bas -> mesure précise du décalage du robot dans sa voie.
    - Visée LOINTAINE (partie haute, de `hauteur_haut` à `hauteur_separation`) : 1re ligne
      exploitable en partant du haut -> angle vers la voie plus loin, pour anticiper.
    - Consigne : angle_lointain + gain_lateral_deg * écart_normalisé, où l'écart normalisé
      (décalage proche / demi-largeur de voie) vaut 0 au centre et +/-1 sur un bord.
      Si une visée manque, on utilise l'autre seule.

    `modele_largeur` : `(a, b)` tel que largeur(px_y) = a * px_y + b, mémorisé par
    l'appelant (ou None). À chaque frame où une mesure cohérente est possible, il est
    rapproché de cette mesure d'une fraction `lissage_modele` (0 = figé, 1 = remplacé).

    Retourne `(consigne, modele_largeur)` : le modèle est à mémoriser par l'appelant ;
    `consigne` vaut None si aucune visée n'est possible, sinon :
    {
        "angle_deg": float,             # angle à suivre (0 = tout droit, > 0 = à gauche)
        "vecteur": (vx, vy),            # vecteur unitaire correspondant (X avant, Y gauche)
        "ecart_normalise": float|None,  # décalage dans la voie (> 0 = centre de voie à gauche)
        "proche": dict | None,          # détail de la visée proche (cf. _direction_sur_ligne)
        "loin": dict | None,            # détail de la visée lointaine
    }
    """
    h, w = masque_lignes.shape[:2]

    # 1. Lecture des bords sur toute la zone autorisée, du bas (proche) vers le haut (loin).
    px_y_bas = int(round(hauteur_bas * (h - 1)))
    px_y_sep = int(round(hauteur_separation * (h - 1)))
    px_y_haut = int(round(hauteur_haut * (h - 1)))
    lectures = [
        (px_y, *_lire_bords_masque(masque_lignes, px_y, demi_bande))
        for px_y in range(px_y_bas, px_y_haut - 1, -pas_px)
    ]

    # 2. Mise à jour du modèle largeur(hauteur) avec toutes les lignes où les 2 bords sont lus.
    nouveau_modele = _ajuster_modele_largeur(lectures, masque_route, part_route_min, h, px_y_haut)
    if nouveau_modele is not None:
        if modele_largeur is None:
            modele_largeur = nouveau_modele        # 1re mesure : on la prend telle quelle
        else:
            # Lissage : le modèle évolue progressivement. Une frame isolée un peu fausse
            # (lignes mal détectées, caméra qui bouge) ne peut plus le faire basculer d'un coup.
            modele_largeur = tuple(
                (1 - lissage_modele) * ancien + lissage_modele * nouveau
                for ancien, nouveau in zip(modele_largeur, nouveau_modele)
            )

    def premiere_visee(lignes):
        """1re ligne de `lignes` (dans l'ordre donné) où une règle s'applique, ou None."""
        for px_y, px_gauche, px_droit in lignes:
            visee = _direction_sur_ligne(
                px_y, px_gauche, px_droit, modele_largeur, masque_route, part_route_min, h, w
            )
            if visee is not None:
                return visee
        return None

    # 3. Visée proche : partie basse, on remonte depuis le bas.
    proche = premiere_visee([l for l in lectures if l[0] >= px_y_sep])
    # 4. Visée lointaine : partie haute, on descend depuis le seuil max (le plus loin possible).
    loin = premiere_visee([l for l in reversed(lectures) if l[0] < px_y_sep])

    if proche is None and loin is None:
        return None, modele_largeur

    # 5. Combinaison. L'écart normalisé ramène le décalage à la largeur de voie :
    #    0 = robot centré, +1 = robot collé au bord droit (le centre de voie est à sa gauche).
    ecart_normalise = None
    if proche is not None and proche["demi_voie_px"] > 0:
        ecart_normalise = proche["ecart_lateral_px"] / proche["demi_voie_px"]

    angle = 0.0
    if loin is not None:
        angle += loin["angle_deg"]                      # anticiper : direction de la voie plus loin
    if ecart_normalise is not None:
        angle += gain_lateral_deg * ecart_normalise     # rester au milieu : correction du décalage

    theta = np.radians(angle)
    consigne = {
        "angle_deg": float(angle),
        "vecteur": (float(np.cos(theta)), float(np.sin(theta))),
        "ecart_normalise": None if ecart_normalise is None else float(ecart_normalise),
        "proche": proche,
        "loin": loin,
    }
    return consigne, modele_largeur
