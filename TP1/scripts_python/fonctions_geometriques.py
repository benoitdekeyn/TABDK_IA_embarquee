"""
Fonctions géométriques sur les contours des lignes :
- equations_bords_lignes(contours_lignes, frame_shape, degre=2) -> dict d'équations y = P(x)
- calculer_vecteur_direction(masque_lignes, masque_route=None, ...) -> dict (vecteur, angle, cible) ou None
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


def calculer_vecteur_direction(masque_lignes, masque_route=None, hauteur_visee=0.6, demi_bande=5, part_route_min=0.5):
    """
    Cas "ligne droite" (2 lignes visibles) : calcule le vecteur directionnel que
    le robot doit suivre, dans le même repère que `equations_bords_lignes`
    (O = coin bas-droit, X vers le haut, Y vers la gauche).

    - Robot : bas-centre de l'image -> (X = 0, Y = (w - 1) / 2)
    - Ligne de visée : horizontale à `hauteur_visee` de l'image (0 = haut, 1 = bas)
    - Bords : lus directement dans `masque_lignes` autour de la ligne de visée
      (moyenne sur 2 * demi_bande + 1 lignes de pixels), sans passer par les
      polynômes : les extrémités arrondies des lignes n'influencent plus le résultat.
    - Cible : milieu des bords intérieurs gauche et droit sur la ligne de visée
    - Contrôle (si `masque_route` est fourni) : entre les deux bords, au moins
      `part_route_min` des pixels doivent être de la route, sinon les deux bords
      trouvés ne délimitent pas une voie (ex. : les bordures d'un îlot vert).

    Retourne None si les deux bords ne sont pas trouvés sur la ligne de visée
    ou si l'espace entre eux n'est pas de la route, sinon :
    {
        "vecteur": (vx, vy),        # vecteur unitaire robot -> cible
        "angle_deg": float,         # 0 = tout droit, > 0 = tourner à gauche, < 0 = à droite
        "cible": (X, Y),            # point visé dans le repère
        "bord_gauche": (X, Y),      # bord intérieur de la ligne gauche sur la ligne de visée
        "bord_droit": (X, Y),       # bord intérieur de la ligne droite sur la ligne de visée
        "distance_gauche": float,   # distance (px) entre le point visé et le bord gauche
        "distance_droite": float,   # distance (px) entre le point visé et le bord droit
    }
    """
    h, w = masque_lignes.shape[:2]

    # 1. Ligne de visée : on regarde "un peu devant" le robot, comme un conducteur.
    #    hauteur_visee est mesurée depuis le haut de l'image (0 = haut, 1 = bas),
    #    alors que l'axe X du repère part du bas -> on inverse.
    px_y_visee = int(round(hauteur_visee * (h - 1)))
    x_visee = float((h - 1) - px_y_visee)

    # 2. Position du robot : la caméra est supposée centrée sur le robot,
    #    donc le robot est au milieu du bas de l'image (X = 0, Y = milieu de la largeur).
    y_robot = (w - 1) / 2.0

    # 3. Lecture directe des bords intérieurs dans le masque, autour de la ligne de visée.
    px_gauche, px_droit = _lire_bords_masque(masque_lignes, px_y_visee, demi_bande)

    # 4. Cas "ligne droite" uniquement : il faut trouver les DEUX bords,
    #    sinon on ne sait pas encore faire.
    if px_gauche is None or px_droit is None:
        return None

    # 4 bis. Contrôle "on est bien sur une voie" : deux bords jaunes ne suffisent pas,
    #        ceux d'un îlot vert passent aussi le test précédent. On vérifie donc que
    #        l'espace ENTRE les deux bords est majoritairement de la route.
    #        (Seuil < 100 % car passages piétons et flèches sont exclus du masque route.)
    if masque_route is not None:
        entre_bords = masque_route[px_y_visee, int(round(px_gauche)):int(round(px_droit)) + 1]
        if entre_bords.size == 0 or np.mean(entre_bords > 0) < part_route_min:
            return None

    # Passage pixels -> repère (Y vers la gauche) pour rester cohérent avec le reste.
    y_gauche = (w - 1) - px_gauche
    y_droite = (w - 1) - px_droit

    # 5. Point visé : le milieu du segment entre les deux bords = le centre de la voie.
    y_cible = (y_gauche + y_droite) / 2.0

    # 6. Vecteur robot -> cible. Composante X = distance "vers l'avant",
    #    composante Y = décalage latéral (positif = la cible est à gauche du robot).
    vx, vy = x_visee, y_cible - y_robot

    # 7. On le normalise (longueur 1) pour ne garder que la direction,
    #    et on en déduit l'angle par rapport à "tout droit" (axe X).
    norme = float(np.hypot(vx, vy))

    # 8. Distances (en pixels, le long de la ligne de visée) entre le point visé
    #    et chaque bord. Les trois points ont le même X, donc seule la différence
    #    en Y compte. Recalculées à chaque frame -> elles suivent la largeur de voie.
    distance_gauche = float(abs(y_gauche - y_cible))
    distance_droite = float(abs(y_cible - y_droite))

    return {
        "vecteur": (vx / norme, vy / norme),
        "angle_deg": float(np.degrees(np.arctan2(vy, vx))),
        "cible": (float(x_visee), float(y_cible)),
        "bord_gauche": (float(x_visee), float(y_gauche)),
        "bord_droit": (float(x_visee), float(y_droite)),
        "distance_gauche": distance_gauche,
        "distance_droite": distance_droite,
    }
