"""
Détection multi-zones par filtrage HSV et morphologie mathématique (sans annotation).
Référence rapport : Section II-B (chaîne de segmentation) et Section V-A (gestion des trous).

Fonctions exposées :
- detecter_zones(n, filtre_hsv, frame, ...) -> (masque, contours)
- contour_vers_centre(contour) -> (cX, cY) ou (None, None)
"""

import cv2 as cv
import numpy as np

from fonctions_evaluation_detection import definir_parametres_detection


def detecter_zones(
    n,
    filtre_hsv,
    frame,
    blur_size=(15, 15),
    morph_size=(7, 7),
    exclure_trous=False,
    aire_min_trous=0,
):
    """
    Segmente les `n` plus grandes zones correspondant à `filtre_hsv` (Rapport, Section II-B) :
    flou de lissage -> conversion BGR vers HSV -> seuillage `inRange` -> ouverture `MORPH_OPEN`
    -> extraction et tri des contours par aire décroissante.

    - `exclure_trous=False` : mode `RETR_EXTERNAL` (contours externes uniquement).
    - `exclure_trous=True`  : mode `RETR_CCOMP` (Rapport, Section V-A) pour découper les trous
      internes d'aire >= `aire_min_trous` (ex. marquages blancs sur la route) et reboucher les autres.

    Retourne `(masque, contours)` où `contours` est complété par `None` jusqu'à longueur `n`.
    """
    lower, upper = filtre_hsv
    definir_parametres_detection(filtre_hsv, blur_size, morph_size)

    # On floute l'image pour lisser les imperfections
    # puis on convertit l'image en HSV et applique le filtrage HSV
    # On obtient ainsi un masque binaire des zones correspondantes au filtre
    frame_lissee = cv.blur(frame, blur_size) if blur_size else frame
    hsv = cv.cvtColor(frame_lissee, cv.COLOR_BGR2HSV)
    masque_brut = cv.inRange(hsv, lower, upper)

    # On dégage les zones détectées qui fonct moins
    # que la taille minimale d'une zone isolée 
    # définie par morph_size
    if morph_size:
        kernel = np.ones(morph_size, np.uint8)
        masque_nettoye = cv.morphologyEx(masque_brut, cv.MORPH_OPEN, kernel)
    else:
        masque_nettoye = masque_brut

    masque = np.zeros_like(masque_nettoye)
    contours_resultat = []

    # 2 mode de détourage de la zone : 
    # - RETR_EXTERNAL : ne garde que les contours externes
    # - RETR_CCOMP : permet de construire les contours des sous-zones (trous)
    #                qui sont indiquée comme ne matchant pas le filtre HSV
    #                dans une zone donnée qui matche le filtre HSV
    if exclure_trous:
        mode = cv.RETR_CCOMP
    else:
        mode = cv.RETR_EXTERNAL

    # On récupère les contours selon le mode choisi
    contours, hierarchy = cv.findContours(masque_nettoye, mode, cv.CHAIN_APPROX_SIMPLE)

    # On ne traite les contours que si on en a trouvé
    if hierarchy is not None:
        # OpenCV retourne `hierarchy` avec une dimension en trop de forme (1, nb_contours, 4).
        # Pour chaque contour i, h_arr[i] = [suivant, precedent, premier_enfant, parent] :
        #   - [0] suivant        : indice du prochain contour au même niveau (-1 s'il n'y en a plus)
        #   - [1] precedent      : indice du contour précédent au même niveau (-1 si aucun)
        #   - [2] premier_enfant : indice du 1er trou à l'intérieur de ce contour (-1 si aucun trou)
        #   - [3] parent         : indice du contour englobant (-1 si c'est un contour externe)

        tableau_contours = hierarchy[0]

        # On ne garde d'abord que les indices des contours externes (ceux sans parent : parent == -1)
        indices_externes = []
        for i in range(len(contours)):
            if tableau_contours[i][3] == -1:
                indices_externes.append(i)

        # On trie ces contours externes du plus grand au plus petit en surface
        indices_gardes = sorted(
            indices_externes, 
            key=lambda i: cv.contourArea(contours[i]),
            reverse=True
        )
        # et on prend les n premiers
        indices_gardes = indices_gardes[:n]

        # Enfin on récupère les contours et le masque pour :
        #    - les zones les plus grandes qu'on a gardées
        #    - les trous suffisamment grands à l'intérieur de ces zones
        for indice_externe in indices_gardes:

            # 1. Ajout du contour externe à la liste des contours à tracer
            contours_resultat.append(contours[indice_externe])

            # 2. Remplissage du contour externe dans le masque global
            cv.drawContours(masque, [contours[indice_externe]], -1, 255, thickness=cv.FILLED)

            # 3. Découpage des trous dont l'aire est suffisamment grande
            # En RETR_EXTERNAL, le premier trou vaut toujours -1.
            trou = tableau_contours[indice_externe][2]
            while trou != -1:
                # Si le trou est assez grand (>= aire_min_trous)
                if cv.contourArea(contours[trou]) >= aire_min_trous:
                    # on découpe le masque
                    cv.drawContours(masque, [contours[trou]], -1, 0, thickness=cv.FILLED)
                    # et on l'ajoute à la liste des contours (pour le tracer ensuite)
                    contours_resultat.append(contours[trou])
                # Passer au trou suivant grâce à l'indice [0] (suivant) ; -1 = fin des trous
                trou = tableau_contours[trou][0]

    # Compléter la liste de contours jusqu'à n avec None si moins de n zones trouvées
    while len(contours_resultat) < n:
        contours_resultat.append(None)

    return masque, contours_resultat


def contour_vers_centre(contour):
    """
    Calcule le barycentre `(cX, cY)` d'un contour via ses moments géométriques (Rapport, Section IV-A).
    Formule : cX = m10 / m00, cY = m01 / m00 (m00 = aire du contour). Retourne `(None, None)` si m00 == 0.
    """
    moments = cv.moments(contour)
    if moments["m00"] != 0:
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
    return None, None
