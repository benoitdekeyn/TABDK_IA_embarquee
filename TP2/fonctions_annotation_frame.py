import cv2 as cv


def tracer_vecteurs_centres(
    frame,
    boxes,
    couleur_centre=(255, 0, 0),
    couleur_vecteur=(0, 255, 0),
    epaisseur=2,
):
    """
    Dessine sur une copie de `frame` le centre de l'image et un vecteur (flèche)
    allant du centre de la frame vers le centre de chaque bounding box détectée.
    """
    sortie = frame.copy()
    if boxes is None or len(boxes) == 0:
        return sortie

    h, w = sortie.shape[:2]
    centre_frame = (int(w / 2), int(h / 2))
    cv.circle(sortie, centre_frame, 5, couleur_centre, -1)

    for box in boxes:
        if box is None or len(box) < 4:
            continue
        x1, y1, x2, y2 = box[:4]
        centre_objet = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        cv.arrowedLine(
            sortie,
            centre_frame,
            centre_objet,
            couleur_vecteur,
            epaisseur,
            tipLength=0.15,
        )

    return sortie
