"""
Détection d'objets par modèle YOLOv8.
Adapté de `TP1/scripts_python/fonctions_detection_zones.py`.

Fonctions exposées :
- detecter_boxes(model, frame, imgsz, conf) -> (frame_annotee, boxes)
"""


def detecter_boxes(model, frame, imgsz=(224, 224), conf=0.6):
    """
    Exécute la prédiction YOLOv8 sur `frame` et retourne `(frame_annotee, boxes)` :
    - `frame_annotee` : image avec les bounding boxes tracées par YOLO
    - `boxes` : liste de coordonnées `[x1, y1, x2, y2]` pour chaque objet détecté
    """
    results = model.predict(frame, imgsz=list(imgsz), conf=conf, verbose=False)

    if len(results) == 0:
        return frame.copy(), []

    r = results[0]
    frame_annotee = r.plot()
    boxes = r.boxes.cpu().xyxy.numpy()
    return frame_annotee, boxes
