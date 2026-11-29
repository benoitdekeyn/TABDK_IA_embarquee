"""
Lecteur de flux MJPEG issu d'une caméra IP (application Android IP Camera).
Référence rapport : Section II-A (environnement de test sur flux caméra en direct).

Fonctions exposées :
- charger_camera(ip, port, username, password, https=True)
- get_frame() -> (ok, frame)
- update_window(frame) -> bool
- fermer_camera()
"""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
import requests
import urllib3

WINDOW_NAME = "Live camera"


@dataclass
class _CameraStream:
    response: requests.Response
    chunks: object
    tampon: bytearray


_camera: _CameraStream | None = None


def charger_camera(ip, port, username, password, https=True):
    """Ouvre la connexion HTTP/HTTPS en streaming vers `/video/mjpeg` de la caméra IP."""
    global _camera
    fermer_camera()

    # Certificat auto-signé fréquent sur caméra IP locale : on désactive l'avertissement SSL
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    protocole = "https" if https else "http"
    url = f"{protocole}://{ip}:{port}/video/mjpeg"
    auth = (username, password) if (username or password) else None

    response = requests.get(url, auth=auth, stream=True, timeout=10, verify=False)
    response.raise_for_status()

    _camera = _CameraStream(
        response=response,
        chunks=response.iter_content(chunk_size=4096),
        tampon=bytearray(),
    )


def get_frame():
    """
    Extrait et décode la prochaine image JPEG complète du flux MJPEG continu.
    Un flux MJPEG concatène des images JPEG délimitées par les marqueurs binaires
    SOI (`0xFFD8`, début d'image) et EOI (`0xFFD9`, fin d'image).
    """
    if _camera is None:
        return False, None

    tampon = _camera.tampon
    while True:
        debut = tampon.find(b"\xff\xd8")
        if debut != -1:
            fin = tampon.find(b"\xff\xd9", debut + 2)
            if fin != -1:
                jpg_bytes = bytes(tampon[debut : fin + 2])
                del tampon[: fin + 2]
                frame = cv.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv.IMREAD_COLOR)
                if frame is not None:
                    return True, frame
                continue
            if debut > 0:
                del tampon[:debut]
        else:
            tampon.clear()

        try:
            chunk = next(_camera.chunks)
        except StopIteration:
            return False, None
        if chunk:
            tampon.extend(chunk)


def update_window(frame) -> bool:
    """Affiche la frame dans la fenêtre OpenCV ; retourne False si l'utilisateur appuie sur `q` ou `Échap`."""
    if _camera is None:
        return False
    cv.imshow(WINDOW_NAME, frame)
    return (cv.waitKey(1) & 0xFF) not in (ord("q"), 27)


def fermer_camera():
    """Ferme proprement le flux réseau et détruit les fenêtres OpenCV."""
    global _camera
    if _camera is not None:
        _camera.response.close()
        _camera = None
    cv.destroyAllWindows()
