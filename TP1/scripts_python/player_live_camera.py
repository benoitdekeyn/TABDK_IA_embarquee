"""
Lecteur de flux MJPEG caméra IP (Android IP Camera).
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
    global _camera
    fermer_camera()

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
    if _camera is None:
        return False
    cv.imshow(WINDOW_NAME, frame)
    return (cv.waitKey(1) & 0xFF) not in (ord("q"), 27)


def fermer_camera():
    global _camera
    if _camera is not None:
        _camera.response.close()
        _camera = None
    cv.destroyAllWindows()
