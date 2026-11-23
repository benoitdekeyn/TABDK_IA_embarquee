import cv2 as cv
import numpy as np
import requests
import urllib3
from traiter_frame import traiter_frame

# URL et identifiants du flux MJPEG fourni par Android IP Camera
# Fonctionne en HTTP et en HTTPS (certificat auto-signe gere par VERIFY_TLS = False)
BASE_URL = "https://192.168.0.101:6767/video/mjpeg"
USERNAME = "tabdk"
PASSWORD = "ThibaultBenoit67"
VERIFY_TLS = False


def lire_flux_mjpeg(url, username="", password="", verify_tls=False, timeout=10):
    """
    Lit un flux MJPEG (multipart/x-mixed-replace) avec authentification HTTP Basic,
    en reprenant le flux `requests` compatible HTTPS auto-signe.
    """
    if not verify_tls:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    auth = (username, password) if (username or password) else None
    with requests.get(
        url,
        auth=auth,
        stream=True,
        timeout=timeout,
        verify=verify_tls,
    ) as response:
        response.raise_for_status()

        tampon = bytearray()
        for chunk in response.iter_content(chunk_size=4096):
            if not chunk:
                continue
            tampon.extend(chunk)

            # Extraire toutes les images JPEG completes (SOI 0xFFD8 -> EOI 0xFFD9)
            while True:
                debut = tampon.find(b"\xff\xd8")
                if debut == -1:
                    tampon.clear()
                    break
                fin = tampon.find(b"\xff\xd9", debut + 2)
                if fin == -1:
                    if debut > 0:
                        del tampon[:debut]
                    break

                jpg_bytes = bytes(tampon[debut : fin + 2])
                del tampon[: fin + 2]

                frame = cv.imdecode(
                    np.frombuffer(jpg_bytes, dtype=np.uint8),
                    cv.IMREAD_COLOR,
                )
                if frame is not None:
                    yield frame


def main():
    try:
        frame_size = None
        for frame in lire_flux_mjpeg(
            BASE_URL,
            username=USERNAME,
            password=PASSWORD,
            verify_tls=VERIFY_TLS,
        ):
            if frame_size is None:
                frame_size = (frame.shape[1], frame.shape[0])  # (largeur, hauteur)

            # Detecter l'objet et dessiner les resultats sur la frame
            processed_frame = traiter_frame(frame, frame_size)

            # Afficher la frame traitee dans une fenetre OpenCV
            cv.imshow("Detection de zone - live camera", processed_frame)

            # Quitter la lecture si l'utilisateur appuie sur 'q'
            if cv.waitKey(1) & 0xFF == ord("q"):
                break
    except requests.RequestException as erreur:
        raise RuntimeError(
            f"Impossible d'ouvrir le flux vidéo ({BASE_URL}) : {erreur}"
        ) from erreur
    finally:
        cv.destroyAllWindows()


# Point d'entree du script
if __name__ == "__main__":
    main()
