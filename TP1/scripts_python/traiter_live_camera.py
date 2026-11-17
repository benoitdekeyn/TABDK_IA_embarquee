import cv2 as cv
from traiter_frame import traiter_frame

# URL du flux video fourni par l'application de camera IP
url = "http://10.182.216.152:8080/video/mjpeg"

def main():
    # Ouvrir le flux video de la camera
    cap = cv.VideoCapture(url)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Impossible d'ouvrir le flux vidéo : {url}")

    # Recuperer la frequence du flux pour regler le rythme d'affichage
    video_fps = cap.get(cv.CAP_PROP_FPS)
    if video_fps <= 0:
        cap.release()
        raise RuntimeError("Impossible de determiner la frequence de la video.")

    frame_delay_ms = max(1, int(round(1000 / video_fps)))

    try:
        while True:
            # Lire la frame suivante de la camera
            ret, frame = cap.read()
            if not ret:
                break

            # Detecter l'objet et dessiner les resultats sur la frame
            processed_frame = traiter_frame(frame)

            # Afficher la frame traitee dans une fenetre OpenCV
            cv.imshow("Detection de zone - live camera", processed_frame)

            # Quitter la lecture si l'utilisateur appuie sur 'q'
            if cv.waitKey(frame_delay_ms) & 0xFF == ord("q"):
                break
    finally:
        # Liberer les ressources et fermer les fenetres OpenCV
        cap.release()
        cv.destroyAllWindows()


# Point d'entree du script
if __name__ == "__main__":
    main()
