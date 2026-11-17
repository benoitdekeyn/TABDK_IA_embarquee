import math
import time

import cv2 as cv
from traiter_frame import traiter_frame

"""
Module pour traiter une video en detectant et annotant les objets détectés
par la fonction `traiter_frame` du module `traiter_frame`

Il est possible de choisir:
 - le chemin vers la vidéo à traiter
 - un intervalle de temps spécifique à traiter dans la vidéo
 - un framerate allégé pour le traitement des frames.

Lors du visionnage de la cidéo traitée, les commmandes clavier sont : 
 - q             : quitter la lecture de la vidéo
 - Espace        : mettre en pause / reprendre la lecture
 - Flèche gauche : revenir en arrière d'environ une seconde
 - Flèche droite : avancer d'environ une seconde
"""

# chemin vers la video a traiter
VIDEO_PATH = "TP1/assets/video-balle-tennis_2Mo.mp4"

# taille des frames pour le traitement
FRAME_SIZE = (192, 320)

# ne ralentit pas la video mais filtre le nombre de frames traitées
FRAME_RATE = 30

# intervalle de temps (en secondes) sur lequel traiter la video
TIME_INTERVAL = [0, 20]

# Codes des fleches retournees par waitKeyEx sous Windows
KEY_LEFT = 2424832
KEY_RIGHT = 2555904

def main():
    # ouvrir le flux video
    video_stream = cv.VideoCapture(VIDEO_PATH)
    if not video_stream.isOpened():
        video_stream.release()
        raise RuntimeError(f"Impossible d'ouvrir la video : {VIDEO_PATH}")

    try:
        # recuperer le framerate de la video
        video_fps = video_stream.get(cv.CAP_PROP_FPS)
        if video_fps <= 0:
            raise RuntimeError("Impossible de determiner la frequence de la video.")

        # Recuperer la duree de la video pour borner l'intervalle demande
        frame_count = int(video_stream.get(cv.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            raise RuntimeError("Impossible de determiner la duree de la video.")
        video_duration = frame_count / video_fps

        # Verifier que l'intervalle contient deux bornes numeriques et finies
        try:
            interval = tuple(float(bound) for bound in TIME_INTERVAL)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "TIME_INTERVAL doit contenir deux valeurs numeriques."
            ) from error
        if len(interval) != 2 or not all(
            math.isfinite(bound) for bound in interval
        ):
            raise ValueError(
                "TIME_INTERVAL doit contenir deux valeurs numeriques finies."
            )

        # Borner les temps a la duree de la video
        start_time = min(max(interval[0], 0.0), video_duration)
        end_time = min(max(interval[1], 0.0), video_duration)
        if start_time >= end_time:
            raise ValueError(
                "La borne de debut doit etre inferieure a la borne de fin."
            )

        # Convertir l'intervalle en indices de frames, avec une borne de fin exclusive
        start_frame = min(math.ceil(start_time * video_fps), frame_count)
        end_frame = min(math.ceil(end_time * video_fps), frame_count)
        if start_frame >= end_frame:
            raise ValueError("TIME_INTERVAL ne contient aucune frame de la video.")

        # calculer le framerate effectif pour le traitement et l'intervalle entre les frames
        effective_fps = min(video_fps, FRAME_RATE)
        frame_interval = 1 / effective_fps

        # Avancer jusqu'a la premiere frame de l'intervalle
        for _ in range(start_frame):
            ret, _ = video_stream.read()
            if not ret:
                break

        # Initialiser l'index de frame et le temps de lecture relatif au segment
        frame_index = start_frame
        next_frame_time = 0.0
        playback_start = time.perf_counter()
        paused = False
        pause_start = 0.0
        seek_frame_pending = False

        def seek_video(direction):
            nonlocal frame_index, next_frame_time, playback_start, pause_start

            # Deplacer la lecture d'environ une seconde et borner au segment choisi
            current_frame = frame_index - 1
            frame_step = max(1, int(round(video_fps)))
            target_frame = min(
                max(current_frame + direction * frame_step, start_frame),
                end_frame - 1,
            )
            if target_frame == current_frame:
                return False
            if not video_stream.set(cv.CAP_PROP_POS_FRAMES, target_frame):
                raise RuntimeError("Impossible de deplacer la lecture dans la video.")

            frame_index = target_frame
            target_time = (target_frame - start_frame) / video_fps
            now = time.perf_counter()
            playback_start = now - target_time
            next_frame_time = target_time
            if paused:
                pause_start = now
            return True

        while frame_index < end_frame:
            if paused and not seek_frame_pending:
                # Attendre une commande pendant la pause
                key = cv.waitKeyEx(0)
                if key == ord("q"):
                    break
                if key == ord(" "):
                    playback_start += time.perf_counter() - pause_start
                    paused = False
                    continue
                if key == KEY_LEFT:
                    seek_frame_pending = seek_video(-1)
                elif key == KEY_RIGHT:
                    seek_frame_pending = seek_video(1)
                if not seek_frame_pending:
                    continue

            show_seeked_frame = seek_frame_pending
            seek_frame_pending = False

            # lire la frame suivante du flux video
            ret, frame = video_stream.read()
            if not ret:
                break

            # calculer si la frame doit etre affichee ou sautee pour respecter le framerate
            frame_time = (frame_index - start_frame) / video_fps
            frame_index += 1
            elapsed = time.perf_counter() - playback_start

            # si la frame est en avance par rapport au temps de lecture, on la saute
            if not show_seeked_frame and (
                frame_time < next_frame_time
                or (frame_index > start_frame + 1 and frame_time < elapsed)
            ):
                continue

            # sinon, on attend jusqu'au moment ou la frame doit etre affichee
            while next_frame_time <= frame_time:
                next_frame_time += frame_interval

            # Redimensionner la frame pour le traitement
            frame = cv.resize(frame, FRAME_SIZE, interpolation=cv.INTER_AREA)

            # Détecter l'objet et dessiner les résultats sur la frame
            processed_frame = traiter_frame(frame)

            # Afficher la frame traitée dans une fenêtre OpenCV
            cv.imshow("Detection motifs video", processed_frame)

            # calculer le temps restant avant d'afficher la frame suivante
            remaining_ms = int(
                (playback_start + frame_time - time.perf_counter()) * 1000
            )

            # Lire les commandes clavier : espace pause/reprise, fleches +/- 1 seconde
            key = cv.waitKeyEx(0 if paused else max(1, remaining_ms))
            if key == ord("q"):
                break
            if key == ord(" "):
                pause_start = time.perf_counter()
                paused = True
            elif key == KEY_LEFT:
                if seek_video(-1):
                    seek_frame_pending = True
                    continue
            elif key == KEY_RIGHT:
                if seek_video(1):
                    seek_frame_pending = True
                    continue
    finally:
        # libérer les ressources video et fermer les fenêtres OpenCV
        video_stream.release()
        cv.destroyAllWindows()

# point d'entrée du script
if __name__ == "__main__":
    main()
