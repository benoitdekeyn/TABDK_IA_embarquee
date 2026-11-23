import math
import time
from dataclasses import dataclass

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
FRAME_RATE = 24

# intervalle de temps (en secondes) sur lequel traiter la video
TIME_INTERVAL = [0, 20]

# Codes des fleches retournees par waitKeyEx sous Windows
KEY_LEFT = 2424832
KEY_RIGHT = 2555904


@dataclass
class _PlaybackState:
    frame_index: int
    next_frame_time: float
    playback_start: float
    paused: bool = False
    pause_start: float = 0.0
    seek_frame_pending: bool = False


def _get_video_info(video_stream):
    # Recuperer le framerate et le nombre de frames de la video
    video_fps = video_stream.get(cv.CAP_PROP_FPS)
    if video_fps <= 0:
        raise RuntimeError("Impossible de determiner la frequence de la video.")

    frame_count = int(video_stream.get(cv.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        raise RuntimeError("Impossible de determiner la duree de la video.")

    return video_fps, frame_count


def _get_frame_interval(video_fps, frame_count):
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
    video_duration = frame_count / video_fps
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

    return start_frame, end_frame


def _seek_video(video_stream, state, direction, video_fps, start_frame, end_frame):
    # Deplacer la lecture d'environ une seconde et borner au segment choisi
    current_frame = state.frame_index - 1
    frame_step = max(1, int(round(video_fps)))
    target_frame = min(
        max(current_frame + direction * frame_step, start_frame),
        end_frame - 1,
    )
    if target_frame == current_frame:
        return False
    if not video_stream.set(cv.CAP_PROP_POS_FRAMES, target_frame):
        raise RuntimeError("Impossible de deplacer la lecture dans la video.")

    state.frame_index = target_frame
    target_time = (target_frame - start_frame) / video_fps
    now = time.perf_counter()
    state.playback_start = now - target_time
    state.next_frame_time = target_time
    if state.paused:
        state.pause_start = now
    return True


def _handle_key(key, video_stream, state, video_fps, start_frame, end_frame):
    if key == ord("q"):
        return False
    if key == ord(" "):
        if state.paused:
            state.playback_start += time.perf_counter() - state.pause_start
            state.paused = False
        else:
            state.pause_start = time.perf_counter()
            state.paused = True
        return True

    direction = {KEY_LEFT: -1, KEY_RIGHT: 1}.get(key)
    if direction is not None:
        state.seek_frame_pending = _seek_video(
            video_stream, state, direction, video_fps, start_frame, end_frame
        )
    return True


def _display_next_frame(
    video_stream, state, video_fps, start_frame, frame_interval
):
    show_seeked_frame = state.seek_frame_pending
    state.seek_frame_pending = False

    # Lire la frame suivante du flux video
    ret, frame = video_stream.read()
    if not ret:
        return False, None

    # Calculer si la frame doit etre affichee ou sautee pour respecter le framerate
    frame_time = (state.frame_index - start_frame) / video_fps
    state.frame_index += 1
    elapsed = time.perf_counter() - state.playback_start

    # Sauter les frames en avance ou en retard, sauf celle demandee par une fleche
    if not show_seeked_frame and (
        frame_time < state.next_frame_time
        or (state.frame_index > start_frame + 1 and frame_time < elapsed)
    ):
        return True, None

    while state.next_frame_time <= frame_time:
        state.next_frame_time += frame_interval

    # Redimensionner, traiter et afficher la frame
    frame = cv.resize(frame, FRAME_SIZE, interpolation=cv.INTER_AREA)
    processed_frame = traiter_frame(frame, FRAME_SIZE)
    cv.imshow("Detection de zone - video", processed_frame)

    remaining_ms = int(
        (state.playback_start + frame_time - time.perf_counter()) * 1000
    )
    key = cv.waitKeyEx(0 if state.paused else max(1, remaining_ms))
    return True, key


def _process_video_interval(video_stream, video_fps, start_frame, end_frame):
    # Calculer le framerate effectif de traitement
    effective_fps = min(video_fps, FRAME_RATE)
    frame_interval = 1 / effective_fps

    # Avancer jusqu'a la premiere frame de l'intervalle
    for _ in range(start_frame):
        ret, _ = video_stream.read()
        if not ret:
            break

    state = _PlaybackState(
        frame_index=start_frame,
        next_frame_time=0.0,
        playback_start=time.perf_counter(),
    )

    while state.frame_index < end_frame:
        if state.paused and not state.seek_frame_pending:
            key = cv.waitKeyEx(0)
            if not _handle_key(
                key, video_stream, state, video_fps, start_frame, end_frame
            ):
                break
            if state.paused and not state.seek_frame_pending:
                continue

        has_frame, key = _display_next_frame(
            video_stream, state, video_fps, start_frame, frame_interval
        )
        if not has_frame:
            break
        if key is not None and not _handle_key(
            key, video_stream, state, video_fps, start_frame, end_frame
        ):
            break


def main():
    # ouvrir le flux video
    video_stream = cv.VideoCapture(VIDEO_PATH)
    if not video_stream.isOpened():
        video_stream.release()
        raise RuntimeError(f"Impossible d'ouvrir la video : {VIDEO_PATH}")

    try:
        video_fps, frame_count = _get_video_info(video_stream)
        start_frame, end_frame = _get_frame_interval(video_fps, frame_count)
        _process_video_interval(video_stream, video_fps, start_frame, end_frame)
    finally:
        # libérer les ressources video et fermer les fenêtres OpenCV
        video_stream.release()
        cv.destroyAllWindows()

# point d'entrée du script
if __name__ == "__main__":
    main()
