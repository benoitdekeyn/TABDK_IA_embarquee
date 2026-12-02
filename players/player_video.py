"""
Lecteur vidéo interactif avec sonde HSV au curseur et synchronisation temps réel.
Référence rapport : Section II-A (commandes play/pause, saut ±1 s, lecture HSV sur image brute).

Commandes clavier :
- `Espace`     : lecture / pause (la sonde HSV reste active en pause)
- `←` / `→`    : reculer / avancer de 1 seconde
- `q` / `Échap`: quitter (finalise automatiquement le log CSV d'évaluation)

Fonctions exposées :
- charger_video(video_path, frame_size, frame_rate, time_interval)
- video_player_step() -> bool
- get_frame() -> (ok, frame)
- get_video_timestamp() -> str
- update_window(frame) -> bool
- fermer_video()
"""

import math
from pathlib import Path
import time
from dataclasses import dataclass

import cv2 as cv

try:
    from fonctions_evaluation_detection import (
        definir_fournisseur_horodatage,
        finaliser_log_evaluation,
        formater_temps_video,
        nouveau_fichier_log,
    )
except ImportError:
    def definir_fournisseur_horodatage(_fournisseur):
        return None

    def finaliser_log_evaluation():
        return None

    def nouveau_fichier_log(_nom_source):
        return None

    def formater_temps_video(secondes: float) -> str:
        total_ms = max(0, int(round(secondes * 1000)))
        minutes, reste_ms = divmod(total_ms, 60_000)
        secs, ms = divmod(reste_ms, 1000)
        return f"{minutes:02d}-{secs:02d}-{ms:03d}"

KEY_LEFT = 2424832
KEY_RIGHT = 2555904
WINDOW_NAME = "Video"


@dataclass
class _VideoPlayer:
    stream: cv.VideoCapture
    frame_size: tuple
    video_fps: float
    start_frame: int
    end_frame: int
    frame_interval: float
    frame_index: int
    next_frame_time: float
    playback_start: float | None = None
    paused: bool = False
    pause_start: float = 0.0
    seek_frame_pending: bool = False
    stopped: bool = False
    pending_frame: object = None
    raw_frame: object = None
    last_display_frame: object = None
    mouse_pos: tuple | None = None
    mouse_callback_set: bool = False
    last_frame_time: float = 0.0


_player: _VideoPlayer | None = None


def _dessiner_hsv_curseur(player: _VideoPlayer):
    """Retourne une copie de la frame affichée avec le HSV du pixel brut sous la souris."""
    frame_affichee = player.last_display_frame.copy()
    if player.mouse_pos is None or player.raw_frame is None:
        return frame_affichee

    x, y = player.mouse_pos
    h, w = player.raw_frame.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        return frame_affichee

    # Lire le HSV sur la frame brute (non annotee)
    bgr = player.raw_frame[y : y + 1, x : x + 1]
    hsv_px = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)[0, 0]
    texte = f"HSV: ({int(hsv_px[0])}, {int(hsv_px[1])}, {int(hsv_px[2])})"

    police = cv.FONT_HERSHEY_SIMPLEX
    echelle = 0.5
    epaisseur = 1
    (tw, th), _ = cv.getTextSize(texte, police, echelle, epaisseur)
    marge = 4

    # Positionner l'etiquette a cote du curseur en restant dans l'image
    bx = x + 12 if x + 12 + tw + 2 * marge <= w else max(0, x - 12 - tw - 2 * marge)
    by = y - 10 - th - 2 * marge if y - 10 - th - 2 * marge >= 0 else min(h - th - 2 * marge, y + 14)

    cv.rectangle(
        frame_affichee,
        (bx, by),
        (bx + tw + 2 * marge, by + th + 2 * marge),
        (0, 0, 0),
        -1,
    )
    cv.putText(
        frame_affichee,
        texte,
        (bx + marge, by + marge + th),
        police,
        echelle,
        (255, 255, 255),
        epaisseur,
        cv.LINE_AA,
    )
    return frame_affichee


def _on_mouse(event, x, y, flags, param):
    """Callback souris OpenCV : met à jour la sonde HSV (et rafraîchit immédiatement si en pause)."""
    if _player is None or event != cv.EVENT_MOUSEMOVE:
        return
    _player.mouse_pos = (x, y)
    if _player.paused and _player.last_display_frame is not None:
        cv.imshow(WINDOW_NAME, _dessiner_hsv_curseur(_player))


def _seek_video(player: _VideoPlayer, direction: int) -> bool:
    """Déplace la lecture de `direction` seconde(s) (-1 ou +1) dans `[start_frame, end_frame[`."""
    current_frame = player.frame_index - 1
    frame_step = max(1, int(round(player.video_fps)))
    target_frame = min(
        max(current_frame + direction * frame_step, player.start_frame),
        player.end_frame - 1,
    )
    if target_frame == current_frame:
        return False
    player.stream.set(cv.CAP_PROP_POS_FRAMES, target_frame)

    player.frame_index = target_frame
    target_time = (target_frame - player.start_frame) / player.video_fps
    now = time.perf_counter()
    # Recale l'horloge temps réel sur la nouvelle position pour éviter de sauter des frames
    player.playback_start = now - target_time
    player.next_frame_time = target_time
    if player.paused:
        player.pause_start = now
    return True


def _handle_key(player: _VideoPlayer, key: int) -> bool:
    """Traite une touche clavier (`q`/Échap, Espace, flèches ←/→) ; retourne False pour quitter."""
    if key in (ord("q"), 27):
        player.stopped = True
        return False
    if key == ord(" "):
        if player.paused:
            # Compense la durée de la pause sur l'horloge de référence
            player.playback_start += time.perf_counter() - player.pause_start
            player.paused = False
        else:
            player.pause_start = time.perf_counter()
            player.paused = True
        return True
    if key == KEY_LEFT:
        player.seek_frame_pending = _seek_video(player, -1)
    elif key == KEY_RIGHT:
        player.seek_frame_pending = _seek_video(player, 1)
    return True


def charger_video(video_path, frame_size, frame_rate, time_interval):
    """
    Ouvre `video_path` sur l'intervalle `[t_debut, t_fin]` (en secondes), redimensionne à `frame_size`,
    cadence au maximum à `frame_rate` Hz et initialise un fichier de log CSV horodaté.
    """
    global _player
    fermer_video()

    stream = cv.VideoCapture(video_path)
    if not stream.isOpened():
        stream.release()
        raise RuntimeError(f"Impossible d'ouvrir la video : {video_path}")

    video_fps = stream.get(cv.CAP_PROP_FPS)
    frame_count = int(stream.get(cv.CAP_PROP_FRAME_COUNT))
    duration = frame_count / video_fps

    start_time = min(max(float(time_interval[0]), 0.0), duration)
    end_time = min(max(float(time_interval[1]), 0.0), duration)
    start_frame = min(math.ceil(start_time * video_fps), frame_count)
    end_frame = min(math.ceil(end_time * video_fps), frame_count)

    for _ in range(start_frame):
        if not stream.read()[0]:
            break

    _player = _VideoPlayer(
        stream=stream,
        frame_size=frame_size,
        video_fps=video_fps,
        start_frame=start_frame,
        end_frame=end_frame,
        frame_interval=1.0 / min(video_fps, frame_rate),
        frame_index=start_frame,
        next_frame_time=0.0,
        playback_start=None,
    )

    # Initialiser un nouveau fichier de log horodaté pour cette session vidéo
    nouveau_fichier_log(Path(video_path).stem)
    definir_fournisseur_horodatage(get_video_timestamp)


def get_video_timestamp() -> str:
    """Retourne l'horodatage courant dans la vidéo au format `MM-SS-mmm` (ex. `00-12-488`)."""
    if _player is None:
        return "00-00-000"
    temps_sec = max(0.0, (_player.frame_index - 1) / _player.video_fps)
    return formater_temps_video(temps_sec)


def video_player_step() -> bool:
    """
    Avance jusqu'à la prochaine frame à afficher (gère la pause et saute les frames en retard
    pour respecter le temps réel). Retourne False à la fin de l'intervalle ou si l'utilisateur quitte.
    """
    if _player is None or _player.stopped:
        return False

    while _player.paused and not _player.seek_frame_pending:
        key = cv.waitKeyEx(20)
        if key != -1 and not _handle_key(_player, key):
            return False

    _player.pending_frame = None
    while _player.frame_index < _player.end_frame:
        show_seeked = _player.seek_frame_pending
        _player.seek_frame_pending = False

        ret, frame = _player.stream.read()
        if not ret:
            _player.stopped = True
            return False

        frame_time = (_player.frame_index - _player.start_frame) / _player.video_fps
        _player.frame_index += 1
        elapsed = (
            0.0
            if _player.playback_start is None
            else time.perf_counter() - _player.playback_start
        )

        if not show_seeked and (
            frame_time < _player.next_frame_time
            or (_player.playback_start is not None and frame_time < elapsed)
        ):
            continue

        while _player.next_frame_time <= frame_time:
            _player.next_frame_time += _player.frame_interval

        resized = cv.resize(
            frame, _player.frame_size, interpolation=cv.INTER_AREA
        )
        _player.pending_frame = resized
        _player.raw_frame = resized
        _player.last_frame_time = frame_time
        return True

    _player.stopped = True
    return False


def get_frame():
    """Retourne `(True, frame)` pour la frame préparée par `video_player_step()`, ou `(False, None)`."""
    if _player is None or _player.pending_frame is None:
        return False, None
    frame = _player.pending_frame
    _player.pending_frame = None
    return True, frame


def update_window(frame) -> bool:
    """Affiche `frame` avec la sonde HSV, attend le délai temps réel et lit le clavier."""
    if _player is None:
        return False

    # Démarrer l'horloge temps réel seulement après le traitement de la 1re frame
    # (évite de sauter 1-2s de vidéo pendant le chargement initial du modèle GPU)
    if _player.playback_start is None:
        _player.playback_start = time.perf_counter() - _player.last_frame_time

    _player.last_display_frame = frame
    cv.imshow(WINDOW_NAME, _dessiner_hsv_curseur(_player))
    if not _player.mouse_callback_set:
        cv.setMouseCallback(WINDOW_NAME, _on_mouse)
        _player.mouse_callback_set = True
    if _player.paused:
        key = cv.waitKeyEx(1)
    else:
        remaining_ms = int(
            (_player.playback_start + _player.last_frame_time - time.perf_counter()) * 1000
        )
        key = cv.waitKeyEx(max(1, remaining_ms))

    return _handle_key(_player, key) if key != -1 else True


def fermer_video():
    """Libère le flux vidéo, ajoute la ligne de moyennes au CSV d'évaluation et ferme les fenêtres."""
    global _player
    if _player is not None:
        _player.stream.release()
        _player = None
        finaliser_log_evaluation()
    definir_fournisseur_horodatage(None)
    cv.destroyAllWindows()
