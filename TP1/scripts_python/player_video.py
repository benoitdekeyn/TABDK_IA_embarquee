"""
Lecteur vidéo pilotable (clavier : q quitter, Espace pause, flèches ←/→ ±1s).
"""

import math
import time
from dataclasses import dataclass

import cv2 as cv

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
    playback_start: float
    paused: bool = False
    pause_start: float = 0.0
    seek_frame_pending: bool = False
    stopped: bool = False
    pending_frame: object = None
    last_frame_time: float = 0.0


_player: _VideoPlayer | None = None


def _seek_video(player: _VideoPlayer, direction: int) -> bool:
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
    player.playback_start = now - target_time
    player.next_frame_time = target_time
    if player.paused:
        player.pause_start = now
    return True


def _handle_key(player: _VideoPlayer, key: int) -> bool:
    if key == ord("q"):
        player.stopped = True
        return False
    if key == ord(" "):
        if player.paused:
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
        playback_start=time.perf_counter(),
    )


def video_player_step() -> bool:
    if _player is None or _player.stopped:
        return False

    while _player.paused and not _player.seek_frame_pending:
        if not _handle_key(_player, cv.waitKeyEx(0)):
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
        elapsed = time.perf_counter() - _player.playback_start

        if not show_seeked and (
            frame_time < _player.next_frame_time
            or (_player.frame_index > _player.start_frame + 1 and frame_time < elapsed)
        ):
            continue

        while _player.next_frame_time <= frame_time:
            _player.next_frame_time += _player.frame_interval

        _player.pending_frame = cv.resize(
            frame, _player.frame_size, interpolation=cv.INTER_AREA
        )
        _player.last_frame_time = frame_time
        return True

    _player.stopped = True
    return False


def get_frame():
    if _player is None or _player.pending_frame is None:
        return False, None
    frame = _player.pending_frame
    _player.pending_frame = None
    return True, frame


def update_window(frame) -> bool:
    if _player is None:
        return False

    cv.imshow(WINDOW_NAME, frame)
    if _player.paused:
        key = cv.waitKeyEx(1)
    else:
        remaining_ms = int(
            (_player.playback_start + _player.last_frame_time - time.perf_counter()) * 1000
        )
        key = cv.waitKeyEx(max(1, remaining_ms))

    return _handle_key(_player, key) if key != -1 else True


def fermer_video():
    global _player
    if _player is not None:
        _player.stream.release()
        _player = None
    cv.destroyAllWindows()
