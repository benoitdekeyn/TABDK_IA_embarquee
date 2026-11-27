"""
Module d'évaluation pixel à pixel de la détection par rapport à un modèle
de référence local ultra-fiable (YOLOE open-vocabulary segmentation).

Ne contient aucune fonction d'annotation sur frame (voir fonctions_annotation_frame.py).

Fonctions principales :
- masque_reference(frame, classes=...)                 -> masque binaire uint8 (H, W) {0, 255}
- comparer_masques(masque_predit, masque_ref)          -> ResultatComparaison (VP, FP, VN, FN + masques)
- enregistrer_log_evaluation(comparaison, chemin_log)  -> enregistre VP/FP/VN/FN horodatés en CSV
- evaluer_detection_masques(masques, frame, frame_size, mots_cles) -> (pourcentages, comparaison)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
from pathlib import Path
import shutil
from typing import Iterable

import cv2 as cv
import numpy as np


_MODELE_CACHE: dict[tuple[str, tuple[str, ...], int | tuple[int, int], str], tuple[object, str]] = {}
_DOSSIER_CACHE_OV = Path(__file__).resolve().parent / ".cache_openvino"


@dataclass(frozen=True)
class ResultatComparaison:
    """Résultat de la comparaison pixel à pixel entre deux masques binaires."""

    VP: int
    FP: int
    VN: int
    FN: int
    masque_faux: np.ndarray
    masque_fp: np.ndarray
    masque_fn: np.ndarray


def _openvino_gpu_disponible() -> bool:
    try:
        import openvino as ov

        return "GPU" in ov.Core().available_devices
    except Exception:
        return False


def _choisir_device(device: str | None) -> str:
    if device is not None:
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
        if _openvino_gpu_disponible():
            return "xpu"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        if _openvino_gpu_disponible():
            return "xpu"
    return "cpu"


def _resoudre_imgsz(
    imgsz: int | tuple[int, int],
    frame_size: tuple[int, int] | None,
) -> int | tuple[int, int]:
    if frame_size is None:
        return imgsz
    w, h = int(frame_size[0]), int(frame_size[1])
    h_aligned = max(32, ((h + 31) // 32) * 32)
    w_aligned = max(32, ((w + 31) // 32) * 32)
    return (h_aligned, w_aligned)


def _charger_modele_yoloe(
    model_name: str,
    classes: tuple[str, ...],
    imgsz: int | tuple[int, int],
    device: str,
) -> tuple[object, str]:
    cle = (model_name, classes, imgsz, device)
    if cle in _MODELE_CACHE:
        return _MODELE_CACHE[cle]

    from ultralytics import YOLO, YOLOE

    if device in ("xpu", "intel:gpu") and _openvino_gpu_disponible():
        cle_classes = hashlib.md5("|".join(classes).encode("utf-8")).hexdigest()[:10]
        nom_base = Path(model_name).stem
        tag_taille = f"{imgsz[0]}x{imgsz[1]}" if isinstance(imgsz, tuple) else str(imgsz)
        dossier_cache = _DOSSIER_CACHE_OV / f"{nom_base}_{tag_taille}_{cle_classes}_openvino_model"

        if not dossier_cache.exists():
            _DOSSIER_CACHE_OV.mkdir(parents=True, exist_ok=True)
            modele_pt = YOLOE(model_name)
            noms_classes = list(classes)
            modele_pt.set_classes(noms_classes, modele_pt.get_text_pe(noms_classes))
            export_path = Path(
                modele_pt.export(format="openvino", imgsz=imgsz, half=True)
            )
            if dossier_cache.exists():
                shutil.rmtree(dossier_cache)
            shutil.move(str(export_path), str(dossier_cache))

        resultat = (YOLO(str(dossier_cache), task="segment"), "xpu")
        _MODELE_CACHE[cle] = resultat
        return resultat

    modele = YOLOE(model_name)
    modele.to(device)
    noms_classes = list(classes)
    modele.set_classes(noms_classes, modele.get_text_pe(noms_classes))
    resultat = (modele, device)
    _MODELE_CACHE[cle] = resultat
    return resultat


def masque_reference(
    frame: np.ndarray,
    classes: Iterable[str],
    conf: float = 0.10,
    imgsz: int | tuple[int, int] = 640,
    model_name: str = "yoloe-11l-seg.pt",
    device: str | None = None,
    frame_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Génère le masque binaire de référence (uint8, HxW, valeurs 0 ou 255) via YOLOE."""
    h, w = frame.shape[:2]
    classes_tuple = (classes,) if isinstance(classes, str) else tuple(classes)

    imgsz_effectif = _resoudre_imgsz(imgsz, frame_size)
    device_demande = _choisir_device(device)
    modele, device_effectif = _charger_modele_yoloe(
        model_name, classes_tuple, imgsz_effectif, device_demande
    )

    resultats = modele.predict(
        source=frame,
        conf=conf,
        imgsz=imgsz_effectif,
        device=device_effectif,
        retina_masks=True,
        verbose=False,
    )

    masque_fusionne = np.zeros((h, w), dtype=np.uint8)
    if not resultats:
        return masque_fusionne

    masques = resultats[0].masks
    if masques is None or not masques.xy:
        return masque_fusionne

    for poly in masques.xy:
        if len(poly) >= 3:
            pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
            cv.fillPoly(masque_fusionne, [pts], 255)
    return masque_fusionne


def comparer_masques(
    masque_predit: np.ndarray,
    masque_ref: np.ndarray,
) -> ResultatComparaison:
    """Compare pixel à pixel deux masques binaires uint8 (H, W) identiques en forme."""
    pred_pos = masque_predit > 0
    ref_pos = masque_ref > 0

    vp_mask = pred_pos & ref_pos
    fp_mask = pred_pos & (~ref_pos)
    vn_mask = (~pred_pos) & (~ref_pos)
    fn_mask = (~pred_pos) & ref_pos
    faux_mask = fp_mask | fn_mask

    return ResultatComparaison(
        VP=int(np.count_nonzero(vp_mask)),
        FP=int(np.count_nonzero(fp_mask)),
        VN=int(np.count_nonzero(vn_mask)),
        FN=int(np.count_nonzero(fn_mask)),
        masque_faux=(faux_mask.astype(np.uint8) * 255),
        masque_fp=(fp_mask.astype(np.uint8) * 255),
        masque_fn=(fn_mask.astype(np.uint8) * 255),
    )


def calculer_pourcentages_erreur(comparaison: ResultatComparaison) -> list[float | None]:
    """
    Retourne `[pct_faux_negatifs, pct_faux_positifs]` rapportés à la taille réelle (FN + VP),
    ou `[None, None]` si FN + VP == 0.
    """
    taille_zone = comparaison.FN + comparaison.VP
    if taille_zone <= 0:
        return [None, None]
    return [
        100.0 * comparaison.FN / taille_zone,
        100.0 * comparaison.FP / taille_zone,
    ]


def enregistrer_log_evaluation(
    comparaison: ResultatComparaison,
    chemin_log: str | Path = "logs_evaluation.csv",
    horodatage: str | None = None,
) -> None:
    """Ajoute une ligne horodatée (VP, FP, VN, FN) dans le fichier CSV."""
    ts = horodatage or datetime.now().isoformat(timespec="milliseconds")
    fichier_log = Path(chemin_log)
    fichier_log.parent.mkdir(parents=True, exist_ok=True)
    fichier_existe = fichier_log.exists() and fichier_log.stat().st_size > 0

    with fichier_log.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not fichier_existe:
            writer.writerow(["horodatage", "VP", "FP", "VN", "FN"])
        writer.writerow([ts, comparaison.VP, comparaison.FP, comparaison.VN, comparaison.FN])


def evaluer_detection_masques(
    masques: Iterable[np.ndarray],
    frame: np.ndarray,
    frame_size: tuple[int, int] | None,
    mots_cles: Iterable[str],
    chemin_log: str | Path = "logs_evaluation.csv",
    conf: float = 0.10,
    imgsz: int | tuple[int, int] = 640,
    model_name: str = "yoloe-11l-seg.pt",
    device: str | None = None,
) -> tuple[list[float | None], ResultatComparaison]:
    """
    Évalue une liste de masques binaires par rapport au modèle de référence YOLOE,
    enregistre les métriques dans le log CSV et retourne `(pourcentages, comparaison)`
    sans modifier la frame.
    """
    h, w = frame.shape[:2]
    masque_fusionne = np.zeros((h, w), dtype=np.uint8)
    for m in masques:
        if m is not None:
            cv.bitwise_or(masque_fusionne, m, dst=masque_fusionne)

    masque_ref = masque_reference(
        frame,
        classes=mots_cles,
        conf=conf,
        imgsz=imgsz,
        model_name=model_name,
        device=device,
        frame_size=frame_size,
    )
    comparaison = comparer_masques(masque_fusionne, masque_ref)
    enregistrer_log_evaluation(comparaison, chemin_log=chemin_log)
    pourcentages = calculer_pourcentages_erreur(comparaison)
    return pourcentages, comparaison
