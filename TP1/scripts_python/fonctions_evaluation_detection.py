"""
Évaluation pixel à pixel d'un masque HSV par rapport à un modèle de référence local
YOLOE open-vocabulary segmentation (avec accélération OpenVINO FP16 si GPU Intel dispo).
Référence rapport : Section III-A (masque de référence YOLOE) et Section III-B (métriques et CSV).

Ne contient aucune fonction d'annotation sur frame (voir `fonctions_annotation_frame.py`).

Fonctions principales :
- masque_reference(frame, classes=...)                 -> masque binaire uint8 (H, W) {0, 255}
- comparer_masques(masque_predit, masque_ref)          -> ResultatComparaison (VP, FP, VN, FN + masques)
- calculer_sensibilite_specificite(comparaison)        -> [sensibilite, specificite]
- enregistrer_log_evaluation(comparaison, chemin_log)  -> ajoute une ligne horodatée dans le CSV
- finaliser_log_evaluation(chemin_log)                 -> ajoute les lignes `moyennes` et `parametres`
- evaluer_detection_masque(masque, frame, ...)         -> ([sensibilite, specificite], comparaison)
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
_DOSSIER_LOGS = Path(__file__).resolve().parent / "logs"
_LOG_COURANT: Path | None = None
_FOURNISSEUR_HORODATAGE = None
_PARAMETRES_DETECTION: dict | None = None


def definir_parametres_detection(filtre_hsv, blur_size, morph_size) -> None:
    """Mémorise les paramètres de détection (filtre HSV, blur, morpho) pour le log CSV."""
    global _PARAMETRES_DETECTION
    lower, upper = filtre_hsv
    _PARAMETRES_DETECTION = {
        "lower": [int(v) for v in lower],
        "upper": [int(v) for v in upper],
        "blur": blur_size,
        "morph": morph_size,
    }


def formater_temps_video(secondes: float) -> str:
    """Formate un temps vidéo en secondes au format `MM-SS-mmm` (ex. `00-12-488`)."""
    total_ms = max(0, int(round(secondes * 1000)))
    minutes, reste_ms = divmod(total_ms, 60_000)
    secs, ms = divmod(reste_ms, 1000)
    return f"{minutes:02d}-{secs:02d}-{ms:03d}"


def nouveau_fichier_log(nom_source: str) -> Path:
    """
    Crée un nouveau chemin de fichier de log CSV dans `TP1/scripts_python/logs/`
    au format `MM-DD-YYYY_HHhMMmSSs_<nom_source>.csv` et le définit comme log courant.
    """
    global _LOG_COURANT
    horodatage_fichier = datetime.now().strftime("%m-%d-%Y_%Hh%Mm%Ss")
    _LOG_COURANT = _DOSSIER_LOGS / f"{horodatage_fichier}_{nom_source}.csv"
    return _LOG_COURANT


def definir_fournisseur_horodatage(fournisseur) -> None:
    """Définit (ou réinitialise avec None) la fonction fournissant l'horodatage vidéo."""
    global _FOURNISSEUR_HORODATAGE
    _FOURNISSEUR_HORODATAGE = fournisseur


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
    """Vérifie si un GPU intégré Intel est utilisable via OpenVINO (Rapport, Section III-A)."""
    try:
        import openvino as ov

        return "GPU" in ov.Core().available_devices
    except Exception:
        return False


def _choisir_device(device: str | None) -> str:
    """Sélectionne automatiquement le meilleur accélérateur disponible (CUDA > XPU/OpenVINO > MPS > CPU)."""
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
    """Arrondit `(h, w)` au multiple de 32 supérieur (stride maximal de l'architecture YOLO)."""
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
    """
    Charge et met en cache YOLOE configuré sur `classes` (Rapport, Section III-A).
    Sur GPU Intel (`xpu`), exporte une fois le modèle en OpenVINO FP16 dans `.cache_openvino/`.
    """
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
    """
    Compare pixel à pixel deux masques binaires `{0, 255}` (Rapport, Section III-B) :
    VP (détecté et réel), FP (détecté à tort), VN (rejeté à raison), FN (oublié).
    """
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


def calculer_sensibilite_specificite(comparaison: ResultatComparaison) -> list[float | None]:
    """
    Calcule les 2 ratios :
    - sensibilité = VP / (VP + FN)  (ou None si VP + FN == 0)
    - spécificité = VN / (VN + FP)  (ou None si VN + FP == 0)
    Retourne `[sensibilite, specificite]`.
    """
    denom_sens = comparaison.VP + comparaison.FN
    denom_spec = comparaison.VN + comparaison.FP
    sensibilite = comparaison.VP / denom_sens if denom_sens > 0 else None
    specificite = comparaison.VN / denom_spec if denom_spec > 0 else None
    return [sensibilite, specificite]


def enregistrer_log_evaluation(
    comparaison: ResultatComparaison,
    chemin_log: str | Path | None = None,
    horodatage: str | None = None,
) -> None:
    """
    Ajoute une ligne horodatée (temps vidéo `MM-SS-mmm` si disponible, sinon date/heure
    sans 'T', VP, FP, VN, FN, sensibilite et specificite à 3 décimales) dans le CSV.
    """
    if horodatage is not None:
        ts = horodatage.replace("T", " ")
    elif _FOURNISSEUR_HORODATAGE is not None:
        ts = _FOURNISSEUR_HORODATAGE()
    else:
        ts = datetime.now().isoformat(timespec="milliseconds").replace("T", " ")

    sensibilite, specificite = calculer_sensibilite_specificite(comparaison)
    txt_sens = f"{sensibilite:.3f}" if sensibilite is not None else "N/A"
    txt_spec = f"{specificite:.3f}" if specificite is not None else "N/A"

    if chemin_log is not None:
        fichier_log = Path(chemin_log)
    else:
        fichier_log = _LOG_COURANT or nouveau_fichier_log("evaluation")

    fichier_log.parent.mkdir(parents=True, exist_ok=True)
    fichier_existe = fichier_log.exists() and fichier_log.stat().st_size > 0

    with fichier_log.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not fichier_existe:
            writer.writerow(
                ["horodatage", "VP", "FP", "VN", "FN", "sensibilite", "specificite"]
            )
        writer.writerow(
            [ts, comparaison.VP, comparaison.FP, comparaison.VN, comparaison.FN, txt_sens, txt_spec]
        )


def finaliser_log_evaluation(chemin_log: str | Path | None = None) -> None:
    """
    Ajoute en dernière ligne du fichier CSV une ligne `moyennes` contenant la moyenne
    de chaque colonne (VP, FP, VN, FN à 2 décimales ; sensibilite, specificite à 3 décimales).
    Les valeurs `N/A` sont ignorées dans le calcul des moyennes.
    """
    fichier_log = Path(chemin_log) if chemin_log is not None else _LOG_COURANT
    if fichier_log is None or not fichier_log.exists() or fichier_log.stat().st_size == 0:
        return

    with fichier_log.open("r", newline="", encoding="utf-8") as f:
        lignes = list(csv.reader(f))

    if len(lignes) <= 1 or lignes[-1][0] in ("moyennes", "parametres"):
        return

    valeurs: list[list[float]] = [[] for _ in range(6)]
    for ligne in lignes[1:]:
        if len(ligne) < 7 or ligne[0] in ("moyennes", "parametres"):
            continue
        for i in range(6):
            txt = ligne[i + 1]
            if txt != "N/A" and txt != "":
                valeurs[i].append(float(txt))

    if not any(valeurs):
        return

    ligne_moyennes = ["moyennes"]
    for i, col in enumerate(valeurs):
        if not col:
            ligne_moyennes.append("N/A")
        else:
            moy = sum(col) / len(col)
            # Entier arrondi pour VP/FP/VN/FN, 3 décimales pour sensibilité/spécificité
            ligne_moyennes.append(str(round(moy)) if i < 4 else f"{moy:.3f}")

    with fichier_log.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(ligne_moyennes)
        if _PARAMETRES_DETECTION is not None:
            writer.writerow(
                [
                    "parametres",
                    f"lower={_PARAMETRES_DETECTION['lower']}",
                    f"upper={_PARAMETRES_DETECTION['upper']}",
                    f"blur={_PARAMETRES_DETECTION['blur']}",
                    f"morph={_PARAMETRES_DETECTION['morph']}",
                ]
            )


def evaluer_detection_masque(
    masque: np.ndarray,
    frame: np.ndarray,
    frame_size: tuple[int, int] | None,
    mots_cles: Iterable[str],
    chemin_log: str | Path | None = None,
    conf: float = 0.10,
    imgsz: int | tuple[int, int] = 640,
    model_name: str = "yoloe-11l-seg.pt",
    device: str | None = None,
) -> tuple[list[float | None], ResultatComparaison]:
    """
    Évalue un masque binaire (uint8, HxW) par rapport au modèle de référence YOLOE,
    enregistre les métriques dans le log CSV et retourne `([sensibilite, specificite], comparaison)`
    sans modifier la frame.
    """
    masque_ref = masque_reference(
        frame,
        classes=mots_cles,
        conf=conf,
        imgsz=imgsz,
        model_name=model_name,
        device=device,
        frame_size=frame_size,
    )
    comparaison = comparer_masques(masque, masque_ref)
    enregistrer_log_evaluation(comparaison, chemin_log=chemin_log)
    metriques = calculer_sensibilite_specificite(comparaison)
    return metriques, comparaison
