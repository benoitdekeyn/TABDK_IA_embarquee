"""
Module d'évaluation pixel à pixel de la détection par rapport à un modèle
de référence local ultra-fiable (YOLOE open-vocabulary segmentation).

Compatible localement (Windows/Linux/macOS, CPU ou GPU) et sur Google Colab
(pip install ultralytics).

Fonctions principales :
- masque_reference(frame, classes=...)          -> masque binaire uint8 (H, W) {0, 255}
- comparer_masques(masque_predit, masque_ref)   -> ResultatComparaison (VP, FP, VN, FN + masque_faux)
- dessiner_zones_fausses(frame, comparaison)    -> frame avec filtre rouge translucide sur les faux
- dessiner_metriques_et_logger(frame, comp)     -> frame annotée + log CSV horodaté
- evaluer_detection(frame, mask, mots_cles)     -> exécute toute la chaîne et retourne la frame évaluée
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


# Cache mémoire du modèle : (model_name, classes, imgsz, device) -> (modele, device_effectif)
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

    @property
    def precision(self) -> float:
        denom = self.VP + self.FP
        return self.VP / denom if denom > 0 else 0.0

    @property
    def rappel(self) -> float:
        denom = self.VP + self.FN
        return self.VP / denom if denom > 0 else 0.0

    @property
    def iou(self) -> float:
        denom = self.VP + self.FP + self.FN
        return self.VP / denom if denom > 0 else 0.0

    @property
    def f1(self) -> float:
        denom = 2 * self.VP + self.FP + self.FN
        return (2 * self.VP) / denom if denom > 0 else 0.0


def _normaliser_masque_binaire(masque: np.ndarray, shape_attendue: tuple[int, int]) -> np.ndarray:
    """Garantit un masque 2D uint8 (H, W) strictement dans {0, 255}."""
    if masque.shape != shape_attendue:
        masque = cv.resize(
            masque,
            (shape_attendue[1], shape_attendue[0]),
            interpolation=cv.INTER_NEAREST,
        )
    return np.where(masque > 0, 255, 0).astype(np.uint8)


def _verifier_masque(masque: np.ndarray, nom: str) -> None:
    """Vérifie qu'un masque respecte strictement le contrat (np.ndarray 2D uint8)."""
    if not isinstance(masque, np.ndarray):
        raise TypeError(f"{nom} doit être un numpy.ndarray, reçu : {type(masque).__name__}")
    if masque.ndim != 2:
        raise ValueError(f"{nom} doit être un tableau 2D (H, W), reçu shape={masque.shape}")
    if masque.dtype != np.uint8:
        raise TypeError(f"{nom} doit être de type uint8, reçu dtype={masque.dtype}")


def _openvino_gpu_disponible() -> bool:
    """Vérifie si OpenVINO détecte un GPU local (ex. Intel Arc 140V)."""
    try:
        import openvino as ov

        return "GPU" in ov.Core().available_devices
    except Exception:
        return False


def _choisir_device(device: str | None) -> str:
    """
    Sélectionne automatiquement le meilleur accélérateur GPU disponible :
    - 'cuda' (Google Colab / GPU NVIDIA)
    - 'xpu'  (GPU Intel Arc via OpenVINO ou PyTorch XPU)
    - 'mps'  (Apple Silicon)
    - 'cpu'  (repli universel)
    """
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
    """
    Convertit `frame_size` (format OpenCV (largeur, hauteur)) en `imgsz` YOLO (hauteur, largeur)
    aligné sur un multiple de 32 pour éviter tout padding letterbox.
    """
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
    Charge et met en cache le modèle YOLOE configuré avec les classes demandées.
    Sur GPU Intel (device='xpu' sans PyTorch XPU), exporte automatiquement le modèle
    en OpenVINO FP16 (mis en cache sur disque) pour tourner sur le GPU Intel Arc.
    """
    cle = (model_name, classes, imgsz, device)
    if cle in _MODELE_CACHE:
        return _MODELE_CACHE[cle]

    try:
        from ultralytics import YOLO, YOLOE
    except ImportError as err:
        raise ImportError(
            "Le paquet 'ultralytics' est requis pour masque_reference. "
            "Installez-le avec : pip install ultralytics"
        ) from err

    # Utiliser OpenVINO sur GPU Intel si device == 'xpu' et OpenVINO GPU disponible
    utiliser_openvino_gpu = device in ("xpu", "intel:gpu") and _openvino_gpu_disponible()
    if utiliser_openvino_gpu:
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

        modele_ov = YOLO(str(dossier_cache), task="segment")
        resultat = (modele_ov, "xpu")
        _MODELE_CACHE[cle] = resultat
        return resultat

    modele = YOLOE(model_name)
    modele.to(device)
    noms_classes = list(classes)
    modele.set_classes(noms_classes, modele.get_text_pe(noms_classes))
    resultat = (modele, device)
    _MODELE_CACHE[cle] = resultat
    return resultat


# ---------------------------------------------------------------------------
# 1. Génération du masque de référence (ndarray 2D uint8, valeurs 0 ou 255)
# ---------------------------------------------------------------------------


def masque_reference(
    frame: np.ndarray,
    classes: Iterable[str] = ("tennis ball", "yellow ball", "sports ball", "ball", "yellow sphere"),
    conf: float = 0.10,
    imgsz: int | tuple[int, int] = 640,
    model_name: str = "yoloe-11l-seg.pt",
    device: str | None = None,
    frame_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Génère le masque binaire de référence (ndarray 2D uint8, valeurs 0 ou 255)
    à l'aide du modèle local ultra-fiable YOLOE Large (segmentation open-vocabulary).
    Tourne automatiquement sur GPU (Intel Arc via OpenVINO en local, CUDA sur Google Colab).

    Exemples de `classes` :
    - Balle de tennis : ("tennis ball", "yellow ball", "sports ball")
    - Lignes jaunes / oranges : ("yellow line", "orange line")
    - Route / zone noire : ("black road", "asphalt road")
    - Surligneur rose : ("pink highlighter", "pink marker")
    """
    h, w = frame.shape[:2]
    classes_tuple = tuple(classes)
    if not classes_tuple:
        raise ValueError("classes doit contenir au moins une description d'objet.")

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

    # Utiliser masques.xy (polygones deja recalibres sans le padding letterbox)
    for poly in masques.xy:
        if len(poly) >= 3:
            pts = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
            cv.fillPoly(masque_fusionne, [pts], 255)
    return masque_fusionne


# ---------------------------------------------------------------------------
# 2. Comparaison pixel à pixel des masques
# ---------------------------------------------------------------------------


def comparer_masques(
    masque_predit: np.ndarray,
    masque_ref: np.ndarray,
) -> ResultatComparaison:
    """
    Compare pixel à pixel deux masques binaires de même type exact (ndarray 2D uint8)
    et de mêmes dimensions.

    Retourne un ResultatComparaison contenant :
    - VP : Vrais Positifs  (prédit=1, ref=1)
    - FP : Faux Positifs   (prédit=1, ref=0)
    - VN : Vrais Négatifs  (prédit=0, ref=0)
    - FN : Faux Négatifs   (prédit=0, ref=1)
    - masque_faux : masque binaire uint8 (255 sur les pixels FP ou FN, 0 ailleurs)
    - masque_fp / masque_fn : masques binaires séparés des FP et FN
    """
    _verifier_masque(masque_predit, "masque_predit")
    _verifier_masque(masque_ref, "masque_ref")
    if masque_predit.shape != masque_ref.shape:
        raise ValueError(
            "Les deux masques doivent avoir exactement les mêmes dimensions : "
            f"{masque_predit.shape} != {masque_ref.shape}"
        )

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


# ---------------------------------------------------------------------------
# 3. Fonctions de dessin et de journalisation
# ---------------------------------------------------------------------------


def dessiner_zones_fausses(
    frame: np.ndarray,
    comparaison: ResultatComparaison | np.ndarray,
    alpha: float = 0.45,
    couleur_fp_bgr: tuple[int, int, int] = (0, 0, 255),
    couleur_fn_bgr: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    """
    Retourne une copie de `frame` avec un filtre translucide appliqué au pixel près :
    - rouge sur les Faux Positifs (FP)
    - vert sur les Faux Négatifs (FN)
    (Si un simple masque binaire ndarray est passé, il est dessiné avec `couleur_fp_bgr`.)
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha doit être compris entre 0.0 et 1.0, reçu : {alpha}")

    sortie = frame.copy()

    def _appliquer_filtre(masque: np.ndarray, nom: str, couleur_bgr: tuple[int, int, int]) -> None:
        _verifier_masque(masque, nom)
        if masque.shape != frame.shape[:2]:
            raise ValueError(
                f"{nom} doit avoir la même taille (H, W) que la frame : "
                f"{masque.shape} != {frame.shape[:2]}"
            )
        pixels = masque > 0
        if np.any(pixels):
            couleur = np.array(couleur_bgr, dtype=np.float32)
            sortie[pixels] = np.clip(
                sortie[pixels].astype(np.float32) * (1.0 - alpha) + couleur * alpha,
                0,
                255,
            ).astype(np.uint8)

    if isinstance(comparaison, ResultatComparaison):
        _appliquer_filtre(comparaison.masque_fp, "masque_fp", couleur_fp_bgr)
        _appliquer_filtre(comparaison.masque_fn, "masque_fn", couleur_fn_bgr)
    else:
        _appliquer_filtre(comparaison, "masque_faux", couleur_fp_bgr)

    return sortie


def dessiner_metriques_et_logger(
    frame: np.ndarray,
    comparaison: ResultatComparaison,
    chemin_log: str | Path = "logs_evaluation.csv",
    horodatage: str | None = None,
) -> np.ndarray:
    """
    Retourne une copie de `frame` sur laquelle sont affichés les 2 pourcentages
    d'erreur rapportés à la taille réelle de la zone (FN + VP) :
    - !Pos = FP / (FN + VP)
    - !Neg = FN / (FN + VP)
    et enregistre VP, FP, VN, FN dans un fichier de logs CSV horodaté.
    """
    if not isinstance(comparaison, ResultatComparaison):
        raise TypeError("comparaison doit être une instance de ResultatComparaison.")

    # 1. Enregistrement horodaté dans le fichier de logs CSV
    ts = horodatage or datetime.now().isoformat(timespec="milliseconds")
    fichier_log = Path(chemin_log)
    fichier_log.parent.mkdir(parents=True, exist_ok=True)
    fichier_existe = fichier_log.exists() and fichier_log.stat().st_size > 0

    with fichier_log.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not fichier_existe:
            writer.writerow(["horodatage", "VP", "FP", "VN", "FN"])
        writer.writerow([ts, comparaison.VP, comparaison.FP, comparaison.VN, comparaison.FN])

    # 2. Calcul des 2 pourcentages d'erreur : !Pos = FP/(FN+VP) et !Neg = FN/(FN+VP)
    taille_zone = comparaison.FN + comparaison.VP
    txt_faux_pos = f"{100.0 * comparaison.FP / taille_zone:.2f}%" if taille_zone > 0 else "N/A"
    txt_faux_neg = f"{100.0 * comparaison.FN / taille_zone:.2f}%" if taille_zone > 0 else "N/A"

    # 3. Dessin des 2 pourcentages sur une copie de la frame
    sortie = frame.copy()
    h, w = sortie.shape[:2]

    # Adapter la taille du texte à la résolution de la frame (ex. 192x320 ou 1080p)
    echelle = max(0.35, min(0.8, min(h, w) / 480.0))
    epaisseur = 1 if echelle < 0.6 else 2
    police = cv.FONT_HERSHEY_SIMPLEX

    lignes = [
        f"!Pos: {txt_faux_pos}",
        f"!Neg: {txt_faux_neg}",
    ]

    marge = 6
    espacement = 4
    tailles = [cv.getTextSize(ligne, police, echelle, epaisseur)[0] for ligne in lignes]
    largeur_boite = max(t[0] for t in tailles) + 2 * marge
    hauteur_ligne = max(t[1] for t in tailles)
    hauteur_boite = len(lignes) * hauteur_ligne + (len(lignes) - 1) * espacement + 2 * marge

    x0, y0 = 6, 6
    x1 = min(w, x0 + largeur_boite)
    y1 = min(h, y0 + hauteur_boite)

    # Fond sombre semi-transparent pour garantir la lisibilité
    zone = sortie[y0:y1, x0:x1]
    fond = np.zeros_like(zone)
    sortie[y0:y1, x0:x1] = cv.addWeighted(zone, 0.35, fond, 0.65, 0)

    y_texte = y0 + marge + hauteur_ligne
    for ligne in lignes:
        cv.putText(
            sortie,
            ligne,
            (x0 + marge, y_texte),
            police,
            echelle,
            (255, 255, 255),
            epaisseur,
            cv.LINE_AA,
        )
        y_texte += hauteur_ligne + espacement

    return sortie


# ---------------------------------------------------------------------------
# 4. Point d'entrée simple pour traiter_frame.py
# ---------------------------------------------------------------------------


def evaluer_detection(
    frame: np.ndarray,
    mask: np.ndarray,
    mots_cles: Iterable[str],
    frame_size: tuple[int, int] | None = None,
    alpha: float = 0.45,
    chemin_log: str | Path = "logs_evaluation.csv",
    conf: float = 0.10,
    imgsz: int | tuple[int, int] = 640,
    model_name: str = "yoloe-11l-seg.pt",
    device: str | None = None,
) -> np.ndarray:
    """
    Évalue le masque produit par notre outil par rapport au modèle de référence,
    dessine le filtre rouge translucide sur les FP et vert sur les FN ainsi que les
    pourcentages d'erreur (enregistrés dans le fichier de logs horodaté) et retourne
    la frame modifiée pour poursuivre le traitement.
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
    comparaison = comparer_masques(mask, masque_ref)
    frame_evaluee = dessiner_zones_fausses(frame, comparaison, alpha=alpha)
    frame_evaluee = dessiner_metriques_et_logger(
        frame_evaluee,
        comparaison,
        chemin_log=chemin_log,
    )
    return frame_evaluee
