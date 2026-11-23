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
from pathlib import Path
from typing import Iterable

import cv2 as cv
import numpy as np


# Cache du modèle YOLOE pour éviter de le recharger à chaque frame
_MODELE_CACHE: dict[tuple[str, tuple[str, ...], str], object] = {}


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


def _choisir_device(device: str | None) -> str:
    """Sélectionne automatiquement le meilleur accélérateur disponible (CUDA/Colab, MPS, CPU)."""
    if device is not None:
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def _charger_modele_yoloe(
    model_name: str,
    classes: tuple[str, ...],
    device: str,
):
    """Charge et met en cache le modèle YOLOE configuré avec les classes demandées."""
    cle = (model_name, classes, device)
    if cle in _MODELE_CACHE:
        return _MODELE_CACHE[cle]

    try:
        from ultralytics import YOLOE
    except ImportError as err:
        raise ImportError(
            "Le paquet 'ultralytics' est requis pour masque_reference. "
            "Installez-le avec : pip install ultralytics"
        ) from err

    modele = YOLOE(model_name)
    modele.to(device)
    noms_classes = list(classes)
    modele.set_classes(noms_classes, modele.get_text_pe(noms_classes))
    _MODELE_CACHE[cle] = modele
    return modele


# ---------------------------------------------------------------------------
# 1. Génération du masque de référence (ndarray 2D uint8, valeurs 0 ou 255)
# ---------------------------------------------------------------------------


def masque_reference(
    frame: np.ndarray,
    classes: Iterable[str] = ("tennis ball", "yellow ball", "sports ball"),
    conf: float = 0.20,
    imgsz: int = 320,
    model_name: str = "yoloe-11m-seg.pt",
    device: str | None = None,
) -> np.ndarray:
    """
    Génère le masque binaire de référence (ndarray 2D uint8, valeurs 0 ou 255)
    à l'aide du modèle local ultra-fiable YOLOE (segmentation open-vocabulary).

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

    device_effectif = _choisir_device(device)
    modele = _charger_modele_yoloe(model_name, classes_tuple, device_effectif)

    resultats = modele.predict(
        source=frame,
        conf=conf,
        imgsz=imgsz,
        device=device_effectif,
        verbose=False,
    )

    masque_fusionne = np.zeros((h, w), dtype=np.uint8)
    if not resultats:
        return masque_fusionne

    masques = resultats[0].masks
    if masques is None or masques.data is None or len(masques.data) == 0:
        return masque_fusionne

    # Fusionner tous les masques détectés correspondant aux classes demandées
    data = masques.data.detach().cpu().numpy()
    union_bool = np.any(data >= 0.5, axis=0).astype(np.uint8) * 255
    return _normaliser_masque_binaire(union_bool, (h, w))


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
    alpha: float = 0.45,
    chemin_log: str | Path = "logs_evaluation.csv",
    conf: float = 0.20,
    imgsz: int = 320,
    model_name: str = "yoloe-11m-seg.pt",
    device: str | None = None,
) -> np.ndarray:
    """
    Évalue le masque produit par notre outil par rapport au modèle de référence,
    dessine le filtre rouge translucide sur les pixels faux ainsi que les compteurs
    VP, FP, VN, FN (enregistrés dans le fichier de logs horodaté) et retourne la
    frame modifiée pour poursuivre le traitement.
    """
    masque_ref = masque_reference(
        frame,
        classes=mots_cles,
        conf=conf,
        imgsz=imgsz,
        model_name=model_name,
        device=device,
    )
    comparaison = comparer_masques(mask, masque_ref)
    frame_evaluee = dessiner_zones_fausses(frame, comparaison, alpha=alpha)
    frame_evaluee = dessiner_metriques_et_logger(
        frame_evaluee,
        comparaison,
        chemin_log=chemin_log,
    )
    return frame_evaluee
