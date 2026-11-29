# IA Embarquée — TP1 : Filtrage HSV et consigne de navigation robot

**Auteurs :** Benoît de Keyn, Thibault Agueh — *ESIEE Paris*  
**Cours :** Intelligence Artificielle Embarquée

Ce dépôt regroupe le code Python, les vidéos de test, les journaux d'évaluation et le rapport IEEE du TP1 :
1. **Segmentation par filtrage couleur HSV** et débruitage morphologique (détection et centrage d'une balle de tennis, puis détection de la route et des lignes jaunes d'une maquette de mini-ville).
2. **Évaluation quantitative pixel à pixel** (sensibilité, spécificité, logs CSV) face à un modèle de référence local **YOLOE** (*open-vocabulary segmentation*).
3. **Calcul géométrique sans mémoire inter-frame (100 % stateless)** d'une consigne de navigation (angle $\theta_{\text{final}} \in [-85^\circ, +85^\circ]$) destinée à un TurtleBot 3.

---

## Documents principaux

- **Rapport complet (format IEEE, 5 pages) :** [`TP1/rapport/rapport_TP1_IA_embarquee.pdf`](TP1/rapport/rapport_TP1_IA_embarquee.pdf) (source LaTeX : [`TP1/rapport/rapport_TP1_IA_embarquee.tex`](TP1/rapport/rapport_TP1_IA_embarquee.tex))
- **Consignes du TP :** [`TP1/Consignes.pdf`](TP1/Consignes.pdf)
- **Notebook d'introduction :** [`TP1/TP1_intro_couleurs_motion.ipynb`](TP1/TP1_intro_couleurs_motion.ipynb)

---

## Démarrage rapide : fichiers Python exécutables

Trois scripts peuvent être lancés directement **depuis la racine du dépôt** :

| Fichier à exécuter | Ce qu'il lance | Commande |
| :--- | :--- | :--- |
| [`detecter_balle_tennis.py`](TP1/scripts_python/detecter_balle_tennis.py) | Détection HSV, centrage et évaluation YOLOE sur la balle de tennis | `python TP1/scripts_python/detecter_balle_tennis.py` |
| [`detecter_route_et_lignes.py`](TP1/scripts_python/detecter_route_et_lignes.py) | Détection HSV de la route et des lignes jaunes en mini-ville uniquement | `python TP1/scripts_python/detecter_route_et_lignes.py` |
| [`detection_puis_consigne.py`](TP1/scripts_python/detection_puis_consigne.py) | **Pipeline complet mini-ville** : détection + calcul de la consigne de navigation | `python TP1/scripts_python/detection_puis_consigne.py` |

> Tous les autres fichiers de `TP1/scripts_python/` sont des modules importés par ces trois scripts. Les prérequis, raccourcis clavier/souris, réglages caméra Android et tableaux de paramètres sont détaillés plus bas.

---

## Arborescence du dépôt

```text
TABDK_IA_embarquee/
├── README.md                              # Présentation du dépôt et guide d'utilisation
├── android_app_camera_live/
│   └── androidipcamera-0.17.0-arm64-v8a-debug.apk   # Application Android de flux caméra IP (MJPEG)
└── TP1/
    ├── Consignes.pdf                      # Énoncé du TP1
    ├── TP1_intro_couleurs_motion.ipynb    # Notebook d'introduction OpenCV / HSV
    ├── assets/                            # Vidéos et images de test
    │   ├── video-balle-tennis.mp4         # Séquence test balle de tennis (30 s, 24 ips)
    │   ├── video_miniville.mp4            # Séquence test mini-ville (39 s, 25 ips)
    │   └── 1.jpg, 2.jpg, 3.jpg, 1_refrence.jpg
    ├── rapport/
    │   ├── rapport_TP1_IA_embarquee.pdf   # Rapport compilé (IEEE A4, 10 pt)
    │   ├── rapport_TP1_IA_embarquee.tex   # Source LaTeX
    │   └── figures/                       # Illustrations du rapport
    └── scripts_python/
        ├── detecter_balle_tennis.py       # [Exécutable] Détection, centrage et évaluation balle
        ├── detecter_route_et_lignes.py    # [Exécutable & module] Détection route + lignes jaunes
        ├── detection_puis_consigne.py     # [Exécutable principal] Pipeline complet + consigne
        ├── fonctions_detection_zones.py   # [Module] Chaîne HSV + morphologie + contours/trous
        ├── fonctions_geometriques.py      # [Module] Calcul géométrique de la consigne (stateless)
        ├── fonctions_annotation_frame.py  # [Module] Dessin des contours, visées, flèches et alertes
        ├── fonctions_evaluation_detection.py # [Module] Masque YOLOE, VP/FP/VN/FN et export CSV
        ├── player_video.py                # [Module] Lecteur vidéo interactif + sonde HSV curseur
        ├── player_live_camera.py          # [Module] Réception du flux MJPEG caméra IP
        └── logs/                          # Fichiers CSV générés lors des évaluations YOLOE
```

### Architecture de `TP1/scripts_python/` (rôle et fonctions exposées)

| Fichier | Type | Rôle et lien avec le rapport | Fonctions principales exposées |
| :--- | :---: | :--- | :--- |
| `detecter_balle_tennis.py` | Exécutable | Détection HSV, vecteur de centrage et évaluation YOLOE sur la balle *(Sections III et IV)* | `traiter_une_frame`, `lancer_sur_video`, `lancer_sur_camera`, `main` |
| `detecter_route_et_lignes.py` | Exécutable / Module | Double filtrage HSV (route + lignes jaunes) et exclusion des marquages blancs *(Section V)* | `detecter_route_lignes`, `lancer_sur_video`, `lancer_sur_camera`, `main` |
| `detection_puis_consigne.py` | Exécutable | Pipeline complet mini-ville : détection puis calcul et affichage de la consigne *(Sections V et VI)* | `traiter_une_frame`, `lancer_sur_video`, `lancer_sur_camera`, `main` |
| `fonctions_detection_zones.py` | Module | Chaîne `blur -> HSV -> inRange -> MORPH_OPEN -> findContours` + gestion des trous `RETR_CCOMP` *(Sections II-B et V-A)* | `detecter_zones`, `contour_vers_centre` |
| `fonctions_geometriques.py` | Module | Algorithme stateless de consigne : bords/tangentes, point proche, point lointain / porte de sortie, fusion et sécurité *(Section VI-C)* | `calculer_vecteur_direction` |
| `fonctions_annotation_frame.py` | Module | Toutes les superpositions visuelles OpenCV (contours, vecteurs, FP/FN, visées, flèche verte, cartouche) *(Sections III-B, IV-A, VI-C)* | `tracer_contours`, `tracer_vecteurs_centres`, `surligner_masque`, `dessiner_zones_fausses`, `dessiner_pourcentages`, `annoter_vecteur_direction` |
| `fonctions_evaluation_detection.py` | Module | Inférence YOLOE (avec cache OpenVINO FP16), calcul VP/FP/VN/FN, sensibilité/spécificité et logs CSV *(Section III)* | `masque_reference`, `comparer_masques`, `calculer_sensibilite_specificite`, `evaluer_detection_masque`, `enregistrer_log_evaluation`, `finaliser_log_evaluation` |
| `player_video.py` | Module | Lecteur vidéo temps réel (play/pause, saut ±1 s) avec sonde HSV au survol de la souris sur l'image brute *(Section II-A)* | `charger_video`, `video_player_step`, `get_frame`, `get_video_timestamp`, `update_window`, `fermer_video` |
| `player_live_camera.py` | Module | Décodage temps réel d'un flux MJPEG HTTP/HTTPS depuis une caméra IP *(Section II-A)* | `charger_camera`, `get_frame`, `update_window`, `fermer_camera` |

---

## Installation et utilisation

### Prérequis Python

```bash
pip install opencv-python numpy requests
```

Pour activer l'évaluation quantitative avec YOLOE (`ACTIVER_EVALUATION = True`), installer en plus :

```bash
pip install ultralytics openvino
```

> Les poids `yoloe-11l-seg.pt` et `mobileclip_blt.ts` sont téléchargés automatiquement par Ultralytics lors de la première exécution s'ils ne sont pas déjà présents à la racine du dépôt.

### Lancer les scripts exécutables

Exécuter les commandes **depuis la racine du dépôt** (`TABDK_IA_embarquee/`) afin que les chemins relatifs vers `TP1/assets/...` soient valides :

```bash
# 1. Détection, centrage et évaluation YOLOE sur la balle de tennis
python TP1/scripts_python/detecter_balle_tennis.py

# 2. Détection de la route et des lignes jaunes en mini-ville uniquement
python TP1/scripts_python/detecter_route_et_lignes.py

# 3. Pipeline complet mini-ville : détection + calcul de la consigne de navigation
python TP1/scripts_python/detection_puis_consigne.py
```

### Contrôles interactifs du lecteur vidéo

Lorsque `SOURCE = "video"`, la fenêtre OpenCV propose les raccourcis suivants *(Rapport, Section II-A)* :

| Action | Touche / Souris | Effet |
| :--- | :--- | :--- |
| Lecture / Pause | `Espace` | Met en pause ou reprend la lecture temps réel |
| Saut temporel | `←` / `→` | Recule ou avance de 1 seconde |
| Sonde HSV | Déplacement souris | Affiche en temps réel `(H, S, V)` du pixel **brut** (hors annotations), y compris en pause |
| Quitter | `q` ou `Échap` | Ferme le lecteur et finalise le CSV de moyennes si l'évaluation est active |

---

## Utilisation avec la caméra Android en direct

Le dossier [`android_app_camera_live/`](android_app_camera_live/) contient l'APK `androidipcamera-0.17.0-arm64-v8a-debug.apk` permettant de transformer un smartphone Android en caméra IP locale :

1. Installer l'APK sur le téléphone et connecter le téléphone et le PC au **même réseau Wi-Fi**.
2. Lancer le serveur dans l'application (protocole HTTP ou HTTPS, port, identifiant/mot de passe si activés) pour exposer le flux `/video/mjpeg`.
3. Dans l'un des trois scripts exécutables, passer `SOURCE = "camera"` et renseigner `CAMERA_IP`, `CAMERA_PORT`, `CAMERA_USER`, `CAMERA_PASSWORD` et `CAMERA_HTTPS`.
4. Lancer le script : la fenêtre `Live camera` affiche le traitement en direct (`q` ou `Échap` pour quitter).

---

## Paramètres configurables par fichier exécutable

Tous les paramètres sont regroupés en haut de chaque fichier exécutable pour être ajustés directement sans modifier le reste du code.

### 1. `TP1/scripts_python/detecter_balle_tennis.py` *(Rapport, Section IV et Tableau I)*

| Paramètre | Valeur par défaut | Rôle |
| :--- | :--- | :--- |
| `SOURCE` | `"video"` | Source d'entrée : `"video"` (fichier local) ou `"camera"` (flux caméra IP) |
| `NB_ZONES` | `1` | Nombre maximal de contours externes conservés (triés par aire décroissante) |
| `LOWER_BALLE_TENNIS` | `[18, 165, 75]` | Borne HSV basse $(H, S, V)$ du filtre couleur de la balle |
| `UPPER_BALLE_TENNIS` | `[60, 255, 255]` | Borne HSV haute $(H, S, V)$ du filtre couleur de la balle |
| `BLUR_BALLE_TENNIS` | `(15, 15)` | Taille du noyau de flou `cv.blur` appliqué avant la conversion HSV |
| `FILTRE_BRUIT_BALLE_TENNIS` | `(7, 7)` | Taille du noyau d'ouverture morphologique (`MORPH_OPEN`) anti-bruit |
| `COULEUR_CONTOUR` / `EPAISSEUR_CONTOUR` | `(255, 255, 0)` / `1` | Couleur BGR et épaisseur du contour tracé sur la balle |
| `ACTIVER_EVALUATION` | `True` | Active la comparaison pixel à pixel avec YOLOE et l'export CSV dans `logs/` |
| `MOTS_CLES_BALLE_TENNIS` | `("tennis ball", ...)` | Mots-clés transmis au modèle YOLOE pour générer le masque de référence |
| `ANNOTER_POURCENTAGES` | `True` | Affiche le bandeau `Sens` / `Spec` en haut à gauche de la fenêtre |
| `VIDEO_PATH` | `"TP1/assets/video-balle-tennis.mp4"` | Chemin de la vidéo locale |
| `FRAME_SIZE` / `FRAME_RATE` | `(405, 720)` / `24` | Résolution de traitement `(largeur, hauteur)` et cadence maximale (ips) |
| `TIME_INTERVAL` | `[0, 30]` | Intervalle de lecture `[début, fin]` en secondes |
| `CAMERA_IP`, `CAMERA_PORT`, `CAMERA_USER`, `CAMERA_PASSWORD`, `CAMERA_HTTPS` | `"192.168.0.101"`, `6767`, ... | Paramètres de connexion au flux MJPEG de la caméra Android |

### 2. `TP1/scripts_python/detecter_route_et_lignes.py` *(Rapport, Section V et Tableau II)*

| Paramètre | Valeur par défaut | Rôle |
| :--- | :--- | :--- |
| `SOURCE` | `"video"` | Source d'entrée : `"video"` ou `"camera"` |
| `NB_ZONES_LIGNES` | `3` | Nombre max de zones jaunes conservées (couvre les carrefours à 3 bords) |
| `LOWER_LIGNES` / `UPPER_LIGNES` | `[15, 90, 150]` / `[26, 220, 255]` | Bornes HSV basse et haute des bordures jaunes |
| `BLUR_LIGNES` / `FILTRE_BRUIT_LIGNES` | `(15, 15)` / `(7, 7)` | Noyaux de flou et d'ouverture morphologique pour les lignes jaunes |
| `NB_ZONES_ROUTE` | `1` | Nombre max de surfaces de route conservées (la plus grande surface grise) |
| `LOWER_ROUTE` / `UPPER_ROUTE` | `[0, 0, 50]` / `[180, 90, 180]` | Bornes HSV basse et haute de la surface de la route |
| `BLUR_ROUTE` / `FILTRE_BRUIT_ROUTE` | `(5, 5)` / `(5, 5)` | Noyaux réduits pour ne pas effacer les pointes des marquages au sol |
| `AIRE_MIN_TROUS_ROUTE` | `200` | Aire minimale (en $\text{px}^2$) d'un trou interne découpé dans la route (`RETR_CCOMP`) |
| `COULEUR_CONTOURS_*` / `EPAISSEUR_CONTOURS_*` | Magenta `1` / Orange `2` | Style des contours de la route et des lignes jaunes |
| `COULEUR_MASQUE_GLOBAL` / `ALPHA_MASQUE_GLOBAL` | `(0, 0, 0)` / `1` | Masquage en noir de tout ce qui n'est ni route ni ligne jaune |
| `COULEUR_MASQUE_ROUTE` / `ALPHA_MASQUE_ROUTE` | `(255, 0, 255)` / `0.05` | Légère teinte appliquée sur la surface de route détectée |
| `ACTIVER_EVALUATION` / `ANNOTER_POURCENTAGES` | `False` / `True` | Active ou non l'évaluation YOLOE (désactivée par défaut sur la maquette) |
| `VIDEO_PATH`, `FRAME_SIZE`, `FRAME_RATE`, `TIME_INTERVAL` | `video_miniville.mp4`, `(1280, 720)`, `25`, `[0, 39]` | Paramètres de lecture de la vidéo mini-ville |
| `CAMERA_*` | `"192.168.0.101"`, `6767`, ... | Paramètres de connexion caméra IP |

### 3. `TP1/scripts_python/detection_puis_consigne.py` *(Rapport, Section VI et Tableau III)*

> Ce script importe la détection route + lignes depuis `detecter_route_et_lignes.py` (ses filtres HSV se règlent donc dans ce dernier fichier).

| Paramètre | Valeur par défaut | Rôle |
| :--- | :--- | :--- |
| `SOURCE` | `"video"` | Source d'entrée : `"video"` ou `"camera"` |
| `AFFICHER_ANNOTATIONS_DETAIL` | `True` | `True` : affiche visées, tangentes, porte de sortie, arcs et alertes ; `False` : affiche uniquement la flèche verte finale et l'angle |
| `PCTG_HAUTEUR_PROCHE_MIN` | `0.35` | Plafond du point proche (en fraction de la hauteur $h$ depuis le haut) *(Section VI-C-2)* |
| `PCTG_MARGE_HAUT_LOIN` | `0.30` | Écart vertical minimal entre le point lointain et le point proche (fraction de la hauteur restante) *(Section VI-C-3)* |
| `ANGLE_MAX_RECENTRAGE` | `20.0` | Amplitude maximale (en degrés) de la correction proportionnelle de recentrage *(Section VI-C-4, Éq. 2)* |
| `PCTG_HAUTEUR_DETECTION_REPULSION` | `0.65` | Portée devant le robot (fraction de $h$) testée par la couche de sécurité *(Section VI-C-5)* |
| `COEF_MARGE_REPULSION` | `0.14` | Marge latérale de sécurité en bas de l'image (fraction de la largeur $w$, réduite en hauteur pour la perspective) *(Section VI-C-5)* |
| `PCTG_LARGEUR_ROUTE_MAX_HAUT` | `0.62` | Largeur maximale d'une voie en haut de l'image (fraction de $w$, interpolée jusqu'à `1.0` en bas) *(Section VI-C-2)* |
| `PCTG_LARGEUR_MAX_VISEE_LOIN` | `0.78` | Longueur maximale autorisée d'une porte de sortie bleue (fraction de $w$) pour filtrer les carrefours trop ouverts *(Section VI-C-3)* |
| `VIDEO_PATH`, `FRAME_SIZE`, `FRAME_RATE`, `TIME_INTERVAL` | `video_miniville.mp4`, `(1280, 720)`, `25`, `[0, 39]` | Paramètres de lecture de la vidéo mini-ville |
| `CAMERA_*` | `"192.168.0.101"`, `6767`, ... | Paramètres de connexion caméra IP |
