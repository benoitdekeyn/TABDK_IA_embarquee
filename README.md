# TP1 IA Embarquée : filtrage HSV et consigne de navigation robot

Auteurs : Benoît de Keyn, Thibault Agueh (ESIEE Paris)  
Cours : Intelligence Artificielle Embarquée

Ce dépôt contient le code Python, les vidéos de test, les fichiers de logs CSV et le rapport du TP1 :
- Détection par filtrage couleur HSV et débruitage morphologique (balle de tennis, puis route et lignes jaunes sur une maquette de mini-ville).
- Évaluation pixel à pixel (sensibilité, spécificité, export CSV) en comparant notre filtre au modèle local YOLOE.
- Calcul géométrique sans mémoire entre images d'une consigne de direction (angle entre -85° et +85°) pour un TurtleBot 3.

## Documents

- Rapport (format IEEE, 5 pages) : [`TP1/rapport/rapport_TP1_IA_embarquee.pdf`](TP1/rapport/rapport_TP1_IA_embarquee.pdf) (source LaTeX : [`TP1/rapport/rapport_TP1_IA_embarquee.tex`](TP1/rapport/rapport_TP1_IA_embarquee.tex))
- Consignes du TP : [`TP1/Consignes.pdf`](TP1/Consignes.pdf)
- Notebook de départ : [`TP1/TP1_intro_couleurs_motion.ipynb`](TP1/TP1_intro_couleurs_motion.ipynb)

## Scripts Python à lancer

Trois fichiers peuvent être exécutés directement depuis la racine du dépôt (`TABDK_IA_embarquee/`) :

| Fichier | Ce qu'il lance | Commande |
| :--- | :--- | :--- |
| [`detecter_balle_tennis.py`](TP1/scripts_python/detecter_balle_tennis.py) | Détection HSV, centrage et évaluation YOLOE sur la balle de tennis | `python TP1/scripts_python/detecter_balle_tennis.py` |
| [`detecter_route_et_lignes.py`](TP1/scripts_python/detecter_route_et_lignes.py) | Détection HSV de la route et des lignes jaunes en mini-ville | `python TP1/scripts_python/detecter_route_et_lignes.py` |
| [`detection_puis_consigne.py`](TP1/scripts_python/detection_puis_consigne.py) | Détection mini-ville + calcul et affichage de la consigne de direction | `python TP1/scripts_python/detection_puis_consigne.py` |

Les autres fichiers de `TP1/scripts_python/` sont des modules importés par ces trois scripts.

## Arborescence du dépôt

```text
TABDK_IA_embarquee/
├── README.md
├── android_app_camera_live/
│   └── androidipcamera-0.17.0-arm64-v8a-debug.apk   # Appli Android de flux caméra IP (MJPEG)
└── TP1/
    ├── Consignes.pdf
    ├── TP1_intro_couleurs_motion.ipynb
    ├── assets/                            # Vidéos et images de test
    │   ├── video-balle-tennis.mp4         # Vidéo balle de tennis (30 s, 24 ips)
    │   ├── video_miniville.mp4            # Vidéo mini-ville (39 s, 25 ips)
    │   └── 1.jpg, 2.jpg, 3.jpg, 1_refrence.jpg
    ├── rapport/
    │   ├── rapport_TP1_IA_embarquee.pdf
    │   ├── rapport_TP1_IA_embarquee.tex
    │   └── figures/                       # Captures utilisées dans le rapport
    └── scripts_python/
        ├── detecter_balle_tennis.py       # [Exécutable] Détection, centrage et évaluation balle
        ├── detecter_route_et_lignes.py    # [Exécutable / module] Détection route + lignes jaunes
        ├── detection_puis_consigne.py     # [Exécutable] Pipeline complet + consigne
        ├── fonctions_detection_zones.py   # [Module] Flou, filtre HSV, morphologie, contours/trous
        ├── fonctions_geometriques.py      # [Module] Calcul géométrique de la consigne
        ├── fonctions_annotation_frame.py  # [Module] Tracé des contours, visées, flèches et alertes
        ├── fonctions_evaluation_detection.py # [Module] Masque YOLOE, VP/FP/VN/FN et logs CSV
        ├── player_video.py                # [Module] Lecteur vidéo interactif + sonde HSV curseur
        ├── player_live_camera.py          # [Module] Lecture du flux MJPEG caméra IP
        └── logs/                          # Logs CSV produits lors des évaluations YOLOE
```

### Contenu de `TP1/scripts_python/`

| Fichier | Type | Rôle (et section du rapport) | Fonctions exposées |
| :--- | :---: | :--- | :--- |
| `detecter_balle_tennis.py` | Exécutable | Détection HSV, vecteur de centrage et évaluation YOLOE sur la balle (Sections III et IV) | `traiter_une_frame`, `lancer_sur_video`, `lancer_sur_camera`, `main` |
| `detecter_route_et_lignes.py` | Exécutable / Module | Double filtrage HSV (route + lignes jaunes) et exclusion des marquages blancs (Section V) | `detecter_route_lignes`, `lancer_sur_video`, `lancer_sur_camera`, `main` |
| `detection_puis_consigne.py` | Exécutable | Pipeline complet mini-ville : détection puis calcul et affichage de la consigne (Sections V et VI) | `traiter_une_frame`, `lancer_sur_video`, `lancer_sur_camera`, `main` |
| `fonctions_detection_zones.py` | Module | Chaîne `blur -> HSV -> inRange -> MORPH_OPEN -> findContours` et gestion des trous `RETR_CCOMP` (Sections II-B et V-A) | `detecter_zones`, `contour_vers_centre` |
| `fonctions_geometriques.py` | Module | Calcul sans mémoire de la consigne : bords/tangentes, point proche, point lointain / porte de sortie, fusion et sécurité (Section VI-C) | `calculer_vecteur_direction` |
| `fonctions_annotation_frame.py` | Module | Superpositions visuelles OpenCV : contours, vecteurs, zones FP/FN, visées, flèche verte et cartouche (Sections III-B, IV-A, VI-C) | `tracer_contours`, `tracer_vecteurs_centres`, `surligner_masque`, `dessiner_zones_fausses`, `dessiner_pourcentages`, `annoter_vecteur_direction` |
| `fonctions_evaluation_detection.py` | Module | Inférence YOLOE (avec cache OpenVINO FP16), calcul VP/FP/VN/FN, sensibilité/spécificité et export CSV (Section III) | `masque_reference`, `comparer_masques`, `calculer_sensibilite_specificite`, `evaluer_detection_masque`, `enregistrer_log_evaluation`, `finaliser_log_evaluation` |
| `player_video.py` | Module | Lecteur vidéo temps réel (play/pause, saut ±1 s) avec sonde HSV au curseur sur l'image brute (Section II-A) | `charger_video`, `video_player_step`, `get_frame`, `get_video_timestamp`, `update_window`, `fermer_video` |
| `player_live_camera.py` | Module | Décodage temps réel d'un flux MJPEG HTTP/HTTPS depuis une caméra IP (Section II-A) | `charger_camera`, `get_frame`, `update_window`, `fermer_camera` |

## Installation et contrôles

Dépendances de base :

```bash
pip install opencv-python numpy requests
```

Pour activer l'évaluation quantitative YOLOE (`ACTIVER_EVALUATION = True`) :

```bash
pip install ultralytics openvino
```

Les poids `yoloe-11l-seg.pt` et `mobileclip_blt.ts` sont téléchargés automatiquement au premier lancement s'ils ne sont pas déjà à la racine du dépôt.

### Commandes du lecteur vidéo

Quand `SOURCE = "video"`, la fenêtre OpenCV accepte les contrôles suivants (Rapport, Section II-A) :

| Action | Touche / Souris | Effet |
| :--- | :--- | :--- |
| Lecture / Pause | `Espace` | Met en pause ou reprend la lecture temps réel |
| Avancer / Reculer | `←` / `→` | Recule ou avance de 1 seconde |
| Sonde HSV | Souris | Affiche `(H, S, V)` du pixel brut sous le curseur (hors annotations), même en pause |
| Quitter | `q` ou `Échap` | Ferme la fenêtre et écrit la ligne de moyennes dans le CSV si l'évaluation est active |

## Caméra Android en direct

Le dossier [`android_app_camera_live/`](android_app_camera_live/) contient l'APK `androidipcamera-0.17.0-arm64-v8a-debug.apk` pour utiliser un smartphone Android comme caméra IP :

1. Installer l'APK sur le téléphone et connecter le téléphone et le PC au même réseau Wi-Fi.
2. Démarrer le serveur dans l'application (HTTP ou HTTPS, port, identifiant/mot de passe) pour exposer `/video/mjpeg`.
3. Dans l'un des trois scripts exécutables, mettre `SOURCE = "camera"` et renseigner `CAMERA_IP`, `CAMERA_PORT`, `CAMERA_USER`, `CAMERA_PASSWORD` et `CAMERA_HTTPS`.
4. Lancer le script (`q` ou `Échap` pour quitter).

## Paramètres configurables par script exécutable

Les paramètres sont placés en haut de chaque fichier exécutable.

### 1. `TP1/scripts_python/detecter_balle_tennis.py` (Rapport, Section IV et Tableau I)

| Paramètre | Valeur par défaut | Rôle |
| :--- | :--- | :--- |
| `SOURCE` | `"video"` | Source d'entrée : `"video"` (fichier local) ou `"camera"` (flux caméra IP) |
| `NB_ZONES` | `1` | Nombre max de contours externes conservés (triés par aire décroissante) |
| `LOWER_BALLE_TENNIS` | `[18, 165, 75]` | Borne HSV basse (H, S, V) du filtre de la balle |
| `UPPER_BALLE_TENNIS` | `[60, 255, 255]` | Borne HSV haute (H, S, V) du filtre de la balle |
| `BLUR_BALLE_TENNIS` | `(15, 15)` | Taille du noyau de flou `cv.blur` avant la conversion HSV |
| `FILTRE_BRUIT_BALLE_TENNIS` | `(7, 7)` | Taille du noyau d'ouverture morphologique (`MORPH_OPEN`) anti-bruit |
| `COULEUR_CONTOUR` / `EPAISSEUR_CONTOUR` | `(255, 255, 0)` / `1` | Couleur BGR et épaisseur du contour tracé sur la balle |
| `ACTIVER_EVALUATION` | `True` | Active la comparaison pixel à pixel avec YOLOE et l'export CSV dans `logs/` |
| `MOTS_CLES_BALLE_TENNIS` | `("tennis ball", ...)` | Mots-clés envoyés à YOLOE pour générer le masque de référence |
| `ANNOTER_POURCENTAGES` | `True` | Affiche le bandeau `Sens` / `Spec` en haut à gauche |
| `VIDEO_PATH` | `"TP1/assets/video-balle-tennis.mp4"` | Chemin de la vidéo locale |
| `FRAME_SIZE` / `FRAME_RATE` | `(405, 720)` / `24` | Résolution `(largeur, hauteur)` et cadence max (ips) |
| `TIME_INTERVAL` | `[0, 30]` | Intervalle de lecture `[début, fin]` en secondes |
| `CAMERA_IP`, `CAMERA_PORT`, `CAMERA_USER`, `CAMERA_PASSWORD`, `CAMERA_HTTPS` | `"192.168.0.101"`, `6767`, ... | Paramètres de connexion au flux MJPEG de la caméra Android |

### 2. `TP1/scripts_python/detecter_route_et_lignes.py` (Rapport, Section V et Tableau II)

| Paramètre | Valeur par défaut | Rôle |
| :--- | :--- | :--- |
| `SOURCE` | `"video"` | Source d'entrée : `"video"` ou `"camera"` |
| `NB_ZONES_LIGNES` | `3` | Nombre max de zones jaunes conservées (couvre les carrefours à 3 bords) |
| `LOWER_LIGNES` / `UPPER_LIGNES` | `[15, 90, 150]` / `[26, 220, 255]` | Bornes HSV basse et haute des bordures jaunes |
| `BLUR_LIGNES` / `FILTRE_BRUIT_LIGNES` | `(15, 15)` / `(7, 7)` | Noyaux de flou et d'ouverture morphologique pour les lignes jaunes |
| `NB_ZONES_ROUTE` | `1` | Nombre max de surfaces de route conservées (la plus grande zone grise) |
| `LOWER_ROUTE` / `UPPER_ROUTE` | `[0, 0, 50]` / `[180, 90, 180]` | Bornes HSV basse et haute de la surface de la route |
| `BLUR_ROUTE` / `FILTRE_BRUIT_ROUTE` | `(5, 5)` / `(5, 5)` | Noyaux réduits pour ne pas effacer les pointes des marquages au sol |
| `AIRE_MIN_TROUS_ROUTE` | `200` | Aire minimale (en px²) d'un trou interne découpé dans la route (`RETR_CCOMP`) |
| `COULEUR_CONTOURS_*` / `EPAISSEUR_CONTOURS_*` | Magenta `1` / Orange `2` | Style des contours de la route et des lignes jaunes |
| `COULEUR_MASQUE_GLOBAL` / `ALPHA_MASQUE_GLOBAL` | `(0, 0, 0)` / `1` | Masquage en noir de tout ce qui n'est ni route ni ligne jaune |
| `COULEUR_MASQUE_ROUTE` / `ALPHA_MASQUE_ROUTE` | `(255, 0, 255)` / `0.05` | Légère teinte appliquée sur la surface de route détectée |
| `ACTIVER_EVALUATION` / `ANNOTER_POURCENTAGES` | `False` / `True` | Active ou non l'évaluation YOLOE (désactivée par défaut sur la maquette) |
| `VIDEO_PATH`, `FRAME_SIZE`, `FRAME_RATE`, `TIME_INTERVAL` | `video_miniville.mp4`, `(1280, 720)`, `25`, `[0, 39]` | Paramètres de lecture de la vidéo mini-ville |
| `CAMERA_*` | `"192.168.0.101"`, `6767`, ... | Paramètres de connexion caméra IP |

### 3. `TP1/scripts_python/detection_puis_consigne.py` (Rapport, Section VI et Tableau III)

Ce script importe la détection route + lignes depuis `detecter_route_et_lignes.py` (les filtres HSV se modifient donc dans ce fichier).

| Paramètre | Valeur par défaut | Rôle |
| :--- | :--- | :--- |
| `SOURCE` | `"video"` | Source d'entrée : `"video"` ou `"camera"` |
| `AFFICHER_ANNOTATIONS_DETAIL` | `True` | `True` : affiche visées, tangentes, porte de sortie, arcs et alertes ; `False` : affiche seulement la flèche verte finale et l'angle |
| `PCTG_HAUTEUR_PROCHE_MIN` | `0.35` | Plafond du point proche (fraction de la hauteur `h` depuis le haut) (Section VI-C-2) |
| `PCTG_MARGE_HAUT_LOIN` | `0.30` | Écart vertical minimal entre le point lointain et le point proche (fraction de la hauteur restante) (Section VI-C-3) |
| `ANGLE_MAX_RECENTRAGE` | `20.0` | Amplitude max (en degrés) de la correction proportionnelle de recentrage (Section VI-C-4, Éq. 2) |
| `PCTG_HAUTEUR_DETECTION_REPULSION` | `0.65` | Portée devant le robot (fraction de `h`) testée par la couche de sécurité (Section VI-C-5) |
| `COEF_MARGE_REPULSION` | `0.14` | Marge latérale de sécurité en bas de l'image (fraction de la largeur `w`, réduite en montant pour la perspective) (Section VI-C-5) |
| `PCTG_LARGEUR_ROUTE_MAX_HAUT` | `0.62` | Largeur max d'une voie en haut de l'image (fraction de `w`, augmentée jusqu'à `1.0` en bas) (Section VI-C-2) |
| `PCTG_LARGEUR_MAX_VISEE_LOIN` | `0.78` | Longueur max autorisée d'une porte de sortie bleue (fraction de `w`) pour filtrer les carrefours trop ouverts (Section VI-C-3) |
| `VIDEO_PATH`, `FRAME_SIZE`, `FRAME_RATE`, `TIME_INTERVAL` | `video_miniville.mp4`, `(1280, 720)`, `25`, `[0, 39]` | Paramètres de lecture de la vidéo mini-ville |
| `CAMERA_*` | `"192.168.0.101"`, `6767`, ... | Paramètres de connexion caméra IP |
