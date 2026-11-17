# 1. Ouvrir le fichier vidéo
cap = cv.VideoCapture('/content/drive/Shareddrives/IA embarquée TABDK 2026/video-balle-tennis_2Mo.mp4')

if not cap.isOpened():
    print("Erreur : Impossible d'ouvrir la vidéo.")

video_fps = 30.0
freq_capture = 1  # fps (fréquence souhaitée)
t_debut_capture = 0  # s
T_capture = 30  # s

t_fin_capture = t_debut_capture + T_capture


frame_step = max(1, int(round(video_fps / freq_capture)))

counter = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Fin de la vidéo ou échec de lecture.")
        break

    current_time_sec = counter / video_fps

    if current_time_sec > t_fin_capture:
        print("Fin de la capture : temps maximum atteint.")
        break

    if current_time_sec >= t_debut_capture:
        if (counter % frame_step) == 0:
            # Utilisation de la fonction de traitement
            processed_frame = traiter_frame(frame)
            cv2_imshow(processed_frame)

            if cv.waitKey(25) & 0xFF == ord('q'):
                break

    counter += 1

cap.release()
cv.destroyAllWindows()