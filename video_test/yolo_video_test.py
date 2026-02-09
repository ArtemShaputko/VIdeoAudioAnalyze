from ultralytics import YOLO
import cv2
import torch
import numpy as np
import time
import os

# Параметры
obj_detected_prob = 0.01
dataset_dir = "video_test/datasets"
video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".MP4"]

# Загрузка модели
model = YOLO("yolo11m_rus.pt")
model.to("cuda") if torch.cuda.is_available() else model.to("cpu")
model.verbose = False

print("Классы модели:", model.names)

# Проверка папки
if not os.path.exists(dataset_dir):
    print(f"Ошибка: Папка {dataset_dir} не существует")
    exit()
print(f"Содержимое папки {dataset_dir}:", os.listdir(dataset_dir))

# Получение видеофайлов
video_files = [os.path.join(dataset_dir, f) for f in os.listdir(dataset_dir) if os.path.splitext(f)[1].lower() in [ext.lower() for ext in video_extensions]]
if not video_files:
    print(f"Ошибка: В папке {dataset_dir} нет видеофайлов с расширениями {video_extensions}")
    exit()

# Обработка видео
for video in video_files:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print(f"Ошибка: Не удалось открыть {video}")
        continue

    frame_count = total_fps = total_conf = conf_count = 0
    class_counts = {}
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Предсказание
        results = model.predict(frame, conf=obj_detected_prob, device="cuda" if torch.cuda.is_available() else "cpu", verbose=False)
        r = results[0]
        detected = torch.nonzero(r.boxes.conf > obj_detected_prob).squeeze()

        # Визуализация
        annotated_frame = np.copy(r.plot()) if detected.numel() else frame

        # Статистика
        curr_time = time.time()
        fps = 1 / (curr_time - start_time)
        total_fps += fps
        start_time = curr_time
        frame_count += 1

        if detected.numel():
            # Обработка conf_scores как массива
            conf_scores = r.boxes.conf[detected].cpu().numpy()
            conf_scores = np.atleast_1d(conf_scores)  # Преобразуем в 1D массив
            total_conf += conf_scores.sum()
            conf_count += len(conf_scores)
            class_ids = r.boxes.cls[detected].cpu().numpy().astype(int)
            class_ids = np.atleast_1d(class_ids)  # Преобразуем в 1D массив
            for cls_id in class_ids:
                cls_name = model.names[cls_id]
                class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

        cv2.imshow("YOLO11", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Вывод статистики
    print(f"\nВидео: {video}")
    print(f"Средний FPS: {total_fps / frame_count:.2f}" if frame_count else "Нет кадров")
    print(f"Средняя уверенность: {total_conf / conf_count:.2f}" if conf_count else "Средняя уверенность: нет детекций")
    print("Объекты по классам:")
    for cls_name, count in class_counts.items():
        print(f"  {cls_name}: {count}")
    print(f"Количество классов: {len(class_counts)}")

    cap.release()

cv2.destroyAllWindows()