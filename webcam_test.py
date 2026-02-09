from ultralytics import YOLO
import cv2
import torch
import numpy as np
import time

# Параметры
class_id = 0  # ID класса для детекции (например, 0 для 'person' в COCO или вашей модели)
obj_detected_prob = 0.5  # Порог уверенности

# Загрузка предобученной модели YOLO11
model = YOLO("yolo11m_rus.pt")
model.to("cuda") if torch.cuda.is_available() else model.to("cpu")

# Проверка классов модели (для отладки)
print("Классы модели:", model.names)
print("cuda:", torch.cuda.is_available())

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print(f"Камера не найдена: /dev/video{0}")
    exit()

# Установка разрешения для повышения FPS
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Переменные для подсчета FPS
prev_time = time.time()
fps = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Ошибка: Не удалось получить кадр")
        break

    # Предсказание на кадре
    results = model.predict(frame, verbose=False, device="cuda" if torch.cuda.is_available() else "cpu")

    # Фильтрация объектов по классу и уверенности
    r = results[0]  # Первый результат
    detected_class_ids = torch.nonzero((r.boxes.cls == class_id) & (r.boxes.conf > obj_detected_prob)).squeeze()

    # Визуализация
    if detected_class_ids.numel():
        # Получаем аннотированный кадр и делаем копию, чтобы снять флаг readonly
        annotated_frame = r.plot()
        annotated_frame = np.copy(annotated_frame)  # Копия для записи
    else:
        annotated_frame = frame  # Используем исходный кадр (уже в BGR)

    # Подсчет FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time)
    prev_time = curr_time

    # Отображение FPS
    cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Показ кадра
    cv2.imshow("YOLO11", annotated_frame)

    # Выход по нажатию 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Освобождение ресурсов
cap.release()
cv2.destroyAllWindows()