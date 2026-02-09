from ultralytics import YOLO

# Load your model
model = YOLO("yolo11m.pt")

for i, name in model.names.items():
    print(i, name)