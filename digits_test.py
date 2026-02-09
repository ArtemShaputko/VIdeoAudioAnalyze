from ultralytics import YOLO

model = YOLO('yolov8l-worldv2.pt')

model.to("cuda")


results = model.predict('digits2.png', device="cuda", verbose=True)

for result in results:
    result.show()