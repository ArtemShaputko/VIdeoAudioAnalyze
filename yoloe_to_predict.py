from ultralytics import YOLO


model = YOLO("yoloe-11s.yaml").load("yoloe-11s-seg.pt")
model.eval()
model.ckpt = {}
model.save("yoloe-11s.pt")
model = YOLO("yoloe-11s.pt", task="detect")
names = ["person", "bus"]
model.set_classes(names, model.get_text_pe(names))
results = model()