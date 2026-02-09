from ultralytics import YOLO
import torch

print(torch.__version__)
cuda_is_ok = torch.cuda.is_available()
print(f"CUDA Enabled: {cuda_is_ok}")

# Load an official or custom model
model = YOLO("yolo11m_rus.pt")  # Load an official Detect model

# Perform tracking with the model
results = model(source="test.mp4", show=True, verbose=False, device=0)