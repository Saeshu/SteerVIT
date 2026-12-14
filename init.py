
import torch
from steervit import SteerViT


# Device selection
device = "cuda" if torch.cuda.is_available() else "cpu"

print("CUDA available:", torch.cuda.is_available())

# if torch.cuda.is_available():
#     print("Number of visible GPUs:", torch.cuda.device_count())
#     print("Selected GPU:", torch.cuda.get_device_name(0))


# Load SteerViT
model = SteerViT.from_pretrained(
    "steervit_dinov2_base.pth",
    device=device
)

# Load image transforms
transform = model.get_transforms()

print("SteerViT initialized successfully.")
