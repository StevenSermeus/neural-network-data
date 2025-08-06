import timm
import torch
import time

# List of model names to test
model_names = [
    "efficientnet_b3_pruned",
    "efficientnet_b2_pruned",
    "efficientnet_b1_pruned",
    "efficientnet_b0",
    "resnet18",
    "mobilenetv3_large_100",
    "mobilenetv3_small_100",
    "resnet50",
    "resnet34",
    "convnext_small",
]

device = "cpu" if torch.cuda.is_available() else "cpu"
batch_size = 8
num_runs = 100  # Increased to 100

results = {}

for model_name in model_names:
    print(f"Testing {model_name}...")
    model = timm.create_model(model_name, pretrained=False)
    model.eval()
    model.to(device)

    # Get input size from model default_cfg
    input_size = model.default_cfg.get("input_size", (3, 224, 224))
    dummy_input = torch.randn(batch_size, *input_size).to(device)

    # Warm-up
    with torch.no_grad():
        for _ in range(10):  # Increased to 10
            _ = model(dummy_input)

    # Timing
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.time()
            _ = model(dummy_input)
            torch.cuda.synchronize() if device == "cuda" else None
            end = time.time()
            times.append(end - start)

    avg_time = sum(times) / len(times)
    results[model_name] = avg_time
    print(f"{model_name}: {avg_time:.4f} seconds (batch_size={batch_size})")

print("\n=== Inference Speed Results ===")
for model_name, avg_time in results.items():
    print(f"{model_name}: {avg_time:.4f} seconds (batch_size={batch_size})")
