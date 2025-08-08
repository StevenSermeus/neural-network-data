import time
import gc
import statistics

import timm
import torch

# ----------------- Config -----------------
model_names = [
    "efficientnet_b3_pruned",
    "efficientnet_b2_pruned",
    "efficientnet_b1_pruned",
    "efficientnet_b1",
    "efficientnet_b0",
    "resnet18",
    "resnet50",
    "resnet101",
    "levit_256",
    "mobilenetv3_large_100",
    "mobilenetv3_small_100",
    "resnet50",
    "resnet34",
    "convnext_small",
    "vit_tiny_patch16_224",
    "vit_small_patch16_224"
]

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 8
num_rounds = 10            # run 10 times per model
iters_per_round = 100      # 100 timed iterations per round
warmup_images = 10         # warmup "images" (batch_size=1) before each round

rest_between_rounds_s = 5  # short rest to avoid overheating
rest_between_models_s = 10 # longer rest between models

torch.backends.cudnn.benchmark = True  # allow fastest algorithms for fixed shapes
# -----------------------------------------

def _sync():
    if device == "cuda":
        torch.cuda.synchronize()

results = {}  # model_name -> {"per_round": [...], "overall_avg": float}

for model_name in model_names:
    print(f"\n=== Testing {model_name} on {device} (batch_size={batch_size}) ===")
    try:
        model = timm.create_model(model_name, pretrained=False)
    except Exception as e:
        print(f"!! Skipping {model_name}: failed to create model ({e})")
        continue

    model.eval().to(device)

    # Determine input size
    input_size = getattr(model, "default_cfg", {}).get("input_size", (3, 224, 224))
    if len(input_size) != 3:
        input_size = (3, 224, 224)  # fallback

    # Create dummy batch (kept constant for all timed passes)
    dummy_batch = torch.randn(batch_size, *input_size, device=device)

    round_avgs = []

    for r in range(1, num_rounds + 1):
        # --- Warmup: run exactly `warmup_images` images with batch_size=1 ---
        with torch.inference_mode():
            for _ in range(warmup_images):
                dummy_warm = torch.randn(1, *input_size, device=device)
                _ = model(dummy_warm)
            _sync()

        # --- Timed section: `iters_per_round` iterations with the configured batch_size ---
        times = []
        with torch.inference_mode():
            for _ in range(iters_per_round):
                start = time.perf_counter()
                _ = model(dummy_batch)
                _sync()
                end = time.perf_counter()
                times.append(end - start)

        avg_time = sum(times) / len(times)
        round_avgs.append(avg_time)
        print(f"Round {r:02d}: {avg_time:.6f} s / iter (batch_size={batch_size})")

        # Rest to avoid overheating
        if r < num_rounds:
            time.sleep(rest_between_rounds_s)

        # Free any transient tensors
        del times
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    overall_avg = sum(round_avgs) / len(round_avgs)
    stdev = statistics.pstdev(round_avgs) if len(round_avgs) > 1 else 0.0
    results[model_name] = {"per_round": round_avgs, "overall_avg": overall_avg, "stdev": stdev}

    print(f"\n>>> {model_name} overall average: {overall_avg:.6f} s / iter "
          f"(±{stdev:.6f}, {num_rounds} rounds, {iters_per_round} iters/round)")

    # Longer rest before the next model
    time.sleep(rest_between_models_s)

print("\n====== Inference Speed Summary ======")
for model_name, stats in results.items():
    print(f"{model_name}: {stats['overall_avg']:.6f} s / iter "
          f"(±{stats['stdev']:.6f}, {num_rounds}x{iters_per_round}, batch_size={batch_size})")
