
import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from tqdm.auto import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

OUTPUT_DIR = (
    "/storage/users/saeshwaran/"
    "grefcoco_steervit_baseline/evaluation_filtered"
)

CHECKPOINT_PATH = (
    "/storage/users/saeshwaran/checkpoint/"
    "grefcoco_steervit/best.pth"
)

CHECKPOINT_INTERVAL = 5000
VIS_INTERVAL = 500

K_VALUES = (10, 20, 30)
HEATMAP_SIZE = (336, 336)

test_datasets = {
    "testA": testA_dataset,
    "testB": testB_dataset,
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

for split in test_datasets:
    os.makedirs(
        os.path.join(OUTPUT_DIR, split, "visualisations"),
        exist_ok=True
    )


# ============================================================
# 2. LOAD FINE-TUNED MODEL
# ============================================================

# model = SteerViT.from_pretrained(
#     "steervit_dinov2_base.pth",
#     device=device
# )

# checkpoint = torch.load(
#     CHECKPOINT_PATH,
#     map_location=device,
#     weights_only=False
# )

# model.load_state_dict(
#     checkpoint["model_state_dict"]
# )

model.eval()

transform = model.get_transforms()

# print("Fine-tuned SteerViT loaded successfully.")
# print("Training step:", checkpoint["current_step"])
# print("Best validation PMass:", checkpoint["best_val_pmass"])


# ============================================================
# 3. ATOMIC CSV CHECKPOINTING
# ============================================================

def atomic_save_csv(df, path):

    temp_path = path + ".tmp"

    df.to_csv(
        temp_path,
        index=False
    )

    os.replace(temp_path, path)


def save_evaluation_checkpoint(
    results,
    last_sample_idx,
    total_samples,
    checkpoint_path,
    progress_path,
    complete=False
):

    results_df = pd.DataFrame(results)

    atomic_save_csv(
        results_df,
        checkpoint_path
    )

    progress = {
        "completed_samples": len(results),
        "last_sample_idx": last_sample_idx,
        "total_samples": total_samples,
        "complete": complete
    }

    temp_path = progress_path + ".tmp"

    with open(temp_path, "w") as f:
        json.dump(progress, f, indent=4)

    os.replace(
        temp_path,
        progress_path
    )

    print(
        f"Checkpoint saved: "
        f"{len(results)}/{total_samples} samples"
    )


# ============================================================
# 4. HEATMAP PROCESSING
# ============================================================

def to_numpy_map(heatmap):

    if isinstance(heatmap, torch.Tensor):

        heatmap = (
            heatmap.detach()
            .float()
            .cpu()
            .numpy()
        )

    heatmap = np.asarray(heatmap).squeeze()

    if heatmap.ndim != 2:

        raise ValueError(
            f"Expected 2D heatmap, "
            f"received shape {heatmap.shape}"
        )

    return heatmap


def resize_heatmap(
    heatmap_np,
    size=(336, 336)
):

    heatmap = torch.as_tensor(
        heatmap_np,
        dtype=torch.float32
    )

    heatmap = F.interpolate(
        heatmap[None, None],
        size=size,
        mode="bilinear",
        align_corners=False
    )

    return heatmap[0, 0].numpy()


# ============================================================
# 5. METRIC CALCULATION
# ============================================================

def calculate_metrics(
    heatmap,
    mask,
    k_values=(10, 20, 30)
):

    heatmap = np.maximum(
        np.asarray(heatmap, dtype=np.float32),
        0
    )

    mask = np.asarray(mask).astype(bool)

    total_activation = heatmap.sum()

    if total_activation == 0:

        mass_percentage = np.nan

    else:

        mass_percentage = (
            heatmap[mask].sum() /
            total_activation
        ) * 100

    metrics = {
        "mass_percentage": mass_percentage
    }

    flat_heatmap = heatmap.flatten()

    num_pixels = flat_heatmap.size

    for k in k_values:

        num_top_pixels = max(
            1,
            int(np.ceil(num_pixels * k / 100))
        )

        top_indices = np.argpartition(
            flat_heatmap,
            -num_top_pixels
        )[-num_top_pixels:]

        prediction = np.zeros(
            num_pixels,
            dtype=bool
        )

        prediction[top_indices] = True

        prediction = prediction.reshape(
            heatmap.shape
        )

        intersection = np.logical_and(
            prediction,
            mask
        ).sum()

        union = np.logical_or(
            prediction,
            mask
        ).sum()

        metrics[f"top_{k}_iou"] = (
            intersection / union
            if union > 0
            else np.nan
        )

    return metrics


# ============================================================
# 6. VISUALISATION
# ============================================================

def denormalize_image(image_tensor):

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    image = image_tensor.cpu() * std + mean

    image = image.clamp(0, 1)

    return image.permute(1, 2, 0).numpy()


def save_visualisation(
    image_tensor,
    heatmap,
    mask,
    prompt,
    ref_id,
    sample_idx,
    save_dir
):

    image_vis = denormalize_image(
        image_tensor
    )

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.imshow(image_vis)

    ax.imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )

    if mask.any():

        ax.contour(
            mask.astype(float),
            levels=[0.5],
            colors="white",
            linewidths=1.2
        )

    ax.set_title(prompt)
    ax.axis("off")

    save_path = os.path.join(
        save_dir,
        f"ref_{ref_id}_sample_{sample_idx}.png"
    )

    fig.savefig(
        save_path,
        bbox_inches="tight",
        dpi=120
    )

    plt.close(fig)


# ============================================================
# 7. MAIN BENCHMARK FUNCTION
# ============================================================

def benchmark_split(
    model,
    dataset,
    split_name,
    device,
    output_dir,
    checkpoint_interval=5000,
    vis_interval=500,
    k_values=(10, 20, 30)
):

    split_dir = os.path.join(
        output_dir,
        split_name
    )

    vis_dir = os.path.join(
        split_dir,
        "visualisations"
    )

    os.makedirs(
        vis_dir,
        exist_ok=True
    )

    checkpoint_path = os.path.join(
        split_dir,
        "checkpoint.csv"
    )

    final_path = os.path.join(
        split_dir,
        "metrics.csv"
    )

    progress_path = os.path.join(
        split_dir,
        "progress.json"
    )

    total_samples = len(dataset)

    # ------------------------------------------
    # Load previous results
    # ------------------------------------------

    if os.path.exists(checkpoint_path):

        previous_df = pd.read_csv(
            checkpoint_path
        )

        results = previous_df.to_dict(
            "records"
        )

        completed_indices = set(
            previous_df["sample_idx"].astype(int)
        )

        print(f"\nResuming {split_name}")

        print(
            f"Already completed: "
            f"{len(completed_indices)}"
        )

    else:

        results = []
        completed_indices = set()

        print(f"\nStarting {split_name}")

    model.eval()

    # ------------------------------------------
    # Evaluation loop
    # ------------------------------------------

    for idx in tqdm(
        range(total_samples),
        desc=f"Evaluating {split_name}"
    ):

        if idx in completed_indices:
            continue

        sample = dataset[idx]

        # Image is already transformed to 336x336
        image_tensor = sample["image"].unsqueeze(0).to(
            device,
            non_blocking=True
        )

        prompt = sample["prompt"]

        ref_id = sample["ref_id"]
        image_id = sample["image_id"]

        # Ground-truth mask is already transformed
        mask = (
            sample["target_pixel_wise"]
            .cpu()
            .numpy()
        )

        mask = mask.squeeze().astype(bool)

        # --------------------------------------
        # SteerViT inference
        # --------------------------------------

        with torch.inference_mode():

            heatmap = model.get_heatmaps(
                image_tensor,
                texts=[prompt]
            )

        heatmap_np = to_numpy_map(
            heatmap
        )

        heatmap_336 = resize_heatmap(
            heatmap_np,
            size=HEATMAP_SIZE
        )

        if heatmap_336.shape != mask.shape:

            raise ValueError(
                f"Shape mismatch: "
                f"heatmap {heatmap_336.shape}, "
                f"mask {mask.shape}"
            )

        # --------------------------------------
        # Calculate metrics
        # --------------------------------------

        metrics = calculate_metrics(
            heatmap_336,
            mask,
            k_values=k_values
        )

        results.append({

            "sample_idx": idx,
            "ref_id": ref_id,
            "image_id": image_id,
            "prompt": prompt,

            **metrics

        })

        # --------------------------------------
        # Visualisations
        # --------------------------------------

        completed_count = len(results)

        if completed_count % vis_interval == 0:

            save_visualisation(
                image_tensor=image_tensor[0],
                heatmap=heatmap_336,
                mask=mask,
                prompt=prompt,
                ref_id=ref_id,
                sample_idx=idx,
                save_dir=vis_dir
            )

        # --------------------------------------
        # Release intermediate objects
        # --------------------------------------

        del image_tensor
        del heatmap
        del heatmap_np
        del heatmap_336

        # --------------------------------------
        # Periodic checkpoint
        # --------------------------------------

        if completed_count % checkpoint_interval == 0:

            save_evaluation_checkpoint(
                results=results,
                last_sample_idx=idx,
                total_samples=total_samples,
                checkpoint_path=checkpoint_path,
                progress_path=progress_path
            )

    # ========================================================
    # 8. FINAL SAVE
    # ========================================================

    results_df = pd.DataFrame(results)

    save_evaluation_checkpoint(
        results=results,
        last_sample_idx=total_samples - 1,
        total_samples=total_samples,
        checkpoint_path=checkpoint_path,
        progress_path=progress_path,
        complete=True
    )

    atomic_save_csv(
        results_df,
        final_path
    )

    # ========================================================
    # 9. SPLIT SUMMARY
    # ========================================================

    metric_columns = [
        "mass_percentage",
        "top_10_iou",
        "top_20_iou",
        "top_30_iou"
    ]

    summary = results_df[
        metric_columns
    ].mean()

    print(f"\n{'='*50}")
    print(f"{split_name} RESULTS")
    print(f"{'='*50}")

    print(summary)

    print(f"\nResults saved to: {final_path}")
    print(f"Visualisations saved to: {vis_dir}")

    return results_df, summary


# ============================================================
# 10. RUN testA AND testB
# ============================================================

test_results = {}
test_summaries = {}

for split_name, dataset in test_datasets.items():

    results_df, summary = benchmark_split(
        model=model,
        dataset=dataset,
        split_name=split_name,
        device=device,
        output_dir=OUTPUT_DIR,
        checkpoint_interval=CHECKPOINT_INTERVAL,
        vis_interval=VIS_INTERVAL,
        k_values=K_VALUES
    )

    test_results[split_name] = results_df

    test_summaries[split_name] = summary


# ============================================================
# 11. COMBINED TEST SUMMARY
# ============================================================

summary_df = pd.DataFrame(
    test_summaries
).T

summary_df.index.name = "split"

summary_path = os.path.join(
    OUTPUT_DIR,
    "test_summary.csv"
)

summary_df.to_csv(
    summary_path
)

print("\nFinal test comparison:")
print(summary_df)

print("\nBenchmark completed!")
print("Summary saved to:", summary_path)
