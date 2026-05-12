"""
S7 In-Class Lab: Vision Foundation Models
=========================================

Hands-on exploration of three pillars of modern computer vision:
    1. PATCHIFICATION     — How images become tokens for a transformer.
    2. SELF-ATTENTION     — What the model actually "looks at" inside an image.
    3. FROZEN BACKBONES   — Using a pre-trained encoder (DINOv2) as a
                            universal feature extractor for image similarity.
    4. HYBRID MODELS      — Comparing a pure ViT to a Conformer-style hybrid
                            (MobileViT) on the same task. [Stretch]

Everything here runs on CPU. No GPU required. No API keys.

USAGE
-----
    # Run all phases in sequence:
    python vision_lab.py --phase all

    # Run a single phase:
    python vision_lab.py --phase 1
    python vision_lab.py --phase 2
    python vision_lab.py --phase 3
    python vision_lab.py --phase 4

First run will download model weights (~500 MB total) and a handful of
sample images. Cached afterwards.
"""

import argparse
import time
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Lazy-import transformers inside functions so phase 1 runs without it.

# Force CPU. Assignments must run on student laptops without GPU.
DEVICE = torch.device("cpu")
torch.set_num_threads(4)

# Paths
HERE = Path(__file__).parent
SAMPLE_DIR = HERE / "sample_images"
SAMPLE_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Sample images — diverse set used for similarity search in Phase 3.
# These are COCO val2017 URLs, which have been stable since 2017.
# ---------------------------------------------------------------------------
SAMPLE_IMAGES = {
    "cats_on_couch":   "http://images.cocodataset.org/val2017/000000039769.jpg",
    "pizza":           "http://images.cocodataset.org/val2017/000000005802.jpg",
    "skateboarder":    "http://images.cocodataset.org/val2017/000000007088.jpg",
    "dog_on_bed":      "http://images.cocodataset.org/val2017/000000061471.jpg",
    "city_traffic":    "http://images.cocodataset.org/val2017/000000037777.jpg",
    "kitchen":         "http://images.cocodataset.org/val2017/000000000139.jpg",
    "skiers":          "http://images.cocodataset.org/val2017/000000017379.jpg",
    "donuts":          "http://images.cocodataset.org/val2017/000000397133.jpg",
    "baseball":        "http://images.cocodataset.org/val2017/000000252219.jpg",
    "elephant":        "http://images.cocodataset.org/val2017/000000459153.jpg",
}

# Default image used for Phases 1 and 2.
DEMO_IMAGE_KEY = "cats_on_couch"


def download_samples():
    """Download sample images if not already cached."""
    print("Checking sample images...")
    for name, url in SAMPLE_IMAGES.items():
        path = SAMPLE_DIR / f"{name}.jpg"
        if not path.exists():
            print(f"  Downloading {name}...")
            try:
                urlretrieve(url, path)
            except Exception as e:
                print(f"    FAILED: {e}")
        else:
            print(f"  Cached: {name}")
    return SAMPLE_DIR


# ===========================================================================
# PHASE 1: PATCHIFICATION — From pixels to tokens
# ===========================================================================
#
# A Vision Transformer doesn't "see" an image. It sees a sequence of patches,
# each one a small square of the original image, flattened into a vector.
# This phase makes that concrete: we'll take a 224x224 image, chop it into
# 14x14 = 196 patches of size 16x16, and visualize them.
# ===========================================================================

def phase_1_patchify():
    print("\n" + "="*70)
    print("PHASE 1 — Patchification")
    print("="*70)

    download_samples()
    img_path = SAMPLE_DIR / f"{DEMO_IMAGE_KEY}.jpg"
    img = Image.open(img_path).convert("RGB").resize((224, 224))
    img_np = np.array(img)
    print(f"Loaded image: {img_path.name}")
    print(f"Shape: {img_np.shape}  (height, width, channels)")

    # ---- Manual patchification ---------------------------------------------
    # A ViT-B/16 uses 16x16 patches on 224x224 images = 14x14 = 196 patches.
    patch_size = 16
    h_patches = w_patches = img_np.shape[0] // patch_size  # 14
    patches = []
    for i in range(h_patches):
        for j in range(w_patches):
            patch = img_np[
                i * patch_size:(i + 1) * patch_size,
                j * patch_size:(j + 1) * patch_size,
                :,
            ]
            patches.append(patch)
    print(f"Created {len(patches)} patches of shape {patches[0].shape}")
    print(f"Each patch flattens to a vector of length "
          f"{patch_size * patch_size * 3} (16*16*3)")
    print(f"These 196 vectors become the input tokens of a ViT.\n")

    # ---- Visualize ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(img_np)
    axes[0].set_title("Original image (224x224)")
    axes[0].axis("off")

    # Reconstruct as a grid of patches with thin separators.
    grid = np.ones((224 + 14, 224 + 14, 3), dtype=np.uint8) * 255
    for i in range(h_patches):
        for j in range(w_patches):
            yo = i * (patch_size + 1)
            xo = j * (patch_size + 1)
            grid[yo:yo + patch_size, xo:xo + patch_size] = patches[i * w_patches + j]
    axes[1].imshow(grid)
    axes[1].set_title(f"As {h_patches}x{w_patches} = {len(patches)} patches "
                      f"(each = 1 token)")
    axes[1].axis("off")

    plt.tight_layout()
    out_path = HERE / "phase1_patches.png"
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    print(f"Saved visualization: {out_path}")
    plt.close()


# ===========================================================================
# PHASE 2: SELF-ATTENTION VISUALIZATION
# ===========================================================================
#
# Load a pre-trained ViT-B/16 and extract the self-attention weights from the
# final transformer block. The CLS token's attention to the 196 patch tokens
# tells us which parts of the image the model considers most important for
# its prediction. We overlay that attention map back on the original image.
# ===========================================================================

def phase_2_attention():
    print("\n" + "="*70)
    print("PHASE 2 — Self-attention visualization")
    print("="*70)

    from transformers import ViTImageProcessor, ViTModel

    download_samples()
    img_path = SAMPLE_DIR / f"{DEMO_IMAGE_KEY}.jpg"
    img = Image.open(img_path).convert("RGB")

    # Load model in eval mode. output_attentions=True is the key flag.
    print("Loading google/vit-base-patch16-224 ...")
    t0 = time.time()
    proc = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = ViTModel.from_pretrained(
        "google/vit-base-patch16-224",
        output_attentions=True,
    ).to(DEVICE).eval()
    print(f"  Loaded in {time.time() - t0:.1f}s "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")

    # Forward pass with attention outputs.
    inputs = proc(images=img, return_tensors="pt").to(DEVICE)
    t0 = time.time()
    with torch.no_grad():
        outputs = model(**inputs)
    print(f"Forward pass: {time.time() - t0:.2f}s on CPU")

    # outputs.attentions is a tuple of 12 tensors (one per transformer block).
    # Each has shape: [batch, num_heads, num_tokens, num_tokens]
    # num_tokens = 197 (= 1 CLS + 196 patches).
    attentions = outputs.attentions
    print(f"Got attention from {len(attentions)} transformer blocks")
    last_attn = attentions[-1]   # final block
    print(f"Last-block attention shape: {tuple(last_attn.shape)}")
    print("  [batch=1, heads=12, tokens=197, tokens=197]")

    # Average over heads. Then take CLS-token's attention to patch tokens.
    attn = last_attn[0].mean(dim=0)            # [197, 197]
    cls_attn = attn[0, 1:]                     # CLS attends to 196 patches
    grid_size = int(np.sqrt(cls_attn.shape[0]))    # 14
    attn_map = cls_attn.reshape(grid_size, grid_size).cpu().numpy()

    # Upsample to image resolution so we can overlay.
    attn_map_resized = F.interpolate(
        torch.tensor(attn_map)[None, None],
        size=img.size[::-1],   # (H, W)
        mode="bicubic",
        align_corners=False,
    )[0, 0].cpu().numpy()
    attn_map_resized = (attn_map_resized - attn_map_resized.min()) / (
        attn_map_resized.max() - attn_map_resized.min() + 1e-8
    )

    # Visualize.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(attn_map, cmap="inferno")
    axes[1].set_title(f"CLS-token attention\n({grid_size}x{grid_size} grid)")
    axes[1].axis("off")

    axes[2].imshow(img)
    axes[2].imshow(attn_map_resized, cmap="inferno", alpha=0.55)
    axes[2].set_title("Overlay on image")
    axes[2].axis("off")

    plt.tight_layout()
    out_path = HERE / "phase2_attention.png"
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    print(f"Saved visualization: {out_path}")
    plt.close()


# ===========================================================================
# PHASE 3: FROZEN BACKBONE — DINOv2 for image similarity
# ===========================================================================
#
# Replace the heavy ViT-B with DINOv2-small (~85M params). Freeze it
# entirely — no fine-tuning, no training. Use it as a feature extractor
# for our 10 sample images, then build a simple similarity-search index.
# This demonstrates the "universal frozen encoder" pattern that DINOv3
# perfected in 2025.
# ===========================================================================

def phase_3_frozen_backbone():
    print("\n" + "="*70)
    print("PHASE 3 — Frozen backbone + image similarity search")
    print("="*70)

    from transformers import AutoImageProcessor, AutoModel

    download_samples()
    image_paths = sorted(SAMPLE_DIR.glob("*.jpg"))
    if len(image_paths) < 5:
        print("ERROR: Not enough sample images. Re-run to download.")
        return
    print(f"Indexing {len(image_paths)} sample images...")

    # DINOv2-small: 22M parameters, runs in ~0.5s per image on CPU.
    print("Loading facebook/dinov2-small ...")
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
    model = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()
    print(f"  Loaded in {time.time() - t0:.1f}s "
          f"({sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params)")

    # Freeze everything. (Already in eval mode but make it explicit.)
    for p in model.parameters():
        p.requires_grad = False

    # Extract one feature vector per image (the CLS token = global descriptor).
    features = []
    names = []
    t0 = time.time()
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        inputs = proc(images=img, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model(**inputs)
        cls = out.last_hidden_state[0, 0]               # [hidden_dim]
        features.append(cls / cls.norm())                # L2-normalize
        names.append(path.stem)
    features = torch.stack(features)
    print(f"Extracted {features.shape[0]} embeddings of dim "
          f"{features.shape[1]} in {time.time() - t0:.1f}s")

    # Pairwise cosine similarity (since vectors are unit-normalized,
    # cosine sim is just dot product).
    sim = features @ features.T
    sim_np = sim.cpu().numpy()

    # ---- Heatmap of similarities -------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim_np, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_title("DINOv2 image similarity (cosine)")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{sim_np[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if sim_np[i, j] < 0.7 else "black",
                    fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout()
    out_path = HERE / "phase3_similarity_heatmap.png"
    plt.savefig(out_path, dpi=110, bbox_inches="tight")
    print(f"Saved heatmap: {out_path}")
    plt.close()

    # ---- Top-3 similar images for each query -------------------------------
    print("\nTop-3 most similar to each image:")
    print("-" * 60)
    for i, name in enumerate(names):
        # Exclude self.
        scores = sim_np[i].copy()
        scores[i] = -1
        top3_idx = np.argsort(scores)[::-1][:3]
        top3_names = [(names[j], scores[j]) for j in top3_idx]
        print(f"  {name:20s} →  " +
              ", ".join(f"{n} ({s:.2f})" for n, s in top3_names))


# ===========================================================================
# PHASE 4 (Stretch): Hybrid model comparison — MobileViT vs DINOv2
# ===========================================================================
#
# MobileViT is a Conformer-style hybrid: MobileNet-style MBConv blocks fused
# with a tiny transformer per stage. It's tiny (~5M params) and CPU-fast.
# We extract features from the same sample images and compare with DINOv2.
# ===========================================================================

def phase_4_hybrid_comparison():
    print("\n" + "="*70)
    print("PHASE 4 — Hybrid model (MobileViT) vs pure ViT (DINOv2)")
    print("="*70)

    from transformers import AutoImageProcessor, AutoModel

    download_samples()
    image_paths = sorted(SAMPLE_DIR.glob("*.jpg"))

    results = {}
    for model_id in [
        "apple/mobilevit-small",     # ~5M params, hybrid CNN+ViT
        "facebook/dinov2-small",     # ~22M params, pure ViT (frozen)
    ]:
        print(f"\nLoading {model_id} ...")
        t0 = time.time()
        proc = AutoImageProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id).to(DEVICE).eval()
        params = sum(p.numel() for p in model.parameters()) / 1e6
        load_t = time.time() - t0
        print(f"  {params:.1f}M params, loaded in {load_t:.1f}s")

        # Time feature extraction over all images.
        t0 = time.time()
        for path in image_paths:
            img = Image.open(path).convert("RGB")
            inputs = proc(images=img, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                _ = model(**inputs)
        inf_t = time.time() - t0
        per_image = inf_t / len(image_paths) * 1000  # ms

        results[model_id] = {
            "params_M": params,
            "load_s": load_t,
            "total_s": inf_t,
            "per_image_ms": per_image,
        }

    print("\n" + "-" * 70)
    print(f"{'Model':<28} {'Params (M)':>12} {'Load (s)':>10} "
          f"{'ms/image':>12}")
    print("-" * 70)
    for m, r in results.items():
        print(f"{m:<28} {r['params_M']:>12.1f} {r['load_s']:>10.1f} "
              f"{r['per_image_ms']:>12.0f}")

    print("\nKey observation:")
    print("  Hybrid models trade some accuracy on standard benchmarks for")
    print("  drastically lower inference cost — the right call when running")
    print("  on-device, in real-time, or at high throughput.")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        choices=["1", "2", "3", "4", "all"],
        default="all",
        help="Which phase to run (default: all).",
    )
    args = ap.parse_args()

    phases = {
        "1": phase_1_patchify,
        "2": phase_2_attention,
        "3": phase_3_frozen_backbone,
        "4": phase_4_hybrid_comparison,
    }

    if args.phase == "all":
        for p in ["1", "2", "3", "4"]:
            phases[p]()
    else:
        phases[args.phase]()

    print("\nDone.")


if __name__ == "__main__":
    main()
