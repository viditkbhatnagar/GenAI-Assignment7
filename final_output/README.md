# S7 In-Class Lab — Vision Foundation Models

Hands-on, CPU-only exploration of patchification, self-attention,
and frozen-backbone feature extraction.

## Setup (≤5 min)

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

First run will download ~500 MB of models from Hugging Face Hub and 10
sample images (~3 MB) from COCO val2017. Cached afterwards.

## Run

```bash
# Run all four phases in sequence:
python vision_lab.py --phase all

# Or run a single phase:
python vision_lab.py --phase 1     # Patchification
python vision_lab.py --phase 2     # Attention visualization
python vision_lab.py --phase 3     # Frozen-backbone similarity search
python vision_lab.py --phase 4     # Hybrid vs pure-ViT comparison (stretch)
```

Each phase saves a PNG visualization in the lab directory.

## What you'll produce

| File | What it shows |
|------|---------------|
| `phase1_patches.png` | Original image vs. the same image as a 14×14 grid of patches |
| `phase2_attention.png` | Original / raw 14×14 CLS attention map / overlay on image |
| `phase3_similarity_heatmap.png` | 10×10 cosine-similarity matrix from DINOv2 embeddings |

## Troubleshooting

- **`ConnectionError` downloading models**: ensure `huggingface.co` is reachable; no auth needed.
- **`urllib.error.URLError` on COCO images**: try a different network. If
  persistent, drop your own JPG files into `sample_images/` and re-run.
- **Phase 2 is slow**: ViT-B is ~330 MB. First inference includes the download.
  Subsequent inference is ~1–3 s per image on a modern CPU.
- **Memory error**: close other apps. ViT-B needs ~1.5 GB RAM during inference.

## Models used

- `google/vit-base-patch16-224` — pre-trained ViT-B/16 for attention demo
- `facebook/dinov2-small` — frozen self-supervised encoder
- `apple/mobilevit-small` — Conformer-style hybrid for Phase 4

All are open weights on Hugging Face Hub. No API keys required.
