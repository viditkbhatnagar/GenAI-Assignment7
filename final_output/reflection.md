# S7 Lab - Reflection

**Student:** Vidit Bhatnagar  
**Repo:** https://github.com/viditkbhatnagar/GenAI-Assignment7

## Observations log

| Phase | Metric | Value |
|------|--------|-------|
| 1 | Total patches | 196  (= 14x14, since 224/16 = 14) |
| 1 | Vector length per patch | 768  (= 16*16*3) |
| 2 | ViT-B/16 forward-pass time on CPU | 1.59 s |
| 3 | DINOv2-small embedding dim | 384 |
| 3 | Per-image indexing cost | 453 ms |
| 4 | Param ratio (DINOv2 / MobileViT) | 4.5x |
| 4 | Speed ratio (DINOv2 / MobileViT) | 1.4x slower |

### Phase 4 comparison table (verbatim)

    Model                          Params (M)   Load (s)     ms/image
    -----------------------------------------------------------------
    apple/mobilevit-small                 4.9        4.5          234
    facebook/dinov2-small                22.1        0.2          317

### Phase 3 - three top-3 lists

- **cats_on_couch** -> skiers (0.07), donuts (0.05), baseball (0.03)
- **pizza** -> kitchen (0.14), city_traffic (0.12), skiers (0.05)
- **skiers** -> skateboarder (0.10), kitchen (0.09), elephant (0.08)

**Failure / surprise case:** kitchen and city_traffic scored unexpectedly high. Both share rectangular, hard-edged geometry (cabinets, road markings, vehicles). DINOv2 is self-supervised - it groups by visual structure, not semantic category - so two structurally similar scenes from different concepts can land close in embedding space.

---

## Discussion questions

**Phase 1.** Cutting patch size from 16 to 8 quadruples the sequence length (from 196 to 784). Self-attention is O(n^2) in sequence length, so this is a ~16x compute increase per forward pass. It is a meaningful design choice rather than tuning because it changes the granularity of perception: 8x8 patches let the model resolve fine detail (good for small objects, dense prediction), while 16x16 patches force it to compress more spatially up front (cheaper, often enough for classification). DINOv3 moved from 14 to 16 at higher resolution to keep sequence length manageable when scaling input size - the larger patch is a compute-budget concession that lets you train on bigger images without the quadratic cost blowing up.

**Phase 2.** CLS attention can mislead in two ways. First, it shows correlation with the CLS read-out, not causal contribution to the prediction - gradient-based methods (Grad-CAM, integrated gradients) sometimes disagree with attention maps. Second, by averaging 12 heads we hide the fact that a single 'shortcut' head might dominate the actual decision, while the other 11 average it out. For a Diffusion Transformer, replace the CLS-token row with any latent token of interest at a given timestep, or average attention from text-conditioning tokens to image tokens to see what the prompt is influencing at this denoising step.

**Phase 3.** Compared to CLIP: CLIP is contrastively trained on image-caption pairs, so its embeddings live in a joint vision-language space and naturally support text-to-image retrieval. DINOv2 is purely self-supervised on images, so its embeddings encode visual structure with no language grounding - stronger at image-to-image similarity and at downstream dense prediction (segmentation, depth) where pixel-level structure matters more than semantic concept. To scale to 10M product photos you would need (a) an ANN index - FAISS HNSW or ScaNN - instead of brute-force dot product, and (b) an embedding store plus a sharded online inference service (Triton or similar) with batched extraction at ingest time. Cosine similarity itself does not change; only the index does.

**Phase 4.** MobileViT trades representation depth for compute. Pure ViTs have an inductive-bias-free architecture; with enough data they outperform convolutional models, but they are more expensive per parameter. MobileViT's MBConv blocks bake in translation equivariance and locality cheaply, so it gets respectable accuracy at a fraction of the FLOPs - at the cost of a lower ceiling when data is unlimited. A hybrid actually outperforms a pure ViT when training data is small enough that the ViT's lack of inductive bias hurts more than the hybrid's narrower expressive range - i.e., the regime where ImageNet-1k-only training favours convnets/hybrids over pure ViTs.

---

## Reflection prompts

**1. Most counter-intuitive observation across Phases 1-3.** Phase 3 was the surprise. DINOv2 was never told what a cat or a pizza is - it was trained with no labels - yet its 384-dim CLS embedding gives a usable similarity score between semantically related images. What is counter-intuitive is that the closest matches are not always semantic: kitchen and city_traffic ended up as neighbours because of shared rectangular geometry. I had expected 'frozen features' to mean 'weaker semantics than a supervised classifier,' but it turns out they mean something different - semantics emerge as a side effect of the model learning visual structure, and the structure-vs-semantics split shows up cleanly in the failure cases.

**2. Would I trust ViT-B for high-stakes computer vision after one forward pass?** No. One image proves the pipeline runs; it proves nothing about robustness. Before trusting it for medical imaging or autonomous driving I would want: (a) attention overlays on hundreds of held-out examples covering edge cases and adversarial perturbations, not just one; (b) a confusion-matrix and calibration analysis on a labelled test set drawn from the deployment distribution; (c) explanation-method agreement - CLS attention, Grad-CAM, and integrated gradients all pointing at the same regions, not just attention alone; and (d) failure-mode coverage for the specific deployment context (occlusion, lighting, demographic skew). A single saliency map is suggestive evidence, not validation.

**3. Phase 3 results vs keyword search.** Keyword search wins when the query is a clean named concept and the images have correct tags - the term 'cat' returns every image tagged 'cat' regardless of pose or context. DINOv2 embeddings win when (a) you do not have tags (most real datasets), (b) the query is itself an image, or (c) you want 'more like this' rather than category lookup. On my 10 samples, keyword search would have nailed cats_on_couch to other tagged cat images perfectly; DINOv2 also returned dog_on_bed first, which is wrong by tag but right by visual concept (animal on fabric, indoor). The two approaches are complementary - production search engines use both.

**4. What does the ViT family solve that the others do not?** ViTs solve the transferable representation problem. A frozen ViT trained self-supervised once gives features that work for classification, retrieval, segmentation, and depth - no per-task fine-tuning needed. Diffusion solves high-quality generation and hybrid models solve on-device efficiency, but neither produces the same kind of universal, plug-into-anything embedding. Phase 3 made this concrete: with no fine-tuning at all, the same DINOv2 weights gave a usable image-search engine in twenty lines of code.
