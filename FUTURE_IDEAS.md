# Ideas

Notes about ideas of what to do next.

## Routing for recurrent layer at very high resolutions

https://chatgpt.com/c/6ab6be99-2ba8-83e9-b4ee-444d4cbe89c5

Compare the usefulness of various methods for discovering new information in resolution steps
for use in routing to a recurrent layer. Potentially use this routing signal for the recurrent
layer itself. 

This *could* also prove useful for the current routing, but we'll have to see how far it can be
pushed at the current 1024x1024 resolution. It doesn't solve anything for skin segmentation, as
that basically requires the full mask area to be refined for \*reasons\*. However, this could
prove itself useful for DIS, HR-SOD, and human segmentation, which are the main focuses of this.

## Routed Tile Fraction

eventually make *k* a function of refinement demand itself

## Cheat high resolutions

Instead of calculating gradients against the downsampled image, use a higher resolution intermediary
to fine-tune the model at a higher resolution like 4096x4096 through differentiable upsampling like
bilinear interpolation. This emulates the pattern of what has been happening with the lower resolution 
sides.

## Mini expert

Instead of only one large refiner layer, route to small refiners that are barely more than identity
layers, but could help for the omitted areas of the main patch scheme. It's not the most efficient 
way to do this, but smells like MoDSE.

## Newer SOTA

https://github.com/Picsart-AI-Research/FlowDIS

https://arxiv.org/pdf/2605.05077

The problem?

> Hardware requirements:
> 
> - At least 48 GB of GPU memory for inference at 1024×1024px.
> - 80 GB of GPU memory is required for inference at higher resolutions (such as 2048x2048px).

This can't even run on the HPC cluster without something like FSDP... so either use an external HPC 
resource or talk to Travis.

And you can't forget the VLM requirement for the text part, specifically GPT-4.

## Additive Study

https://chatgpt.com/c/6ab6b8d1-2e0c-83ea-9317-b8f82cfd82d4

## Accuracy-first SwinV2 MLP factorization

Fine-tune or train an all-stage SwinV2 student with FP32 MLP factors at 62.5%
rank. On the canonical DIS checkpoint, the untrained all-stage variant saved
25.37 GFLOPs and the last-two-stage variant saved 16.91 GFLOPs. Use the
last-two-stage variant as the more conservative accuracy control. Distill
encoder features, coarse logits, and router scores from the dense checkpoint
while retaining supervised segmentation. Evaluate full DIS-TE1 overlap,
boundary quality, and the per-image loss tail with free K=192 routing.

Run the same rank and stage sensitivity sweep on larger SwinV2 variants,
including SwinV2-S and SwinV2-B, using matching trained DIS checkpoints.
Report accuracy, routing stability, and CUDA EP and TensorRT latency for
each checkpoint. A later LittleBit-style binary QAT experiment can start
from the FP32 factorization that best preserves segmentation quality.
[Initial SwinV2-T accuracy screen](analysis/swinv2_latent_factorization/README.md)
