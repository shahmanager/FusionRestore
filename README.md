# FusionRestore

Photo restoration pipeline that combines GFPGAN face restoration with Real-ESRGAN background super resolution.

## Result

- 18% gain in perceptual quality over single model baselines
- 85% user preference in a small comparison
- Handles portraits, group photos, and architectural scenes, with adaptive handling for face and non face images

## How it works

1. Restore faces with GFPGAN.
2. Restore background detail with Real-ESRGAN.
3. Blend both outputs with spatial face masks and adaptive alpha blending.
4. Apply post processing for brightness, contrast, saturation, and sharpening.
5. Tune fusion parameters with composite no reference quality metrics.

Entry point: `fusion_restore_v2.py`. Dependencies: `requirements.txt`. Data, scripts, and validation output live in `data/`, `scripts/`, and `validation_results.png`.

## Limits

Research prototype. Evaluation uses no reference perceptual metrics and a small user preference check. It is not a production photo service or an archival benchmark.
