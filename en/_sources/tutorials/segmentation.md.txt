# Segment a binary foreground

Unlike classification, segmentation predicts a label for each spatial location. Generate noisy images containing circles and provide a clean per-pixel binary mask. Six image/mask pairs train the model; two are held out.

| Tensor | Shape | Meaning |
| --- | --- | --- |
| Image | (B, 3, 32, 32) | Three input channels |
| Mask | (B, 1, 32, 32) | Binary foreground labels |
| Prediction | (B, 1, 32, 32) | Foreground probabilities |

The [unet_brain](../api/models/unet_brain) foundation returns probabilities after a sigmoid; use binary cross entropy, **not** BCEWithLogitsLoss on those probabilities. Explicitly disable pretrained downloads. Its default architecture has four encoder/decoder stages, so use spatial dimensions divisible by 16 for this example.

```{literalinclude} /examples/segmentation.py
:language: python
```

Save as `segmentation.py` and run `python segmentation.py`. The assertions cover output shape/range, six optimizer updates and changed weights. For evaluation, threshold at 0.5 and aggregate foreground intersection and union across both validation images. This is foreground IoU, not mean class IoU: it intentionally avoids assuming arbitrary-dimensional and empty-class support from the current [miou](../api/objectives/miou) implementation.

The small synthetic run is a contract check, not a claim of medical segmentation quality. For real tasks define class coverage, missing labels, threshold selection and empty-mask policies before reporting results.
