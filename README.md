# NEURIS 2D tumor segmentation

Initial baseline: compact U-Net (base channels 16), 256x256 grayscale inputs,
aspect-preserving padding, BCE + soft Dice loss, AdamW, paired augmentation.
All three tumor types share a binary foreground label. Classification is separate.

Run from this directory with Python containing torch, numpy and Pillow:

```powershell
python train.py --resume --epochs 100 --threads 4
python predict.py path/to/mri.jpg --output prediction.png
```

`--resume` uses the saved split and resumes last.pt if present. Checkpoints are
saved at epoch boundaries. The best validation Dice checkpoint is best.pt.
Training stops after 20 epochs without improvement, up to 100 epochs.
Read runs/unet_v1/status.json and training.log for progress; metrics.jsonl holds
epoch results. test_metrics.json is produced only at the end using best.pt.
The inference function returns foreground probability at original resolution
and saves a binary PNG and a float probability NPY. Threshold is fixed at 0.5.

Dataset audit found 3933 training pairs and 860 test pairs. Exact decoded-image
duplicates are excluded by a manifest (source files are never changed), keeping
test precedence. The resulting split is 3236 train / 570 validation / 853 test.
Validation is stratified by tumor type and anatomical plane with seed 42.
The test result is therefore for a deduplicated subset, not the full benchmark.
Some identical images have different masks; audit.json records these conflicts.
Mask values are near 0 and 255; threshold 127 removes compression artifacts.

Patient IDs are absent: patient-independent evaluation and near-duplicate leakage
remain unresolved. Training data contain no no-tumor examples; false positives
on tumor-free images have not been evaluated. Do not equate pixel accuracy with
tumor Dice. No 95% score or clinical readiness is claimed. This initial run uses
CPU because the installed PyTorch build has no CUDA support. A GPU-compatible
environment and further experiments may be needed for stronger performance.

For application integration import predict.predict(image_path, checkpoint,
output). This is an offline inference adapter; no existing NEURIS app is changed.
# test
