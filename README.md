# Lightweight CNN-GRU for Potato Leaf Disease Classification

Official implementation of the CNN-GRU framework with **Deterministic Spatial
Sequencing** described in *"A Lightweight CNN-GRU Framework with Deterministic
Spatial Sequencing for Plant Leaf Disease Classification"* (Ewieda, Hassan &
Roushdy). 3-class classification (Healthy, Early Blight, Late Blight) on the
PlantVillage potato-leaf subset, plus external validation on PlantDoc.

## Repository Structure

```
CNN_GRU_Plant_Disease/
│
├── README.md
├── requirements.txt
├── LICENSE
├── preprocessing.py            # Config (hyperparameters/paths) + DeterministicSpatialSequencing layer
├── model.py                    # CNN backbone + GRU + classifier (create_cnn_gru_model)
├── dataset.py                  # PlantVillage loading, preprocessing, augmentation (Sec. 4.4)
├── train.py                    # Training loop: Adam, ReduceLROnPlateau, EarlyStopping (Sec. 4.5)
├── evaluate.py                 # Console classification report / confusion matrix
├── evaluate_plantdoc.py        # External validation on PlantDoc (Sec. 5.5, Tables 11-12)
├── metrics.py                  # Accuracy/loss curves, confusion matrix, multi-class ROC (Sec. 5.3)
├── predict.py                  # Batch inference helper
├── test.py                     # End-to-end train + evaluate entry point
├── benchmark.py                # Baseline comparison, Table 10 (VGG16/ResNet50/EfficientNetB0/
│                                #   MobileNetV2/V3/SqueezeNet/ShuffleNetV2/MobileViT/Xception)
├── lightweight_architectures.py# From-scratch SqueezeNet / ShuffleNetV2 / MobileViT-style builders
│                                #   (not in tf.keras.applications; NOT ImageNet-pretrained - see note below)
├── ablation_gru_config.py      # GRU hidden-size / layer / bidirectional sweep, Sec. 5.7.2 / Table 21
├── spatial_traversal.py        # Row/column/snake/Hilbert/attention traversal variants, Sec. 5.7.1 / Table 20
├── complexity.py               # Parameter/FLOPs analysis, analytical (Eq. 19-26) + profiler cross-check, Table 13
├── robustness.py                # Gaussian noise / motion blur / low-illumination + group-based split robustness,
│                                #   Sec. 5.10 / Table 25
├── gradcam.py                  # Grad-CAM heatmaps + ROIAR/BAR quantitative analysis, Sec. 5.9 / Table 24
├── weights/                    # Saved model checkpoints (best_model.keras, final_model.keras, ...)
├── logs/
└── notebooks/
```

There is no separate `configs.py` or `models.py` file: hyperparameters/paths
live in `preprocessing.py::Config`, and the model builder lives in `model.py`.

## Setup & Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/CNN_GRU_Plant_Disease.git
   cd CNN_GRU_Plant_Disease
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Arrange the PlantVillage potato subset as:
   ```
   Dataset/
     training/
       Potato_healthy/*.jpg
       Potato_Early_blight/*.jpg
       Potato_Late_blight/*.jpg
     testing/
       Potato_healthy/*.jpg
       Potato_Early_blight/*.jpg
       Potato_Late_blight/*.jpg
   ```
   or point `PLANT_DISEASE_PROJECT_DIR` at a folder with that layout.

4. Train:
   ```bash
   python train.py
   ```

5. Reproduce the paper's additional analyses:
   ```bash
   python benchmark.py                                   # Table 10
   python complexity.py                                   # Table 13 / Eq. 19-26
   python gradcam.py --roi-analysis                       # Table 24
   python gradcam.py --image path/to/leaf.jpg             # Fig. 13
   python evaluate_plantdoc.py --plantdoc-dir /path/to/PlantDoc/potato   # Tables 11-12
   python spatial_traversal.py                            # Table 20 (builds each variant)
   python ablation_gru_config.py                          # Table 21 (hidden-size/layer/bidirectional sweep)
   ```

## Known reproducibility gaps (please read before submitting/citing)

This codebase implements the architecture, training protocol, and all of the
analysis scripts referenced in the paper. A few items still need attention
before it can be considered a full, exact reproduction package:

- **`lightweight_architectures.py`** (SqueezeNet/ShuffleNetV2/MobileViT) are
  original from-scratch Keras implementations trained without ImageNet
  pretraining, since no official pretrained Keras checkpoints exist for
  them. If Table 10's reported numbers came from pretrained torch/timm
  checkpoints, re-run `benchmark.py` and update the manuscript's numbers
  to whatever this codebase actually produces, rather than assuming a match.
- **Five-fold cross-validation** (Sec. 4.3 protocol, results reported in
  Sec. 5.6.5 / Table 16) is not yet wired into a single script; `train.py`
  currently performs a single train/val/test split. A `cross_validate.py`
  driver that loops `sklearn.model_selection.StratifiedKFold` over
  `create_cnn_gru_model()` is needed to regenerate Table 16 automatically.
- **McNemar's test and confidence-interval analysis** (Sec. 5.6.2/5.6.3,
  Tables 14-15) are described analytically in the paper but have no
  corresponding script in this repository yet.
- **Group-based (leaf-wise) split** (Sec. 5.10, Table 25) requires leaf
  instance IDs that are not encoded in the current `dataset.py` folder
  layout; this needs either metadata from the source dataset or a
  documented heuristic before it can be scripted. Note that `robustness.py`
  as listed above only covers the Gaussian-noise/motion-blur/low-illumination
  perturbations from Table 25 — the leaf-wise split row of that same table
  still requires this metadata.

If you are preparing this repository for a Zenodo/journal code-availability
statement, treat the above as a checklist to close out, or add a note in the
manuscript identifying which reported numbers were produced by scripts in
this repository versus computed separately.
