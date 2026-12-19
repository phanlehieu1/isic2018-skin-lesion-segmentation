# ISIC 2018 Skin Lesion Segmentation

A PyTorch training, checkpoint-resuming, and evaluation pipeline for binary skin lesion segmentation on the **ISIC 2018** dataset, supporting **Swin-UNet** (SwinV2-Large encoder with relative position bias interpolation) and **U-Net** architectures.

## Features

- **Backbone Architectures**:
  - **Swin-UNet (`model/Swin_unet.py`)**: Hierarchical Vision Transformer U-Net (`SwinTransformerSys`) configured for `256x256` inputs (`patch_size=4`, `embed_dim=192`, `depths=[2, 2, 18, 2]`, `num_heads=[6, 12, 24, 48]`, `window_size=16`, `pretrained_window_sizes=[12, 12, 12, 6]`), with bicubic interpolation for mismatched pretrained window sizes and ImageNet encoder loading via `load_pretrained_encoder`.
  - **U-Net (`model/Unet.py`)**: 4-stage convolutional encoder-decoder (`64 -> 128 -> 256 -> 512 -> 1024`) with `BatchNorm2d`, `ReLU`, progressive `Dropout`, and `ConvTranspose2d` upsampling.
- **Three Execution Modes**: `train`, `pretrain` (resume training from a saved checkpoint), and `evaluate`.
- **Data Pipeline (`dataset.py`)**: Albumentations preprocessing (`256x256` resize, ImageNet normalization, binary mask thresholding `> 127`) with optional training augmentation (`--augment`: random horizontal flip and ±30° rotation).
- **Training Utilities (`trainer.py`, `utils.py`, `result.py`)**:
  - Reproducible seeding (`SEED = 42`) across Python, NumPy, PyTorch, CUDA, and DataLoader workers.
  - `ReduceLROnPlateau` learning rate scheduling (`factor=0.5`, `patience=5`, `min_lr=1e-6`) and early stopping (`patience=50`).
  - Dice Coefficient and IoU tracking, automatic best/last checkpointing, CSV history export, and metric curve plotting.

## Project Structure

```text
.
├── model/
│   ├── Swin_unet.py     # Swin-UNet (SwinTransformerSys, SwinUnet) and pretrained encoder loader
│   └── Unet.py          # Standard U-Net architecture with BatchNorm and Dropout
├── config.py            # Default hyperparameters, device setup, and dataset path resolution
├── dataset.py           # SegmentationDataset, Albumentations transforms, and DataLoader factory
├── optimizer.py         # Adam / SGD optimizer builder
├── utils.py             # Dice coefficient, IoU metric, Dice loss, and BCE+Dice loss helpers
├── trainer.py           # Training, checkpoint resume (pretrain), and evaluation loops
├── result.py            # Checkpoint export, CSV logging, and training curve plotting
├── train.py             # CLI entry point
├── requirements.txt     # Python dependencies
└── LICENSE              # MIT License
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/phanlehieu1/isic2018-skin-lesion-segmentation.git
cd isic2018-skin-lesion-segmentation
```

2. Install Python dependencies (install a CUDA-enabled PyTorch build matching your GPU if training on CUDA):

```bash
pip install -r requirements.txt
```

3. **Pretrained SwinV2 Encoder Weights** (for `SwinUnet`):
   `train.py` defaults to `Swin_unet.SwinUnet()` and loads pretrained encoder weights from `swinv2_large_patch4_window12to16_192to256_22kto1k_ft.pth` in the working directory (checkpoint dictionary with key `"model"`). Place the weight file in the repository root or update the path in `train.py`. To train with the CNN U-Net instead, uncomment `model1 = Unet.Unet(input_channel = 3)` in `train.py` and comment out the `SwinUnet` initialization.

## Dataset Preparation

This pipeline targets the **ISIC 2018** skin lesion segmentation dataset (for example, formatted splits from [ISIC 2018 on Kaggle](https://www.kaggle.com/datasets/kookmindoo/isic2018)). Organize the dataset root directory passed to `--data` as follows:

```text
<DATA_DIR>/
├── train/
│   ├── images/
│   └── masks/
├── valid/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

Image and mask files inside each split are matched in sorted filename order. Images are read in RGB; masks are read in grayscale and binarized at pixel intensity `> 127`.

## CLI Reference (`train.py`)

| Argument | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `--mode` | `str` | Yes | — | Execution mode: `train`, `pretrain`, or `evaluate`. |
| `--data` | `str` | Yes | — | Path to the extracted dataset root directory (`train/`, `valid/`, `test/`). |
| `--epoch` | `int` | `train` / `pretrain` | — | Total number of epochs (in `pretrain` mode, must be greater than the epoch saved in `--checkpoint`). |
| `--checkpoint` | `str` | `pretrain` / `evaluate` | — | Path to a `.pth` checkpoint file saved by `Trainer`. |
| `--augment` | flag | No | `False` | Enable training augmentation (`HorizontalFlip(p=0.5)` and `Rotate(limit=30, p=0.5)`). |
| `--saveas` | `str` | No | `output` | Base output directory for checkpoints, CSV logs, and plots. |
| `--lr0` | `float` | No | `0.0001` | Initial learning rate. |
| `--batchsize` | `int` | No | `8` | Batch size for train/valid/test DataLoaders. |
| `--weight_decay` | `float` | No | `1e-6` | Weight decay for the optimizer. |
| `--img_size` | `int int` | No | `256 256` | Input image height and width (`--img_size 256 256`). |
| `--numclass` | `int` | No | `1` | Number of segmentation classes. |
| `--loss` | `str` | No | `Dice_loss` | Loss function choice: `Dice_loss` or `BCEDice_loss`. |
| `--optimizer` | `str` | No | `Adam` | Optimizer choice: `Adam` or `SGD`. |

## Usage Examples

### 1. Train from Pretrained SwinV2 Encoder

```bash
python train.py \
  --mode train \
  --epoch 50 \
  --lr0 0.0001 \
  --batchsize 8 \
  --data ./data/ISIC2018 \
  --saveas ./outputs/swin_unet_run1
```

### 2. Train with Data Augmentation

```bash
python train.py \
  --augment \
  --mode train \
  --epoch 50 \
  --lr0 0.0001 \
  --batchsize 8 \
  --data ./data/ISIC2018 \
  --saveas ./outputs/swin_unet_aug
```

### 3. Resume Training (`pretrain` Mode)

Continue training from an existing checkpoint (`last_model.pth`) up to a higher total `--epoch` count (with or without `--augment`):

```bash
python train.py \
  --augment \
  --mode pretrain \
  --epoch 100 \
  --lr0 0.0001 \
  --batchsize 8 \
  --data ./data/ISIC2018 \
  --checkpoint ./outputs/swin_unet_aug/output_epoch42_dice0.9100/last_model.pth \
  --saveas ./outputs/swin_unet_aug_resumed
```

### 4. Evaluate a Saved Checkpoint

```bash
python train.py \
  --mode evaluate \
  --data ./data/ISIC2018 \
  --checkpoint ./outputs/swin_unet_aug/output_epoch42_dice0.9100/best_model.pth \
  --saveas ./outputs/eval_results
```

## Outputs

- **Training / Resume (`train`, `pretrain`)**: Exports `best_model.pth`, `last_model.pth`, `training_history_current_1.csv`, and `metrics_from_excel.png` (Loss, Dice, and IoU curves) into `<saveas>/output_epoch<best_epoch>_dice<best_dice>/`.
- **Evaluation (`evaluate`)**: Exports per-image `ImagePath`, `Dice`, and `IoU` scores to `<saveas>/test_metrics_with_paths.csv` and prints average Dice and IoU scores.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
