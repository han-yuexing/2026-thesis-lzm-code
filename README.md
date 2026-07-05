# FW2SS

Official implementation of **"Scribble Consistency Match and Pixel-level Prototype Contrastive Calibration for Weakly Supervised Medical Segmentation"**, published in *Neurocomputing*, 681 (2026) 133258.

**DOI:** [10.1016/j.neucom.2026.133258](https://doi.org/10.1016/j.neucom.2026.133258)

## Datasets

FW2SS is evaluated on two cardiac MRI segmentation datasets:

### ACDC

- Dataset: [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/)
- Scribble annotations: [ACDC scribbles](https://gvalvano.github.io/wss-multiscale-adversarial-attention-gates/data)
- Preprocessed data: [WSL4MIS](https://github.com/HiLab-git/WSL4MIS)

### MSCMRseg

- Dataset: [MSCMRseg](https://zmiclab.github.io/zxh/0/mscmrseg19/)
- Scribble annotations: [MSCMR scribbles](https://github.com/BWGZK/CycleMix)

## Requirements

Main dependencies:

- Python 3.8
- CUDA 11.3
- PyTorch 1.10.1
- torchvision 0.11.2
- numpy
- scipy
- scikit-image
- SimpleITK
- medpy

Please refer to the [official PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) for environment setup.

## Training

```bash
python train.py \
  --root_path <dataset_path> \
  --exp <path_to_save_model> \
  --bilinear \
  --linear_layer \
  --fold MAAGfold \
  --max_epoches 300 \
  --batch_size 8 \
  --lr 0.001
```

## Evaluation

```bash
python test.py \
  --bilinear \
  --linear_layer \
  --fold MAAGfold \
  --exp <path_to_save_model> \
  --save_prediction
```

## Acknowledgement

This codebase builds on [ScribFormer][scribformer] and [WSL4MIS][wsl4mis]. We thank the authors for their valuable contributions.

[scribformer]: https://github.com/HUANGLIZI/ScribFormer
[wsl4mis]: https://github.com/HiLab-git/WSL4MIS
