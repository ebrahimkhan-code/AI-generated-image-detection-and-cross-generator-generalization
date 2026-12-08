# AI-Generated Image Detection and Generalization

**Authors:** M. Ebrahim Khan and Ali Hashir

Can a detector recognize AI-generated images from a generator it has never seen? This repository benchmarks image classifiers on COCO photographs and images from SD 1.5, SD 2.1, SDXL Turbo, and ProGAN. It includes dataset preparation, training, robustness evaluation, and report generation.

- [Quick start](#quick-start)
- [Dataset preparation](#dataset-preparation)
- [Experiments](#experiments)
- [Results](#results)

## Quick start

Run these commands from the repository root in a Python 3.11 virtual environment. The demo creates a small synthetic dataset and runs the training and reporting pipeline on CPU or CUDA. The full benchmark uses the dataset described below.

```sh
python -m pip install -r requirements.txt
python scripts/make_synthetic_demo.py --n 30
python scripts/build_manifest.py --data data_synth --out data_synth/manifest.csv
python -m aidetect.run --model tiny --protocol single --name smoke --seeds 0 --set manifest=data_synth/manifest.csv pretrained=false epochs=1 num_workers=0
python -m aidetect.report --name smoke --model tiny
```

The demo writes its metrics and plots to `results/smoke/tiny/report/`.

For GPU training, install CUDA-enabled PyTorch and torchvision in the same environment. Verify that PyTorch can see the GPU with `python -c "import torch; print(torch.cuda.is_available())"`. On Windows, you can use `.\.venv\Scripts\python.exe` in place of `python` if the virtual environment is inactive.

## Dataset preparation

The benchmark manifest contains 2,500 images, with 500 each from COCO, SD 1.5, SD 2.1, SDXL Turbo, and ProGAN. Each source contributes 350 training, 75 validation, and 75 test images. Validation AUC selects the best epoch for each run.

The manifest uses four columns, `path`, `label`, `generator`, and `split`. The label is `0` for a COCO photograph and `1` for a generated image. COCO captions serve as prompts for the Stable Diffusion samples. The classifiers take RGB image crops and produce a score from 0 to 1. Scores of at least 0.5 receive the generated label.

Download the COCO validation images and captions, then generate 500 images per Stable Diffusion model. Image generation and pretrained model loading require downloads. A CUDA GPU is recommended for generation.

```sh
python scripts/download_coco.py --n 2000
python scripts/generate_images.py --gen sd15 --n 500
python scripts/generate_images.py --gen sd21 --n 500
python scripts/generate_images.py --gen sdxl_turbo --n 500
```

Place 500 public ProGAN images in `data/fake/progan/` to reproduce the four-generator setup, then build the manifest.

```sh
python scripts/build_manifest.py --data data --max_per_gen 500
```

The benchmark sampled its ProGAN images from the [CNNDetection ProGAN test archive](https://huggingface.co/datasets/sywang/CNNDetection/tree/main). The local datasets and experiment outputs are excluded by [`.gitignore`](.gitignore).

## Experiments

| Protocol | Training and evaluation |
| --- | --- |
| `all` | Train on every generator and measure in-distribution performance. |
| `single` | Train one detector per generator and evaluate each detector on every source. |
| `logo` | Hold out a different generator in each experiment. Evaluate on both the held-out generator and the training sources. |

Each protocol holds out test images. The default configuration in [configs/default.yaml](configs/default.yaml) uses five epochs and three seeds. These commands use zero data-loading workers for PowerShell compatibility.

```sh
python -m aidetect.run --protocol all --model resnet50 --name baseline-all --set num_workers=0 batch_size=32
python -m aidetect.run --protocol single --model resnet50 --name baseline-single --robustness --set num_workers=0 batch_size=32
python -m aidetect.run --protocol logo --model resnet50 --name baseline-logo --robustness --gradcam --set num_workers=0 batch_size=32
python -m aidetect.run --protocol logo --model clip_linear --name baseline-logo --robustness --set num_workers=0 batch_size=32
python -m aidetect.run --protocol logo --model vit_b16 --name baseline-logo --robustness --set num_workers=0 batch_size=16
python -m aidetect.run --protocol logo --model resnet50 --name aug --robustness --set num_workers=0 batch_size=32 train_augment.blur_p=0.3 train_augment.jpeg_p=0.3 train_augment.resize_p=0.3
python -m aidetect.run --protocol logo --model resnet50_freq --name freq --robustness --set num_workers=0 batch_size=32
python -m aidetect.run --protocol logo --model resnet50 --name baseline-logo-jpeg --robustness --set num_workers=0 batch_size=32 force_jpeg_quality=95
python -m aidetect.report --name baseline-logo --model resnet50
```

Pass the matching `--name` and `--model` to the report command for each experiment. Pretrained weights download on first use. Use a new experiment name to retrain because existing runs with saved clean predictions are skipped.

## Results

The benchmark ran on an NVIDIA GeForce RTX 4080 SUPER. Accuracy and AUC are the reported means across three seeds.

| Leave-one-generator-out model | Seen accuracy | Held-out accuracy | Held-out ROC AUC |
| --- | ---: | ---: | ---: |
| ResNet-50 | 95.8% | 85.1% | 0.950 |
| CLIP linear probe | 95.3% | **92.1%** | **0.987** |
| ViT-B/16 | 90.2% | 72.7% | 0.837 |
| ResNet-50 with augmentation | 91.4% | 69.6% | 0.848 |
| ResNet-50 with frequency branch | 96.3% | 87.6% | 0.957 |
| ResNet-50 with uniform JPEG encoding | 93.4% | 83.1% | 0.924 |

ResNet-50 averaged 96.3% accuracy when trained on all generators. Under single-generator training it averaged 96.1% on the seen generator and 64.8% on unseen generators.

### Reports and interpretation

Reports are saved under `results/<name>/<model>/report/`. They include per-generator metrics with 95% confidence intervals across seeds, seen-versus-unseen summaries, ROC curves, confusion matrices, and failure cases. The single-generator protocol also produces a generalization heatmap. Robustness runs test JPEG compression, resizing, and blur. Grad-CAM grids are saved in individual seed directories.

Per-generator metrics compare fake images from each source with the real test images. ROC AUC measures ranking across thresholds. Accuracy, precision, recall, and F1 use the fixed threshold of 0.5. The dataset includes one black SD 1.5 safety-filter output, and ProGAN samples come from a different content distribution. The uniform JPEG comparison helps assess the effect of format differences.

## Repository layout

| Path | Contents |
| --- | --- |
| [`aidetect/`](aidetect/) | Data loading, models, training, evaluation, and reporting |
| [`scripts/`](scripts/) | Dataset preparation and synthetic demo |
| [`configs/`](configs/) | Default experiment settings |
| [`tests/`](tests/) | Tests for metrics, image degradations, and model forward passes |

## Tests

```sh
python -m pytest tests
```
