# GroundingDINO on MBP

This repo can run on macOS without CUDA by using the PyTorch fallback for
multi-scale deformable attention. It is slower than CUDA, but works for local
inference.

## Environment

```bash
conda create -n groundingdino python=3.10 -y
conda activate groundingdino
python -m pip install torch torchvision
python -m pip install -r requirements.txt
python -m pip install -e . --no-build-isolation
```

`--no-build-isolation` is required because `setup.py` imports `torch` while
building the editable package.

## Caches

The model uses Hugging Face for `bert-base-uncased`. On machines where the home
directory is not writable from the current shell, keep caches inside the repo:

```bash
mkdir -p .cache/matplotlib .cache/huggingface weights outputs
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export HF_HOME="$PWD/.cache/huggingface"
```

## Weights

```bash
curl -L \
  https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth \
  -o weights/groundingdino_swint_ogc.pth
```

## Run

```bash
python demo/inference_on_a_image.py \
  -c groundingdino/config/GroundingDINO_SwinT_OGC.py \
  -p weights/groundingdino_swint_ogc.pth \
  -i .asset/cat_dog.jpeg \
  -o outputs/cat_dog_cpu \
  -t "cat . dog ." \
  --device cpu
```

`--device auto` is also supported. On this MBP environment, PyTorch reported no
CUDA and no MPS, so CPU is the verified path.
