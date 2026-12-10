# Keyframe registration for Endo3R
Final project for BMDS76 Fall 2026. 

Group members: Jolie Teo, Aaron Wang


Depth from monocular endoscopy video with a stable scale. Uses the released [Endo3R](https://github.com/wrld/Endo3R)
weights, without training.

| File | What it does |
|---|---|
| `kfr/registration.py` | Keyframe registration (our method) |
| `kfr/endo3r.py` | Endo3R baseline and model loading |
| `kfr/run.py` | Predicts depth for the test videos |
| `kfr/evaluate.py` | Scores the predictions |
| `kfr/prepare_scared.py` | Extracts the SCARED images and depth maps |
| `kfr/data.py` | Loads the test videos |
| `Endo3R/` | Original Endo3R code (submodule) |

## Install

Needs Linux, an NVIDIA GPU and Python 3.10.

```bash
git clone --recursive https://github.com/azwfarmer/kfr_endo.git
cd kfr_endo
pip install -r requirements.txt
```

Run all commands below from the `kfr_endo` folder.

## Download the checkpoints

Endo3R:

```bash
mkdir -p checkpoints
gdown 11hbBHEqBWes4oK2e8OeNi2RM-QtzhKE0 -O checkpoints/endo3r.pth
```

DUSt3R, which Endo3R is built on:

```bash
wget -P checkpoints https://download.europe.naverlabs.com/ComputerVision/DUSt3R/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
```

RAFT, needed only for the baseline:

```bash
wget -O checkpoints/raft.zip https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip
unzip -j checkpoints/raft.zip models/raft-things.pth -d checkpoints
```

## Download the test datasets

SCARED, datasets 8 and 9 (51 GB; terms on the [challenge page](https://endovissub2019-scared.grand-challenge.org/)):

```bash
hf download maxhallan7/scared dataset_8.zip dataset_9.zip --repo-type dataset --local-dir data/scared
python -m kfr.prepare_scared
```

Hamlyn, [rectified](https://huggingface.co/datasets/Recasens/HamlynRectifiedDataset) (11 GB):

```bash
hf download Recasens/HamlynRectifiedDataset --repo-type dataset --local-dir data/hamlyn
unzip -q 'data/hamlyn/rectified*.zip' -d data/hamlyn
```

## Run

Keyframe registration:

```bash
python -m kfr.run --method kfr --dataset scared
python -m kfr.run --method kfr --dataset hamlyn
```

Endo3R baseline:

```bash
python -m kfr.run --method endo3r --dataset scared
python -m kfr.run --method endo3r --dataset hamlyn
```

Score both methods:

```bash
python -m kfr.evaluate --dataset scared
python -m kfr.evaluate --dataset hamlyn
```

To try a single video with one method:

```bash
python -m kfr.run --method kfr --dataset scared --videos dataset_9_keyframe_3
python -m kfr.evaluate --methods kfr --dataset scared --videos dataset_9_keyframe_3
```

Depth maps are saved in `outputs/<method>/<dataset>/<video>/<frame>.npy`.
