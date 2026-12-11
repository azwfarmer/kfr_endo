# Keyframe registration for Endo3R

Final project for BMDS76 Fall 2026. Group members: Jolie Teo, Aaron Wang

Depth from monocular endoscopy video with a stable scale. Uses the released [Endo3R](https://github.com/wrld/Endo3R)
weights, without training.

![Depth at four frames of one video](assets/depth_frames.png)

*Depth at four frames of SCARED 6/4 (a validation video), with one scale for the whole video. Endo3R's depth drifts
by up to 38% from the truth, while keyframe registration stays within 4%. Gray pixels have no ground truth.*

## Why

With one camera, the overall size of a 3D reconstruction can't be known, so a model guesses it. What matters is that
the guess stays the same over a video. If it drifts, the same lesion measures a different size depending on the frame,
and a scan lined up at the start of a procedure slowly falls out of place.

[Endo3R](https://github.com/wrld/Endo3R) (MICCAI 2025) claims scale-consistent video depth. We found that most of its
error on SCARED is this drift. If every frame gets its own scale, its error falls from 0.156 to 0.056, so the shape of
each depth map is already good and the size is what moves. The size should be kept by Endo3R's memory of earlier
frames, but our tests showed the memory doesn't keep it.

## How it works

![Endo3R against keyframe registration](assets/method_overview.png)

Keyframe registration keeps Endo3R's network as released and replaces its memory with a small bank of keyframes, each
saved with its 3D. Frame 0 is the first keyframe and sets the size for the whole video.

For each new frame, we run it as a pair with a keyframe through Endo3R's two-image pass. The pass redraws the keyframe
next to the new frame. We already know the keyframe's true 3D, so fitting the redrawn keyframe to its saved 3D tells us
how much to scale the new frame. We do this with up to three keyframes, in both orders, and combine the results. Keyframes closer to frame 0 count more, because each hand-over between keyframes adds a little error. When
the camera moves on and the new frame overlaps less than 60% with the keyframes, it becomes a keyframe itself.

There's no training and no feature matching. It runs at about 10 frames per second on one RTX 4090.

## Results

Video AbsRel fits one scale per video (Endo3R's official metric, lower is better). Drift SD measures how much the
scale moves over a video (lower is better). Every frame of every test video is used.

| Method | SCARED test, video AbsRel | SCARED test, drift SD | Hamlyn, video AbsRel | Hamlyn, drift SD |
|---|---|---|---|---|
| Endo3R, reported in its paper | 0.124 | – | 0.170 | – |
| Endo3R, released checkpoint | 0.156 | 0.150 | 0.299 | 0.251 |
| **Keyframe registration (ours)** | **0.068** | **0.053** | **0.206** | **0.156** |

Keyframe registration more than halves Endo3R's error on SCARED test and cuts it by about a third on Hamlyn, which
Endo3R never saw in training. We couldn't reproduce Endo3R's reported numbers with its released code, so we compare
against the released checkpoint run on the same machine.

![Scale over time on three SCARED test videos](assets/scale_over_time.png)

*The scale each frame needs, relative to the one scale of its video. A flat line at 1× is a consistent scale. On 9/0,
Endo3R's scale jumps about 2× halfway through the video.*

<img src="assets/per_video.png" alt="Error per video" width="480">

*Error per test video. Below the line, keyframe registration is better. It's better on 7 of 8 SCARED test videos and
20 of 22 Hamlyn videos.*

## Code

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
