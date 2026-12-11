# Keyframe registration for Endo3R

Final project for BMDS276 Fall 2026, by Jolie Teo and Aaron Wang.

Depth from monocular endoscopy video, with a scale that stays the same over the whole video. It uses the released
[Endo3R](https://github.com/wrld/Endo3R) weights and needs no training.

![Depth at four frames of one video](assets/depth_frames.png)

*An example video (SCARED 6/4). Our model stays close to the ground truth the whole time.*

## Motivation

With one camera, a model can't tell whether a point is at (0.8, 0.5, 0.7) or (80, 50, 70), because of the
pinhole camera model. That's why someone can look like they're
holding up the Leaning Tower of Pisa in a photo, or why your thumb can cover the whole moon. A small thing close to the
camera looks the same as a big thing far away. So the model can't know the real size of the scene.

Because of this, depth models are only judged on shape. Before scoring, the evaluation stretches or shrinks the
prediction by one number, called the scale, so that it's the same size as the ground truth. For example, if the model
says a point is 0.7 away and it's really 70 mm away, the scale is 100.

Many endoscopic depth models, like AF-SfMLearner and EndoDAC, predict one frame at a time and are scored with a new scale for every frame. So it's rarely checked whether the scale stays the same over a video.

Endo3R (MICCAI 2025) uses a memory of earlier frames so that one scale can be used for the whole video. In fact, it
struggles with the same thing. We found that its scale drifted around a lot within each video. When we give each frame
its own scale, its error on SCARED drops from 0.156 to 0.056, so most of its error comes from the scale, and the shape
was already good. Our tests showed that the memory doesn't hold on to the scale.

## Method

![Endo3R against keyframe registration](assets/method_overview.png)

We keep Endo3R's network and drop its memory. Instead, we keep a small set of keyframes, each saved with its 3D at
frame 0's size. Frame 0 is the first keyframe.

For each new frame, we run it as a pair with a keyframe through Endo3R. The network predicts both images, so it also
redraws the keyframe. We saved the keyframe's 3D at frame 0's size, so fitting the redrawn keyframe to it tells us how
much to scale the new frame. We do this with up to three keyframes, in both orders, and combine the results. Keyframes
closer to frame 0 count more, because every hand-over between keyframes adds a little error. A new frame that overlaps
less than 60% with its keyframes becomes a keyframe itself.

It runs at about 10 frames per second on one RTX 4090.

## Results

Video AbsRel is Endo3R's official metric. It's the average error of each pixel's depth as a fraction of the true depth,
after fitting one scale to the whole video. Drift SD measures how much the scale changes over a video. Lower is better for both. We score every frame of every
test video.

| Method | SCARED test, video AbsRel | SCARED test, drift SD | Hamlyn, video AbsRel | Hamlyn, drift SD |
|---|---|---|---|---|
| Endo3R, reported in its paper | 0.124 | – | 0.170 | – |
| Endo3R, released checkpoint | 0.156 | 0.150 | 0.299 | 0.251 |
| **Keyframe registration (ours)** | **0.068** | **0.053** | **0.206** | **0.156** |

On SCARED test, keyframe registration more than halves Endo3R's error. On Hamlyn, which Endo3R never trained on, it
cuts the error by about a third. We couldn't get Endo3R's reported numbers with its released code, so we compare
against the released checkpoint run on our machine.

![Scale over time on three SCARED test videos](assets/scale_over_time.png)

*1× is the perfect, consistent scale. You can see
that Endo3R's scale varies a lot.*

<img src="assets/per_video.png" alt="Error per video" width="480">

*Error on each test video. Points below the line are videos where keyframe registration is better. You can see
that 27 of the 30 videos perform better.*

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
