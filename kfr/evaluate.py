"""Score the predictions of kfr.run.

    python -m kfr.evaluate --dataset scared

AbsRel: absolute relative depth error after one median scale per video (Endo3R's protocol), averaged over videos
weighted by their frames. drift SD: standard deviation over a video's frames of the log of the per-frame median scale,
averaged over videos.
"""
import argparse
from multiprocessing import Pool

import cv2
import numpy as np

from kfr import OUTPUTS
from kfr.data import SIZE, crop_resize, load_videos


def black_border(image):
    """Black pixels connected to the image edge (left over from rectification)."""
    _, labels = cv2.connectedComponents((image.max(axis=2) <= 10).astype(np.uint8), connectivity=8)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, edge[edge != 0])


def load_gt(dataset, depth_path, image_path):
    """Ground-truth depth at SIZE, 0 where invalid."""
    raw = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    depth = raw.astype(np.float32) / 1000
    if dataset == 'scared':
        return cv2.resize(depth, SIZE, interpolation=cv2.INTER_NEAREST)
    image = cv2.imread(str(image_path))
    depth[(raw == 65535) | black_border(image)] = 0
    return crop_resize(image, depth)[1]


def score(job):
    """(frames scored, AbsRel, drift SD) of one video. Frames with a non-finite prediction are left out."""
    dataset, method, video = job
    frames, gts, preds = 0, [], []
    for image_path, depth_path in zip(video.images, video.depths, strict=True):
        pred = np.load(OUTPUTS / method / dataset / video.name / f'{depth_path.stem}.npy')
        if not np.isfinite(pred).all():
            continue
        frames += 1
        gt = load_gt(dataset, depth_path, image_path)
        if (gt > 0).any():
            gts.append(gt[gt > 0])
            preds.append(pred[gt > 0])
    scale = np.median(np.concatenate(gts)) / np.median(np.concatenate(preds))
    abs_rel = np.mean([np.mean(np.abs(g - np.clip(p * scale, 1e-4, 100)) / g) for g, p in zip(gts, preds)], dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        log_scales = np.log([np.median(g) / np.median(p) for g, p in zip(gts, preds)])
    return frames, abs_rel, log_scales[np.isfinite(log_scales)].std()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, choices=['scared', 'hamlyn'])
    parser.add_argument('--methods', nargs='+', default=['endo3r', 'kfr'], choices=['endo3r', 'kfr'])
    parser.add_argument('--videos', nargs='+', help='only these videos')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    videos = load_videos(args.dataset, args.videos)
    missing = [f'{m}/{v.name}' for m in args.methods for v in videos
               if not (OUTPUTS / m / args.dataset / v.name).exists()]
    if missing:
        raise SystemExit(f'no predictions for {", ".join(missing)}: use kfr.run, or choose --methods and --videos')
    with Pool(args.workers) as pool:
        scores = pool.map(score, [(args.dataset, m, v) for m in args.methods for v in videos], chunksize=1)
    scores = np.array(scores).reshape(len(args.methods), len(videos), 3)
    for method, (frames, abs_rel, drift) in zip(args.methods, scores.transpose(0, 2, 1)):
        print(f'\n{method:<24}{"frames":>8}{"AbsRel":>10}{"drift SD":>10}')
        for video, n, a, d in zip(videos, frames, abs_rel, drift):
            print(f'{video.name:<24}{n:>8.0f}{a:>10.4f}{d:>10.4f}')
        print(f'{"all":<24}{frames.sum():>8.0f}{np.average(abs_rel, weights=frames):>10.4f}{drift.mean():>10.4f}')


if __name__ == '__main__':
    main()
