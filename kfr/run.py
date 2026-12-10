"""Predict depth for the test videos.

    python -m kfr.run --dataset scared                      keyframe registration
    python -m kfr.run --dataset scared --method endo3r      the Endo3R baseline

Writes outputs/<method>/<dataset>/<video>/<frame>.npy. Finished videos are skipped.
"""
import argparse
import time

import numpy as np

from kfr import OUTPUTS
from kfr.data import load_videos
from kfr.endo3r import endo3r, load_model
from kfr.registration import keyframe_registration

METHODS = {'kfr': keyframe_registration, 'endo3r': endo3r}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True, choices=['scared', 'hamlyn'])
    parser.add_argument('--method', default='kfr', choices=list(METHODS))
    parser.add_argument('--videos', nargs='+', help='only these videos, e.g. rectified01 or dataset_8_keyframe_0')
    args = parser.parse_args()
    model = load_model()
    for video in load_videos(args.dataset, args.videos):
        out = OUTPUTS / args.method / args.dataset / video.name
        if out.exists():
            print(f'{video.name}: done already', flush=True)
            continue
        partial = out.with_name(out.name + '.partial')
        partial.mkdir(parents=True, exist_ok=True)
        start = time.time()
        for image, depth in zip(video.images, METHODS[args.method](model, video)):
            np.save(partial / f'{image.stem}.npy', depth)
        partial.rename(out)
        print(f'{video.name}: {len(video)} frames, {len(video) / (time.time() - start):.1f} fps', flush=True)


if __name__ == '__main__':
    main()
