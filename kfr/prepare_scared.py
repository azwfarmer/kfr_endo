"""Extract the SCARED test videos (datasets 8-9, keyframes 0-3): rectified left images and their depth maps.

    python -m kfr.prepare_scared

Reads data/scared/dataset_8.zip and dataset_9.zip and writes, next to them,
dataset_<d>/keyframe_<k>/data/{left_rectified,depthmap_rectified}/<frame>.png (depth: uint16, millimetres x 256).
Finished videos are skipped.
"""
import argparse
import re
import tarfile
import tempfile
import zipfile
from itertools import product
from multiprocessing import Pool

import cv2
import numpy as np

from kfr import DATA

W, H = 1280, 1024


def rectify(calibration):
    """Rotation and camera matrix of the rectified left camera, and the maps that rectify its images."""
    fs = cv2.FileStorage(calibration, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    M1, D1, M2, D2, R, T = (fs.getNode(k).mat() for k in ('M1', 'D1', 'M2', 'D2', 'R', 'T'))
    R1, _, P1, *_ = cv2.stereoRectify(M1, D1, M2, D2, (W, H), R.astype(float), T.astype(float).reshape(3, 1), alpha=-1)
    maps = cv2.initUndistortRectifyMap(M1, D1, R1, P1, (W, H), cv2.CV_32FC1)
    return R1, P1[:, :3], cv2.convertMaps(*maps, cv2.CV_16SC2)  # fixed point: the same images from OpenCV 4 and 5


def rectified_depth(points, R, K):
    """Depth map of the scene points (N,3) in the rectified left camera."""
    points = points.astype(float) @ R.T
    uv = points @ K.T
    u, v = np.round(uv[:, :2] / uv[:, 2:]).T
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    depth = np.zeros((H, W))
    depth[v[inside].astype(int), u[inside].astype(int)] = points[inside, 2] * 256
    depth[depth > 65535] = 0
    return depth.astype(np.uint16)


def extract(video):
    d, k = video
    name = f'dataset_{d}/keyframe_{k}'
    out = DATA / 'scared' / name / 'data'
    if out.exists():
        return
    partial = out.with_name('data.partial')
    for folder in ('left_rectified', 'depthmap_rectified'):
        (partial / folder).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(DATA / 'scared' / f'dataset_{d}.zip') as archive:
        R, K, maps = rectify(archive.read(f'{name}/endoscope_calibration.yaml').decode())
        frames = 0
        with archive.open(f'{name}/data/scene_points.tar.gz') as f, tarfile.open(fileobj=f, mode='r|gz') as tar:
            for member in tar:
                frame = int(re.sub(r'\D', '', member.name))
                tiff = np.frombuffer(tar.extractfile(member).read(), np.uint8)
                points = cv2.imdecode(tiff, cv2.IMREAD_UNCHANGED)[:H, :, ::-1].reshape(-1, 3)  # left view, as x, y, z
                points = points[np.isfinite(points).all(1) & (points[:, 2] != 0)]
                cv2.imwrite(str(partial / 'depthmap_rectified' / f'{frame:06d}.png'), rectified_depth(points, R, K))
                frames += 1
        with tempfile.TemporaryDirectory() as tmp:
            capture = cv2.VideoCapture(archive.extract(f'{name}/data/rgb.mp4', tmp))
            for frame in range(frames):
                left = capture.read()[1][:H]  # the right view is stacked below
                left = cv2.remap(left, *maps, cv2.INTER_LINEAR)
                cv2.imwrite(str(partial / 'left_rectified' / f'{frame:06d}.png'), left)
    partial.rename(out)
    print(f'{name}: {frames} frames', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=4)
    with Pool(parser.parse_args().workers) as pool:
        pool.map(extract, product((8, 9), range(4)), chunksize=1)


if __name__ == '__main__':
    main()
