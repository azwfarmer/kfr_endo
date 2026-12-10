"""The test videos, with frames prepared as in Endo3R's evaluation."""
from collections.abc import Sequence

import numpy as np
import torch

from kfr import DATA
from dust3r.datasets.base.base_stereo_view_dataset import BaseStereoViewDataset
from dust3r.datasets.utils.transforms import ImgNorm
from dust3r.utils.image import imread_cv2

SIZE = (320, 256)  # network input (width, height)


def crop_resize(image, depth):
    """Endo3R's rescale and centre crop to SIZE. Returns a PIL image and a depth map."""
    H, W = depth.shape
    K = np.array([[1, 0, W // 2], [0, 1, H // 2], [0, 0, 1]], np.float32)
    return BaseStereoViewDataset._crop_resize_if_necessary(None, image, depth, K, SIZE)[:2]


class Video(Sequence):
    """One video: indexing gives a frame as an Endo3R view; `images` and `depths` are the image and GT files."""

    def __init__(self, name, image_dir, depth_dir):
        self.name = name
        self.images = sorted(p for p in image_dir.iterdir() if p.suffix in ('.png', '.jpg'))
        self.depths = sorted(depth_dir.glob('*.png'))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        image = imread_cv2(str(self.images[i]))
        image, _ = crop_resize(image, np.ones(image.shape[:2], np.float32))
        return dict(img=ImgNorm(image)[None].cuda(), origin_img=torch.from_numpy(np.array(image))[None],
                    true_shape=torch.tensor([SIZE[::-1]], dtype=torch.int32))


def load_videos(dataset, names=None):
    """SCARED: datasets 8-9, keyframes 0-3. Hamlyn: all rectified videos (left view)."""
    if dataset == 'scared':
        videos = [Video(f'{d.parent.name}_{d.name}', d / 'data' / 'left_rectified', d / 'data' / 'depthmap_rectified')
                  for d in sorted((DATA / 'scared').glob('dataset_[89]/keyframe_[0-3]'))]
    else:
        videos = [Video(d.name, d / 'image01', d / 'depth01') for d in sorted((DATA / 'hamlyn').glob('rectified??'))]
    if not videos:
        raise SystemExit(f'no videos found in {DATA / dataset}')
    unknown = set(names or ()) - {v.name for v in videos}
    if unknown:
        raise SystemExit(f'not in {DATA / dataset}: {", ".join(sorted(unknown))}')
    return [v for v in videos if names is None or v.name in names]
