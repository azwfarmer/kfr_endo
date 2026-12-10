"""The baseline: the released Endo3R and its online loop with the feature memory."""
import os
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

from kfr import CHECKPOINTS
from dust3r.model import Endo3R, SpatialTempralMemory
from dust3r.post_process import estimate_focal_knowing_depth

os.environ.setdefault('TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD', '1')  # the released checkpoints contain argparse objects
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='Environment variable TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD')

PNP_THREADS = 8


def load_model():
    model = Endo3R(dus3r_name=str(CHECKPOINTS / 'DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth'))
    model.load_state_dict(torch.load(CHECKPOINTS / 'endo3r.pth', map_location='cpu')['model'])
    return model.cuda().eval()


class Memory(SpatialTempralMemory):
    """Endo3R's memory with a NaN guard. The memory read drops attention weights below a threshold and renormalises;
    a query with all its weights below the threshold becomes 0/0, and the NaN then spreads through the memory. Such
    queries use their full attention instead. All others are read as released."""

    def memory_read(self, feat, res=True):
        out = super().memory_read(feat, res)
        empty = out.isnan().any(-1, keepdim=True)
        if empty.any():
            threshold, self.attn_thresh = self.attn_thresh, 0
            out = torch.where(empty, super().memory_read(feat, res), out)
            self.attn_thresh = threshold
        return out


def depth_axis(points, K):
    """Camera pose of a global pointmap (H,W,3) by PnP-RANSAC, with the settings of Endo3R's demo. Returns the row
    (r, t) of the world-to-camera matrix that gives depth = r . point + t."""
    H, W, _ = points.shape
    pixels = np.stack(np.meshgrid(np.arange(W), np.arange(H)), axis=-1).reshape(-1, 2).astype(np.float32)
    ok, rotation, translation, _ = cv2.solvePnPRansac(points.reshape(-1, 3), pixels, K, np.zeros(4, np.float32),
                                                      iterationsCount=100, reprojectionError=2)
    return np.append(cv2.Rodrigues(rotation)[0][2], translation[2]) if ok else np.full(4, np.nan)


@torch.no_grad()
def endo3r(model, video):
    """Yields the depth map (H,W) of every frame. PnP runs in threads while the network goes on."""
    memory = Memory(model.norm_q, model.norm_k, model.norm_v)
    memory.sf_model.cuda()
    pool, pending = ThreadPoolExecutor(PNP_THREADS), deque()

    def submit(points):
        pending.append((points, pool.submit(depth_axis, points[0].cpu().numpy(), K)))

    def next_depth():
        points, axis = pending.popleft()
        axis = torch.tensor(axis.result(), dtype=torch.float32, device='cuda')
        return ((points * axis[:3]).sum(-1) + axis[3])[0].cpu().numpy()

    feat1 = feat2 = pos1 = pos2 = shape1 = shape2 = key2 = stored_view = stored_points = None
    view2 = video[0]
    for i in range(len(video) - 1):
        view1, view2 = view2, video[i + 1]
        feat1, feat2, pos1, pos2, shape1, shape2 = model.encode_frames(view1, view2, feat1, feat2, pos1, pos2,
                                                                       shape1, shape2)
        dec1, dec2 = model.decode(feat1 if key2 is None else memory.memory_read(key2), pos1, feat2, pos2)
        key1 = model.encode_feat_key(feat1, dec1[-1], 1)
        key2 = model.encode_feat_key(feat2, dec2[-1], 2)
        res1 = model.downstream_head(dec1, shape1, 1)
        res2 = model.downstream_head(dec2, shape2, 2)
        value = model.encode_cur_value(res1, dec1, pos1, shape1) + key1
        points = res1['pts3d']
        memory.add_mem_check(key1, value, index=i, ref_view=stored_view, cur_view=view1, ref_pointmap=stored_points,
                             cur_pts3d=points, cur_conf=res1['conf'])
        if memory.spatial_buffer[-1] == i:  # frame i entered the spatial memory
            stored_view, stored_points = view1, points
        if i == 0:
            _, H, W, _ = points.shape
            focal = float(estimate_focal_knowing_depth(points.cpu(), torch.tensor((W / 2, H / 2)),
                                                       focal_mode='weiszfeld'))
            K = np.array([[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]], np.float32)
            yield points[0, ..., 2].cpu().numpy()
        else:
            submit(points)
        if len(pending) > 2 * PNP_THREADS:
            yield next_depth()
    submit(res2['pts3d'])
    while pending:
        yield next_depth()
    pool.shutdown()
