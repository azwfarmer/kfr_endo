"""Keyframe registration: online depth from the released Endo3R weights without its feature memory.

Endo3R regresses the size of every new frame from features, and nothing ties that size to what was reconstructed
before, so its depth scale drifts along a video. Keyframe registration uses Endo3R's encoder, decoders and heads as
they are, but decodes each frame t in memory-free two-image passes against stored keyframes r, and measures the size
of the frame on their stored geometry. Every pass predicts the pixels of both images in the camera of the first one:

    order A: (t, r) -> X_t, X_r|t        order B: (r, t) -> X_r, X_t|r

A similarity fit of the keyframe's predicted points to its stored global points (the same pixels, so no matching is
needed) carries the pass, and frame t with it, into the global frame, which frame 0 fixes. The two orders swap the
roles of the two heads, so averaging their log sizes cancels a size offset between the heads. The sizes from several
keyframes are fused by inverse variance. A keyframe stores the variance of its own size, 0 for frame 0, so short paths
back to frame 0 weigh more than long chains. Depth is the fused scale times the depth of the frame's own pointmap.
"""
import math
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

MAX_REFS = 3            # keyframes a frame is registered to
MIN_COVISIBILITY = 0.2  # with the previous frame, for a keyframe to be tried (the latest always is)
MIN_OVERLAP = 0.3       # with the new frame, for a keyframe to be used
MAX_RESIDUAL = 0.1      # relative fit residual up to which a registration is trusted
KEYFRAME_OVERLAP = 0.6  # a frame that overlaps the keyframes it used by less becomes a keyframe
TRANSFER_SD = 0.01      # SD (log size) of one registration
OVERLAP_SD = 0.05       # additional SD at zero overlap
RESIDUAL_SD = 1.0       # additional SD per unit of fit residual, for rescued frames
LOST_VAR = 1.0          # additional variance of a frame placed through the previous frame
STRIDE = 4              # pixel stride of the fits
FIT_ROUNDS = 5          # reweighting rounds of the robust fit


@dataclass
class Frame:
    """A placed frame. A point x in its camera is s R x + T in the global frame."""
    tokens: tuple         # encoder output: features, positions, image shape
    points: torch.Tensor  # global pointmap (1,H,W,3)
    conf: torch.Tensor    # confidence (1,H,W)
    var: float            # variance of the log size
    s: torch.Tensor
    R: torch.Tensor
    T: torch.Tensor
    fov: tuple            # tangents of the half field of view (x, y)


# ------------------------------------------------------------------------------------------------ similarity fits

def transform(s, R, T, X):
    """s R x + T for points X (B,N,3)."""
    return s[:, None, None] * torch.einsum('bij,bnj->bni', R, X) + T[:, None]


def fit_similarity(X, Y, w, symmetric=False):
    """Weighted similarity (s, R, T) of X to Y, (B,N,3) each. The scale is the least-squares one, or with `symmetric`
    the ratio of the RMS spreads: least squares is biased low under noise in X, which would compound over keyframes."""
    w = w / w.sum(-1, keepdim=True)
    mean_x, mean_y = (w[..., None] * X).sum(1), (w[..., None] * Y).sum(1)
    Xc, Yc = X - mean_x[:, None], Y - mean_y[:, None]
    U, D, Vh = torch.linalg.svd(torch.einsum('bn,bni,bnj->bij', w, Yc, Xc))
    sign = torch.ones_like(D)
    sign[:, 2] = torch.sign(torch.linalg.det(U) * torch.linalg.det(Vh))
    R = U @ torch.diag_embed(sign) @ Vh
    var_x, var_y = (w * (Xc ** 2).sum(-1)).sum(-1), (w * (Yc ** 2).sum(-1)).sum(-1)
    s = torch.sqrt(var_y / var_x) if symmetric else (D * sign).sum(-1) / var_x
    return s, R, mean_y - s[:, None] * torch.einsum('bij,bj->bi', R, mean_x)


def weighted_median(x, w):
    x, order = torch.sort(x, dim=-1)
    cumulative = torch.cumsum(torch.gather(w, -1, order), -1)
    k = torch.searchsorted(cumulative, 0.5 * cumulative[:, -1:].contiguous()).clamp_max(x.shape[-1] - 1)
    return torch.gather(x, -1, k).squeeze(-1)


def spread(X, w):
    """Weighted mean squared distance of the points X (B,N,3) from their centroid."""
    w = w / w.sum(-1, keepdim=True)
    centroid = (w[..., None] * X).sum(1, keepdim=True)
    return (w * ((X - centroid) ** 2).sum(-1)).sum(-1)


def log_size(X, w):
    return 0.5 * torch.log(spread(X, w))


def robust_similarity(X, Y, w):
    """Similarity of X to Y with Cauchy reweighting. Returns s, R, T and the median residual relative to the size
    of Y."""
    def residuals(fit):
        r = (transform(*fit, X) - Y).norm(dim=-1)
        return r, weighted_median(r, w)

    w_fit = w
    for _ in range(FIT_ROUNDS):
        r, median = residuals(fit_similarity(X, Y, w_fit))
        w_fit = w / (1 + (r / (2.5 * median[:, None]).clamp_min(1e-12)) ** 2)
    fit = fit_similarity(X, Y, w_fit, symmetric=True)
    return *fit, residuals(fit)[1] / torch.sqrt(spread(Y, w_fit))


# -------------------------------------------------------------------------------------------------- co-visibility

def field_of_view(X):
    """Tangents of the half field of view of a pointmap (H,W,3) in its own camera."""
    X = X.double().reshape(-1, 3)
    return tuple(float(torch.quantile(X[:, i].abs() / X[:, 2].clamp_min(1e-9), 0.98)) for i in (0, 1))


def visible_share(a, b):
    """Share of the points of frame a (on a sparse grid) inside the viewing cone of frame b."""
    points = a.points[0, 8::16, 8::16].reshape(-1, 3).double()
    x, y, z = ((points - b.T) @ b.R / b.s).unbind(-1)
    return float(((z > 0) & (x.abs() < b.fov[0] * z) & (y.abs() < b.fov[1] * z)).double().mean())


def choose_references(keyframes, previous):
    """The keyframes to register the next frame to: frame 0 if it is co-visible with the previous frame, the latest
    keyframe, then the most co-visible ones."""
    share = [min(visible_share(k, previous), visible_share(previous, k)) for k in keyframes]
    covisible = [i for i in range(len(keyframes)) if share[i] >= MIN_COVISIBILITY]
    order = [i for i in covisible if i == 0] + [len(keyframes) - 1] + sorted(covisible, key=lambda i: -share[i])
    return [keyframes[i] for i in list(dict.fromkeys(order))[:MAX_REFS]]


def overlap(X1, X2, tolerance=0.25):
    """Share of the second image's points X2 that the first image sees: they project into it and agree with its
    depth. X1, X2: (B,h,w,3) in the camera of the first image."""
    B, h, w, _ = X1.shape
    z1, z2 = X1[..., 2].clamp_min(1e-9), X2[..., 2]
    u = torch.arange(w, device=X1.device, dtype=X1.dtype) - (w - 1) / 2
    focals = (u * z1 / X1[..., 0])[..., u.abs() > w / 8].reshape(B, -1)  # 0/0 towards the centre column
    focal = torch.stack([f[torch.isfinite(f) & (f > 0)].median() for f in focals])[:, None, None]
    col = (focal * X2[..., 0] / z2.clamp_min(1e-9) + (w - 1) / 2).round().long()
    row = (focal * X2[..., 1] / z2.clamp_min(1e-9) + (h - 1) / 2).round().long()
    inside = torch.isfinite(focal) & (z2 > 0) & (col >= 0) & (col < w) & (row >= 0) & (row < h)
    index = row.clamp(0, h - 1) * w + col.clamp(0, w - 1)
    seen = torch.gather(z1.reshape(B, -1), 1, index.reshape(B, -1)).reshape(B, h, w)
    return (inside & ((z2 - seen).abs() <= tolerance * seen)).double().mean((1, 2))


# --------------------------------------------------------------------------------------------------- registration

def decode_pair(model, tokens1, tokens2):
    """Endo3R's memory-free pass. Returns pointmap and confidence of both images, in the camera of the first."""
    (feat1, pos1, shape1), (feat2, pos2, shape2) = tokens1, tokens2
    dec1, dec2 = model.decode(feat1, pos1, feat2, pos2)
    res1, res2 = model.downstream_head(dec1, shape1, 1), model.downstream_head(dec2, shape2, 2)
    return res1['pts3d'], res1['conf'], res2['pts3d'], res2['conf']


def register(model, tokens, refs):
    """Decode a frame against every reference in both orders and fit each reference to its stored points. Returns,
    per reference, the log size of the frame in the global frame, the variances of the registration and of the
    reference itself, the fit residual, the overlap, and the order-A pointmap and fit that `place` needs."""
    m = len(refs)
    new = [x.expand(m, *x.shape[1:]) for x in tokens]
    old = [torch.cat(x) for x in zip(*(r.tokens for r in refs))]
    X1, C1, X2, C2 = decode_pair(model, [torch.cat(x) for x in zip(new, old)], [torch.cat(x) for x in zip(old, new)])

    def sample(x):
        return x[:, ::STRIDE, ::STRIDE].double()

    def weight(conf):
        return torch.log(sample(conf)).clamp_min(1e-3).reshape(len(conf), -1)

    x1, x2 = sample(X1), sample(X2)
    shared = torch.minimum(overlap(x1[:m], x2[:m]), overlap(x1[m:], x2[m:]))
    (new_a, old_b), (old_a, new_b) = x1.reshape(2, m, -1, 3), x2.reshape(2, m, -1, 3)
    stored = sample(torch.cat([r.points for r in refs])).reshape(m, -1, 3)
    w_stored = weight(torch.cat([r.conf for r in refs]))
    w_new = weight(C1[:m]).mean(0, keepdim=True).expand(m, -1)
    s, R, T, residual_a = robust_similarity(old_a, stored, weight(C2[:m]) * w_stored)
    s_b, _, _, residual_b = robust_similarity(old_b, stored, weight(C1[m:]) * w_stored)
    size_a = torch.log(s) + log_size(new_a, w_new)
    size_b = torch.log(s_b) + log_size(new_b, w_new)
    return SimpleNamespace(
        size=0.5 * (size_a + size_b), residual=torch.maximum(residual_a, residual_b), overlap=shared,
        var=TRANSFER_SD ** 2 + (0.5 * (size_b - size_a)) ** 2 + (OVERLAP_SD * (1 - shared)) ** 2,
        var_ref=torch.tensor([r.var for r in refs], dtype=torch.float64, device=s.device),
        points=X1[:m], conf=C1[:m], sampled=new_a, weight=w_new, size_a=size_a, s=s, R=R, T=T)


def place(tokens, reg, used, var_reg):
    """Fuse the log sizes from the references `used` (bool mask), whose registrations have variance `var_reg`, and
    place the frame with the pointmap of the heaviest reference, rescaled about its centroid to the fused size. The
    references descend from the same frames, so their own errors are taken as one common error and do not average
    down; the errors of the registrations are independent and do. Returns the frame and its depth map."""
    i = used.nonzero()[:, 0]
    w = 1 / (reg.var_ref[i] + var_reg[i])
    w = w / w.sum()
    size = (w * reg.size[i]).sum()
    var = (w * torch.sqrt(reg.var_ref[i])).sum() ** 2 + (w ** 2 * var_reg[i]).sum()
    best = int(i[torch.argmax(w)])
    X, R = reg.points[best:best + 1], reg.R[best:best + 1]
    s = reg.s[best] * torch.exp(size - reg.size_a[best])
    w_points = reg.weight[best] / reg.weight[best].sum()
    centroid = (w_points[:, None] * reg.sampled[best]).sum(0, keepdim=True)
    rotated = torch.einsum('bij,bj->bi', R, centroid)
    T = reg.s[best] * rotated + reg.T[best] - s * rotated
    points = transform(s[None], R, T, X.double().reshape(1, -1, 3)).reshape(X.shape).float()
    frame = Frame(tokens, points, reg.conf[best:best + 1], float(var), s, R[0], T[0], field_of_view(X[0]))
    return frame, (s * X[0, ..., 2].double()).float()


@torch.no_grad()
def keyframe_registration(model, video):
    """Yields the depth map (H,W) of every frame."""
    tokens = model.encode_image(video[0])
    points, conf, _, _ = decode_pair(model, tokens, model.encode_image(video[1]))
    s, R, T = (x.double().cuda() for x in (torch.ones(()), torch.eye(3), torch.zeros(3)))
    previous = Frame(tokens, points, conf, 0.0, s, R, T, field_of_view(points[0]))
    keyframes = [previous]
    yield points[0, ..., 2].cpu().numpy()

    for t in range(1, len(video)):
        tokens = model.encode_image(video[t])
        reg = register(model, tokens, choose_references(keyframes, previous))
        usable = (reg.overlap >= MIN_OVERLAP) & torch.isfinite(reg.size + reg.residual)
        trusted = usable & (reg.residual < MAX_RESIDUAL)
        if trusted.any():
            frame, depth = place(tokens, reg, trusted, reg.var)
            is_keyframe = reg.overlap[trusted].max() < KEYFRAME_OVERLAP
        elif usable.any():  # rescue: stay on the keyframes, each weighted down by its fit residual
            frame, depth = place(tokens, reg, usable, reg.var + (RESIDUAL_SD * reg.residual) ** 2)
            is_keyframe = reg.overlap[usable].max() < KEYFRAME_OVERLAP
        else:  # no keyframe overlaps: go through the previous frame
            reg = register(model, tokens, [previous])
            frame, depth = place(tokens, reg, torch.ones_like(reg.overlap, dtype=torch.bool), reg.var)
            frame.var += LOST_VAR
            is_keyframe = True
        if not (torch.isfinite(depth).all() and math.isfinite(frame.var)):
            yield np.full(depth.shape, np.nan, np.float32)
            continue
        previous = frame
        if is_keyframe:
            keyframes.append(frame)
        yield depth.cpu().numpy()
