import numpy as np
import math
import torch
import torch.nn.functional as F
import typing


def hdist(H: torch.Tensor, pts_matches: torch.Tensor):
    '''Function, calculates one-way reprojection error
    
    Return:
        torch.Tensor: per-correspondence Eucledian squared error


    Shape:
        - Input :math:`(3, 3)`, :math:`(B, 4)`
        - Output: :math:`(B, 1)`
    '''
    N = pts_matches.shape[0]
    pts1 = pts_matches[:, :2]  # (N, 2) source points
    pts2 = pts_matches[:, 2:]  # (N, 2) target points

    ones = torch.ones(N, 1, dtype=pts_matches.dtype, device=pts_matches.device)
    pts1_h = torch.cat([pts1, ones], dim=1)  # (N, 3) homogeneous

    # Project: (3,3) @ (3,N) -> (3,N)
    proj = (H @ pts1_h.T).T  # (N, 3)
    proj_e = proj[:, :2] / proj[:, 2:3].clamp(min=1e-8)  # (N, 2)

    dist = ((proj_e - pts2) ** 2).sum(dim=1, keepdim=True)  # (N, 1) squared pixel dist
    return dist


def sample(pts_matches: torch.Tensor, num: int=4):
    '''Function, which draws random sample from pts_matches
    
    Return:
        torch.Tensor:

    Args:
        pts_matches: torch.Tensor: 2d tensor
        num (int): number of correspondences to sample

    Shape:
        - Input :math:`(B, 4)`
        - Output: :math:`(num, 4)`
    '''
    idx = torch.randperm(pts_matches.shape[0], device=pts_matches.device)[:num]
    return pts_matches[idx]



def getH(min_sample):
    '''Function, which estimates homography from minimal sample
    Return:
        torch.Tensor:

    Args:
        min_sample: torch.Tensor: 2d tensor

    Shape:
        - Input :math:`(B, 4)`
        - Output: :math:`(3, 3)`
    '''
    N = min_sample.shape[0]  # should be 4
    dtype = min_sample.dtype
    device = min_sample.device

    # Collinearity check: for all C(N,3)=4 triplets of source points,
    # compute the signed triangle area via the cross product.
    # If any triplet is collinear the homography is degenerate → return None.
    pts = min_sample[:, :2]  # source points only (destination has the same issue)
    from itertools import combinations
    for i, j, k in combinations(range(N), 3):
        ax, ay = pts[i, 0] - pts[k, 0], pts[i, 1] - pts[k, 1]
        bx, by = pts[j, 0] - pts[k, 0], pts[j, 1] - pts[k, 1]
        area = ax * by - ay * bx          # twice the signed area
        if abs(area.item()) < 1.0:        # threshold in px² (< 1 px² area)
            return None

    # Build 2N x 9 constraint matrix
    C = torch.zeros(2 * N, 9, dtype=dtype, device=device)
    for i in range(N):
        x,  y  = min_sample[i, 0], min_sample[i, 1]
        xp, yp = min_sample[i, 2], min_sample[i, 3]
        C[2*i]   = torch.stack([-x, -y, torch.tensor(-1., dtype=dtype, device=device),
                                 torch.tensor(0., dtype=dtype, device=device),
                                 torch.tensor(0., dtype=dtype, device=device),
                                 torch.tensor(0., dtype=dtype, device=device),
                                 xp*x, xp*y, xp])
        C[2*i+1] = torch.stack([torch.tensor(0., dtype=dtype, device=device),
                                 torch.tensor(0., dtype=dtype, device=device),
                                 torch.tensor(0., dtype=dtype, device=device),
                                 -x, -y, torch.tensor(-1., dtype=dtype, device=device),
                                 yp*x, yp*y, yp])

    # Null-space via SVD: h is the right singular vector for smallest singular value
    _, _, Vh = torch.linalg.svd(C)
    h = Vh[-1]  # (9,)
    H = h.reshape(3, 3)

    # Degenerate check
    if abs(H[2, 2].item()) < 1e-8:
        return None

    H_norm = H / H[2, 2]
    return H_norm


def nsamples(n_inl: int, num_tc: int, sample_size: int, conf: float):
    if n_inl == 0 or num_tc == 0:
        return 0
    inl_ratio = n_inl / num_tc
    if inl_ratio >= 1.0:
        return 1
    eps = 1e-10
    return int(math.log(max(1.0 - conf, eps)) /
               math.log(max(1.0 - inl_ratio ** sample_size, eps))) + 1
    


def ransac_h(pts_matches: torch.Tensor, th: float = 4.0, conf: float = 0.99, max_iter:int = 1000):
    '''Function, which robustly estimates homography from noisy correspondences
    
    Return:
        torch.Tensor: per-correspondence Eucledian squared error

    Args:
        pts_matches: torch.Tensor: 2d tensor
        th (float): pixel threshold for correspondence to be counted as inlier
        conf (float): confidence
        max_iter (int): maximum iteration, overrides confidence
        
    Shape:
        - Input  :math:`(B, 4)`
        - Output: :math:`(3, 3)`,   :math:`(B, 1)`
    '''
    N = pts_matches.shape[0]
    if N < 4:
        return torch.eye(3), torch.zeros(N, 1, dtype=torch.bool)

    Hbest = torch.eye(3, dtype=pts_matches.dtype, device=pts_matches.device)
    best_inl = torch.zeros(N, 1, dtype=torch.bool, device=pts_matches.device)
    best_n_inl = 0
    current_max_iter = max_iter
    it = 0

    while it < current_max_iter:
        min_sample = sample(pts_matches, 4)
        H = getH(min_sample)
        if H is None:
            it += 1
            continue

        dist = hdist(H, pts_matches)       # (N, 1) squared distances
        inl = dist < (th ** 2)             # (N, 1) bool
        n_inl = int(inl.sum().item())

        if n_inl > best_n_inl:
            best_n_inl = n_inl
            Hbest = H
            best_inl = inl
            new_max = nsamples(n_inl, N, 4, conf)
            current_max_iter = min(max_iter, new_max)

        it += 1

    return Hbest, best_inl




