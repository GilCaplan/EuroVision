import math
import torch
import torch.nn.functional as F
from typing import Tuple
from imagefiltering import * 
from local_detector import *


def affine_from_location(b_ch_d_y_x: torch.Tensor)-> Tuple[torch.Tensor, torch.Tensor]:
    r"""Computes transformation matrix A which transforms point in homogeneous coordinates from canonical coordinate system into image
    from keypoint location (output of scalespace_harris or scalespace_hessian)
    Return:
        torch.Tensor: affine tranformation matrix

    Shape:
        - Input :math:`(B, 5)`
        - Output: :math:`(B, 3, 3)`, :math:`(B, 1)`

    """
    N = b_ch_d_y_x.size(0)
    A = torch.eye(3, dtype=b_ch_d_y_x.dtype, device=b_ch_d_y_x.device).unsqueeze(0).repeat(N, 1, 1)
    img_idxs = b_ch_d_y_x[:, 0].long()

    scale = b_ch_d_y_x[:, 2]
    y = b_ch_d_y_x[:, 3]
    x = b_ch_d_y_x[:, 4]

    A[:, 0, 0] = scale
    A[:, 1, 1] = scale
    A[:, 0, 2] = x
    A[:, 1, 2] = y

    return A, img_idxs


def affine_from_location_and_orientation(b_ch_d_y_x: torch.Tensor,
                                         ori: torch.Tensor)-> Tuple[torch.Tensor, torch.Tensor]:
    r"""Computes transformation matrix A which transforms point in homogeneous coordinates from canonical coordinate system into image
    from keypoint location (output of scalespace_harris or scalespace_hessian). Ori - orientation angle in radians
    Return:
        torch.Tensor: affine tranformation matrix

    Shape:
        - Input :math:`(B, 5)`, :math:`(B, 1)
        - Output: :math:`(B, 3, 3)`, :math:`(B, 1)`

    """
    N = b_ch_d_y_x.size(0)
    A = torch.eye(3, dtype=b_ch_d_y_x.dtype, device=b_ch_d_y_x.device).unsqueeze(0).repeat(N, 1, 1)
    img_idxs = b_ch_d_y_x[:, 0].long()

    scale = b_ch_d_y_x[:, 2]
    y = b_ch_d_y_x[:, 3]
    x = b_ch_d_y_x[:, 4]
    angle = ori[:, 0]

    cos_a = torch.cos(angle)
    sin_a = torch.sin(angle)

    # A = [[sigma, 0, x], [0, sigma, y], [0, 0, 1]] @ [[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]]
    A[:, 0, 0] = scale * cos_a
    A[:, 0, 1] = scale * sin_a
    A[:, 0, 2] = x
    A[:, 1, 0] = -scale * sin_a
    A[:, 1, 1] = scale * cos_a
    A[:, 1, 2] = y

    return A, img_idxs


def affine_from_location_and_orientation_and_affshape(b_ch_d_y_x: torch.Tensor,
                                                      ori: torch.Tensor,
                                                      aff_shape: torch.Tensor)-> Tuple[torch.Tensor, torch.Tensor]:
    r"""Computes transformation matrix A which transforms point in homogeneous coordinates from canonical coordinate system into image
    from keypoint location (output of scalespace_harris or scalespace_hessian)
    Return:
        torch.Tensor: affine tranformation matrix

    Shape:
        - Input :math:`(B, 5)`, :math:`(B, 1)`, :math:`(B, 3)`
        - Output: :math:`(B, 3, 3)`, :math:`(B, 1)`

    """
    N = b_ch_d_y_x.size(0)
    A = torch.eye(3, dtype=b_ch_d_y_x.dtype, device=b_ch_d_y_x.device).unsqueeze(0).repeat(N, 1, 1)
    img_idxs = b_ch_d_y_x[:, 0].long()

    scale = b_ch_d_y_x[:, 2]
    y = b_ch_d_y_x[:, 3]
    x = b_ch_d_y_x[:, 4]

    for i in range(N):
        s = scale[i].item()
        c11 = aff_shape[i, 0].item()
        c12 = aff_shape[i, 1].item()
        c22 = aff_shape[i, 2].item()

        C = torch.tensor([[c11, c12], [c12, c22]],
                         dtype=b_ch_d_y_x.dtype, device=b_ch_d_y_x.device)

        # C^{-1/2} via eigendecomposition
        eigvals, eigvecs = torch.linalg.eigh(C)
        eigvals = eigvals.clamp(min=1e-8)
        C_inv_half = eigvecs @ torch.diag(1.0 / torch.sqrt(eigvals)) @ eigvecs.T

        # Normalise by sqrt(det)
        det_val = torch.det(C_inv_half).abs().clamp(min=1e-8)
        C_inv_half_norm = C_inv_half / torch.sqrt(det_val)

        # A1 = sigma * inv(C_inv_half_norm)
        A1 = s * torch.linalg.inv(C_inv_half_norm)

        # Apply rotation
        angle = ori[i, 0]
        cos_a, sin_a = torch.cos(angle), torch.sin(angle)
        R = torch.tensor([[cos_a, sin_a], [-sin_a, cos_a]],
                         dtype=b_ch_d_y_x.dtype, device=b_ch_d_y_x.device)
        A1_rot = A1 @ R

        A[i, 0, 0] = A1_rot[0, 0]
        A[i, 0, 1] = A1_rot[0, 1]
        A[i, 0, 2] = x[i]
        A[i, 1, 0] = A1_rot[1, 0]
        A[i, 1, 1] = A1_rot[1, 1]
        A[i, 1, 2] = y[i]

    return A, img_idxs


def estimate_patch_dominant_orientation(x: torch.Tensor, num_angular_bins: int = 36):
    """Function, which estimates the dominant gradient orientation of the given patches, in radians.
    Zero angle points towards right.
    
    Args:
        x: (torch.Tensor) shape (B, 1, PS, PS)
        num_angular_bins: int, default is 36
    
    Returns:
        angles: (torch.Tensor) in radians shape [Bx1]
    """
    B, C, PS, _ = x.shape
    grads = spatial_gradient_first_order(x, 1.0)  # (B, C, 2, PS, PS)
    gx = grads[:, 0, 0, :, :]  # (B, PS, PS)
    gy = grads[:, 0, 1, :, :]

    mag = torch.sqrt(gx ** 2 + gy ** 2)
    ori = torch.atan2(gy, gx)  # [-pi, pi]

    # Gaussian weight centred on patch
    center = (PS - 1) / 2.0
    ys = torch.arange(PS, dtype=x.dtype, device=x.device)
    xs = torch.arange(PS, dtype=x.dtype, device=x.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    dist2 = (grid_x - center) ** 2 + (grid_y - center) ** 2
    gauss_w = torch.exp(-dist2 / (2.0 * (PS / 6.0) ** 2))

    w_mag = mag * gauss_w.unsqueeze(0)  # (B, PS, PS)

    # Map [-pi, pi] -> [0, num_angular_bins)
    ori_bins = (ori + math.pi) / (2.0 * math.pi) * num_angular_bins  # [0, num_angular_bins)

    # Soft (linear) assignment to neighbouring bins
    bin_lo = ori_bins.floor().long() % num_angular_bins
    bin_hi = (bin_lo + 1) % num_angular_bins
    frac_hi = ori_bins - ori_bins.floor()
    frac_lo = 1.0 - frac_hi

    hist = torch.zeros(B, num_angular_bins, dtype=x.dtype, device=x.device)
    hist.scatter_add_(1, bin_lo.reshape(B, -1), (w_mag * frac_lo).reshape(B, -1))
    hist.scatter_add_(1, bin_hi.reshape(B, -1), (w_mag * frac_hi).reshape(B, -1))

    # Smooth histogram with a small 1-D Gaussian (circular padding)
    ksize = 5
    k = torch.arange(-(ksize // 2), ksize // 2 + 1, dtype=x.dtype, device=x.device)
    smooth_k = torch.exp(-k ** 2 / (2.0 * 1.5 ** 2))
    smooth_k = smooth_k / smooth_k.sum()
    # Circular padding then conv1d
    pad = ksize // 2
    hist_circ = torch.cat([hist[:, -pad:], hist, hist[:, :pad]], dim=1)
    hist_smooth = F.conv1d(hist_circ.unsqueeze(1), smooth_k.view(1, 1, -1)).squeeze(1)

    max_bin = hist_smooth.argmax(dim=1, keepdim=True).float()
    # Convert bin centre back to radians
    out = (max_bin + 0.5) / num_angular_bins * 2.0 * math.pi - math.pi
    return out

def estimate_patch_affine_shape(x: torch.Tensor):
    """Function, which estimates the patch affine shape by second moment matrix. Returns ellipse parameters: a, b, c
    Args:
        x: (torch.Tensor) shape (B, 1, PS, PS)
    
    Returns:
        ell: (torch.Tensor) in radians shape [Bx3]
    """
    B, C, PS, _ = x.shape
    grads = spatial_gradient_first_order(x, 1.0)  # (B, C, 2, PS, PS)
    gx = grads[:, 0, 0, :, :]  # (B, PS, PS)
    gy = grads[:, 0, 1, :, :]

    # Gaussian window: sigma = PS / sqrt(2) so it covers the full patch
    center = (PS - 1) / 2.0
    ys = torch.arange(PS, dtype=x.dtype, device=x.device)
    xs = torch.arange(PS, dtype=x.dtype, device=x.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    dist2 = (grid_x - center) ** 2 + (grid_y - center) ** 2
    sigma = float(PS) / math.sqrt(2.0)
    gauss_w = torch.exp(-dist2 / (2.0 * sigma ** 2))

    # Apply Gaussian to gradients, then compute second moment via mean of squares
    gx_w = gx * gauss_w.unsqueeze(0)
    gy_w = gy * gauss_w.unsqueeze(0)

    c11 = (gx_w * gx_w).mean(dim=(-2, -1))  # (B,)
    c12 = (gx_w * gy_w).mean(dim=(-2, -1))
    c22 = (gy_w * gy_w).mean(dim=(-2, -1))

    out = torch.stack([c11, c12, c22], dim=1)  # (B, 3)

    # Handle degenerate patches (near-zero gradients) → fall back to circular shape
    eps = 1e-10
    bad_mask = ((out < eps).float().sum(dim=1, keepdim=True) >= 2).to(out.dtype)
    circular = torch.tensor([1.0, 0.0, 1.0], dtype=out.dtype, device=out.device).view(1, 3)
    out = out * (1.0 - bad_mask) + circular * bad_mask

    # Normalize so the largest component is 1 (shape only, not scale)
    out = out / out.max(dim=1, keepdim=True)[0].clamp(min=eps)
    return out



    

def calc_sift_descriptor(input: torch.Tensor,
                  num_ang_bins: int = 8,
                  num_spatial_bins: int = 4,
                  clipval: float = 0.2) -> torch.Tensor:
    '''    
    Args:
        x: torch.Tensor (B, 1, PS, PS)
        num_ang_bins: (int) Number of angular bins. (8 is default)
        num_spatial_bins: (int) Number of spatial bins (4 is default)
        clipval: (float) default 0.2
        
    Returns:
        Tensor: SIFT descriptor of the patches

    Shape:
        - Input: (B, 1, PS, PS)
        - Output: (B, num_ang_bins * num_spatial_bins ** 2)
    '''
    B, _, PS, _ = input.shape

    # Compute gradients
    grads = spatial_gradient_first_order(input, 1.0)  # (B, 1, 2, PS, PS)
    gx = grads[:, 0, 0, :, :]  # (B, PS, PS)
    gy = grads[:, 0, 1, :, :]
    mag = torch.sqrt(gx ** 2 + gy ** 2)
    ori = torch.atan2(gy, gx)  # [-pi, pi]

    # Overall Gaussian window
    center = (PS - 1) / 2.0
    ys = torch.arange(PS, dtype=input.dtype, device=input.device)
    xs = torch.arange(PS, dtype=input.dtype, device=input.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    gauss_overall = torch.exp(
        -((grid_x - center) ** 2 + (grid_y - center) ** 2) / (2.0 * (PS / 2.0) ** 2)
    )
    mag_w = mag * gauss_overall.unsqueeze(0)  # (B, PS, PS)

    bin_size = PS / num_spatial_bins

    # Orientation bin index with soft assignment
    ori_bins = (ori + math.pi) / (2.0 * math.pi) * num_ang_bins  # [0, num_ang_bins)
    bin_lo = ori_bins.floor().long() % num_ang_bins
    bin_hi = (bin_lo + 1) % num_ang_bins
    frac_hi = ori_bins - ori_bins.floor()
    frac_lo = 1.0 - frac_hi

    desc = torch.zeros(B, num_spatial_bins, num_spatial_bins, num_ang_bins,
                       dtype=input.dtype, device=input.device)

    for si in range(num_spatial_bins):
        for sj in range(num_spatial_bins):
            # Centre of this spatial bin in pixel coordinates
            cy = (si + 0.5) * bin_size
            cx = (sj + 0.5) * bin_size
            # Gaussian weight by distance to bin centre (overlapping subpatches)
            gauss_bin = torch.exp(
                -((grid_x - cx) ** 2 + (grid_y - cy) ** 2) / (2.0 * (bin_size / 2.0) ** 2)
            )
            w = mag_w * gauss_bin.unsqueeze(0)  # (B, PS, PS)

            ang_hist = torch.zeros(B, num_ang_bins, dtype=input.dtype, device=input.device)
            ang_hist.scatter_add_(1, bin_lo.reshape(B, -1), (w * frac_lo).reshape(B, -1))
            ang_hist.scatter_add_(1, bin_hi.reshape(B, -1), (w * frac_hi).reshape(B, -1))
            desc[:, si, sj, :] = ang_hist

    # Flatten, L2-normalise, clip, L2-normalise
    desc = desc.reshape(B, -1)
    desc = F.normalize(desc, p=2, dim=1)
    desc = desc.clamp(max=clipval)
    out = F.normalize(desc, p=2, dim=1)
    return out


def photonorm(x: torch.Tensor):
    """Function, which normalizes the patches such that the mean intensity value per channel will be 0 and the standard deviation will be 1.0. Values outside the range < -3,3> will be set to -3 or 3 respectively
    Args:
        x: (torch.Tensor) shape [BxCHxHxW]
    
    Returns:
        out: (torch.Tensor) shape [BxCHxHxW]
    """
    mean = x.mean(dim=(-2, -1), keepdim=True)
    std = x.std(dim=(-2, -1), keepdim=True).clamp(min=1e-8)
    out = (x - mean) / std
    out = out.clamp(-3.0, 3.0)
    return out



