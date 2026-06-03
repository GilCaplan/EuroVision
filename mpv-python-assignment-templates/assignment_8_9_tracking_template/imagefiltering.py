import math
import typing

import numpy as np
import torch
import torch.nn.functional as F

def get_gausskernel_size(sigma: float, force_odd: bool = True) -> int:
    ksize = 2 * math.ceil(sigma * 3.0) + 1
    if ksize % 2 == 0 and force_odd:
        ksize += 1
    return int(ksize)


def gaussian1d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Compute values of a 1-D Gaussian with zero mean and variance sigma^2.

    G(x) = 1 / (sqrt(2*pi) * sigma) * exp(-x^2 / (2*sigma^2))
    """
    return torch.exp(-x ** 2 / (2.0 * sigma ** 2)) / (math.sqrt(2.0 * math.pi) * sigma)



def gaussian_deriv1d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Function that computes values of a (1D) Gaussian derivative
    dG/dx = -(x / sigma^2) * G(x)
    """
    return -(x / (sigma ** 2)) * gaussian1d(x, sigma)


def filter2d(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Convolve a (B, C, H, W) tensor with a (kH, kW) kernel.

    PyTorch's F.conv2d computes cross-correlation; we flip the kernel in both
    spatial dimensions to obtain true convolution.  Replicate padding is used
    so that the output shape equals the input shape.
    """
    b, c, h, w = x.shape
    kH, kW = kernel.shape

    # Flip kernel for true convolution
    k_flip = torch.flip(kernel, [0, 1])

    # Reshape kernel for conv2d: (out_ch, in_ch, kH, kW)
    k_conv = k_flip.unsqueeze(0).unsqueeze(0)  # (1, 1, kH, kW)
    # Replicate to apply the same kernel to every channel independently
    k_conv = k_conv.expand(c, 1, kH, kW)

    # Replicate pad
    pad_h = kH // 2
    pad_w = kW // 2
    x_pad = F.pad(x, (pad_w, pad_w, pad_h, pad_h), mode='replicate')

    # Depthwise convolution (groups=c so each channel gets its own filter copy)
    out = F.conv2d(x_pad, k_conv.to(dtype=x.dtype), groups=c)
    return out


def gaussian_filter2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur a (B, C, H, W) tensor with a separable Gaussian filter.

    The Gaussian is separable (G(x,y) = G(x)*G(y)), so we apply two 1-D
    convolutions in sequence — first along width, then along height.
    """
    ksize = get_gausskernel_size(sigma)
    half = ksize // 2
    coords = torch.arange(-half, half + 1, dtype=x.dtype, device=x.device).float()
    kernel_1d = gaussian1d(coords, sigma)            # (ksize,)
    kernel_1d = kernel_1d / kernel_1d.sum()          # normalise to sum=1

    # Apply horizontally (1, ksize) kernel
    out = filter2d(x, kernel_1d.unsqueeze(0))        # row vector
    # Apply vertically  (ksize, 1) kernel
    out = filter2d(out, kernel_1d.unsqueeze(1))      # column vector
    return out


def spatial_gradient_first_order(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Estimate the first-order image gradient after Gaussian smoothing.

    Convolution with the Gaussian derivative along one axis and the Gaussian
    itself along the other gives an estimate of the partial derivative.

    Output shape: (B, C, 2, H, W) where index 0 = gx, index 1 = gy.
    """
    ksize = get_gausskernel_size(sigma)
    half = ksize // 2
    coords = torch.arange(-half, half + 1, dtype=x.dtype, device=x.device).float()

    g  = gaussian1d(coords, sigma)
    dg = gaussian_deriv1d(coords, sigma)

    # Normalise g so that smoothing does not change the mean intensity
    g = g / g.sum()

    b, c, h, w = x.shape
    out = torch.zeros(b, c, 2, h, w, dtype=x.dtype, device=x.device)

    # gx: derivative in x (width), smoothed in y (height)
    gx = filter2d(x, dg.unsqueeze(0))   # (B, C, H, W)  — deriv along W
    gx = filter2d(gx, g.unsqueeze(1))   # smooth along H
    out[:, :, 0, :, :] = gx

    # gy: derivative in y (height), smoothed in x (width)
    gy = filter2d(x, dg.unsqueeze(1))   # deriv along H
    gy = filter2d(gy, g.unsqueeze(0))   # smooth along W
    out[:, :, 1, :, :] = gy

    return out


def affine(center: torch.Tensor,
           unitx:  torch.Tensor,
           unity:  torch.Tensor) -> torch.Tensor:
    """Build a (B, 3, 3) affine matrix from three point correspondences.

    The transformation maps the canonical coordinate system to the image:
      (0, 0, 1) -> center
      (1, 0, 1) -> unitx
      (0, 1, 1) -> unity

    Column structure of A (homogeneous):
      col0 = unitx  - center   (x unit vector in image space)
      col1 = unity  - center   (y unit vector in image space)
      col2 = center             (origin in image space)
    """
    assert center.size(0) == unitx.size(0)
    assert center.size(0) == unity.size(0)
    B = center.size(0)

    dtype  = center.dtype
    device = center.device

    col0 = (unitx  - center).to(dtype=dtype, device=device)   # (B, 2)
    col1 = (unity  - center).to(dtype=dtype, device=device)   # (B, 2)
    col2 = center.to(dtype=dtype, device=device)               # (B, 2)

    # Bottom row [0, 0, 1]
    bottom = torch.zeros(B, 1, 3, dtype=dtype, device=device)
    bottom[:, 0, 2] = 1.0

    # Stack columns into (B, 2, 3)
    top = torch.stack([col0, col1, col2], dim=2)  # (B, 2, 3)

    out = torch.cat([top, bottom], dim=1)          # (B, 3, 3)
    return out


def extract_affine_patches(input:    torch.Tensor,
                           A:        torch.Tensor,
                           img_idxs: torch.Tensor,
                           PS:       int   = 32,
                           ext:      float = 6.0) -> torch.Tensor:
    """Extract patches defined by affine transformations A from image tensor.

    Args:
        input:    (B, CH, H, W)
        A:        (N, 3, 3)  — mapping from canonical coords to image coords
        img_idxs: (N,)       — index of image in batch each patch belongs to
        PS:       output patch size in pixels
        ext:      half-extent of the canonical coordinate window

    Returns:
        patches: (N, CH, PS, PS)
    """
    b, ch, h, w = input.size()
    num_patches  = A.size(0)
    dtype        = input.dtype
    device       = input.device

    # Build canonical grid in [-ext, ext] x [-ext, ext], shape (PS, PS, 2)
    lin = torch.linspace(-ext, ext, PS, dtype=dtype, device=device)  # (PS,)
    # meshgrid: cx varies along width, cy along height
    grid_y, grid_x = torch.meshgrid(lin, lin, indexing='ij')   # (PS, PS) each
    # Homogeneous coords: (3, PS*PS)
    ones   = torch.ones_like(grid_x).reshape(-1)
    grid_h = torch.stack(
        [grid_x.reshape(-1), grid_y.reshape(-1), ones],
        dim=0
    )  # (3, PS*PS)

    # Apply affine matrices → image coordinates
    # A: (N, 3, 3),  grid_h: (3, PS*PS) → (N, 3, PS*PS)
    img_coords = torch.matmul(A.to(dtype=dtype, device=device),
                              grid_h.unsqueeze(0))   # (N, 3, PS*PS)
    # Drop the homogeneous dimension (it stays 1 for affine)
    img_x = img_coords[:, 0, :]   # (N, PS*PS)  — pixel column
    img_y = img_coords[:, 1, :]   # (N, PS*PS)  — pixel row

    # Normalise to [-1, 1] for F.grid_sample
    # grid_sample convention: x along width, y along height;
    # (-1,-1) = top-left, (1,1) = bottom-right
    norm_x = (img_x / (w - 1)) * 2.0 - 1.0   # (N, PS*PS)
    norm_y = (img_y / (h - 1)) * 2.0 - 1.0   # (N, PS*PS)

    # F.grid_sample expects grid of shape (N, Hout, Wout, 2)
    sample_grid = torch.stack([norm_x, norm_y], dim=2)  # (N, PS*PS, 2)
    sample_grid = sample_grid.reshape(num_patches, PS, PS, 2)

    # Sample one patch per affine transform from the appropriate image
    out = torch.zeros(num_patches, ch, PS, PS, dtype=dtype, device=device)

    # img_idxs tells us which image in the batch each patch comes from
    img_idxs_long = img_idxs.long().reshape(-1)

    for i in range(num_patches):
        idx = img_idxs_long[i].item()
        single_img  = input[idx].unsqueeze(0)           # (1, CH, H, W)
        single_grid = sample_grid[i].unsqueeze(0)        # (1, PS, PS, 2)
        patch = F.grid_sample(single_img, single_grid,
                              mode='bilinear',
                              padding_mode='zeros',
                              align_corners=True)         # (1, CH, PS, PS)
        out[i] = patch[0]

    return out

def extract_antializased_affine_patches(input:    torch.Tensor,
                                        A:        torch.Tensor,
                                        img_idxs: torch.Tensor,
                                        PS:       int   = 32,
                                        ext:      float = 6.0):
    """Extract patches from a scale pyramid.  Calls extract_affine_patches."""
    b, ch, h, w = input.size()
    num_patches  = A.size(0)
    a_val = ext * A[:, 0, 0]
    b_val = ext * A[:, 0, 1]
    c_val = ext * A[:, 1, 0]
    d_val = ext * A[:, 1, 1]
    det = a_val * d_val - b_val * c_val
    scale = torch.sqrt(torch.abs(det)).view(-1, 1, 1) / float(PS)
    half: float = 0.5
    pyr_idx = (scale.log2()).relu().long()
    cur_img = input
    cur_pyr_level = 0
    out = torch.zeros(num_patches, ch, PS, PS).to(device=A.device, dtype=A.dtype)
    while min(cur_img.size(2), cur_img.size(3)) >= PS:
        _, ch_cur, h_cur, w_cur = cur_img.size()
        scale_mask = (pyr_idx == cur_pyr_level).view(-1)
        if (scale_mask.float().sum()) >= 0:
            scale_mask   = (scale_mask > 0).view(-1)
            current_A    = A[scale_mask]
            current_A[:, :2, :3] *= (float(h_cur) / float(h))
            patches = extract_affine_patches(cur_img, current_A,
                                             img_idxs[scale_mask], PS, ext)
            out.masked_scatter_(scale_mask.view(-1, 1, 1, 1), patches)
        kernel_1d = torch.tensor([1., 4., 6., 4., 1.], device=cur_img.device) / 16.0
        kernel_2d = kernel_1d.unsqueeze(1) * kernel_1d.unsqueeze(0)
        kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0).to(cur_img.dtype)
        kernel_2d = kernel_2d.expand(cur_img.size(1), 1, 5, 5)
        img_pad = F.pad(cur_img, (2, 2, 2, 2), mode='reflect')
        cur_img = F.conv2d(img_pad, kernel_2d, groups=cur_img.size(1))[:, :, ::2, ::2]
        cur_pyr_level += 1
    return out
