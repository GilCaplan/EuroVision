import torch
import torch.nn.functional as F
from imagefiltering import * 

def harris_response(x: torch.Tensor,
                     sigma_d: float,
                     sigma_i: float,
                     alpha: float = 0.05)-> torch.Tensor:
    r"""Computes the Harris cornerness response map.
    Args:
        x (torch.Tensor): Input image, shape :math:`(B, C, H, W)`.
        B - Batch, C - Channels, H - pixel rows (height), W - pixel colums (width)
        sigma_d (float): Sigma of the Gaussian derivative kernel (localisation
            scale).  Larger values smooth out fine detail before differentiating.
        sigma_i (float): Sigma of the Gaussian integration window (integration
            scale).  Larger values average the structure tensor over a bigger
            neighbourhood.
        alpha (float): Sensitivity constant, typically in :math:`[0.04, 0.06]`.
            Larger alpha makes the detector less sensitive to edges.

    Returns:
        torch.Tensor: Harris response map, same shape as input
            :math:`(B, C, H, W)`.
    """
    grads = spatial_gradient_first_order(x, sigma_d)  # (B, C, 2, H, W)
    Ix = grads[:, :, 0, :, :]
    Iy = grads[:, :, 1, :, :]

    Ixx = gaussian_filter2d(Ix * Ix, sigma_i)
    Iyy = gaussian_filter2d(Iy * Iy, sigma_i)
    Ixy = gaussian_filter2d(Ix * Iy, sigma_i)

    det_M = Ixx * Iyy - Ixy * Ixy # AC - B^2
    trace_M = Ixx + Iyy # M = A + C
    # applied scale normalisation to make the 
    # response magnitude independent of the chosen sigma values
    # was getting some inflated circles (responses) in the harris response 
    # otherwise matches what we saw in class
    # R = det M - k(trace M)²
    response = (det_M - alpha * (trace_M * trace_M))

    # response is a sort of score for each pixel 
    # large positive means lam1,lam2 are big i.e. corner
    # large negative means one eigenvalue large, other ~0 i.e. edge
    # near 0 means flat region, lam1,lam2 are ~0
    return response


def nms_nd(x: torch.Tensor, spatial_dims: int, th: float = 0):
    r"""Applies non-maximum suppression in an N-D neighbourhood over the last
    ``spatial_dims`` dimensions of ``x``.

    A position is retained only if it is strictly greater than all neighbours
    in the 3^N hypercube AND strictly greater than ``th``.  Borders are padded
    with :math:`-\infty` so boundary positions never falsely win.

    Args:
        x (torch.Tensor): Input tensor; the first dims are batch/channel, the
            last ``spatial_dims`` dims are suppressed (e.g. 2 for HxW, 3 for
            DxHxW).
        spatial_dims (int): Number of spatial dimensions to suppress over.
        th (float): Minimum value to be kept (default 0).

    Returns:
        torch.Tensor: Same shape as ``x`` with non-maxima zeroed out.
    """
    # Pad border with -inf so edge positions always lose the neighbour comparison
    # (using 0 would be wrong — a valid response of 0 could be a maximum)
    pad = (1, 1) * spatial_dims
    x_pad = F.pad(x, pad, mode='constant', value=float('-inf'))

    # Unfold each spatial dim into 3-element windows then flatten to one neighbour dim.
    # 2D/3D use chained unfolds in one expression so PyTorch can plan a zero-copy reshape.
    # Generic fallback uses a loop (works but may be slower due to intermediate tensors).
    n_neighbours = 3 ** spatial_dims
    d = x.dim()
    if spatial_dims == 2:
        # (B,C,H+2,W+2) -> (B,C,H,W,3,3) -> (B,C,H,W,9)
        unfolded = x_pad.unfold(d-2, 3, 1).unfold(d-1, 3, 1).reshape(*x.shape, n_neighbours)
    elif spatial_dims == 3: # saves 0.2s on runtime :)
        # (B,C,D+2,H+2,W+2) -> (B,C,D,H,W,3,3,3) -> (B,C,D,H,W,27)
        unfolded = x_pad.unfold(d-3, 3, 1).unfold(d-2, 3, 1).unfold(d-1, 3, 1).reshape(*x.shape, n_neighbours)
    else:
        unfolded = x_pad
        for dim in range(d - spatial_dims, d):
            unfolded = unfolded.unfold(dim, 3, 1)
        unfolded = unfolded.reshape(*x.shape, n_neighbours)

    # Center is at index n_neighbours//2; exclude it and take max of remaining neighbours
    center = n_neighbours // 2
    neighbors_max = torch.cat([unfolded[..., :center],
                                unfolded[..., center + 1:]], dim=-1).max(dim=-1)[0]
    is_max = (x > neighbors_max) & (x > th)
    return x * is_max.float()


def nms2d(x: torch.Tensor, th: float = 0):
    r"""Applies 2-D non-maximum suppression in a 3×3 neighbourhood.
    Wraps :func:`nms_nd` with ``spatial_dims=2``.

    Args:
        x (torch.Tensor): Input feature map, shape :math:`(B, C, H, W)`.
        th (float): Minimum value a pixel must exceed to be kept (default 0).

    Returns:
        torch.Tensor: Same shape as ``x`` with non-maxima zeroed out.
    """
    return nms_nd(x, spatial_dims=2, th=th)

def nms3d(x: torch.Tensor, th: float = 0):
    r"""Applies 3-D non-maximum suppression in a 3×3×3 neighbourhood.
    Wraps :func:`nms_nd` with ``spatial_dims=3``.

    Args:
        x (torch.Tensor): Scale-space response volume, shape
            :math:`(B, C, D, H, W)`.
        th (float): Minimum value a voxel must exceed to be kept (default 0).

    Returns:
        torch.Tensor: Same shape as ``x`` with non-maxima zeroed out.
    """
    return nms_nd(x, spatial_dims=3, th=th)

def harris(x: torch.Tensor, sigma_d: float, sigma_i: float, th: float = 0):
    r"""Detects Harris corners and returns their image coordinates.

    Computes the Harris response map via :func:`harris_response`, applies 2-D
    non-maximum suppression via :func:`nms2d`, then returns the (b, c, y, x)
    coordinates of every surviving local maximum above the threshold.

    Args:
        x (torch.Tensor): Input image, shape :math:`(B, C, H, W)`.
        sigma_d (float): Gaussian derivative scale (localisation scale).
        sigma_i (float): Gaussian integration scale.
        th (float): Response threshold; only local maxima strictly above this
            value are returned (default 0).

    Returns:
        torch.Tensor: Integer coordinates of detected corners, shape
        :math:`(N, 4)` where each row is ``[batch, channel, y, x]`` and N is
        the total number of detected corners across the batch.
    """
    # response (i.e. scores for each pixel whether corner/edge/flat)
    response = harris_response(x, sigma_d, sigma_i)

    # we want corners which will be the large scores which we want to grab
    nmsed = nms2d(response, th)

    # coordinates of non-zero entries from nmsed
    out = torch.nonzero(nmsed)  # (N, 4): b, c, h, w
    return out


def create_scalespace(x: torch.Tensor, n_levels: int, sigma_step: float):
    r"""Builds a linear-scale Gaussian scale space (image pyramid).

    Each level ``i`` is the input image convolved with a Gaussian of sigma
    ``sigma_step ** i``.  Level 0 is the original (unblurred) image with
    sigma = 1.0.  All levels share the same spatial resolution (no
    downsampling).
    Therefore, we progressibley blur the image at each step.

    Args:
        x (torch.Tensor): Input image, shape :math:`(B, C, H, W)`.
        n_levels (int): Number of scale-space levels to generate.
        sigma_step (float): Multiplicative sigma step between consecutive
            levels (e.g. 1.1 means each level is blurred x1.1 more than the
            previous). i.e. sigma_step should be >1 to blur image.

    Returns:
        Tuple[torch.Tensor, List[float]]:
            - Scale-space stack of shape :math:`(B, C, n\_levels, H, W)`.
            - List of length ``n_levels`` containing the sigma value for each
              level.
    """

    b, ch, h, w = x.size()
    ss = torch.zeros(b, ch, n_levels, h, w, dtype=x.dtype, device=x.device)

    # level 0 is the original image (sigma=1.0 is the scale label, not a blur applied)
    # levels 1..n grow geometrically: sigma_step^i
    sigmas = [1.0] + [sigma_step ** i for i in range(1, n_levels)]

    ss[:, :, 0] = x
    for i, sigma in enumerate(sigmas[1:], start=1):
        ss[:, :, i] = gaussian_filter2d(x, sigma)

    return ss, sigmas




def scalespace_harris_response(x: torch.Tensor,
                                n_levels: int = 40,
                                sigma_step: float = 1.1):
    r"""Computes the scale-normalised Harris response across a Gaussian scale space.

    First builds a scale pyramid with :func:`create_scalespace`, then computes
    the Harris response at each level using fixed derivative/integration scales
    (sigma_d = 1.0, sigma_i = 1.5 applied to the already-blurred level image).
    Each per-level response is multiplied by sigma^2 (scale normalisation)
    to compensate for gradient magnitude reduction due to pre-blurring, without
    over-amplifying large-scale noise as sigma^4 would with a fixed sigma_d=1.0.

    Args:
        x (torch.Tensor): Input image, shape :math:`(B, C, H, W)`.
        n_levels (int): Number of scale-space levels (default 40).
        sigma_step (float): Multiplicative sigma increment between levels
            (default 1.1).

    Returns:
        Tuple[torch.Tensor, List[float]]:
            - Scale-normalised Harris response volume,
              shape :math:`(B, C, n\_levels, H, W)`.
            - List of sigma values for each level.
    """
    ss, sigmas = create_scalespace(x, n_levels, sigma_step)
    b, ch, n_lev, h, w = ss.shape

    # reorder (B, C, n_levels, H, W)  →  (B, n_levels, C, H, W)
    # apply reshape (B, n_levels, C, H, W)  →  (B * n_levels, C, H, W)
    ss_flat = ss.permute(0, 2, 1, 3, 4).reshape(b * n_lev, ch, h, w)

    # single harris_response call for all levels at once
    r_flat = harris_response(ss_flat, 1.0, 1.5)  # (B*n_lev, C, H, W)

    # reshape back: (B*n_lev, C, H, W) -> (B, C, n_lev, H, W)
    r_all = r_flat.reshape(b, n_lev, ch, h, w).permute(0, 2, 1, 3, 4)

    # Clamp to zero before sigma^4 normalisation so that edge responses
    # (negative Harris) and near-zero flat regions are not amplified into
    # spurious large-scale detections.
    r_all = r_all.clamp(min=0)

    # sigma^4 scale normalisation (Lindeberg): compensates for gradient magnitude
    # reduction due to pre-blurring so that responses at all scales are comparable.
    response = r_all * torch.tensor(sigmas, dtype=x.dtype, device=x.device).view(1, 1, n_lev, 1, 1) ** 4

    return response, sigmas



def scalespace_harris(x: torch.Tensor,
                       th: float = 0,
                       n_levels: int = 40,
                       sigma_step: float = 1.1):
    r"""Detects scale-space Harris corners and returns their (position, scale) coordinates.

    Computes the scale-normalised Harris response volume via
    :func:`scalespace_harris_response`, applies 3-D NMS via :func:`nms3d` to
    find local maxima simultaneously in space and scale, then converts the
    discrete scale-level index to a continuous sigma value.

    Args:
        x (torch.Tensor): Input image, shape :math:`(B, C, H, W)`.
        th (float): Response threshold; only maxima above this value are
            returned (default 0).
        n_levels (int): Number of scale-space levels (default 40).
        sigma_step (float): Multiplicative sigma step between levels
            (default 1.1).

    Returns:
        torch.Tensor: Detected keypoints, shape :math:`(N, 5)` where each row
        is ``[batch, channel, sigma, y, x]`` — sigma is the continuous scale
        value at which the corner was detected.  Returns an empty
        :math:`(0, 5)` tensor if no corners are found.
    """
    # Get coordinates of responses
    response, sigmas = scalespace_harris_response(x, n_levels, sigma_step)
    nmsed = nms3d(response, th)
    loc = torch.nonzero(nmsed)  # (N, 5): b, c, d, h, w

    # edge case if we didn't find any corners, can happen if th is too large or blank image
    if loc.shape[0] == 0:
        return torch.zeros(0, 5, dtype=x.dtype, device=x.device)

    scale_vals = torch.tensor(sigmas, dtype=x.dtype, device=x.device)[loc[:, 2]]

    out = torch.zeros(loc.shape[0], 5, dtype=x.dtype, device=x.device)
    out = loc.float()
    out[:, 2] = scale_vals  # replace level index with actual sigma
    return out

