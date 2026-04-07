import numpy as np
import math
import torch
import torch.nn.functional as F
import typing
from typing import Tuple




def match_snn(desc1: torch.Tensor, desc2: torch.Tensor, th: float = 0.8):
    '''Function, which finds nearest neightbors for each vector in desc1,
    which satisfy first to second nearest neighbor distance <= th check
    
    Return:
        torch.Tensor: indexes of matching descriptors in desc1 and desc2
        torch.Tensor: L2 desriptor distance ratio 1st to 2nd nearest neighbor


    Shape:
        - Input :math:`(B1, D)`, :math:`(B2, D)`
        - Output: :math:`(B3, 2)`, :math:`(B3, 1)` where 0 <= B3 <= B1
    '''
    if desc1.shape[0] == 0 or desc2.shape[0] == 0:
        return torch.zeros(0, 2, dtype=torch.long), torch.zeros(0)

    dist_matrix = torch.cdist(desc1, desc2)  # (B1, B2)

    if desc2.shape[0] < 2:
        # Cannot do ratio test; return all nearest matches
        dists, idxs = dist_matrix.min(dim=1)
        matches_idxs = torch.stack([torch.arange(desc1.shape[0], device=desc1.device), idxs], dim=1)
        return matches_idxs, dists

    # Two nearest neighbours in desc2 for each descriptor in desc1
    nn_dists, nn_idxs = dist_matrix.topk(2, dim=1, largest=False)  # (B1, 2)
    ratio = nn_dists[:, 0] / (nn_dists[:, 1] + 1e-8)
    mask = ratio < th

    if mask.sum() == 0:
        return torch.zeros(0, 2, dtype=torch.long, device=desc1.device), \
               torch.zeros(0, dtype=desc1.dtype, device=desc1.device)

    idx1 = torch.where(mask)[0]
    idx2 = nn_idxs[mask, 0]
    matches_idxs = torch.stack([idx1, idx2], dim=1)
    match_dists = ratio[mask]
    return matches_idxs, match_dists


def match_smnn(desc1: torch.Tensor, desc2: torch.Tensor, th: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
    '''Mutual nearest neighbor matching with SNN ratio check in both directions.

    A match (i, j) is kept only when:
      - desc2[j] is the nearest neighbor of desc1[i]  (forward)
      - desc1[i] is the nearest neighbor of desc2[j]  (backward)
      - the SNN ratio is < th in the forward direction
      - the SNN ratio is < th in the backward direction

    Return:
        torch.Tensor: indexes of matching descriptors, shape (B3, 2)
        torch.Tensor: max of the two SNN ratios for each match, shape (B3,)

    Shape:
        - Input: (B1, D), (B2, D)
        - Output: (B3, 2), (B3,)  where 0 <= B3 <= min(B1, B2)
    '''
    if desc1.shape[0] == 0 or desc2.shape[0] == 0:
        return torch.zeros(0, 2, dtype=torch.long), torch.zeros(0)

    dist_matrix = torch.cdist(desc1, desc2)  # (B1, B2)

    # Forward: nearest and second-nearest in desc2 for each desc1
    if desc2.shape[0] >= 2:
        nn_fwd, idx_fwd = dist_matrix.topk(2, dim=1, largest=False)  # (B1, 2)
        ratio_fwd = nn_fwd[:, 0] / (nn_fwd[:, 1] + 1e-8)
    else:
        nn_fwd_dist, idx_fwd_0 = dist_matrix.min(dim=1)
        idx_fwd = idx_fwd_0.unsqueeze(1)
        ratio_fwd = torch.zeros(desc1.shape[0], device=desc1.device, dtype=desc1.dtype)

    # Backward: nearest and second-nearest in desc1 for each desc2
    if desc1.shape[0] >= 2:
        nn_bwd, idx_bwd = dist_matrix.topk(2, dim=0, largest=False)  # (2, B2)
        ratio_bwd = nn_bwd[0] / (nn_bwd[1] + 1e-8)               # (B2,)
        nn1_of_desc2 = idx_bwd[0]                                  # (B2,) nearest in desc1 for each desc2
    else:
        nn_bwd_dist, nn1_of_desc2 = dist_matrix.min(dim=0)
        ratio_bwd = torch.zeros(desc2.shape[0], device=desc1.device, dtype=desc1.dtype)

    # Mutual consistency: desc1[i]'s NN in desc2 is j, and desc2[j]'s NN in desc1 is i
    nn1_of_desc1 = idx_fwd[:, 0]   # (B1,) nearest in desc2 for each desc1
    i_idx = torch.arange(desc1.shape[0], device=desc1.device)
    mutual_mask = nn1_of_desc2[nn1_of_desc1] == i_idx

    # SNN check in both directions
    snn_mask = (ratio_fwd < th) & (ratio_bwd[nn1_of_desc1] < th)
    mask = mutual_mask & snn_mask

    if mask.sum() == 0:
        return torch.zeros(0, 2, dtype=torch.long, device=desc1.device), \
               torch.zeros(0, dtype=desc1.dtype, device=desc1.device)

    idx1 = torch.where(mask)[0]
    idx2 = nn1_of_desc1[mask]
    matches_idxs = torch.stack([idx1, idx2], dim=1)
    # Quality = max of both SNN ratios (higher = less confident)
    match_dists = torch.maximum(ratio_fwd[mask], ratio_bwd[idx2])
    return matches_idxs, match_dists


def detect_and_describe(img: torch.Tensor,
                        det: str = 'harris',
                        th: float = 1e-6,
                        affine: bool = False,
                        PS: int = 31) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    '''Detect keypoints, estimate orientation (and optionally affine shape),
    extract patches, and compute SIFT descriptors.

    Args:
        img:    (1, 1, H, W) grayscale image tensor
        det:    detector name ('harris')
        th:     detection threshold
        affine: if True, also estimate affine shape
        PS:     patch size for final descriptor extraction

    Returns:
        keypoint_locations: (N, 5) tensor [batch, ch, sigma, y, x]
        descs:              (N, D) SIFT descriptors
        A:                  (N, 3, 3) affine transformation matrices
    '''
    from local_detector import scalespace_harris
    from local_descriptor import (affine_from_location,
                                   affine_from_location_and_orientation,
                                   affine_from_location_and_orientation_and_affshape,
                                   estimate_patch_affine_shape,
                                   estimate_patch_dominant_orientation,
                                   calc_sift_descriptor)
    from imagefiltering import extract_affine_patches

    if det.lower() == 'harris':
        keypoint_locations = scalespace_harris(img, th, 20, 1.3)
    else:
        raise ValueError(f'Unknown detector: {det}. Try harris.')

    n_kp = keypoint_locations.size(0)
    if n_kp == 0:
        D = 8 * 4 * 4
        return keypoint_locations, torch.zeros(0, D, device=img.device), \
               torch.eye(3, device=img.device).unsqueeze(0).expand(0, -1, -1)

    A, img_idxs = affine_from_location(keypoint_locations)

    aff_shape = None
    if affine:
        patches = extract_affine_patches(img, A, img_idxs, 19, 5.0)
        aff_shape = estimate_patch_affine_shape(patches)
        dummy_angles = torch.zeros(n_kp, 1, dtype=torch.float, device=img.device)
        A, img_idxs = affine_from_location_and_orientation_and_affshape(
            keypoint_locations, dummy_angles, aff_shape)

    # Estimate dominant orientation from small patches
    patches = extract_affine_patches(img, A, img_idxs, 19, 5.0)
    ori = estimate_patch_dominant_orientation(patches)

    if affine:
        A, img_idxs = affine_from_location_and_orientation_and_affshape(
            keypoint_locations, ori, aff_shape)
    else:
        A, img_idxs = affine_from_location_and_orientation(keypoint_locations, ori)

    # Extract larger patches for the final descriptor
    patches = extract_affine_patches(img, A, img_idxs, PS, 10.0)
    descs = calc_sift_descriptor(patches)
    return keypoint_locations, descs, A
