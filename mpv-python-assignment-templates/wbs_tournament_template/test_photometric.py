import torch
import torch.nn.functional as F
import numpy as np
import cv2
import time
import math

def homography_warp(img, H, out_shape):
    h, w = out_shape
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=img.device),
                          torch.linspace(-1, 1, w, device=img.device), indexing='ij')
    ones = torch.ones_like(x)
    grid = torch.stack([x, y, ones], dim=-1).reshape(-1, 3)
    
    # Actually grid_sample expects coordinates in [-1, 1] mapped to source image.
    # To warp img (source) into out_shape (target), we map target coords to source coords
    # using H_inv. 
    H_inv = torch.linalg.inv(H)
    src_pts = (grid @ H_inv.T)
    src_pts = src_pts[:, :2] / src_pts[:, 2:3].clamp(min=1e-8)
    # The grid was generated in [-1, 1] range for target. We need source coords in [-1, 1] too!
    # Wait, the coordinate mapping H was computed for pixel coordinates [0, w-1] x [0, h-1].
    return None

# Let's write the evaluation using PyTorch autograd over pixel coords.
def photometric_refine(img1, img2, H_init, lr=0.01, iters=50):
    b, c, h, w = img1.shape
    # target grid in [-1, 1]
    y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=img1.device),
                          torch.linspace(-1, 1, w, device=img1.device), indexing='ij')
    
    # We want img1(x) ~ img2(H * x). So we map img2 backward by H.
    # grid_sample samples from img2. For target point (ux, uy) in img1,
    # the source point in img2 is H * (ux, uy).
    # But grid_sample coords must be in [-1, 1].
    # So we must map [-1, 1] -> [0, W], apply H, then [0, W] -> [-1, 1].
    def to_pixel(pts_norm):
        return (pts_norm + 1.0) / 2.0 * torch.tensor([w-1, h-1], device=img1.device)
    
    def to_norm(pts_pixel):
        return pts_pixel / torch.tensor([w-1, h-1], device=img1.device) * 2.0 - 1.0

    target_grid_norm = torch.stack([x, y], dim=-1)
    target_grid_pix = to_pixel(target_grid_norm).reshape(-1, 2)
    ones = torch.ones(target_grid_pix.shape[0], 1, device=img1.device)
    target_pts_homo = torch.cat([target_grid_pix, ones], dim=-1)

    H_refined = H_init.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([H_refined], lr=lr)

    t0 = time.time()
    for i in range(iters):
        optimizer.zero_grad()
        src_pts_homo = (target_pts_homo @ H_refined.T)
        src_pts_pix = src_pts_homo[:, :2] / src_pts_homo[:, 2:3].clamp(min=1e-8)
        src_grid_norm = to_norm(src_pts_pix).reshape(1, h, w, 2)
        
        warped_img2 = F.grid_sample(img2, src_grid_norm, align_corners=True, padding_mode='zeros')
        
        # Mask where the mapping is valid
        mask = (src_grid_norm[..., 0] >= -1) & (src_grid_norm[..., 0] <= 1) & \
               (src_grid_norm[..., 1] >= -1) & (src_grid_norm[..., 1] <= 1)
        
        mask = mask.unsqueeze(1).float()
        
        if mask.sum() < 100:
            break
            
        i1 = img1 * mask
        i2 = warped_img2 * mask
        mu1 = i1.sum() / mask.sum()
        mu2 = i2.sum() / mask.sum()
        
        i1_c = (i1 - mu1) * mask
        i2_c = (i2 - mu2) * mask
        
        cov = (i1_c * i2_c).sum()
        var1 = (i1_c ** 2).sum()
        var2 = (i2_c ** 2).sum()
        ncc = cov / torch.sqrt(max(var1 * var2, torch.tensor(1e-8)))
        
        loss = -ncc
        loss.backward()
        optimizer.step()
        
    print(f"Refinement took {time.time()-t0:.3f}s. Final loss: {loss.item():.4f}")
    return H_refined.detach()

if __name__ == "__main__":
    img = torch.rand(1, 1, 400, 400)
    H_gt = torch.tensor([[1.0, 0.05, 10.0], [0.0, 1.05, -5.0], [0.0001, 0.0, 1.0]])
    img2 = F.grid_sample(img, torch.rand(1, 400, 400, 2)*2-1) # dirty setup just to check compilation
    refine = photometric_refine(img, img, H_gt, iters=20)
