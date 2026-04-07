import cProfile
import pstats
import torch
from wbs import matchImages
import cv2

# Load an actual image to avoiding noise-induced keypoint explosions
img = cv2.imread('../assignment_7_8_retrieval_template/data/imgs/pokemons_view00.jpg', 0)
h, w = img.shape
timg1 = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0) / 255.0
# Apply a simple shift and rotation
M = cv2.getRotationMatrix2D((w/2, h/2), 15, 0.8)
img2 = cv2.warpAffine(img, M, (w, h))
timg2 = torch.from_numpy(img2).float().unsqueeze(0).unsqueeze(0) / 255.0

print("Profiling matchImages")
profiler = cProfile.Profile()
profiler.enable()
H = matchImages(timg1, timg2)
profiler.disable()

stats = pstats.Stats(profiler)
stats.sort_stats('time').print_stats(20)
