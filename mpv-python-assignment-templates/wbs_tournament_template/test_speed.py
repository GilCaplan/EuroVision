import torch
import time
from wbs import matchImages

timg1 = torch.rand(1, 1, 1800, 1600)
timg2 = torch.rand(1, 1, 1800, 1600)

print("Starting matchImages")
t0 = time.time()
H = matchImages(timg1, timg2)
t1 = time.time()
print(f"Time taken: {t1 - t0:.3f} seconds")
print("H:", H)
