# Cut the official UiTM lockup out of the supplied image without altering its artwork.
# Shield: kept in its original colours (background removed by flood-fill from outside).
# Wordmark: on white it is dark ink; on a dark background it is shown as the light (reversed) version.
import sys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
src, out = sys.argv[1], sys.argv[2]
im = np.asarray(Image.open(src).convert('RGB')).astype(np.float32) / 255
top = im[:700]
lum = top.mean(2)
ink = lum < 0.93
ys, xs = np.where(ink)
y0, y1, x0, x1 = ys.min() - 4, ys.max() + 5, xs.min() - 4, xs.max() + 5
crop = top[y0:y1, x0:x1]
H, W = crop.shape[:2]
lum = crop.mean(2)
# split shield / wordmark by the empty column gap
cols = (lum < 0.93).sum(0)
gap = [x for x in range(W // 5, W // 2) if cols[x] == 0]
sx = gap[len(gap) // 2]
print('crop', (x0, y0, x1, y1), 'split', sx)
rgba = np.zeros((H, W, 4), np.float32)
# shield: background = near-white connected to the crop border
sh = crop[:, :sx]
import cv2
nonwhite = (sh.min(2) < 0.80).astype(np.uint8)
pts = cv2.findNonZero(nonwhite)
hull = cv2.convexHull(pts)
m = np.zeros((H * 4, sx * 4), np.uint8)  # 4x supersampled for an anti-aliased edge
cv2.fillPoly(m, [hull * 4 + 1], 255)
m = cv2.erode(m, np.ones((5, 5), np.uint8))
a = cv2.resize(m.astype(np.float32) / 255, (sx, H), interpolation=cv2.INTER_AREA)
rgba[:, :sx, :3] = sh
rgba[:, :sx, 3] = np.clip(a, 0, 1)
# wordmark: alpha from ink coverage; jawi keeps a hint of its purple, latin in near-white
wm = crop[:, sx:]
cov = np.clip((1 - wm.min(2)) / 0.92, 0, 1) ** 0.9
chroma = wm.max(2) - wm.min(2)
purple = np.clip(chroma / 0.25, 0, 1)[..., None]
light = np.ones_like(wm) * np.array([0.97, 0.98, 1.0])
tint = np.array([0.93, 0.82, 1.0])
rgba[:, sx:, :3] = light * (1 - purple) + tint * purple
rgba[:, sx:, 3] = cov
Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), 'RGBA').save(out)
