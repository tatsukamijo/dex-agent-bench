"""Contact sheet of a generated clip: python experiments/genvid/sheet.py <clip.npz> [n=12]  ->  <clip>_sheet.jpg"""
import sys, numpy as np, cv2
f = np.load(sys.argv[1])["frames"]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
idx = np.linspace(0, len(f) - 1, n).astype(int)
tiles = []
for i in idx:
    t = cv2.resize(f[i], (424, 240)); cv2.putText(t, f"{i * 2 / 16:.1f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1); tiles.append(t)
rows = [np.concatenate(tiles[r:r + 4], 1) for r in range(0, n, 4)]
cv2.imwrite(sys.argv[1].replace(".npz", "_sheet.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR)); print(f.shape)
