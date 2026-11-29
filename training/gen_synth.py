"""Synthetic training data for the coin detector (YOLO format).

Pastes coin cut-outs (training/coins/<denomination>/*.png, RGBA) onto real textures
(any folder of photos: tablecloths, wood, marble, banknotes...) with heavy variation:
size, rotation, overlap/piles, shadows, lighting, colour cast, perspective, blur, noise,
JPEG. Optionally mixes in real photos exported from the app (images/ + labels/).

Usage:
  python gen_synth.py --coins coins --textures textures --out data --n 4000 [--real real_export]
"""
import argparse, glob, os, random, shutil
import cv2
import numpy as np

CLASSES = ["0.1", "0.5", "1", "2", "5", "10"]          # class index = position
MM = {"0.1": 22, "0.5": 26, "1": 18, "2": 21.6, "5": 24, "10": 23}
IMG = 640


def load_coins(folder):
    coins = {c: [] for c in CLASSES}
    for c in CLASSES:
        for f in glob.glob(os.path.join(folder, c, "*.png")):
            im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
            if im is None or im.shape[2] != 4:
                continue
            ys, xs = np.where(im[:, :, 3] > 128)
            if len(xs) < 50:
                continue
            im = im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]   # tight crop: coin spans the box
            coins[c].append(im)
    missing = [c for c in CLASSES if not coins[c]]
    if missing:
        raise SystemExit(f"no cut-outs for {missing}")
    return coins


def load_textures(folder):
    files = []
    for ext in ("jpg", "jpeg", "png", "webp"):
        files += glob.glob(os.path.join(folder, "**", f"*.{ext}"), recursive=True)
    return files


def background(tex_files, W, H):
    r = random.random()
    if tex_files and r < 0.8:
        im = cv2.imread(random.choice(tex_files))
        if im is not None:
            s = max(W / im.shape[1], H / im.shape[0]) * random.uniform(1.0, 2.5)
            im = cv2.resize(im, None, fx=s, fy=s)
            y = random.randint(0, im.shape[0] - H); x = random.randint(0, im.shape[1] - W)
            return im[y:y + H, x:x + W].copy()
    col = np.array([random.randint(0, 255) for _ in range(3)], np.float32)
    bg = np.ones((H, W, 3), np.float32) * col
    bg += np.random.randn(H, W, 1).astype(np.float32) * random.uniform(0, 12)
    return np.clip(cv2.GaussianBlur(bg, (0, 0), random.uniform(0.5, 3)), 0, 255).astype(np.uint8)


def jitter_coin(c):
    rgb = c[:, :, :3].astype(np.float32); a = c[:, :, 3:].astype(np.float32) / 255
    rgb = rgb * random.uniform(0.6, 1.3) + random.uniform(-25, 25)          # brightness / contrast
    if random.random() < 0.5:                                                 # wear / tarnish
        rgb = rgb * np.array([random.uniform(0.93, 1.03), random.uniform(0.95, 1.03), random.uniform(0.95, 1.05)], np.float32)
    if random.random() < 0.3:                                                 # side light: gradient across coin
        h, w = rgb.shape[:2]; g = np.linspace(random.uniform(0.7, 1), random.uniform(1, 1.3), w)[None, :, None]
        rgb = rgb * g if random.random() < 0.5 else rgb * g[:, ::-1]
    return np.clip(rgb, 0, 255), a


def paste(bg, coin, cx, cy, diam, angle, shadow):
    rgb, a = jitter_coin(coin)
    h, w = a.shape[:2]
    s = diam / max(h, w)
    rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    a = cv2.resize(a, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    rgb = cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    a = cv2.warpAffine(a, M, (w, h))
    if a.ndim == 2:
        a = a[:, :, None]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    H, W = bg.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb:
        return None
    sub = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
    if shadow:
        off = int(diam * random.uniform(0.02, 0.08)); dx = off * random.choice([-1, 1]); dy = off
        sa = cv2.GaussianBlur(a, (0, 0), diam * 0.04 + 1)
        if sa.ndim == 2: sa = sa[:, :, None]
        sxa, sya, sxb, syb = max(0, x0 + dx), max(0, y0 + dy), min(W, x0 + dx + w), min(H, y0 + dy + h)
        if sxa < sxb and sya < syb:
            ss = sa[sya - y0 - dy:syb - y0 - dy, sxa - x0 - dx:sxb - x0 - dx]
            bg[sya:syb, sxa:sxb] = bg[sya:syb, sxa:sxb] * (1 - random.uniform(0.25, 0.5) * ss)
    bg[ya:yb, xa:xb] = bg[ya:yb, xa:xb] * (1 - a[sub]) + rgb[sub] * a[sub]
    m = np.zeros((H, W), np.uint8); m[ya:yb, xa:xb] = (a[sub][:, :, 0] > 0.5)
    return m


def scene(coins, tex_files):
    W = random.choice([640, 800, 960, 1024]); H = int(W * random.choice([0.75, 1.0, 0.5625, 1.333]))
    bg = background(tex_files, W, H).astype(np.float32)
    mode = random.random()
    n = random.randint(1, 8) if mode < 0.35 else random.randint(8, 30) if mode < 0.8 else random.randint(30, 80)
    single = random.random() < 0.35                       # a till count often is one denomination per photo
    dens = [random.choice(CLASSES)] * n if single else [random.choice(CLASSES) for _ in range(n)]
    mean_d = min(W, H) / random.uniform(2.5, 4) if n <= 8 else min(W, H) / random.uniform(5, 14) / max(1, (n / 30) ** 0.5)
    px_mm = mean_d / 22
    overlap = random.choice([0.0, 0.0, 0.15, 0.35])        # allowed overlap (piles)
    placed, masks = [], []
    for d in dens:
        diam = MM[d] * px_mm * random.uniform(0.95, 1.05)
        for _ in range(60):
            cx = random.uniform(-0.2 * diam, W + 0.2 * diam); cy = random.uniform(-0.2 * diam, H + 0.2 * diam)
            if all(np.hypot(cx - p[0], cy - p[1]) > (diam + p[2]) / 2 * (1 - overlap) for p in placed):
                break
        else:
            continue
        m = paste(bg, random.choice(coins[d]), cx, cy, diam, random.uniform(0, 360), random.random() < 0.7)
        if m is None:
            continue
        for k in range(len(masks)):
            masks[k] = masks[k] & (1 - m)                  # later coins hide earlier ones
        placed.append((cx, cy, diam, d)); masks.append(m)
    img = np.clip(bg, 0, 255).astype(np.uint8)
    labels = []
    for (cx, cy, diam, d), m in zip(placed, masks):
        full = np.pi * (diam / 2) ** 2
        if m.sum() < 0.35 * full:                          # mostly hidden or off-frame: not labelled
            continue
        x0, y0, x1, y1 = cx - diam / 2, cy - diam / 2, cx + diam / 2, cy + diam / 2
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        labels.append([CLASSES.index(d), (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H])
    return finish(img, labels)


def finish(img, labels):
    H, W = img.shape[:2]
    if random.random() < 0.4:                              # perspective (shot at an angle)
        t = random.uniform(0.03, 0.18) * W
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = np.float32([[t, 0], [W - t, 0], [W, H], [0, H]]) if random.random() < 0.5 else np.float32([[0, 0], [W, 0], [W - t, H], [t, H]])
        P = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, P, (W, H), borderMode=cv2.BORDER_REFLECT)
        new = []
        for c, x, y, w, h in labels:
            pts = np.float32([[(x - w / 2) * W, (y - h / 2) * H], [(x + w / 2) * W, (y - h / 2) * H], [(x + w / 2) * W, (y + h / 2) * H], [(x - w / 2) * W, (y + h / 2) * H]])[None]
            q = cv2.perspectiveTransform(pts, P)[0]
            x0, y0 = q.min(0); x1, y1 = q.max(0)
            new.append([c, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H])
        labels = new
    f = img.astype(np.float32)
    if random.random() < 0.6:                              # uneven light / vignette / glare
        yy, xx = np.mgrid[0:H, 0:W]; cx, cy = random.uniform(0, W), random.uniform(0, H)
        f *= (1 - random.uniform(0, 0.5) * np.hypot(xx - cx, yy - cy) / np.hypot(W, H))[:, :, None]
        if random.random() < 0.25:
            f += (np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (W * 0.12) ** 2)) * random.uniform(40, 120))[:, :, None]
    if random.random() < 0.5:                              # colour cast (white balance)
        f *= np.array([random.uniform(0.9, 1.1) for _ in range(3)], np.float32)
    if random.random() < 0.3:
        f = cv2.GaussianBlur(f, (0, 0), random.uniform(0.5, 2.0))
    f += np.random.randn(*f.shape).astype(np.float32) * random.uniform(0, 8)
    img = np.clip(f, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, random.randint(55, 95)])
    return cv2.imdecode(enc, 1), labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coins", default="coins"); ap.add_argument("--textures", default="textures")
    ap.add_argument("--out", default="data"); ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--real", default=None, help="folder exported from the app (images/, labels/)")
    ap.add_argument("--real_repeat", type=int, default=4); ap.add_argument("--val", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed)
    coins = load_coins(a.coins); tex = load_textures(a.textures)
    print("cut-outs:", {k: len(v) for k, v in coins.items()}, "textures:", len(tex))
    for s in ("train", "val"):
        os.makedirs(f"{a.out}/images/{s}", exist_ok=True); os.makedirs(f"{a.out}/labels/{s}", exist_ok=True)
    def write(name, img, labels, split):
        cv2.imwrite(f"{a.out}/images/{split}/{name}.jpg", img)
        with open(f"{a.out}/labels/{split}/{name}.txt", "w") as fh:
            for c, x, y, w, h in labels:
                fh.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
    for i in range(a.n):
        img, labels = scene(coins, tex)
        write(f"syn{i:05d}", img, labels, "val" if random.random() < a.val else "train")
        if i % 500 == 0:
            print(i, "/", a.n)
    if a.real:  # real photos from the app: most valuable data, repeated with light augmentation
        files = sorted(glob.glob(os.path.join(a.real, "images", "*.jpg")))
        print("real photos:", len(files))
        for k, f in enumerate(files):
            lf = os.path.join(a.real, "labels", os.path.splitext(os.path.basename(f))[0] + ".txt")
            if not os.path.exists(lf):
                continue
            labels = [[int(p[0])] + [float(v) for v in p[1:]] for p in (l.split() for l in open(lf)) if len(p) == 5]
            img0 = cv2.imread(f)
            split = "val" if k % 10 == 9 else "train"
            write(f"real{k:04d}_0", img0, labels, split)
            if split == "train":
                for r in range(a.real_repeat):
                    img, lab = finish(img0.copy(), [l[:] for l in labels])
                    write(f"real{k:04d}_{r + 1}", img, lab, "train")
    with open(f"{a.out}/coins.yaml", "w") as fh:
        fh.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(CLASSES):
            fh.write(f"  {i}: '{c}'\n")
    print("done ->", a.out)


if __name__ == "__main__":
    main()
