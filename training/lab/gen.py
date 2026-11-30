# Stress lab: synthetic hard scenes made from real, labelled coin close-ups.
import os, numpy as np, glob, json, random, io, sys
from PIL import Image, ImageDraw, ImageFilter
CROPS = os.environ.get('CROPS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'crops'))
MM = {'0.1': 22, '0.5': 26, '1': 18, '2': 21.6, '5': 24, '10': 23}
def sources():
    S = {}
    for d in MM:
        fs = sorted(glob.glob(f'{CROPS}/{d}/*.jpg'))
        # one framing per coin (skip the jittered copies), sharp ones first
        fs = [f for f in fs if not os.path.basename(f).startswith('cut_') and (('jit' not in f and not f.split('_')[-1].startswith(('1.', '2.', '3.', '4.', '5.', '6.', '7.', '8.'))) or f.endswith('_0.jpg'))]
        S[d] = fs
    return S
SRC = sources()
yy, xx = np.mgrid[0:128, 0:128]; DISK = (np.hypot(xx - 63.5, yy - 63.5) <= 55.5).astype(np.float32)

def wood(W, H, rng):
    base = np.array(rng.choice([[222, 200, 165], [190, 150, 105], [150, 100, 60], [235, 225, 205], [120, 80, 50], [205, 180, 140]]), np.float32)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); a = rng.uniform(0, np.pi)
    u = x * np.cos(a) + y * np.sin(a); v = -x * np.sin(a) + y * np.cos(a)
    warp = 25 * np.sin(v / rng.uniform(80, 300) + rng.uniform(0, 6)) + 8 * np.sin(v / 37)
    g = np.sin((u + warp) / rng.uniform(4, 14)) * 0.5 + 0.5
    g = g ** rng.uniform(1, 4) + 0.15 * np.sin((u + warp) / rng.uniform(40, 90))
    img = base[None, None] * (0.82 + 0.18 * g[..., None])
    return img + rng.normal(0, 4, img.shape)
def solid(W, H, rng):
    c = np.array([rng.uniform(0, 255) for _ in range(3)], np.float32)
    return np.ones((H, W, 3), np.float32) * c + rng.normal(0, 5, (H, W, 3))
def fabric(W, H, rng):
    c1 = np.array([rng.uniform(0, 255) for _ in range(3)]); c2 = np.array([rng.uniform(0, 255) for _ in range(3)])
    y, x = np.mgrid[0:H, 0:W]; p = rng.integers(6, 40)
    m = (((x // p) + (y // p)) % 2) if rng.random() < 0.5 else ((x // p) % 2)
    img = np.where(m[..., None] > 0, c1, c2).astype(np.float32)
    return img + rng.normal(0, 8, img.shape)
def paper(W, H, rng):
    return np.ones((H, W, 3), np.float32) * rng.uniform(225, 250) + rng.normal(0, 3, (H, W, 3))
def marble(W, H, rng):
    small = rng.normal(0, 1, (H // 32 + 2, W // 32 + 2))
    n = np.array(Image.fromarray(((small - small.min()) / (np.ptp(small) + 1e-6) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32) / 255
    c = np.array([rng.uniform(60, 240) for _ in range(3)])
    return c * (0.7 + 0.5 * n[..., None]) + rng.normal(0, 3, (H, W, 3))
def busy(W, H, rng):   # cluttered: random shapes and lines (books, cables, objects)
    im = Image.fromarray(np.clip(solid(W, H, rng), 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for _ in range(rng.integers(8, 25)):
        col = tuple(int(v) for v in rng.uniform(0, 255, 3)); x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
        if rng.random() < 0.5: d.rectangle([x0, y0, x0 + rng.uniform(30, 300), y0 + rng.uniform(30, 300)], fill=col)
        else: d.line([x0, y0, rng.uniform(0, W), rng.uniform(0, H)], fill=col, width=int(rng.uniform(3, 20)))
    return np.array(im, np.float32)
BGS = {'wood': wood, 'solid': solid, 'fabric': fabric, 'paper': paper, 'marble': marble, 'busy': busy}

def scene(seed, W=1600, H=1200, cond=None):
    rng = np.random.default_rng(seed); random.seed(seed)
    cond = dict(cond or {})
    bgname = cond.get('bg') or rng.choice(list(BGS)); cond['bg'] = bgname
    img = BGS[bgname](W, H, rng)
    dist = cond.get('dist') or rng.choice(['close', 'mid', 'far', 'veryfar']); cond['dist'] = dist
    ppm = {'close': rng.uniform(6, 9), 'mid': rng.uniform(3, 5), 'far': rng.uniform(1.8, 2.6), 'veryfar': rng.uniform(1.1, 1.6)}[dist]  # px per mm
    n = {'close': rng.integers(2, 6), 'mid': rng.integers(5, 14), 'far': rng.integers(8, 20), 'veryfar': rng.integers(10, 25)}[dist]
    placed = []; GT = []
    for _ in range(n * 6):
        if len(placed) >= n: break
        d = rng.choice(list(MM)); r = MM[d] / 2 * ppm
        x, y = rng.uniform(r + 4, W - r - 4), rng.uniform(r + 4, H - r - 4)
        if any(np.hypot(x - px, y - py) < r + pr + 2 for px, py, pr in placed): continue
        src = Image.open(rng.choice(SRC[d])).convert('RGB').rotate(rng.uniform(0, 360), resample=Image.BILINEAR, fillcolor=(114, 114, 114))
        a = np.array(src, np.float32)
        size = max(4, int(round(2 * r * 64 / 56)))  # crop 128 px holds a coin of radius 56
        tile = np.array(Image.fromarray(a.astype(np.uint8)).resize((size, size), Image.LANCZOS), np.float32)
        m = np.array(Image.fromarray((DISK * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR), np.float32)[..., None] / 255
        # contact shadow
        x0, y0 = int(round(x - size / 2)), int(round(y - size / 2))
        if x0 < 0 or y0 < 0 or x0 + size > W or y0 + size > H: continue
        sh = np.array(Image.fromarray((m[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(1, r * 0.08))), np.float32)[..., None] / 255
        off = max(1, int(r * 0.06))
        ys, xs = slice(y0 + off, y0 + off + size), slice(x0 + off, x0 + off + size)
        if y0 + off + size <= H and x0 + off + size <= W: img[ys, xs] *= 1 - 0.35 * sh
        img[y0:y0 + size, x0:x0 + size] = img[y0:y0 + size, x0:x0 + size] * (1 - m) + tile * m
        placed.append((x, y, r)); GT.append({'x': x, 'y': y, 'r': r, 'd': d})
    # ---- light ----
    light = cond.get('light') or rng.choice(['normal', 'glare', 'blinding', 'warm', 'cool', 'green', 'dim', 'shadow', 'spot']); cond['light'] = light
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    if light == 'warm': img *= np.array([1.15, 1.0, 0.75])
    if light == 'cool': img *= np.array([0.8, 0.95, 1.2])
    if light == 'green': img *= np.array([0.85, 1.1, 0.8])
    if light == 'dim': img = img * rng.uniform(0.25, 0.45) + rng.normal(0, 7, img.shape)
    if light == 'spot':
        cx, cy = rng.uniform(0, W), rng.uniform(0, H); img *= (0.35 + 1.0 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (W * 0.35) ** 2)))[..., None]
    if light == 'shadow':
        p = [(rng.uniform(-200, W), rng.uniform(-200, H)) for _ in range(5)]
        mk = Image.new('L', (W, H), 0); ImageDraw.Draw(mk).polygon(p, fill=255); mk = np.array(mk.filter(ImageFilter.GaussianBlur(25)), np.float32)[..., None] / 255
        img *= 1 - 0.55 * mk
    if light == 'glare':   # shiny highlights on coins (metal reflects a lamp)
        for (cx, cy, r) in placed:
            if rng.random() < 0.6:
                gx, gy = cx + rng.uniform(-0.5, 0.5) * r, cy + rng.uniform(-0.5, 0.5) * r
                s = r * rng.uniform(0.15, 0.45); a = rng.uniform(0.5, 1.0)
                g = np.exp(-(((x - gx) ** 2) + ((y - gy) ** 2) * rng.uniform(0.3, 1)) / (2 * s * s))
                inside = (np.hypot(x - cx, y - cy) < r)
                img += (255 * a * g * inside)[..., None]
    if light == 'blinding':   # a bright light washing out part of the photo
        cx, cy = rng.uniform(0, W), rng.uniform(0, H); s = rng.uniform(0.2, 0.5) * W
        img = img + (rng.uniform(120, 230) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s)))[..., None]
    img = np.clip(img, 0, 255).astype(np.uint8); im = Image.fromarray(img)
    # ---- camera ----
    tilt = cond.get('tilt') if 'tilt' in cond else float(rng.choice([0, 0, 0.06, 0.12]))
    cond['tilt'] = tilt
    if tilt:
        # perspective: far edge shrinks
        k = tilt * W; src = [(0, 0), (W, 0), (W, H), (0, H)]; dst = [(k, 0), (W - k, 0), (W, H), (0, H)]
        A = []; B = []
        for (X, Y), (u, v) in zip(dst, src):
            A.append([X, Y, 1, 0, 0, 0, -u * X, -u * Y]); B.append(u); A.append([0, 0, 0, X, Y, 1, -v * X, -v * Y]); B.append(v)
        co = np.linalg.solve(np.array(A, float), np.array(B, float))
        im = im.transform((W, H), Image.PERSPECTIVE, co, Image.BILINEAR, fillcolor=(30, 30, 30))
        M = np.linalg.inv(np.array([[co[0], co[1], co[2]], [co[3], co[4], co[5]], [co[6], co[7], 1]]))
        for g in GT:
            p = M @ np.array([g['x'], g['y'], 1]); q = M @ np.array([g['x'] + g['r'], g['y'], 1])
            nx, ny = p[0] / p[2], p[1] / p[2]; g['r'] = abs(q[0] / q[2] - nx); g['x'], g['y'] = nx, ny
    blur = cond.get('blur') or rng.choice(['none', 'none', 'soft', 'motion']); cond['blur'] = blur
    if blur == 'soft': im = im.filter(ImageFilter.GaussianBlur(rng.uniform(1, 2.5)))
    if blur == 'motion':
        a = np.array(im, np.float32); k = int(rng.integers(5, 13)); out = np.zeros_like(a)
        for i in range(k): out += np.roll(a, i - k // 2, axis=1)
        im = Image.fromarray((out / k).astype(np.uint8))
    b = io.BytesIO(); im.save(b, 'JPEG', quality=int(rng.integers(55, 92))); im = Image.open(b).convert('RGB')
    return im, GT, cond

if __name__ == '__main__':
    out = sys.argv[1]; n = int(sys.argv[2]); start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    os.makedirs(out, exist_ok=True); man = []
    for s in range(start, start + n):
        im, GT, cond = scene(s)
        W, H = im.size; rgba = im.convert('RGBA')
        open(f'{out}/s{s}.raw', 'wb').write(rgba.tobytes()); open(f'{out}/s{s}.dim', 'w').write(f'{W} {H}')
        if s < start + 12: im.save(f'{out}/s{s}.jpg', quality=85)
        man.append({'id': s, 'GT': GT, 'cond': {k: (float(v) if isinstance(v, (np.floating, float)) else str(v)) for k, v in cond.items()}})
    json.dump(man, open(f'{out}/manifest.json', 'w'))
    print(len(man), 'scenes,', sum(len(m['GT']) for m in man), 'coins')


FOCUS = {  # the four stress labs: everything mixed, and one each for blur, light and backgrounds
    'mixed': {},
    'blur': {'blur': ['soft', 'motion', 'soft', 'none'], 'dist': ['far', 'veryfar', 'mid']},
    'light': {'light': ['glare', 'blinding', 'warm', 'cool', 'green', 'dim', 'shadow', 'spot']},
    'background': {'bg': ['wood', 'fabric', 'marble', 'busy', 'solid', 'paper']},
}
def yolo_dataset(out, n, seed0=0, val_frac=0.1, focus=None, skip_existing=True):
    """hard scenes as a YOLO dataset (same class order as gen_synth.py). focus: one of FOCUS (cycled when None)"""
    CLASSES = ["0.1", "0.5", "1", "2", "5", "10"]
    for sp in ('train', 'val'):
        os.makedirs(f'{out}/images/{sp}', exist_ok=True); os.makedirs(f'{out}/labels/{sp}', exist_ok=True)
    names = list(FOCUS)
    for s in range(seed0, seed0 + n):
        sp = 'val' if random.Random(s).random() < val_frac else 'train'
        if skip_existing and os.path.exists(f'{out}/labels/{sp}/h{s}.txt'): continue   # resume after a disconnect
        f = focus or names[s % len(names)]; r = random.Random(s * 7 + 1)
        cond = {k: r.choice(v) for k, v in FOCUS[f].items()}
        try: im, GT, cond = scene(s, cond=cond)
        except Exception as e: print('skipped scene', s, e); continue
        W, H = im.size
        im.save(f'{out}/images/{sp}/h{s}.jpg', quality=90)
        with open(f'{out}/labels/{sp}/h{s}.txt', 'w') as fh:
            for g in GT:
                if g['x'] - g['r'] < 0 or g['y'] - g['r'] < 0 or g['x'] + g['r'] > W or g['y'] + g['r'] > H: continue
                fh.write(f"{CLASSES.index(g['d'])} {g['x'] / W:.5f} {g['y'] / H:.5f} {2 * g['r'] / W:.5f} {2 * g['r'] / H:.5f}\n")
