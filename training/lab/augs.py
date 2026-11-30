"""Close-up augmentations for the unified coin model: the three stress labs at close-up level.
   light  - glare, blinding light, colour casts, darkness + noise, hard shadows
   blur   - far away (shrink to 12-56 px), soft focus, hand shake, heavy JPEG
   background - the coin cut out and laid on wood / cloth / marble / clutter / colours / paper"""
import io, random, numpy as np
from PIL import Image, ImageDraw, ImageFilter
import gen

_yy, _xx = np.mgrid[0:128, 0:128]
DISK = (np.hypot(_xx - 63.5, _yy - 63.5) <= 55.5).astype(np.float32)[..., None]

def light(im):
    a = np.asarray(im, np.float32); y, x = _yy, _xx
    k = random.choice(['glare', 'glare', 'blind', 'cast', 'cast', 'dim', 'shadow'])
    if k == 'glare':
        for _ in range(random.randint(1, 2)):
            gx, gy, s = random.uniform(30, 98), random.uniform(30, 98), random.uniform(5, 22)
            a = a + 255 * random.uniform(0.5, 1) * np.exp(-((x - gx) ** 2 + (y - gy) ** 2 * random.uniform(0.3, 1)) / (2 * s * s))[..., None]
    elif k == 'blind':
        gx, gy, s = random.uniform(-40, 168), random.uniform(-40, 168), random.uniform(30, 90)
        a = a + random.uniform(80, 200) * np.exp(-((x - gx) ** 2 + (y - gy) ** 2) / (2 * s * s))[..., None]
    elif k == 'cast':
        a = a * np.array(random.choice([[1.15, 1, .75], [1.25, 1.05, .7], [.8, .95, 1.2], [.85, 1.1, .8], [1.1, .9, 1.1]]))
    elif k == 'dim':
        a = a * random.uniform(0.2, 0.5) + np.random.normal(0, random.uniform(3, 9), a.shape)
    else:
        m = Image.new('L', (128, 128), 0); ImageDraw.Draw(m).polygon([(random.uniform(-60, 190), random.uniform(-60, 190)) for _ in range(4)], fill=255)
        a = a * (1 - 0.6 * (np.asarray(m.filter(ImageFilter.GaussianBlur(6)), np.float32) / 255)[..., None])
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def blur(im):
    k = random.choice(['far', 'far', 'soft', 'shake', 'jpeg'])
    if k == 'far':
        n = random.randint(12, 56); im = im.resize((n, n), random.choice([Image.BILINEAR, Image.BOX, Image.LANCZOS])).resize((128, 128), random.choice([Image.BILINEAR, Image.BICUBIC]))
    elif k == 'soft': im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.8, 2.5)))
    elif k == 'shake':
        b = np.asarray(im, np.float32); n = random.randint(3, 11); ax = random.randint(0, 1)
        im = Image.fromarray((sum(np.roll(b, i - n // 2, axis=ax) for i in range(n)) / n).astype(np.uint8))
    if k == 'jpeg' or random.random() < 0.3:
        b = io.BytesIO(); im.save(b, 'JPEG', quality=random.randint(20, 70)); im = Image.open(b).convert('RGB')
    return im

def background(im):
    rng = np.random.default_rng(random.randint(0, 10 ** 9))
    bg = gen.BGS[random.choice(list(gen.BGS))](128, 128, rng)
    a = np.asarray(im, np.float32)
    return Image.fromarray(np.clip(bg * (1 - DISK) + a * DISK, 0, 255).astype(np.uint8))

def stress(im, p_light=0.3, p_blur=0.3, p_bg=0.35):
    if random.random() < p_bg: im = background(im)
    if random.random() < p_light: im = light(im)
    if random.random() < p_blur: im = blur(im)
    return im
