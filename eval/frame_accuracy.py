"""Точность на кадре терминала 640 x 480: снимок LFW вписан в кадр (сторона 375 или 200 точек), детектор 640 или 320.
Отбор людей, маски, правило решения и пороги 0,40/0,25/0,05 те же, что в eval (300 сотрудников, 1000 посторонних).
Эталон – крупный кадр (375) без маски с тем же входом детектора. Лицо меньше 60 точек отбрасывается, как в движке."""
import argparse, json, os, random, time, zlib
import cv2, numpy as np
from eval.masks import MaskPainter
from recognition.align import norm_crop
from recognition.detectors import make_detector
from recognition.embedder import ArcFaceEmbedder
from recognition.matcher import Thresholds, decide
from recognition.types import Decision, Match
ap = argparse.ArgumentParser()
ap.add_argument('--models', required=True)
ap.add_argument('--lfw', required=True)
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'frame_accuracy.json'))
a_ = ap.parse_args()
M, LFW, OUT = a_.models, a_.lfw, a_.out
TH = Thresholds(accept=0.40, review=0.25, margin=0.05)
rec = ArcFaceEmbedder(os.path.join(M, 'buffalo_l/w600k_r50.onnx'))
painter = MaskPainter(os.path.join(M, 'buffalo_l/2d106det.onnx'))
DET = {s: make_detector('scrfd', os.path.join(M, 'buffalo_l/det_10g.onnx'), s, 0.5) for s in (640, 320)}
people = sorted(os.listdir(LFW)); cnt = {p: len(os.listdir(os.path.join(LFW, p))) for p in people}
rnd = random.Random(42)
gal = rnd.sample([p for p in people if cnt[p] >= 2], 300); imp = rnd.sample([p for p in people if cnt[p] == 1], 1000)
def near(faces, c): return min(faces, key=lambda x: np.linalg.norm((x.bbox[:2] + x.bbox[2:]) / 2 - c)) if faces else None
src = {}
def photo(p, i, masked):
    """Снимок LFW; маска рисуется один раз на исходном снимке, чтобы не зависела от настройки детектора."""
    img = cv2.imread(os.path.join(LFW, p, f'{p}_{i:04d}.jpg'))
    if not masked: return img
    f = near(DET[320].detect(img), np.array(img.shape[1::-1]) / 2)
    if f is None: return None
    color = 'blue' if zlib.crc32(f'{p}_{i:04d}_m'.encode()) % 2 else 'white'
    return painter.paint(img, painter.landmarks(img, f.bbox, f.kps), color)
wid = {}
def vec(img, side, ds):
    if img is None: return None
    fr = np.full((480, 640, 3), 90, np.uint8); y, x = (480 - side) // 2, (640 - side) // 2
    fr[y:y + side, x:x + side] = cv2.resize(img, (side, side))
    f = near(DET[ds].detect(fr), np.array([320, 240]))
    if f is None or min(f.width, f.height) < 60: return None
    wid.setdefault((side, ds), []).append(f.width)
    return rec.embed(norm_crop(fr, f.kps))
CFG = [(side, ds) for side in (375, 200) for ds in (640, 320)]
t0 = time.time(); G = {}; ids = {}
for ds in (640, 320):
    v = {p: vec(photo(p, 1, False), 375, ds) for p in gal}
    ids[ds] = [p for p in gal if v[p] is not None]; G[ds] = np.stack([v[p] for p in ids[ds]])
wid.clear(); print('эталоны', {k: len(x) for k, x in ids.items()}, round(time.time() - t0), 'с', flush=True)
def match(v, ds):
    if v is None: return Match(None, -1.0)
    s = G[ds] @ v; o = np.argsort(-s); return Match(int(o[0]), float(s[o[0]]), float(s[o[1]]))
out = {}
for masked in (False, True):
    gen = {c: [] for c in CFG}; im = {c: [] for c in CFG}
    for p in gal:
        ph = photo(p, 2, masked)
        for c in CFG:
            v = vec(ph, *c); m = match(v, c[1]); t = ids[c[1]].index(p) if p in ids[c[1]] else -1
            gen[c].append((v is None, decide(m, TH), m.employee_id == t))
    print('сотрудники', masked, round(time.time() - t0), 'с', flush=True)
    for p in imp:
        ph = photo(p, 1, masked)
        for c in CFG:
            v = vec(ph, *c); im[c].append((v is None, decide(match(v, c[1]), TH)))
    print('посторонние', masked, round(time.time() - t0), 'с', flush=True)
    for c in CFG:
        g, k, n = gen[c], im[c], len(gal)
        out[f'side{c[0]}_det{c[1]}_{"mask" if masked else "plain"}'] = {
            'n': n, 'no_face': sum(a for a, _, _ in g), 'auto_correct': sum(d == Decision.ACCEPT and ok for _, d, ok in g),
            'auto_wrong': sum(d == Decision.ACCEPT and not ok for _, d, ok in g),
            'review_correct': sum(d == Decision.REVIEW and ok for _, d, ok in g),
            'review_wrong': sum(d == Decision.REVIEW and not ok for _, d, ok in g),
            'unknown': sum(d == Decision.UNKNOWN for _, d, _ in g),
            'imp_n': len(k), 'imp_no_face': sum(a for a, _ in k), 'imp_auto': sum(d == Decision.ACCEPT for _, d in k),
            'imp_review': sum(d == Decision.REVIEW for _, d in k)}
    json.dump({'results': out, 'face_width_median': {f'{a}_{b}': round(float(np.median(w)), 1) for (a, b), w in wid.items()},
               'gallery': {k: len(x) for k, x in ids.items()}}, open(OUT, 'w'), ensure_ascii=False, indent=1)
print('готово', round(time.time() - t0), 'с', flush=True)
