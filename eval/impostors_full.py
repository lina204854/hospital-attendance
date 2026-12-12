"""Проверка доли ложных допусков на всех людях LFW, у которых один снимок (4 069 человек).

Запуск: python -m eval.impostors_full --lfw /путь/к/lfw --models /путь/к/моделям
База из 300 эталонов, маски, правило решения и пороги 0,40/0,25/0,05 те же, что в eval.thresholds и eval.frame_accuracy.
Первые 1 000 посторонних (seed 42) использовались при подборе порогов, остальные 3 069 в подборе не участвовали
и считаются отдельно. Условия опыта заданы до запуска, пороги по его итогам не меняются.
crop  – исходный снимок LFW; frame – снимок в кадре терминала 640 x 480, сторона 375 точек. Вход детектора 320.
Верхняя граница – односторонняя, доверительная вероятность 95 % (точный биномиальный метод Клоппера – Пирсона)."""
import argparse, json, os, random, time
from math import exp, lgamma, log, log1p
from types import SimpleNamespace
import cv2, numpy as np
from eval.lfw_experiments import HERE, Extractor
from recognition.align import norm_crop
from recognition.matcher import Thresholds, decide
from recognition.types import Decision, Match

TH = Thresholds(accept=0.40, review=0.25, margin=0.05)


def upper(k, n, conf=0.95):
    """Верхняя граница доли при k ошибках в n попытках."""
    def cdf(p):
        return sum(exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log1p(-p)) for i in range(k + 1))
    a, b = 1e-12, 1 - 1e-12
    for _ in range(100):
        m = (a + b) / 2
        a, b = (m, b) if cdf(m) > 1 - conf else (a, m)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lfw', required=True)
    ap.add_argument('--models', required=True)
    ap.add_argument('--cache', default=os.environ.get('EVAL_CACHE', os.path.join(HERE, 'cache')))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'impostors_full.json'))
    a = ap.parse_args()
    ex = Extractor(SimpleNamespace(lfw=a.lfw, models=a.models, rec='buffalo_l/w600k_r50.onnx', cache=a.cache))
    people = sorted(os.listdir(a.lfw)); cnt = {p: len(os.listdir(os.path.join(a.lfw, p))) for p in people}
    single = [p for p in people if cnt[p] == 1]
    rnd = random.Random(42)                                  # тот же отбор, что в lfw_experiments
    gallery = rnd.sample([p for p in people if cnt[p] >= 2], 300)
    first = rnd.sample(single, 1000); rest = [p for p in single if p not in set(first)]

    def near(faces, c): return min(faces, key=lambda x: np.linalg.norm((x.bbox[:2] + x.bbox[2:]) / 2 - c)) if faces else None

    def masked_photo(p):
        import zlib
        img = cv2.imread(ex.path((p, 1))); f = near(ex.det.detect(img), np.array(img.shape[1::-1]) / 2)
        if f is None: return None
        color = 'blue' if zlib.crc32(f'{p}_0001_m'.encode()) % 2 else 'white'
        return ex.painter.paint(img, ex.painter.landmarks(img, f.bbox, f.kps), color)

    def frame_vec(img, side=375):
        if img is None: return None
        fr = np.full((480, 640, 3), 90, np.uint8); y, x = (480 - side) // 2, (640 - side) // 2
        fr[y:y + side, x:x + side] = cv2.resize(img, (side, side))
        f = near(ex.det.detect(fr), np.array([320, 240]))
        if f is None or min(f.width, f.height) < 60: return None
        return ex.rec.embed(norm_crop(fr, f.kps))

    t0 = time.time()
    G = {'crop': np.stack([ex.vec((p, 1)) for p in gallery]),
         'frame': np.stack([frame_vec(cv2.imread(ex.path((p, 1)))) for p in gallery])}

    def match(v, kind):
        if v is None: return Match(None, -1.0)
        s = G[kind] @ v; o = np.argsort(-s); return Match(int(o[0]), float(s[o[0]]), float(s[o[1]]))

    rows = {f'{k}_{m}': {} for k in G for m in ('plain', 'mask')}
    for i, p in enumerate(first + rest, 1):
        raw = cv2.imread(ex.path((p, 1)))
        for m in ('plain', 'mask'):
            for k in G:
                v = ex.vec((p, 1), m == 'mask') if k == 'crop' else frame_vec(raw if m == 'plain' else masked_photo(p))
                r = match(v, k); rows[f'{k}_{m}'][p] = (v is None, decide(r, TH), r)
        if i % 250 == 0: print(i, round(time.time() - t0), 'с', flush=True)

    def summary(d, names):
        n = len(names); k = sum(d[p][1] == Decision.ACCEPT for p in names)
        return {'n': n, 'no_face': sum(d[p][0] for p in names), 'auto': k, 'auto_share': k / n, 'auto_upper95': upper(k, n),
                'review': sum(d[p][1] == Decision.REVIEW for p in names), 'score_max': round(max(d[p][2].score for p in names), 4)}
    out = {'gallery': len(gallery), 'thresholds': [TH.accept, TH.review, TH.margin], 'results': {}, 'top': {}}
    for key, d in rows.items():
        out['results'][key] = {'first1000': summary(d, first), 'new': summary(d, rest), 'all': summary(d, first + rest)}
        top = sorted(d, key=lambda p: -d[p][2].score)[:8]
        out['top'][key] = [[p, gallery[d[p][2].employee_id], round(d[p][2].score, 4), d[p][1].name] for p in top]
    json.dump(out, open(a.out, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)); print('готово', round(time.time() - t0), 'с')


if __name__ == '__main__':
    main()
