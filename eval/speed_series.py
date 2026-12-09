"""Серия замеров ответа терминалу: 12 раундов, старт раунда каждые 2 мин, в раунде по 20 обращений (3 кадра)
для входа детектора 640 и 320; порядок настроек чередуется. Способ и кадр те же, что в eval/speed.py.
Показатели (заданы до замеров): медиана, 95-й процентиль, доля ответов не дольше 1 с."""
import argparse, json, os, time, datetime
import cv2, numpy as np
from eval.speed import make_frame
from recognition.engine import EngineConfig, FaceEngine
ap = argparse.ArgumentParser()
ap.add_argument('--models', required=True)
ap.add_argument('--lfw', required=True)
ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'speed_series.json'))
a_ = ap.parse_args()
M, LFW, OUT = a_.models, a_.lfw, a_.out
ROUNDS, N, WARM, STEP = 12, 20, 3, 120
def stat():
    v = list(map(int, open('/proc/stat').readline().split()[1:9])); return v[7], sum(v)
frame = make_frame(LFW); rng = np.random.default_rng(0)
gal = [(i, rng.normal(size=512).astype(np.float32)) for i in range(1, 301)]
eng = {}
for s in (640, 320):
    eng[s] = FaceEngine(EngineConfig(models_dir=M, det_size=s)); eng[s].gallery.load(gal)
jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
res = {'frame_faces': len(eng[640].detector.detect(frame)), 'rounds': []}
t00 = time.time()
for r in range(ROUNDS):
    time.sleep(max(0, t00 + r * STEP - time.time()))
    row = {'start': datetime.datetime.now().isoformat(timespec='seconds'), 'load': os.getloadavg()[0]}
    for s in ((640, 320) if r % 2 == 0 else (320, 640)):
        for _ in range(WARM): eng[s].identify([frame] * 3)
        s0, a0 = stat(); ts, det = [], []
        for _ in range(N):
            t = time.perf_counter(); x = eng[s].identify([frame] * 3); ts.append(time.perf_counter() - t)
            det.append(x.timings['detect'])
        s1, a1 = stat()
        row[str(s)] = {'ms': [round(t * 1000, 1) for t in ts], 'detect_ms': [round(t * 1000, 1) for t in det],
                       'steal': round((s1 - s0) / max(1, a1 - a0), 4)}
    t = time.perf_counter()
    for _ in range(30): cv2.imdecode(jpg, 1)
    row['decode3_ms'] = round((time.perf_counter() - t) / 10 * 1000, 1)
    res['rounds'].append(row); json.dump(res, open(OUT, 'w'), ensure_ascii=False, indent=1)
    print(row['start'], *(f"{s}: мед {np.median(row[str(s)]['ms']):.0f} макс {max(row[str(s)]['ms']):.0f} steal {row[str(s)]['steal']:.1%}" for s in (640, 320)), flush=True)
