"""Полное время ответа сервера терминалу: HTTP-запрос с тремя снимками JPEG, все этапы распознавания,
запись отметки в PostgreSQL и ответ. Сервер запускается как в deploy: gunicorn, 1 процесс, 4 потока.

Запуск: python -m eval.speed_server --lfw /путь/к/lfw
Создается отдельная тестовая база, после замера она удаляется; рабочая база не затрагивается.
300 сотрудников по очереди, 3 серии с паузой 2 минуты, перед каждой серией журнал отметок очищается.
Порог «живости» на время замера равен 0: снимки LFW – не живые лица, а пройти должны все этапы, включая запись.
Не входят: съемка кадров в браузере (3 кадра с паузой 250 мс), сеть больницы, nginx с TLS."""
import argparse, json, os, random, subprocess, sys, time, urllib.request, uuid
os.environ['FACE_LIVENESS'] = '0'
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'config.settings')
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
PORT, ROUNDS, PAUSE = 8139, 3, 120


def frame(img):
    f = np.full((480, 640, 3), 90, np.uint8); f[52:427, 132:507] = cv2.resize(img, (375, 375)); return f


def post(url, token, jpg):
    b = uuid.uuid4().hex
    body = b''.join(f'--{b}\r\nContent-Disposition: form-data; name="frames"; filename="f{i}.jpg"\r\n'
                    'Content-Type: image/jpeg\r\n\r\n'.encode() + jpg + b'\r\n' for i in range(3)) + f'--{b}--\r\n'.encode()
    rq = urllib.request.Request(url, body, {'Content-Type': f'multipart/form-data; boundary={b}', 'X-Kiosk-Key': token})
    t = time.perf_counter()
    with urllib.request.urlopen(rq, timeout=30) as r: data = json.load(r)
    return (time.perf_counter() - t) * 1000, data['decision']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lfw', required=True)
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'speed_server.json'))
    a = ap.parse_args()
    import django; django.setup()
    from django.db import connection
    old = connection.settings_dict['NAME']
    test = connection.creation.create_test_db(verbosity=0, autoclobber=False)
    srv = None
    try:
        from apps.attendance import engine_service as es
        from apps.attendance.models import AccessPoint, AttendanceEvent as Ev
        from apps.staff.models import Department, Employee, FaceTemplate, Position
        people = sorted(os.listdir(a.lfw)); cnt = {p: len(os.listdir(os.path.join(a.lfw, p))) for p in people}
        gallery = random.Random(42).sample([p for p in people if cnt[p] >= 2], 300)
        img = lambda p, i: cv2.imread(os.path.join(a.lfw, p, f'{p}_{i:04d}.jpg'))
        eng = es.build_engine(); dep = Department.objects.create(name='Отделение', code='ОТД')
        pos = Position.objects.create(name='Должность', category='nurse')
        for k, p in enumerate(gallery, 1):
            e = Employee.objects.create(personnel_number=f'{k:05d}', last_name=f'Сотрудник{k}', first_name='Тест',
                                        department=dep, position=pos, consent='given')
            f = frame(img(p, 1)); v = eng.embedder.embed(__import__('recognition.align', fromlist=['x']).norm_crop(f, eng.main_face(f).kps))
            FaceTemplate.objects.create(employee=e, model_name=es.model_name(), vector=es.cipher().encrypt(v), quality=1)
        del eng
        point = AccessPoint(name='Вход', building='Стационар'); token = point.issue_token(); point.save()
        jpgs = [cv2.imencode('.jpg', frame(img(p, 2)), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes() for p in gallery]
        srv = subprocess.Popen([os.path.join(os.path.dirname(sys.executable), 'gunicorn'), 'config.wsgi', '-b', f'127.0.0.1:{PORT}',
                                '-w', '1', '--threads', '4', '--timeout', '60', '--log-level', 'error'], env={**os.environ, 'POSTGRES_DB': test})
        time.sleep(6); url = f'http://127.0.0.1:{PORT}/api/kiosk/recognize/'
        for j in jpgs[:3]: post(url, token, j)                        # загрузка моделей и прогрев
        res = {'employees': 300, 'jpeg_kb_median': round(float(np.median([len(j) for j in jpgs])) / 1024, 1), 'rounds': []}
        for r in range(ROUNDS):
            if r: time.sleep(PAUSE)
            Ev.objects.all().delete(); out = [post(url, token, j) for j in jpgs]
            dec = {}
            for _, d in out: dec[d] = dec.get(d, 0) + 1
            res['rounds'].append({'ms': [round(t, 1) for t, _ in out], 'decisions': dec, 'events_saved': Ev.objects.count()})
            print(r + 1, dec, 'записей', res['rounds'][-1]['events_saved'], 'медиана', round(float(np.median([t for t, _ in out]))), flush=True)
        v = np.array([x for r in res['rounds'] for x in r['ms']])
        res['summary'] = {'n': len(v), 'median': float(np.median(v)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max()),
                          'under_1s': int((v <= 1000).sum())}
        json.dump(res, open(a.out, 'w'), ensure_ascii=False, indent=1); print(res['summary'], res['jpeg_kb_median'])
    finally:
        if srv: srv.terminate(); srv.wait(15)
        connection.close(); time.sleep(1); connection.creation.destroy_test_db(old, verbosity=0)


if __name__ == '__main__':
    main()
