"""Run with lm_4 from the project root. No external services required."""
import base64
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import threading
import unittest

import numpy as np
from app import web_demo as web
from tools.field_test import match, register_custom_modules, YOLO


class Matching(unittest.TestCase):
    def test_unique_and_class(self):
        box = np.array([[0,0,10,10]])
        truth = np.array([0]), box
        pred = np.repeat(box,3,axis=0), np.array([.9,.8,.7]), np.array([1,0,0])
        self.assertEqual(match(truth,pred,.25),(1,2,0))
        self.assertEqual(match(truth,pred,.85),(0,1,1))

    def test_matched_split(self):
        root = Path('data/pcb_yolo/matched')
        if not root.exists(): self.skipTest('Matched split unavailable')
        for split in ('val','test','train'):
            def read(group):
                return {p.name:p.read_bytes() for p in (root/group/split/'labels').glob('*.txt')}
            a,b = read('clean'),read('leaky')
            if split == 'train':
                self.assertEqual(len(a),481)
                self.assertEqual(len(a.keys()-b.keys()),60)
                self.assertCountEqual([v.split()[0] for v in a.values()],[v.split()[0] for v in b.values()])
            else:
                self.assertEqual(a,b)
                self.assertEqual(len(a),92 if split=='val' else 60)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        register_custom_modules()
        weight = Path('runs/detect/p2ema_board/weights/best.pt')
        image = Path('data/pcb_yolo/board/test/images/09_missing_hole_01.jpg')
        if not weight.exists() or not image.exists():
            raise unittest.SkipTest('Local model and test image required')
        cls.raw = image.read_bytes()
        cls.server = web.ThreadingHTTPServer(('127.0.0.1',0),web.Handler)
        cls.server.enable_ai = False
        cls.server.detector = web.Detector(YOLO(str(weight)),weight,640,web.CLASS_ZH)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, body=None, headers=None):
        from contextlib import closing
        with closing(HTTPConnection('127.0.0.1',self.server.server_port,timeout=30)) as conn:
            conn.request('GET' if body is None else 'POST',path,body,headers or {})
            res = conn.getresponse()
            return res.status, res.read()

    def test_rejection(self):
        for query in ('','?conf=nan','?conf=2','?mode=unknown','?conf=bad'):
            self.assertEqual(self.request('/api/detect_raw'+query,b'bad')[0],400)
        for body in (b'[]',b'{',b'{}',b'{"image":"x,??"}'):
            self.assertEqual(self.request('/api/detect',body)[0],400)

    def test_batch_order_and_isolation(self):
        def frame(data):
            return len(data).to_bytes(4, "big") + data
        payload = frame(self.raw) + frame(b"not an image") + frame(self.raw)
        code, raw = self.request("/api/detect_batch", payload)
        self.assertEqual(code, 200)
        first, bad, last = json.loads(raw)
        self.assertIn("error", bad)
        self.assertEqual(first["batch_size"], 2)
        self.assertEqual(first["boxes"], last["boxes"])
        self.assertEqual(first["conf_used"], .25)
        for invalid in (frame(b"x") * 5, payload[:-1], b""):
            self.assertEqual(self.request("/api/detect_batch", invalid)[0], 400)

    def test_single_and_parallel(self):
        body = json.dumps(dict(image='data:image/jpeg;base64,'+base64.b64encode(self.raw).decode()))
        code,raw = self.request('/api/detect',body)
        self.assertEqual(code,200,raw)
        data = json.loads(raw)
        self.assertEqual(len(data['boxes']),5)
        def run(mode):
            code,raw = self.request('/api/detect_raw?mode='+mode,self.raw)
            self.assertEqual(code,200,raw)
            return json.loads(raw)
        with ThreadPoolExecutor(3) as pool:
            rows = list(pool.map(run,['sensitive','full','strict']))
        self.assertEqual([r['conf_used'] for r in rows],[.15,.25,.5])
        self.assertEqual(rows[1]['boxes'],data['boxes'])
        self.assertEqual(len(data['model_sha256']),64)
        print('API ms:', [round(r['elapsed_ms'],2) for r in rows])


class LocalUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = web.ThreadingHTTPServer(('127.0.0.1', 0), web.Handler)
        cls.server.enable_ai = False
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    tearDownClass = classmethod(Integration.tearDownClass.__func__)
    request = Integration.request

    def test_local_only(self):
        self.assertEqual(self.request('/api/ai/chat',b'{}')[0],403)
        self.assertEqual(self.request('/api/detect_raw',b'x',{'Origin':'https://example.org'})[0],403)
        self.assertFalse(json.loads(self.request('/api/ai/config')[1])['enabled'])

    def test_page(self):
        code,body = self.request('/')
        self.assertEqual(code,200)
        self.assertIn(b'exportResults',body)
        self.assertNotIn(b'PASS',body)

    def test_workspace_assets(self):
        for url in ('/desk.js', '/desk.css'):
            code, data = self.request(url)
            self.assertEqual(code, 200)
            self.assertTrue(data)
        self.assertEqual(self.request('/api/samples')[0], 404)
        self.assertEqual(self.request('/sample/unknown.jpg')[0], 404)
        self.assertNotIn(b'/api/samples', self.request('/desk.js')[1])


if __name__ == '__main__':
    unittest.main()
