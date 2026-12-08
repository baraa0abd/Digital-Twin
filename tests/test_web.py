"""End-to-end check of the web API: list equipment, assess a held-out example, reject bad input."""
import json
import threading
import unittest
import urllib.error
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from digital_twin.web import Handler, build_state


class WebApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        state = build_state(Path(__file__).parent.parent / "data")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, state=state))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def post(self, payload):
        request = urllib.request.Request(f"{self.base}/api/assess", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    def test_page_assets_and_assessment(self):
        with urllib.request.urlopen(self.base + "/") as response:
            self.assertIn(b"Equipment Health Check", response.read())
        with urllib.request.urlopen(self.base + "/api/assets") as response:
            assets = json.load(response)
        self.assertEqual(len(assets), 3)
        for asset in assets:
            for example in asset["examples"]:
                status, result = self.post({"asset": asset["id"], "reading": example["reading"]})
                self.assertEqual(status, 200)
                self.assertIn(result["tone"], {"good", "watch", "bad"})

    def test_bad_input_gets_plain_error(self):
        status, body = self.post({"asset": "pump_prognostics", "reading": {"shaft_power_kw": None}})
        self.assertEqual((status, body["error"]), (400, "Every reading must be a normal number"))
        self.assertEqual(self.post({"asset": "nope", "reading": {}})[0], 400)
        self.assertEqual(self.post({"asset": "pump_prognostics", "reading": {}})[0], 400)


if __name__ == "__main__":
    unittest.main()
