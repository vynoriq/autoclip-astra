import json
import threading
import urllib.request

from autoclip_astra import config
from autoclip_astra.server import App, Server, make_handler


def _start(tmp_path):
    srv = Server(("127.0.0.1", 0), make_handler(App(tmp_path / "out")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())


def test_ui_serves_page_and_saves_key_locally(tmp_path):
    srv, base = _start(tmp_path)
    try:
        html = urllib.request.urlopen(base + "/").read().decode()
        assert "AutoClip" in html and "/static/app.js" in html
        st = json.loads(urllib.request.urlopen(base + "/api/status").read())
        assert st["key_source"] == "none"
        r = _post(base + "/api/settings", {"openai_api_key": "sk-test-0000000000000000"})
        assert r["key_source"] == "settings" and "0000000000000000" not in r["key_masked"]
        assert json.loads(config.SETTINGS.read_text())["openai_api_key"].startswith("sk-test")
        _post(base + "/api/settings", {"openai_api_key": ""})
        assert config.key_source() == "none"
        # path traversal is refused
        try:
            urllib.request.urlopen(base + "/out/..%2F..%2Fsecret.txt")
            raised = False
        except urllib.error.HTTPError as e:
            raised = e.code in (400, 404)
        assert raised
    finally:
        srv.shutdown()
        srv.server_close()
