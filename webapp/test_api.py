"""Live API test for the pix2pix Flask web app."""
import urllib.request, json, io, http.client
from PIL import Image

BASE = "http://127.0.0.1:5000"
PASS = 0; FAIL = 0

def ok(msg):
    global PASS; PASS += 1; print(f"  PASS: {msg}")

def fail(msg):
    global FAIL; FAIL += 1; print(f"  FAIL: {msg}")

# ── Test 1: GET /model_status ─────────────────────────────────────
print("Test 1: GET /model_status")
try:
    r    = urllib.request.urlopen(f"{BASE}/model_status")
    data = json.loads(r.read())
    models = list(data["models"].keys())
    ok(f"status={r.status}  models={models}  device={data['device']}")
except Exception as e:
    fail(str(e))

# ── Test 2: POST /set_model ───────────────────────────────────────
print("Test 2: POST /set_model (pix2pix)")
try:
    req  = urllib.request.Request(
        f"{BASE}/set_model",
        data    = json.dumps({"model": "pix2pix"}).encode(),
        headers = {"Content-Type": "application/json"},
        method  = "POST",
    )
    r    = urllib.request.urlopen(req)
    data = json.loads(r.read())
    ok(f"status={r.status}  label={data.get('label')}  demo={data.get('demo')}")
except Exception as e:
    fail(str(e))

# ── Test 3: POST /translate (synthetic image) ─────────────────────
print("Test 3: POST /translate")
try:
    img = Image.new("RGB", (256, 256), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    buf.seek(0)
    img_bytes = buf.read()

    boundary = "----BOUNDARY123"
    body  = f"--{boundary}\r\n"
    body += 'Content-Disposition: form-data; name="model"\r\n\r\npix2pix\r\n'
    body += f"--{boundary}\r\n"
    body += 'Content-Disposition: form-data; name="image"; filename="test.jpg"\r\n'
    body += "Content-Type: image/jpeg\r\n\r\n"
    body  = body.encode()
    body += img_bytes
    body += f"\r\n--{boundary}--\r\n".encode()

    conn = http.client.HTTPConnection("127.0.0.1", 5000, timeout=60)
    conn.request(
        "POST", "/translate", body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    resp = conn.getresponse()
    data = json.loads(resp.read())
    if data.get("ok"):
        ok(f"status={resp.status}  time={data['time_ms']}ms  demo={data['demo']}  output_size={len(data['output_b64'])} chars")
    else:
        fail(f"Server error: {data.get('error')}\n{data.get('trace','')[:500]}")
except Exception as e:
    fail(str(e))

# ── Test 4: POST /set_model cyclegan ─────────────────────────────
print("Test 4: POST /set_model (cyclegan)")
try:
    req  = urllib.request.Request(
        f"{BASE}/set_model",
        data    = json.dumps({"model": "cyclegan"}).encode(),
        headers = {"Content-Type": "application/json"},
        method  = "POST",
    )
    r    = urllib.request.urlopen(req)
    data = json.loads(r.read())
    ok(f"status={r.status}  label={data.get('label')}")
except Exception as e:
    fail(str(e))

# ── Test 5: POST /translate with cyclegan ────────────────────────
print("Test 5: POST /translate (cyclegan)")
try:
    img = Image.new("RGB", (512, 256), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    buf.seek(0)
    img_bytes = buf.read()

    boundary = "----BOUNDARY456"
    body  = f"--{boundary}\r\n"
    body += 'Content-Disposition: form-data; name="model"\r\n\r\ncyclegan\r\n'
    body += f"--{boundary}\r\n"
    body += 'Content-Disposition: form-data; name="image"; filename="test.png"\r\n'
    body += "Content-Type: image/png\r\n\r\n"
    body  = body.encode()
    body += img_bytes
    body += f"\r\n--{boundary}--\r\n".encode()

    conn = http.client.HTTPConnection("127.0.0.1", 5000, timeout=60)
    conn.request(
        "POST", "/translate", body,
        {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    resp = conn.getresponse()
    data = json.loads(resp.read())
    if data.get("ok"):
        ok(f"status={resp.status}  time={data['time_ms']}ms")
    else:
        fail(f"Server error: {data.get('error')}")
except Exception as e:
    fail(str(e))

# ── Summary ────────────────────────────────────────────────────────
print()
print("=" * 40)
print(f"  Results: {PASS} passed  {FAIL} failed")
print("=" * 40)
