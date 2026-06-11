"""
pix2pix Web App -- Flask Backend (debugged)
============================================
Fixes:
  - /load_checkpoint 500 error (DataParallel prefix stripping + robust key lookup)
  - Unicode bullet chars replaced with ASCII (Windows cp1252 safe)
  - SPADE inference: uses image as seg map in demo mode
  - _tensor_to_b64: proper uint8 clamping
  - All errors returned as JSON with stack trace in debug mode
  - favicon 404 suppressed
  - Model loaded-status reflects actual state correctly
"""

import sys, os, io, base64, uuid, time, traceback, logging
from pathlib import Path

from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
import torch
import torchvision.transforms as transforms

# ── Path setup ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from pix2pix_cGAN import UNetGenerator
from extensions.cyclegan import ResNetGenerator
from extensions.spade import SPADEGenerator

# ── Flask app ────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB

# Suppress werkzeug request logs for cleaner output
log = logging.getLogger("werkzeug")
log.setLevel(logging.WARNING)

UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Device: {DEVICE}")

# ── Global model registry ────────────────────────────────────────────────────
# NOTE: Use only ASCII in description strings (Windows cp1252 safe)
MODELS = {
    "pix2pix": {
        "label"      : "pix2pix (U-Net)",
        "description": "Paired image translation - U-Net + PatchGAN",
        "instance"   : None,
        "checkpoint" : None,
    },
    "cyclegan": {
        "label"      : "CycleGAN (ResNet-9)",
        "description": "Unpaired translation - ResNet + LSGAN",
        "instance"   : None,
        "checkpoint" : None,
    },
    "spade": {
        "label"      : "SPADE (GauGAN)",
        "description": "Segmentation-to-image - Spatially-adaptive norm",
        "instance"   : None,
        "checkpoint" : None,
    },
}

CURRENT_MODEL = "pix2pix"


# ── Model helpers ─────────────────────────────────────────────────────────────
def _build_net(model_type: str):
    """Instantiate a fresh network for the given model type."""
    if model_type == "pix2pix":
        return UNetGenerator(in_channels=3, out_channels=3, ngf=64).to(DEVICE)
    elif model_type == "cyclegan":
        return ResNetGenerator(in_channels=3, out_channels=3, ngf=64).to(DEVICE)
    elif model_type == "spade":
        # label_nc=3 so a regular RGB image can be used as input in demo mode
        return SPADEGenerator(label_nc=3, ngf=32, img_size=256, z_dim=0).to(DEVICE)
    else:
        raise ValueError(f"Unknown model type: {model_type!r}")


def _strip_ddp_prefix(state_dict: dict) -> dict:
    """
    Remove 'module.' prefix added by nn.DataParallel / DistributedDataParallel.
    Allows loading checkpoints saved with multi-GPU training on a single GPU.
    """
    new_sd = {}
    for k, v in state_dict.items():
        new_k = k[len("module."):] if k.startswith("module.") else k
        new_sd[new_k] = v
    return new_sd


def _load_model(model_type: str, checkpoint_path: str = None):
    """
    Build the model, optionally load weights from a checkpoint.
    Handles:
      - Multiple checkpoint key formats: 'netG', 'G', 'generator', bare state_dict
      - DataParallel 'module.' prefix stripping
      - strict=False so partially-matching checkpoints still load
    """
    net = _build_net(model_type)
    net.eval()
    MODELS[model_type]["instance"]   = net
    MODELS[model_type]["checkpoint"] = None

    if checkpoint_path and Path(checkpoint_path).exists():
        try:
            ckpt = torch.load(checkpoint_path, map_location=DEVICE)

            # Locate the generator state dict inside the checkpoint
            if isinstance(ckpt, dict):
                for key in ("netG", "G", "generator", "state_dict", "model"):
                    if key in ckpt:
                        state = ckpt[key]
                        break
                else:
                    # Assume the whole dict IS the state dict
                    state = ckpt
            else:
                state = ckpt   # raw state dict

            state = _strip_ddp_prefix(state)
            missing, unexpected = net.load_state_dict(state, strict=False)

            if missing:
                print(f"  [WARN] Missing keys ({len(missing)}): {missing[:3]}...")
            if unexpected:
                print(f"  [WARN] Unexpected keys ({len(unexpected)}): {unexpected[:3]}...")

            MODELS[model_type]["checkpoint"] = checkpoint_path
            print(f"  [OK] Loaded checkpoint: {Path(checkpoint_path).name}")

        except Exception as e:
            print(f"  [ERR] Failed to load checkpoint: {e}")
            # Keep model with random weights but mark checkpoint as failed
            MODELS[model_type]["checkpoint"] = None
            raise RuntimeError(f"Checkpoint load failed: {e}") from e
    else:
        print(f"  [INFO] No checkpoint for {model_type} -- demo mode (random weights)")

    return net


# ── Image utilities ───────────────────────────────────────────────────────────
def _pil_to_tensor(pil_img: Image.Image, size: int = 256) -> torch.Tensor:
    """PIL Image -> normalised [-1,1] tensor [1,C,H,W]."""
    tf = transforms.Compose([
        transforms.Resize((size, size), Image.BICUBIC),
        transforms.ToTensor(),                           # [0,1]
        transforms.Normalize([0.5]*3, [0.5]*3),         # [-1,1]
    ])
    return tf(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)


def _tensor_to_b64(tensor: torch.Tensor) -> str:
    """Convert output tensor [1,3,H,W] in [-1,1] -> base64-encoded PNG string."""
    arr = tensor.squeeze(0).cpu().detach().float()
    arr = ((arr.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)
    arr = arr.permute(1, 2, 0).numpy()            # [H,W,3]
    pil = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _pil_to_b64(pil_img: Image.Image, size: int = 256) -> str:
    """Resize PIL image -> base64 PNG."""
    pil_img = pil_img.convert("RGB").resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    return "", 204   # No content -- suppress 404 spam


@app.route("/model_status")
def model_status():
    status = {}
    for key, info in MODELS.items():
        status[key] = {
            "label"      : info["label"],
            "description": info["description"],
            "loaded"     : info["instance"] is not None,
            "checkpoint" : Path(info["checkpoint"]).name if info["checkpoint"] else None,
        }
    return jsonify({
        "models"       : status,
        "current_model": CURRENT_MODEL,
        "device"       : str(DEVICE),
    })


@app.route("/set_model", methods=["POST"])
def set_model():
    global CURRENT_MODEL
    data = request.get_json(silent=True) or {}
    model_type = data.get("model", "pix2pix")

    if model_type not in MODELS:
        return jsonify({"error": f"Unknown model: {model_type!r}"}), 400

    CURRENT_MODEL = model_type

    # Lazy-load with random weights if not yet loaded
    if MODELS[model_type]["instance"] is None:
        try:
            _load_model(model_type)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return jsonify({
        "ok"    : True,
        "model" : model_type,
        "label" : MODELS[model_type]["label"],
        "demo"  : MODELS[model_type]["checkpoint"] is None,
    })


@app.route("/load_checkpoint", methods=["POST"])
def load_checkpoint():
    """Accept a .pth file upload and load its weights into the chosen model."""
    global CURRENT_MODEL

    if "file" not in request.files:
        return jsonify({"error": "No file in request. Send as multipart form-data with key 'file'."}), 400

    f          = request.files["file"]
    model_type = request.form.get("model", CURRENT_MODEL)

    if model_type not in MODELS:
        return jsonify({"error": f"Unknown model: {model_type!r}"}), 400

    if not f.filename.endswith(".pth"):
        return jsonify({"error": "File must be a .pth checkpoint"}), 400

    # Save uploaded file
    safe_name  = f"ckpt_{model_type}_{uuid.uuid4().hex[:8]}.pth"
    ckpt_path  = str(UPLOAD_DIR / safe_name)
    try:
        f.save(ckpt_path)
    except Exception as e:
        return jsonify({"error": f"Could not save file: {e}"}), 500

    # Load into model
    try:
        _load_model(model_type, ckpt_path)
    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

    return jsonify({
        "ok"      : True,
        "model"   : model_type,
        "label"   : MODELS[model_type]["label"],
        "filename": safe_name,
    })


@app.route("/translate", methods=["POST"])
def translate():
    """
    POST /translate  (multipart/form-data)
      image : image file
      model : model key (optional)

    Returns JSON:
      input_b64, output_b64, model, label, demo, time_ms, device
    """
    global CURRENT_MODEL

    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in request"}), 400

    model_type = request.form.get("model", CURRENT_MODEL)
    if model_type not in MODELS:
        return jsonify({"error": f"Unknown model: {model_type!r}"}), 400

    CURRENT_MODEL = model_type

    # Lazy load
    if MODELS[model_type]["instance"] is None:
        try:
            _load_model(model_type)
        except Exception as e:
            return jsonify({"error": f"Model load failed: {e}"}), 500

    net = MODELS[model_type]["instance"]

    # Decode uploaded image
    try:
        pil_img = Image.open(request.files["image"].stream).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot read image: {e}"}), 400

    input_b64 = _pil_to_b64(pil_img, size=256)

    # Run inference
    try:
        t0  = time.perf_counter()
        src = _pil_to_tensor(pil_img, size=256)

        with torch.no_grad():
            if model_type == "spade":
                # In demo mode treat the image itself as the "segmentation map"
                out = net(src)
            else:
                out = net(src)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        output_b64 = _tensor_to_b64(out)

    except Exception as e:
        return jsonify({"error": f"Inference failed: {e}", "trace": traceback.format_exc()}), 500

    return jsonify({
        "ok"        : True,
        "input_b64" : input_b64,
        "output_b64": output_b64,
        "model"     : model_type,
        "label"     : MODELS[model_type]["label"],
        "demo"      : MODELS[model_type]["checkpoint"] is None,
        "time_ms"   : elapsed_ms,
        "device"    : str(DEVICE),
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  pix2pix Studio  --  Web App")
    print(f"  Device : {DEVICE}")
    print("  URL    : http://127.0.0.1:5000")
    print("="*55 + "\n")

    # Pre-load pix2pix in demo mode so first request is fast
    _load_model("pix2pix")

    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
