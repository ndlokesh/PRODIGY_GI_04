/* ─────────────────────────────────────────────────────────────────
   pix2pix Studio — Frontend Logic
   ───────────────────────────────────────────────────────────────── */

// ── State ──────────────────────────────────────────────────────────
let currentModel   = 'pix2pix';
let uploadedFile   = null;
let outputDataURL  = null;
let isDragging     = false;

// ── DOM refs ───────────────────────────────────────────────────────
const uploadZone   = document.getElementById('upload-zone');
const uploadInner  = document.getElementById('upload-inner');
const fileInput    = document.getElementById('file-input');
const btnTranslate = document.getElementById('btn-translate');
const btnClear     = document.getElementById('btn-clear');
const btnDownload  = document.getElementById('btn-download');
const resultViewer = document.getElementById('result-viewer');
const spinner      = document.getElementById('spinner');
const modelGrid    = document.getElementById('model-grid');
const ckptFile     = document.getElementById('ckpt-file');
const ckptLabel    = document.getElementById('ckpt-label-text');
const ckptStatus   = document.getElementById('ckpt-status');
const toast        = document.getElementById('toast');
const demoBanner   = document.getElementById('demo-banner');
const deviceLabel  = document.getElementById('device-label');

// Stats
const statModel    = document.getElementById('stat-model');
const statTime     = document.getElementById('stat-time');
const statDevice   = document.getElementById('stat-device');
const statMode     = document.getElementById('stat-mode');

// Tabs & views
const tabSide      = document.getElementById('tab-side');
const tabSlider    = document.getElementById('tab-slider');
const sideView     = document.getElementById('side-view');
const sliderView   = document.getElementById('slider-view');

// Images
const inputImg     = document.getElementById('input-img');
const outputImg    = document.getElementById('output-img');
const compareBefore= document.getElementById('compare-before');
const compareAfter = document.getElementById('compare-after');
const compareHandle= document.getElementById('compare-handle');
const compareWrap  = document.getElementById('compare-wrap');


// ── Init ───────────────────────────────────────────────────────────
async function init() {
  await loadModelStatus();
  setupDragDrop();
  setupComparisionSlider();
}

// ── Model status ───────────────────────────────────────────────────
async function loadModelStatus() {
  try {
    const res  = await fetch('/model_status');
    const data = await res.json();

    currentModel = data.current_model;
    deviceLabel.textContent = data.device.toUpperCase();
    statDevice.textContent  = data.device.toUpperCase();

    // Build model buttons
    modelGrid.innerHTML = '';
    for (const [key, info] of Object.entries(data.models)) {
      const btn = document.createElement('button');
      btn.className = `model-btn${key === currentModel ? ' active' : ''}`;
      btn.dataset.model = key;
      btn.innerHTML = `
        <span class="model-name">${info.label}</span>
        <span class="model-desc">${info.description}</span>
        <span class="model-badge ${info.checkpoint ? 'loaded' : 'demo'}">
          ${info.checkpoint ? 'Checkpoint loaded' : 'Demo mode'}
        </span>`;
      btn.addEventListener('click', () => selectModel(key));
      modelGrid.appendChild(btn);
    }
    updateStats();
  } catch(e) {
    showToast('Could not connect to server', 'error');
  }
}

// ── Select model ───────────────────────────────────────────────────
async function selectModel(key) {
  try {
    const res  = await fetch('/set_model', {
      method : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body   : JSON.stringify({ model: key }),
    });
    const data = await res.json();
    currentModel = key;

    document.querySelectorAll('.model-btn').forEach(b => b.classList.toggle('active', b.dataset.model === key));
    statModel.textContent = data.label;
    statMode.textContent  = data.demo ? 'Demo' : 'Trained';
    showToast(`Model: ${data.label}`, 'success');
  } catch(e) {
    showToast('Failed to set model', 'error');
  }
}

// ── Checkpoint upload ──────────────────────────────────────────────
ckptFile.addEventListener('change', async () => {
  const file = ckptFile.files[0];
  if (!file) return;

  ckptLabel.textContent = `Uploading ${file.name}…`;
  const fd = new FormData();
  fd.append('file',  file);
  fd.append('model', currentModel);

  try {
    const res  = await fetch('/load_checkpoint', { method: 'POST', body: fd });
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    ckptStatus.textContent = `Checkpoint loaded: ${data.filename}`;
    ckptStatus.classList.remove('hidden');
    ckptLabel.textContent = file.name;
    statMode.textContent  = 'Trained';
    showToast('Checkpoint loaded!', 'success');

    // Refresh model badges
    await loadModelStatus();
  } catch(e) {
    showToast(`Checkpoint error: ${e.message}`, 'error');
    ckptLabel.textContent = 'Click to upload .pth checkpoint';
  }
});

// ── Drag & Drop ────────────────────────────────────────────────────
function setupDragDrop() {
  ['dragenter','dragover'].forEach(evt =>
    uploadZone.addEventListener(evt, e => { e.preventDefault(); uploadZone.classList.add('drag-over'); })
  );
  ['dragleave','drop'].forEach(evt =>
    uploadZone.addEventListener(evt, e => { e.preventDefault(); uploadZone.classList.remove('drag-over'); })
  );
  uploadZone.addEventListener('drop', e => {
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) setFile(file);
    else showToast('Please drop an image file', 'error');
  });
  uploadZone.addEventListener('click', () => { if (!uploadedFile) fileInput.click(); });
  fileInput.addEventListener('change', () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });
}

function setFile(file) {
  uploadedFile = file;
  const url = URL.createObjectURL(file);

  // Replace upload inner with preview
  uploadInner.innerHTML = `<img class="preview-img" src="${url}" alt="Preview" />`;
  uploadZone.classList.add('has-image');

  btnTranslate.disabled = false;
  btnClear.classList.remove('hidden');
  resultViewer.classList.add('hidden');
  outputDataURL = null;
}

function clearAll() {
  uploadedFile  = null;
  outputDataURL = null;
  fileInput.value = '';

  uploadInner.innerHTML = `
    <div class="upload-icon-wrap">
      <svg class="upload-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
        <path d="M3 15v4c0 1.1.9 2 2 2h14a2 2 0 002-2v-4M17 8l-5-5-5 5M12 3v12"/>
      </svg>
    </div>
    <h3 class="upload-title">Drop your image here</h3>
    <p class="upload-hint">or <label class="upload-link" for="file-input">browse files</label></p>
    <p class="upload-formats">PNG, JPEG, BMP, WEBP — up to 32 MB</p>`;

  uploadZone.classList.remove('has-image');
  btnTranslate.disabled = true;
  btnClear.classList.add('hidden');
  resultViewer.classList.add('hidden');
}

btnClear.addEventListener('click', clearAll);

// ── Translate ──────────────────────────────────────────────────────
btnTranslate.addEventListener('click', async () => {
  if (!uploadedFile) return;

  spinner.classList.remove('hidden');
  btnTranslate.disabled = true;

  const fd = new FormData();
  fd.append('image', uploadedFile);
  fd.append('model', currentModel);

  try {
    const res  = await fetch('/translate', { method: 'POST', body: fd });
    const data = await res.json();

    if (data.error) throw new Error(data.error);

    const inSrc  = `data:image/png;base64,${data.input_b64}`;
    const outSrc = `data:image/png;base64,${data.output_b64}`;
    outputDataURL = outSrc;

    // Populate images
    inputImg.src  = inSrc;  outputImg.src  = outSrc;
    compareBefore.src = inSrc; compareAfter.src = outSrc;

    // Show result
    resultViewer.classList.remove('hidden');
    demoBanner.classList.toggle('hidden', !data.demo);

    // Stats
    statModel.textContent  = data.label;
    statTime.textContent   = `${data.time_ms} ms`;
    statDevice.textContent = data.device.toUpperCase();
    statMode.textContent   = data.demo ? 'Demo' : 'Trained';

    showToast(`Done in ${data.time_ms} ms`, 'success');

    // Reset slider
    compareAfter.style.clipPath = 'inset(0 0 0 50%)';
    compareAfter.style.webkitClipPath = 'inset(0 0 0 50%)';
    compareHandle.style.left = '50%';

  } catch(e) {
    showToast(`Error: ${e.message}`, 'error');
  } finally {
    spinner.classList.add('hidden');
    btnTranslate.disabled = false;
  }
});

// ── Download ───────────────────────────────────────────────────────
btnDownload.addEventListener('click', () => {
  if (!outputDataURL) return;
  const a  = document.createElement('a');
  a.href   = outputDataURL;
  a.download = `translated_${currentModel}_${Date.now()}.png`;
  a.click();
});

// ── Tab switching ──────────────────────────────────────────────────
tabSide.addEventListener('click', () => {
  tabSide.classList.add('active');
  tabSlider.classList.remove('active');
  sideView.classList.remove('hidden');
  sliderView.classList.add('hidden');
});
tabSlider.addEventListener('click', () => {
  tabSlider.classList.add('active');
  tabSide.classList.remove('active');
  sliderView.classList.remove('hidden');
  sideView.classList.add('hidden');
});

// ── Before/After comparison slider ────────────────────────────────
function setupComparisionSlider() {
  let dragging = false;

  function setSlider(pct) {
    pct = Math.max(0, Math.min(100, pct));
    compareAfter.style.clipPath = `inset(0 0 0 ${pct}%)`;
    compareAfter.style.webkitClipPath = `inset(0 0 0 ${pct}%)`;
    compareHandle.style.left  = `${pct}%`;
  }

  function getPercent(e) {
    const rect = compareWrap.getBoundingClientRect();
    const x    = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
    return (x / rect.width) * 100;
  }

  compareWrap.addEventListener('mousedown',  e => { dragging = true; setSlider(getPercent(e)); });
  compareWrap.addEventListener('touchstart', e => { dragging = true; setSlider(getPercent(e)); }, { passive: true });

  window.addEventListener('mousemove',  e => { if (dragging) setSlider(getPercent(e)); });
  window.addEventListener('touchmove',  e => { if (dragging) setSlider(getPercent(e)); }, { passive: true });

  window.addEventListener('mouseup',  () => dragging = false);
  window.addEventListener('touchend', () => dragging = false);
}

// ── Toast helper ───────────────────────────────────────────────────
let toastTimer;
function showToast(msg, type = '') {
  clearTimeout(toastTimer);
  toast.textContent = msg;
  toast.className   = `toast${type ? ' ' + type : ''}`;
  toast.classList.remove('hidden');
  toastTimer = setTimeout(() => toast.classList.add('hidden'), 3000);
}

// ── Stats init ─────────────────────────────────────────────────────
function updateStats() {
  statModel.textContent = '—';
  statTime.textContent  = '—';
  statMode.textContent  = '—';
}

// ── Boot ───────────────────────────────────────────────────────────
init();
