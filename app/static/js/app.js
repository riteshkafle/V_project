const API = "/api";

// ── Feature configs ──────────────────────────────────────
const SYNC_FEATURES = new Set(["video-editor", "enhance-speech", "ai-reframe", "upscale", "discover-clips", "script-to-video"]);

const FEATURE_CONFIG = {
  "long-to-shorts": {
    title: "Long to Shorts",
    description: "AI finds hooks, highlights, and turns your video into viral shorts.",
    inputType: "video",
    cta: "Find viral clips",
    endpoint: "discover-clips",
    resultType: "clips",
  },
  "ai-captions": {
    title: "AI Captions",
    description: "Auto-transcribe and burn animated word-by-word captions directly into your video.",
    inputType: "video",
    cta: "Add captions",
  },
  "video-editor": {
    title: "Video Editor",
    description: "Trim and cut your video to the exact segment you need. Stream-copy means no quality loss.",
    inputType: "video",
    cta: "Trim video",
    options: [
      { type: "number", id: "start_time", label: "Start time (seconds)", placeholder: "0.0" },
      { type: "number", id: "end_time", label: "End time (seconds)", placeholder: "30.0" },
    ],
  },
  "enhance-speech": {
    title: "Enhance Speech",
    description: "Reduce background noise, normalize volume, and boost vocal clarity with AI-powered audio processing.",
    inputType: "video",
    cta: "Enhance audio",
  },
  "ai-reframe": {
    title: "AI Reframe",
    description: "AI detects faces and key subjects, then intelligently crops your video to any aspect ratio.",
    inputType: "video",
    cta: "Reframe video",
    options: [
      { type: "select", id: "aspect_ratio", label: "Target aspect ratio",
        choices: [
          { value: "9:16", label: "9:16 (Vertical / Reels)" },
          { value: "1:1", label: "1:1 (Square)" },
          { value: "16:9", label: "16:9 (Landscape)" },
        ],
      },
    ],
  },
  "ai-broll": {
    title: "AI B-Roll",
    description: "AI analyzes your video's transcript, generates scene descriptions, and creates matching B-roll clips.",
    inputType: "video",
    cta: "Generate B-Roll",
  },
  "ai-hook": {
    title: "AI Hook",
    description: "AI writes a scroll-stopping hook, synthesizes voiceover, and overlays it on your video's first 5 seconds.",
    inputType: "video",
    cta: "Generate hook",
  },
  "upscale": {
    title: "Upscale",
    description: "Upscale your video resolution using high-quality resampling for sharper, crisper output.",
    inputType: "video",
    cta: "Upscale video",
    options: [
      { type: "select", id: "target_resolution", label: "Target resolution",
        choices: [
          { value: "1080p", label: "1080p (Full HD)" },
          { value: "4k", label: "4K (Ultra HD)" },
        ],
      },
    ],
  },
  "script-to-video": {
    title: "Script to Video",
    description: "Write a script and AI generates a complete video with scene-by-scene visuals and voiceover narration.",
    inputType: "text",
    cta: "Generate video",
  },
};

const STAGE_LABELS = {
  audio_extraction: "Extracting audio...",
  transcription: "Transcribing with Whisper...",
  keyframe_extraction: "Analyzing video frames...",
  clip_discovery: "AI finding viral moments...",
  thumbnails: "Generating thumbnails...",
  clip_extraction: "Cutting preview clips...",
  caption_generation: "Applying effects &amp; branding...",
  trimming: "Trimming video...",
  speech_enhancement: "Enhancing audio...",
  face_detection: "Detecting faces...",
  reframing: "Reframing video...",
  broll_generation: "Generating B-roll...",
  hook_generation: "Generating hook...",
  tts_synthesis: "Synthesizing voiceover...",
  upscaling: "Upscaling video...",
  script_processing: "Processing script...",
  scene_generation: "Generating scenes...",
  assembly: "Assembling final video...",
};

// ── DOM refs ──────────────────────────────────────────────
const ytInput = document.getElementById("yt-input");
const ctaBtn = document.getElementById("cta-btn");
const uploadBtn = document.getElementById("upload-btn");
const uploadModal = document.getElementById("upload-modal");
const uploadBox = document.getElementById("upload-box");
const fileInput = document.getElementById("file-input");
const progressOverlay = document.getElementById("progress-overlay");
const progressText = document.getElementById("progress-text");
const progressStage = document.getElementById("progress-stage");
const projectsGrid = document.getElementById("projects-grid");

// Feature modal refs
const featureModal = document.getElementById("feature-modal");
const featureTitle = document.getElementById("feature-modal-title");
const featureDesc = document.getElementById("feature-modal-desc");
const featureInputVideo = document.getElementById("feature-input-video");
const featureInputText = document.getElementById("feature-input-text");
const featureOptions = document.getElementById("feature-options");
const featureCtaBtn = document.getElementById("feature-cta-btn");
const featureYtInput = document.getElementById("feature-yt-input");
const featureFileInput = document.getElementById("feature-file-input");
const featureUploadBtn = document.getElementById("feature-upload-btn");

// Result modal refs
const resultModal = document.getElementById("result-modal");
const resultVideo = document.getElementById("result-video");
const resultDownload = document.getElementById("result-download");
const resultTitle = document.getElementById("result-modal-title");

// Branding refs
const brandingSection = document.getElementById("branding-section");
const brandingToggle = document.getElementById("branding-toggle");
const brandingBody = document.getElementById("branding-body");
const logoUploadBtn = document.getElementById("logo-upload-btn");
const logoFileInput = document.getElementById("logo-file-input");
const logoFileName = document.getElementById("logo-file-name");
const addRegionBtn = document.getElementById("add-region-btn");
const removeRegionsList = document.getElementById("remove-regions-list");

// Script-to-video refs
const scriptImagesBtn = document.getElementById("script-images-btn");
const scriptImagesInput = document.getElementById("script-images-input");
const scriptImagesGrid = document.getElementById("script-images-grid");
const stvUploadZone = document.getElementById("stv-upload-zone");
const stvDropState = document.getElementById("stv-drop-state");
const stvPreviewMain = document.getElementById("stv-preview-main");
const stvFileCount = document.getElementById("stv-file-count");

// ── State ─────────────────────────────────────────────────
let projects = JSON.parse(localStorage.getItem("projects") || "[]");
let activeFeature = null;
let featureFile = null;
let logoFile = null;
let scriptImageFiles = [];

// ── Init ──────────────────────────────────────────────────
async function refreshStaleProjects() {
  let changed = false;
  for (const p of projects) {
    if (p.status !== "processing") continue;
    try {
      const resp = await fetch(`${API}/job/${p.job_id}`);
      const data = await resp.json();
      if (data.status === "done") {
        p.status = "done";
        p.clip_count = data.clip_count || 0;
        if (data.clips && data.clips[0]) p.thumbnail_url = data.clips[0].thumbnail_url;
        changed = true;
      } else if (data.status === "failed") {
        p.status = "failed";
        changed = true;
      }
    } catch (e) { /* server unreachable, leave as-is */ }
  }
  if (changed) {
    localStorage.setItem("projects", JSON.stringify(projects));
    renderProjects();
  }
}

function init() {
  renderProjects();
  refreshStaleProjects();

  // Main hero CTA — Long to shorts by default
  ctaBtn.addEventListener("click", handleCTA);
  ytInput.addEventListener("keydown", (e) => { if (e.key === "Enter") handleCTA(); });

  // Main upload modal
  uploadBtn.addEventListener("click", () => uploadModal.classList.add("active"));
  uploadModal.addEventListener("click", (e) => { if (e.target === uploadModal) uploadModal.classList.remove("active"); });
  uploadBox.addEventListener("dragover", (e) => { e.preventDefault(); uploadBox.classList.add("dragover"); });
  uploadBox.addEventListener("dragleave", () => uploadBox.classList.remove("dragover"));
  uploadBox.addEventListener("drop", (e) => {
    e.preventDefault(); uploadBox.classList.remove("dragover");
    if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => { if (fileInput.files.length) handleFileUpload(fileInput.files[0]); });

  // Feature items — open modal on click
  document.querySelectorAll(".feature-item[data-feature]").forEach((el) => {
    el.addEventListener("click", () => openFeatureModal(el.dataset.feature));
  });

  // Feature modal — close
  document.getElementById("feature-modal-close").addEventListener("click", closeFeatureModal);
  featureModal.addEventListener("click", (e) => { if (e.target === featureModal) closeFeatureModal(); });

  // Feature modal — upload
  featureUploadBtn.addEventListener("click", () => featureFileInput.click());
  featureFileInput.addEventListener("change", () => {
    if (featureFileInput.files.length) {
      featureFile = featureFileInput.files[0];
      featureUploadBtn.textContent = featureFile.name.slice(0, 20) + (featureFile.name.length > 20 ? "..." : "");
    }
  });

  // Feature modal — CTA
  featureCtaBtn.addEventListener("click", handleFeatureSubmit);
  featureYtInput.addEventListener("keydown", (e) => { if (e.key === "Enter") handleFeatureSubmit(); });

  // Result modal — close
  document.getElementById("result-modal-close").addEventListener("click", () => resultModal.classList.remove("active"));
  resultModal.addEventListener("click", (e) => { if (e.target === resultModal) resultModal.classList.remove("active"); });

  // Branding section
  brandingToggle.addEventListener("click", () => {
    const open = brandingBody.style.display === "none";
    brandingBody.style.display = open ? "" : "none";
    brandingToggle.classList.toggle("open", open);
  });
  logoUploadBtn.addEventListener("click", () => logoFileInput.click());
  logoFileInput.addEventListener("change", () => {
    if (logoFileInput.files.length) {
      logoFile = logoFileInput.files[0];
      logoFileName.textContent = logoFile.name;
    }
  });
  addRegionBtn.addEventListener("click", addRemoveRegionRow);

  // Script-to-video image upload
  scriptImagesBtn.addEventListener("click", () => scriptImagesInput.click());
  stvUploadZone.addEventListener("click", () => scriptImagesInput.click());
  stvUploadZone.addEventListener("dragover", (e) => { e.preventDefault(); stvUploadZone.classList.add("dragover"); });
  stvUploadZone.addEventListener("dragleave", () => stvUploadZone.classList.remove("dragover"));
  stvUploadZone.addEventListener("drop", (e) => {
    e.preventDefault(); stvUploadZone.classList.remove("dragover");
    const files = Array.from(e.dataTransfer.files).filter(f => f.type.startsWith("image/"));
    if (files.length) { scriptImageFiles.push(...files); renderScriptImages(); }
  });
  scriptImagesInput.addEventListener("change", () => {
    if (scriptImagesInput.files.length) {
      scriptImageFiles.push(...Array.from(scriptImagesInput.files));
      renderScriptImages();
      scriptImagesInput.value = "";
    }
  });
}

// ── Feature modal ─────────────────────────────────────────
function openFeatureModal(featureName) {
  const config = FEATURE_CONFIG[featureName];
  if (!config) return;

  activeFeature = featureName;
  featureFile = null;
  featureFileInput.value = "";
  featureYtInput.value = "";

  featureTitle.textContent = config.title;
  featureDesc.textContent = config.description;
  featureCtaBtn.textContent = config.cta;

  // Show video or text input
  const modalContent = document.querySelector(".feature-modal-content");
  featureInputVideo.style.display = config.inputType === "video" ? "" : "none";
  featureInputText.style.display = config.inputType === "text" ? "" : "none";
  modalContent.classList.toggle("wide", config.inputType === "text");
  if (config.inputType === "text") {
    document.getElementById("feature-script-input").value = "";
    scriptImageFiles = [];
    renderScriptImages();
  }

  // Render feature-specific options
  featureOptions.innerHTML = "";
  if (config.options) {
    config.options.forEach((opt) => {
      const label = document.createElement("label");
      label.textContent = opt.label;
      if (opt.type === "number") {
        const inp = document.createElement("input");
        inp.type = "number"; inp.step = "0.1"; inp.id = opt.id;
        inp.placeholder = opt.placeholder || "";
        label.appendChild(inp);
      } else if (opt.type === "select") {
        const sel = document.createElement("select");
        sel.id = opt.id;
        opt.choices.forEach((ch) => {
          const o = document.createElement("option");
          o.value = ch.value; o.textContent = ch.label;
          sel.appendChild(o);
        });
        label.appendChild(sel);
      }
      featureOptions.appendChild(label);
    });
  }

  featureUploadBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg> Upload';

  // Show branding section for clip discovery features
  const showBranding = config.endpoint === "discover-clips" || featureName === "long-to-shorts";
  brandingSection.style.display = showBranding ? "" : "none";
  resetBrandingUI();

  featureModal.classList.add("active");
}

function closeFeatureModal() {
  featureModal.classList.remove("active");
  activeFeature = null;
  featureFile = null;
  logoFile = null;
}

function addRemoveRegionRow() {
  const row = document.createElement("div");
  row.className = "region-row";
  row.innerHTML =
    '<input type="number" placeholder="X" class="region-x" min="0">' +
    '<input type="number" placeholder="Y" class="region-y" min="0">' +
    '<input type="number" placeholder="W" class="region-w" min="1">' +
    '<input type="number" placeholder="H" class="region-h" min="1">' +
    '<button type="button" class="region-remove" title="Remove">&times;</button>';
  row.querySelector(".region-remove").addEventListener("click", () => row.remove());
  removeRegionsList.appendChild(row);
}

function collectBrandingData(fd) {
  if (logoFile) fd.append("logo_file", logoFile);
  const pos = document.getElementById("logo-position").value;
  if (pos) fd.append("logo_position", pos);
  const w = document.getElementById("logo-width").value;
  if (w) fd.append("logo_width", w);
  const rows = removeRegionsList.querySelectorAll(".region-row");
  if (rows.length) {
    const regions = [];
    rows.forEach((r) => {
      const x = r.querySelector(".region-x").value;
      const y = r.querySelector(".region-y").value;
      const rw = r.querySelector(".region-w").value;
      const rh = r.querySelector(".region-h").value;
      if (x && y && rw && rh) regions.push({ x: +x, y: +y, w: +rw, h: +rh });
    });
    if (regions.length) fd.append("remove_regions_json", JSON.stringify(regions));
  }
}

function resetBrandingUI() {
  logoFile = null;
  logoFileInput.value = "";
  logoFileName.textContent = "";
  document.getElementById("logo-position").value = "top-right";
  document.getElementById("logo-width").value = "";
  removeRegionsList.innerHTML = "";
  brandingBody.style.display = "none";
  brandingToggle.classList.remove("open");
}

function renderScriptImages() {
  if (scriptImageFiles.length === 0) {
    stvDropState.style.display = "";
    stvPreviewMain.style.display = "none";
    stvFileCount.textContent = "No images selected";
    scriptImagesGrid.innerHTML = "";
    return;
  }

  // Show first image as main preview
  const mainUrl = URL.createObjectURL(scriptImageFiles[0]);
  stvPreviewMain.src = mainUrl;
  stvPreviewMain.style.display = "";
  stvDropState.style.display = "none";
  stvFileCount.textContent = `${scriptImageFiles.length} image${scriptImageFiles.length > 1 ? "s" : ""} selected`;

  // Show all as thumbnail grid
  scriptImagesGrid.innerHTML = scriptImageFiles.map((f, i) => {
    const url = URL.createObjectURL(f);
    return `<div class="stv-thumb-item">
      <img src="${url}" alt="${escapeHtml(f.name)}">
      <button class="stv-thumb-remove" onclick="removeScriptImage(${i})">&times;</button>
    </div>`;
  }).join("");
}

function removeScriptImage(index) {
  scriptImageFiles.splice(index, 1);
  renderScriptImages();
}

// ── Feature submit ────────────────────────────────────────
async function handleFeatureSubmit() {
  const feature = activeFeature;
  const config = FEATURE_CONFIG[feature];
  if (!config) return;

  // For long-to-shorts, use sync discover-clips
  if (config.endpoint === "discover-clips") {
    const url = featureYtInput.value.trim();
    if (!url && !featureFile) { featureYtInput.focus(); return; }
    const savedFile = featureFile;
    const fd = new FormData();
    collectBrandingData(fd);
    closeFeatureModal();
    if (savedFile) {
      fd.append("file", savedFile);
      await submitJob(fd, savedFile.name, "sync-feature/discover-clips", "clips");
    } else {
      fd.append("youtube_url", url);
      await submitJob(fd, url, "sync-feature/discover-clips", "clips");
    }
    return;
  }

  const fd = new FormData();
  const isSyncFeature = SYNC_FEATURES.has(feature);
  const ep = isSyncFeature ? `sync-feature/${feature}` : `feature/${feature}`;

  if (config.inputType === "text") {
    const script = document.getElementById("feature-script-input").value.trim();
    if (!script) { document.getElementById("feature-script-input").focus(); return; }
    if (scriptImageFiles.length === 0) { alert("Please upload at least one image."); return; }
    fd.append("script_text", script);
    scriptImageFiles.forEach(f => fd.append("image_files", f));
  } else {
    const url = featureYtInput.value.trim();
    if (!url && !featureFile) { featureYtInput.focus(); return; }
    if (featureFile && featureFile.size > 50 * 1024 * 1024) {
      const savedFile = featureFile;
      const brandingFd = new FormData();
      collectBrandingData(brandingFd);
      closeFeatureModal();
      await chunkedUpload(savedFile, ep, config.resultType || "file", brandingFd);
      return;
    }
    if (featureFile) fd.append("file", featureFile);
    else fd.append("youtube_url", url);
  }

  // Collect options
  if (config.options) {
    config.options.forEach((opt) => {
      const el = document.getElementById(opt.id);
      if (el && el.value) fd.append(opt.id, el.value);
    });
  }

  closeFeatureModal();
  await submitJob(fd, config.title, ep, config.resultType || "file");
}

// ── Main hero CTA — Long to shorts ───────────────────────
async function handleCTA() {
  const url = ytInput.value.trim();
  if (!url) { ytInput.focus(); return; }
  const fd = new FormData();
  fd.append("youtube_url", url);
  await submitJob(fd, url, "sync-feature/discover-clips", "clips");
}

async function handleFileUpload(file) {
  if (file.size > 100 * 1024 * 1024 * 1024) {
    alert("File exceeds 100 GB limit.");
    return;
  }
  // Use chunked upload for all files (no branding from hero drop)
  await chunkedUpload(file, "discover-clips", "clips", null);
}

// ── Chunked upload ───────────────────────────────────────
let uploadAborted = false;

async function chunkedUpload(file, endpoint, resultType, brandingFd) {
  uploadAborted = false;
  const CHUNK_SIZE = 10 * 1024 * 1024; // 10 MB

  // Show progress UI
  const dropState = document.getElementById("upload-drop-state");
  const progressState = document.getElementById("upload-progress-state");
  dropState.style.display = "none";
  progressState.style.display = "";
  document.getElementById("upload-file-name").textContent = file.name;
  document.getElementById("upload-file-size").textContent = formatFileSize(file.size);
  document.getElementById("upload-percent").textContent = "0%";
  document.getElementById("upload-speed").textContent = "";
  document.getElementById("upload-eta").textContent = "";
  document.getElementById("upload-bar").style.width = "0%";
  uploadModal.classList.add("active");

  const cancelBtn = document.getElementById("upload-cancel-btn");
  cancelBtn.onclick = () => {
    uploadAborted = true;
    resetUploadUI();
  };

  try {
    // Step 1: Init upload session
    const initFd = new FormData();
    initFd.append("filename", file.name);
    initFd.append("file_size", String(file.size));
    initFd.append("chunk_size", String(CHUNK_SIZE));
    const initResp = await fetch(`${API}/upload/init`, { method: "POST", body: initFd });
    if (!initResp.ok) {
      const err = await initResp.json();
      throw new Error(err.detail || "Upload init failed");
    }
    const { upload_id, total_chunks } = await initResp.json();

    // Step 2: Send chunks with progress
    const startTime = Date.now();
    const CONCURRENT = 3;

    for (let i = 0; i < total_chunks; i += CONCURRENT) {
      if (uploadAborted) throw new Error("Upload cancelled");

      const batch = [];
      for (let j = i; j < Math.min(i + CONCURRENT, total_chunks); j++) {
        const start = j * CHUNK_SIZE;
        const end = Math.min(start + CHUNK_SIZE, file.size);
        const blob = file.slice(start, end);

        const fd = new FormData();
        fd.append("upload_id", upload_id);
        fd.append("chunk_index", String(j));
        fd.append("chunk", blob, `chunk_${j}`);
        batch.push(fetch(`${API}/upload/chunk`, { method: "POST", body: fd }));
      }

      const results = await Promise.all(batch);
      for (const r of results) {
        if (!r.ok) {
          const err = await r.json();
          throw new Error(err.detail || "Chunk upload failed");
        }
      }

      const done = Math.min(i + CONCURRENT, total_chunks);
      const pct = Math.round(done / total_chunks * 100);
      const elapsed = (Date.now() - startTime) / 1000;
      const bytesUploaded = Math.min((i + CONCURRENT) * CHUNK_SIZE, file.size);
      const speed = bytesUploaded / elapsed;
      const remaining = (file.size - bytesUploaded) / speed;

      document.getElementById("upload-bar").style.width = pct + "%";
      document.getElementById("upload-percent").textContent = pct + "%";
      document.getElementById("upload-speed").textContent = formatFileSize(speed) + "/s";
      document.getElementById("upload-eta").textContent = remaining > 0 ? formatTime(remaining) + " left" : "";
    }

    // Step 3: Finish upload
    document.getElementById("upload-percent").textContent = "Assembling...";
    document.getElementById("upload-speed").textContent = "";
    document.getElementById("upload-eta").textContent = "";

    const finishFd = new FormData();
    finishFd.append("upload_id", upload_id);
    const finishResp = await fetch(`${API}/upload/finish`, { method: "POST", body: finishFd });
    if (!finishResp.ok) {
      const err = await finishResp.json();
      throw new Error(err.detail || "Upload finish failed");
    }

    const { job_id } = await finishResp.json();
    resetUploadUI();
    saveProject(job_id, file.name);

    const featureName = endpoint.replace("sync-feature/", "").replace("feature/", "");
    if (SYNC_FEATURES.has(featureName)) {
      showProgress("Processing...", "starting");
      const processFd = new FormData();
      processFd.append("job_id", job_id);
      if (brandingFd) {
        for (const [k, v] of brandingFd.entries()) processFd.append(k, v);
      }
      const processResp = await fetch(`${API}/sync-feature/${featureName}`, { method: "POST", body: processFd });
      if (!processResp.ok) {
        const err = await processResp.json();
        throw new Error(err.detail || "Processing failed");
      }
      const processData = await processResp.json();
      await pollJob(processData.job_id, resultType);
    } else {
      hideProgress();
      alert("Upload complete. This feature requires Celery for processing.");
    }
  } catch (err) {
    console.error("chunkedUpload error:", err, "endpoint:", endpoint);
    if (err.message !== "Upload cancelled") alert(`Upload error: ${err.message}`);
    resetUploadUI();
  }
}

function resetUploadUI() {
  uploadModal.classList.remove("active");
  document.getElementById("upload-drop-state").style.display = "";
  document.getElementById("upload-progress-state").style.display = "none";
}

function formatFileSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  return (bytes / (1024 * 1024 * 1024)).toFixed(2) + " GB";
}

function formatTime(seconds) {
  if (seconds < 60) return Math.ceil(seconds) + "s";
  if (seconds < 3600) return Math.ceil(seconds / 60) + "m";
  return (seconds / 3600).toFixed(1) + "h";
}

// ── Generic job submission ────────────────────────────────
async function submitJob(body, title, endpoint, resultType) {
  showProgress("Uploading...", "preparing");
  ctaBtn.disabled = true;

  try {
    const fd = body instanceof FormData ? body : (() => {
      const f = new FormData();
      Object.entries(body).forEach(([k, v]) => f.append(k, v));
      return f;
    })();

    const resp = await fetch(`${API}/${endpoint}`, { method: "POST", body: fd });
    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || "Request failed");
    }

    const { job_id } = await resp.json();
    saveProject(job_id, title);
    await pollJob(job_id, resultType);
  } catch (err) {
    console.error("submitJob error:", err, "endpoint:", endpoint);
    alert(`Error: ${err.message}`);
    hideProgress();
  } finally {
    ctaBtn.disabled = false;
  }
}

// ── Poll job status ───────────────────────────────────────
async function pollJob(jobId, resultType) {
  while (true) {
    const resp = await fetch(`${API}/job/${jobId}`);
    const data = await resp.json();

    if (data.status === "done") {
      hideProgress();
      updateProject(jobId, data);

      if (resultType === "clips" && data.clips) {
        window.location.href = `/clips.html?job=${jobId}`;
      } else if (data.output_url) {
        showResult(data.output_url);
      }
      return;
    }

    if (data.status === "failed") {
      hideProgress();
      failProject(jobId, data.error);
      alert(`Job failed: ${data.error}`);
      return;
    }

    const stage = data.stage || "processing";
    showProgress(STAGE_LABELS[stage] || `Processing (${stage})...`, stage);
    await sleep(2000);
  }
}

// ── Result modal ──────────────────────────────────────────
function showResult(url) {
  resultVideo.src = url;
  resultDownload.href = url;
  resultTitle.textContent = "Processing Complete";
  resultModal.classList.add("active");
}

// ── Project persistence ───────────────────────────────────
function saveProject(jobId, title) {
  projects.unshift({
    job_id: jobId, title, created_at: new Date().toISOString(),
    status: "processing", clip_count: 0,
  });
  localStorage.setItem("projects", JSON.stringify(projects));
  renderProjects();
}

function updateProject(jobId, data) {
  const p = projects.find((p) => p.job_id === jobId);
  if (p) {
    p.status = "done";
    p.clip_count = data.clip_count || 0;
    p.content_type = data.content_type || "";
    if (data.output_url) p.output_url = data.output_url;
    if (data.clips && data.clips[0]) p.thumbnail_url = data.clips[0].thumbnail_url;
    localStorage.setItem("projects", JSON.stringify(projects));
    renderProjects();
  }
}

function failProject(jobId, error) {
  const p = projects.find((p) => p.job_id === jobId);
  if (p) {
    p.status = "failed";
    p.error = error || "Unknown error";
    localStorage.setItem("projects", JSON.stringify(projects));
    renderProjects();
  }
}

function renderProjects() {
  const countEl = document.getElementById("project-count");
  if (countEl) countEl.textContent = projects.length;
  if (!projectsGrid) return;

  if (projects.length === 0) {
    projectsGrid.innerHTML = '<p style="color:var(--text-muted);grid-column:1/-1;text-align:center;padding:40px">No projects yet. Drop a YouTube link or upload a video to get started.</p>';
    return;
  }

  projectsGrid.innerHTML = projects.map((p) => `
    <div class="project-card" onclick="openProject('${p.job_id}')">
      <img class="project-thumb" src="${p.thumbnail_url || p.output_url || ''}" alt=""
           onerror="this.style.background='var(--bg-input)';this.removeAttribute('src')">
      <div class="project-info">
        <div class="project-title">${escapeHtml(p.title)}</div>
        <div class="project-meta-text">
          ${p.status === "done" ? (p.clip_count ? `${p.clip_count} clips` : "Done") : p.status === "failed" ? "Failed" : "Processing..."}
          &middot; ${timeAgo(p.created_at)}
        </div>
      </div>
    </div>`).join("");
}

function openProject(jobId) {
  const p = projects.find((p) => p.job_id === jobId);
  if (p && p.output_url && !p.clip_count) showResult(p.output_url);
  else window.location.href = `/clips.html?job=${jobId}`;
}

// ── Progress overlay ──────────────────────────────────────
function showProgress(text, stage) {
  progressOverlay.classList.add("active");
  progressText.textContent = text;
  progressStage.textContent = stage.replace(/_/g, " ");
}
function hideProgress() { progressOverlay.classList.remove("active"); }

// ── Utils ─────────────────────────────────────────────────
function sleep(ms) { return new Promise((r) => setTimeout(r, ms)); }
function escapeHtml(s) { const d = document.createElement("div"); d.textContent = s; return d.innerHTML; }
function timeAgo(iso) {
  const diff = Date.now() - new Date(iso).getTime();
  const mins = Math.floor(diff / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

// ── Social connections ───────────────────────────────────
const socialModal = document.getElementById("social-modal");
const socialFilter = document.getElementById("social-filter");
const socialFilterBtn = document.getElementById("social-filter-btn");
const socialFilterLabel = document.getElementById("social-filter-label");
const socialDropdown = document.getElementById("social-dropdown");
const socialAccountsList = document.getElementById("social-accounts-list");
const socialEmpty = document.getElementById("social-empty");
const addAccountModal = document.getElementById("add-account-modal");

let socialFilterPlatform = "all";
let selectedPlatform = null;

const PLATFORM_ICONS = {
  youtube: { svg: '<svg width="12" height="12" viewBox="0 0 24 24" fill="white"><path d="M23.5 6.2a3.02 3.02 0 00-2.12-2.14C19.5 3.5 12 3.5 12 3.5s-7.5 0-9.38.56A3.02 3.02 0 00.5 6.2 31.7 31.7 0 000 12a31.7 31.7 0 00.5 5.8 3.02 3.02 0 002.12 2.14c1.88.56 9.38.56 9.38.56s7.5 0 9.38-.56a3.02 3.02 0 002.12-2.14A31.7 31.7 0 0024 12a31.7 31.7 0 00-.5-5.8zM9.55 15.5V8.5l6.27 3.5-6.27 3.5z"/></svg>', bg: "#FF0000" },
  tiktok: { svg: '<svg width="12" height="12" viewBox="0 0 24 24" fill="white"><path d="M19.3 5.7a5.3 5.3 0 01-3.5-1.3A5.3 5.3 0 0114.5.9h-3.8v14.4a3.15 3.15 0 01-3.2 3.2 3.15 3.15 0 01-3.2-3.2 3.15 3.15 0 013.2-3.2c.3 0 .7.1 1 .2V8.4c-.3 0-.7-.1-1-.1A7 7 0 00.5 15.3a7 7 0 007 7 7 7 0 007-7V8.8a9.1 9.1 0 005.3 1.7V6.7a5.5 5.5 0 01-.5 0v-1z"/></svg>', bg: "#000" },
  instagram: { svg: '<svg width="12" height="12" viewBox="0 0 24 24" fill="white"><rect x="2" y="2" width="20" height="20" rx="5" fill="none" stroke="white" stroke-width="2"/><circle cx="12" cy="12" r="5" fill="none" stroke="white" stroke-width="2"/><circle cx="17.5" cy="6.5" r="1.5" fill="white"/></svg>', bg: "linear-gradient(45deg,#f09433,#e6683c,#dc2743,#cc2366,#bc1888)" },
  facebook: { svg: '<svg width="12" height="12" viewBox="0 0 24 24" fill="white"><path d="M24 12.07C24 5.41 18.63 0 12 0S0 5.41 0 12.07c0 6.02 4.39 11.01 10.13 11.93v-8.44H7.08v-3.49h3.04V9.41c0-3.02 1.79-4.7 4.53-4.7 1.31 0 2.68.24 2.68.24v2.97h-1.51c-1.49 0-1.95.93-1.95 1.89v2.26h3.33l-.53 3.49h-2.8v8.44C19.61 23.08 24 18.09 24 12.07z"/></svg>', bg: "#1877F2" },
  linkedin: { svg: '<svg width="12" height="12" viewBox="0 0 24 24" fill="white"><path d="M20.45 20.45h-3.55v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.36V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 110-4.12 2.06 2.06 0 010 4.12zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.23.79 24 1.77 24h20.45c.98 0 1.78-.77 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z"/></svg>', bg: "#0A66C2" },
  x: { svg: '<svg width="10" height="10" viewBox="0 0 24 24" fill="white"><path d="M18.24 2.25h3.55l-7.76 8.87L23.52 21.75h-7.15l-5.6-7.32-6.41 7.32H.81l8.3-9.49L.48 2.25h7.33l5.06 6.69 5.37-6.69zm-1.25 17.52h1.97L7.08 4.26H4.97l12.02 15.51z"/></svg>', bg: "#000" },
};

const PLATFORM_LABELS = {
  youtube: "YouTube", tiktok: "TikTok", instagram: "Instagram Business",
  facebook: "Facebook Page", linkedin: "LinkedIn", x: "X",
};

const PLATFORM_SUBS = {
  youtube: "Channel", tiktok: "Feed or Inbox", instagram: "Business or creator",
  facebook: "Page", linkedin: "Personal page or profile", x: "Profile",
};

function initSocial() {
  document.getElementById("social-sidebar-btn").addEventListener("click", openSocialModal);
  document.getElementById("social-modal-close").addEventListener("click", closeSocialModal);
  socialModal.addEventListener("click", (e) => { if (e.target === socialModal) closeSocialModal(); });

  socialFilterBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    socialFilter.classList.toggle("open");
  });
  document.addEventListener("click", () => socialFilter.classList.remove("open"));

  document.querySelectorAll(".social-dropdown-item").forEach((el) => {
    el.addEventListener("click", (e) => {
      e.stopPropagation();
      document.querySelectorAll(".social-dropdown-item").forEach((i) => i.classList.remove("active"));
      el.classList.add("active");
      socialFilterPlatform = el.dataset.platform;
      socialFilterLabel.textContent = el.textContent.trim();
      socialFilter.classList.remove("open");
      loadSocialAccounts();
    });
  });

  document.getElementById("social-add-btn").addEventListener("click", openAddAccountModal);
  document.getElementById("add-account-close").addEventListener("click", closeAddAccountModal);
  addAccountModal.addEventListener("click", (e) => { if (e.target === addAccountModal) closeAddAccountModal(); });

  // Platform card clicks
  document.querySelectorAll(".platform-card").forEach((card) => {
    card.addEventListener("click", () => showLoginStep(card.dataset.platform));
  });

  // Back button
  document.getElementById("login-back").addEventListener("click", showPickStep);

  // Submit
  document.getElementById("add-account-submit").addEventListener("click", submitAddAccount);
}

function openSocialModal() {
  socialModal.classList.add("active");
  loadSocialAccounts();
}

function closeSocialModal() {
  socialModal.classList.remove("active");
}

async function loadSocialAccounts() {
  try {
    const param = socialFilterPlatform !== "all" ? `?platform=${socialFilterPlatform}` : "";
    const resp = await fetch(`${API}/social/accounts${param}`);
    const accounts = await resp.json();
    renderSocialAccounts(accounts);
  } catch {
    renderSocialAccounts([]);
  }
}

function renderSocialAccounts(accounts) {
  if (accounts.length === 0) {
    socialAccountsList.innerHTML = "";
    socialAccountsList.appendChild(createEmptyState());
    return;
  }

  socialAccountsList.innerHTML = accounts.map((a) => {
    const icon = PLATFORM_ICONS[a.platform] || PLATFORM_ICONS.x;
    const bgStyle = icon.bg.includes("gradient") ? `background:${icon.bg}` : `background:${icon.bg}`;
    return `
    <div class="social-account-row" data-id="${a.id}">
      <span class="platform-icon" style="${bgStyle}">${icon.svg}</span>
      <div class="social-account-info">
        <div class="social-account-name">${escapeHtml(a.account_name)}</div>
        <div class="social-account-handle">${escapeHtml(a.account_handle)} &middot; ${PLATFORM_LABELS[a.platform] || a.platform}</div>
      </div>
      <span class="social-account-status">Active</span>
      <button class="social-account-disconnect" title="Disconnect" onclick="disconnectAccount('${a.id}')">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>
      </button>
    </div>`;
  }).join("");
}

function createEmptyState() {
  const div = document.createElement("div");
  div.className = "social-empty";
  div.innerHTML = `
    <svg width="48" height="48" fill="none" stroke="var(--text-muted)" stroke-width="1.5" viewBox="0 0 24 24"><path d="M10 13a5 5 0 007.54.54l3-3a5 5 0 00-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 00-7.54-.54l-3 3a5 5 0 007.07 7.07l1.71-1.71"/></svg>
    <p>No accounts connected</p>
    <p style="font-size:12px;color:var(--text-muted)">Connect your social accounts to publish clips directly</p>`;
  return div;
}

function openAddAccountModal() {
  showPickStep();
  addAccountModal.classList.add("active");
}

function closeAddAccountModal() {
  addAccountModal.classList.remove("active");
  selectedPlatform = null;
}

function showPickStep() {
  document.getElementById("add-step-pick").style.display = "";
  document.getElementById("add-step-login").style.display = "none";
  selectedPlatform = null;
}

function showLoginStep(platform) {
  selectedPlatform = platform;
  const icon = PLATFORM_ICONS[platform];
  const iconEl = document.getElementById("login-platform-icon");
  iconEl.innerHTML = icon.svg.replace(/width="\d+"/, 'width="22"').replace(/height="\d+"/, 'height="22"');
  iconEl.style.background = icon.bg;
  if (platform === "tiktok" || platform === "x") iconEl.style.border = "1px solid #444";
  else iconEl.style.border = "none";

  document.getElementById("login-platform-title").textContent = `Sign in to ${PLATFORM_LABELS[platform]}`;
  document.getElementById("login-platform-sub").textContent = `Connect your ${PLATFORM_SUBS[platform] || "account"} to publish clips directly.`;

  document.getElementById("add-account-name").value = "";
  document.getElementById("add-account-handle").value = "";

  document.getElementById("add-step-pick").style.display = "none";
  document.getElementById("add-step-login").style.display = "";

  setTimeout(() => document.getElementById("add-account-name").focus(), 100);
}

async function submitAddAccount() {
  if (!selectedPlatform) return;
  const name = document.getElementById("add-account-name").value.trim();
  const handle = document.getElementById("add-account-handle").value.trim();

  if (!name) {
    document.getElementById("add-account-name").focus();
    return;
  }

  const btn = document.getElementById("add-account-submit");
  const origHTML = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = '<span class="progress-spinner" style="width:16px;height:16px;border-width:2px;display:inline-block;vertical-align:-3px;margin-right:8px"></span> Connecting...';

  try {
    const resp = await fetch(`${API}/social/accounts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ platform: selectedPlatform, account_name: name, account_handle: handle || null }),
    });

    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.detail || "Connection failed");
    }

    closeAddAccountModal();
    loadSocialAccounts();
  } catch (err) {
    alert(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.innerHTML = origHTML;
  }
}

async function disconnectAccount(id) {
  if (!confirm("Disconnect this account?")) return;
  try {
    await fetch(`${API}/social/accounts/${id}`, { method: "DELETE" });
    loadSocialAccounts();
  } catch (err) {
    alert(`Error: ${err.message}`);
  }
}

document.addEventListener("DOMContentLoaded", init);
document.addEventListener("DOMContentLoaded", initSocial);
