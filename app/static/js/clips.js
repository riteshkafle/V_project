const API = "/api";
const params = new URLSearchParams(window.location.search);
const JOB_ID = params.get("job");

const clipsGrid = document.getElementById("clips-grid");
const clipDetail = document.getElementById("clip-detail");
const clipCount = document.getElementById("clip-count");
const backBtn = document.getElementById("back-btn");
const viewToggle = document.querySelectorAll(".view-toggle");

let clipsData = [];
let currentView = "grid";

async function init() {
  if (!JOB_ID) {
    window.location.href = "/";
    return;
  }

  backBtn.addEventListener("click", () => window.location.href = "/");
  viewToggle.forEach(btn => {
    btn.addEventListener("click", () => {
      viewToggle.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentView = btn.dataset.view;
      renderClips();
    });
  });

  const resp = await fetch(`${API}/job/${JOB_ID}`);
  if (!resp.ok) {
    clipsGrid.innerHTML = '<p style="color:var(--text-muted);padding:40px;text-align:center">Job not found.</p>';
    return;
  }

  const data = await resp.json();
  if (data.status !== "done" || !data.clips) {
    clipsGrid.innerHTML = '<p style="color:var(--text-muted);padding:40px;text-align:center">Clips not ready yet.</p>';
    return;
  }

  clipsData = data.clips;
  clipCount.textContent = clipsData.length;
  renderClips();
}

function renderClips() {
  clipDetail.style.display = "none";
  clipsGrid.style.display = currentView === "grid" ? "grid" : "flex";
  clipsGrid.className = currentView === "grid" ? "clips-grid" : "clips-list";

  clipsGrid.innerHTML = clipsData.map((clip, i) => {
    const duration = (clip.source_end - clip.source_start).toFixed(0);
    const startFmt = formatTime(clip.source_start);
    const endFmt = formatTime(clip.source_end);

    if (currentView === "list") {
      return `
        <div class="clip-list-item" onclick="showDetail(${i})">
          <div class="clip-list-thumb-wrap">
            <img src="${clip.thumbnail_url || ''}" alt="" class="clip-list-thumb"
                 onerror="this.style.background='var(--bg-input)'">
            <span class="clip-duration">${startFmt} ${endFmt}</span>
          </div>
          <div class="clip-list-info">
            <div class="clip-list-score">${clip.virality_score}</div>
            <div class="clip-list-title">${escapeHtml(clip.title)}</div>
          </div>
        </div>`;
    }

    return `
      <div class="clip-card" onclick="showDetail(${i})">
        <div class="clip-thumb-wrap">
          <img src="${clip.thumbnail_url || ''}" alt="" class="clip-thumb"
               onerror="this.style.background='var(--bg-input)'">
          <span class="clip-duration">${startFmt} ${endFmt}</span>
          <div class="clip-actions">
            <button class="clip-action-btn" title="Like">&#9825;</button>
            <button class="clip-action-btn" title="Dislike">&#9737;</button>
          </div>
        </div>
        <div class="clip-info">
          <div class="clip-score">${clip.virality_score}</div>
          <div class="clip-card-icons">
            <span title="Schedule">&#128197;</span>
            <span title="Download">&#8615;</span>
            <span title="Edit">&#9986;</span>
          </div>
        </div>
        <div class="clip-title">${escapeHtml(clip.title)}</div>
      </div>`;
  }).join("");
}

function showDetail(index) {
  const clip = clipsData[index];
  if (!clip) return;

  clipsGrid.style.display = "none";
  clipDetail.style.display = "flex";

  const startFmt = formatTime(clip.source_start);
  const endFmt = formatTime(clip.source_end);
  const hasTranscript = clip.transcript && clip.transcript.trim().length > 0;
  const hasVertical = !!clip.preview_url_vertical;
  const hasSquare = !!clip.preview_url_square;
  const defaultSrc = clip.preview_url_vertical || clip.preview_url_square || clip.preview_url || '';

  clipDetail.innerHTML = `
    <div class="detail-left">
      ${(hasVertical || hasSquare) ? `
      <div class="ratio-tabs">
        ${hasVertical ? '<button class="ratio-tab active" data-ratio="vertical">9:16 Vertical</button>' : ''}
        ${hasSquare ? '<button class="ratio-tab" data-ratio="square">1:1 Square</button>' : ''}
      </div>` : ''}
      <div class="detail-preview-wrap">
        ${defaultSrc
          ? `<video id="detail-player" class="detail-video" controls poster="${clip.thumbnail_url || ''}">
               <source src="${defaultSrc}" type="video/mp4">
             </video>`
          : `<img src="${clip.thumbnail_url || ''}" class="detail-video" alt="">`}
        <span class="detail-res">PREVIEW</span>
        <span class="clip-duration" style="top:8px;right:8px;left:auto;bottom:auto">${startFmt} ${formatTime(clip.source_end - clip.source_start)}</span>
      </div>
      <div class="detail-scores">
        <div class="detail-big-score">
          <span class="big-num">${clip.virality_score}</span><span class="big-denom">/100</span>
        </div>
        <div class="score-row"><span class="score-grade">${clip.hook_score}</span> Hook</div>
        <div class="score-row"><span class="score-grade">${clip.flow_score}</span> Flow</div>
        <div class="score-row"><span class="score-grade">${clip.value_score}</span> Value</div>
        <div class="score-row"><span class="score-grade">${clip.trend_score}</span> Trend</div>
      </div>
      <button class="back-detail-btn" onclick="renderClips()">&#8592; Back to clips</button>
    </div>
    <div class="detail-right">
      <div class="detail-rank">#${clip.clip_index + 1}</div>
      <h2 class="detail-title">${escapeHtml(clip.title)}</h2>
      <hr style="border-color:var(--border);margin:12px 0">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <h3 class="detail-section-title">Scene analysis</h3>
        ${hasTranscript ? `<label class="transcript-toggle">
          <input type="checkbox" id="transcript-toggle" checked>
          <span class="transcript-toggle-label">Transcript on</span>
        </label>` : ''}
      </div>
      <p class="detail-text">${escapeHtml(clip.scene_analysis)}</p>
      <div class="detail-timestamp">[${startFmt} - ${endFmt}]</div>
      ${hasTranscript ? `<div class="detail-transcript-wrap" id="transcript-wrap">
        <span class="cc-badge">CC</span>
        <p class="detail-transcript">${escapeHtml(clip.transcript)}</p>
      </div>` : '<p class="detail-transcript" style="color:var(--text-muted)">No transcript available.</p>'}
      <div class="detail-actions" id="detail-actions">
        ${hasVertical ? `<a class="detail-action-btn" href="${clip.preview_url_vertical}" download>Vertical (9:16)</a>` : ''}
        ${hasSquare ? `<a class="detail-action-btn" href="${clip.preview_url_square}" download>Square (1:1)</a>` : ''}
        ${clip.raw_preview_url ? `<a class="detail-action-btn" href="${clip.raw_preview_url}" download>Raw (original)</a>` : ''}
        <button class="detail-action-btn">Edit clip</button>
      </div>
    </div>`;

  // Ratio tab switching
  clipDetail.querySelectorAll(".ratio-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      clipDetail.querySelectorAll(".ratio-tab").forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      const r = tab.dataset.ratio;
      const src = r === "square" ? clip.preview_url_square : clip.preview_url_vertical;
      const player = document.getElementById("detail-player");
      if (player && src) {
        player.querySelector("source").src = src;
        player.load();
        player.style.aspectRatio = r === "square" ? "1/1" : "9/16";
      }
    });
  });

  if (hasTranscript) {
    document.getElementById("transcript-toggle").addEventListener("change", (e) => {
      document.getElementById("transcript-wrap").style.display = e.target.checked ? "" : "none";
    });
  }
}

function formatTime(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function escapeHtml(s) {
  const d = document.createElement("div");
  d.textContent = s || "";
  return d.innerHTML;
}

document.addEventListener("DOMContentLoaded", init);
