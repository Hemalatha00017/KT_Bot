"use strict";

const dropZone   = document.getElementById("drop-zone");
const fileInput  = document.getElementById("file-input");
const fileList   = document.getElementById("file-list");
const selectedEl = document.getElementById("selected-files");
const uploadBtn  = document.getElementById("upload-btn");
const alertArea  = document.getElementById("alert-area");

let selectedFiles = [];
let pollTimer = null;

const ALLOWED = new Set([".mp4", ".mkv", ".avi", ".mov"]);

if (dropZone && fileInput) {
  ["dragenter", "dragover"].forEach(ev =>
    dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.add("drag-over"); })
  );
  ["dragleave", "drop"].forEach(ev =>
    dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.remove("drag-over"); })
  );
  dropZone.addEventListener("drop", e => handleFiles(e.dataTransfer.files));
  fileInput.addEventListener("change", () => handleFiles(fileInput.files));
}

function handleFiles(files) {
  const arr     = Array.from(files || []);
  const valid   = arr.filter(f => ALLOWED.has("." + f.name.split(".").pop().toLowerCase()));
  const invalid = arr.filter(f => !ALLOWED.has("." + f.name.split(".").pop().toLowerCase()));

  if (invalid.length)
    showAlert(`Skipped ${invalid.length} unsupported file(s): ${invalid.map(f=>f.name).join(", ")}. Allowed: mp4, mkv, avi, mov.`, "danger");

  if (!valid.length) return;

  const existingNames = new Set(selectedFiles.map(f => f.name));
  const newFiles = valid.filter(f => !existingNames.has(f.name));
  if (newFiles.length < valid.length)
    showAlert(`${valid.length - newFiles.length} duplicate file(s) skipped.`, "warning");

  selectedFiles = [...selectedFiles, ...newFiles];
  renderFileList();
}

function renderFileList() {
  if (!fileList || !selectedEl) return;
  fileList.innerHTML = "";
  selectedFiles.forEach((f, i) => {
    const size = formatSize(f.size);
    fileList.insertAdjacentHTML("beforeend", `
      <div class="kt-upload-item">
        <i class="bi bi-file-play" style="color:var(--blue);font-size:1.1rem;flex-shrink:0"></i>
        <span class="kt-upload-name">${escHtml(f.name)}</span>
        <span class="kt-upload-size">${size}</span>
        <button class="btn-kt-ghost btn-sm" onclick="removeFile(${i})" title="Remove">
          <i class="bi bi-x"></i>
        </button>
      </div>`);
  });
  selectedEl.style.display = selectedFiles.length ? "block" : "none";
}

function removeFile(i)    { selectedFiles.splice(i, 1); renderFileList(); }

function clearSelection() {
  selectedFiles = [];
  if (fileInput) fileInput.value = "";
  renderFileList();
}

async function startUpload() {
  if (!selectedFiles.length || !uploadBtn) return;
  uploadBtn.disabled = true;
  uploadBtn.innerHTML = `<span class="spinner-border spinner-border-sm" style="width:13px;height:13px"></span> Uploading...`;
  clearAlert();

  const formData = new FormData();
  selectedFiles.forEach(f => formData.append("files", f));

  try {
    const res  = await fetch("/api/upload/video", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      showAlert(data.detail || "Upload failed.", "danger");
    } else {
      const count = Array.isArray(data) ? data.length : 1;
      showAlert(`✓ ${count} file(s) uploaded. Processing has started.`, "success");
      clearSelection();
      loadRecordings();
      startPolling();
    }
  } catch {
    showAlert("Network error during upload. Is the server running?", "danger");
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.innerHTML = `<i class="bi bi-cloud-upload"></i> Upload & Process`;
  }
}

const STATUS_META = {
  uploaded:              { label: "Uploaded",                spin: false },
  extracting_audio:      { label: "Extracting audio...",     spin: true  },
  transcribing:          { label: "Transcribing...",         spin: true  },
  generating_embeddings: { label: "Generating embeddings...",spin: true  },
  completed:             { label: "Completed",               spin: false },
  failed:                { label: "Failed",                  spin: false },
};

async function loadRecordings() {
  const wrap = document.getElementById("recordings-wrap");
  if (!wrap) return;
  try {
    const res  = await fetch("/api/upload/recordings");
    if (!res.ok) throw new Error("HTTP " + res.status);
    const recs = await res.json();

    const hasActive = recs.some(r =>
      ["uploaded","extracting_audio","transcribing","generating_embeddings"].includes(r.status)
    );
    hasActive ? startPolling() : stopPolling();

    if (!recs.length) {
      wrap.innerHTML = `
        <div class="text-center py-5 muted">
          <i class="bi bi-inbox" style="font-size:2rem;display:block;margin-bottom:.5rem"></i>
          <div style="font-size:.9rem">No recordings yet.</div>
          <div style="font-size:.82rem;margin-top:.25rem">Upload a video to get started.</div>
        </div>`;
      return;
    }

    wrap.innerHTML = `
      <div style="overflow-x:auto">
        <table class="kt-table">
          <thead><tr>
            <th>Recording</th><th>Status</th>
            <th>Duration</th><th>Chunks</th><th>Uploaded</th><th></th>
          </tr></thead>
          <tbody>${recs.map(recordingRow).join("")}</tbody>
        </table>
      </div>`;
  } catch (e) {
    wrap.innerHTML = `
      <div class="kt-alert kt-alert-danger">
        <i class="bi bi-exclamation-circle"></i>
        Failed to load recordings. ${escHtml(e.message)}
      </div>`;
  }
}

function recordingRow(r) {
  const s      = STATUS_META[r.status] || { label: r.status, spin: false };
  const dot    = s.spin ? "spinning" : "";
  const date   = r.created_at ? new Date(r.created_at).toLocaleDateString() : "—";
  const dur    = r.duration_seconds ? formatDuration(r.duration_seconds) : "—";
  const chunks = r.chunk_count != null ? r.chunk_count : "—";
  return `
    <tr>
      <td>
        <div style="font-weight:600;max-width:260px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"
          title="${escHtml(r.original_name)}">${escHtml(r.original_name)}</div>
        <div class="mono" style="font-size:.75rem;color:var(--muted)">#${r.id}</div>
      </td>
      <td><span class="status-badge status-${r.status}"><span class="status-dot ${dot}"></span>${s.label}</span></td>
      <td class="mono">${dur}</td>
      <td class="mono">${chunks}</td>
      <td class="mono">${date}</td>
      <td>
        <button class="btn-kt-ghost btn-sm" onclick="deleteRecording(${r.id},'${escHtml(r.original_name).replace(/'/g,"\\'")}')">
          <i class="bi bi-trash3"></i>
        </button>
      </td>
    </tr>`;
}

async function deleteRecording(id, name) {
  if (!confirm(`Delete "${name}"?\n\nThis removes the video, transcripts, and indexed chunks for this recording.`)) return;
  try {
    const res  = await fetch(`/api/upload/recordings/${id}`, { method: "DELETE" });
    const data = await res.json();
    showAlert(data.message || "Recording deleted.", "success");
    loadRecordings();
  } catch { showAlert("Failed to delete recording.", "danger"); }
}

function startPolling() { if (pollTimer) return; pollTimer = setInterval(loadRecordings, 5000); }
function stopPolling()  { if (!pollTimer) return; clearInterval(pollTimer); pollTimer = null; }

function showAlert(msg, type = "success") {
  if (!alertArea) return;
  const cls  = type === "success" ? "kt-alert-success" : "kt-alert-danger";
  const icon = type === "success" ? "check-circle" : "exclamation-circle";
  alertArea.innerHTML = `
    <div class="kt-alert ${cls}">
      <i class="bi bi-${icon}"></i><span>${escHtml(msg)}</span>
    </div>`;
  if (type === "success") setTimeout(clearAlert, 5000);
}
function clearAlert() { if (alertArea) alertArea.innerHTML = ""; }

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g,"&amp;").replace(/</g,"&lt;")
    .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function formatSize(bytes) {
  if (bytes < 1024)     return bytes + " B";
  if (bytes < 1024**2)  return (bytes/1024).toFixed(1) + " KB";
  if (bytes < 1024**3)  return (bytes/1024**2).toFixed(1) + " MB";
  return (bytes/1024**3).toFixed(2) + " GB";
}

function formatDuration(seconds) {
  const h = Math.floor(seconds/3600);
  const m = Math.floor((seconds%3600)/60);
  const s = Math.floor(seconds%60);
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

loadRecordings();