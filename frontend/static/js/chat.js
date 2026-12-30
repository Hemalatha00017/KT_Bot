/* ═══════════════════════════════════════════════════
   KT Chatbot — Chat Page JS
   Implements all functions called by chat.html:
     initializeChatPage, startNewChat, loadSession,
     sendMessage, sendSuggestion, handleKeyDown,
     autoResize, clearChat, clearAllSessions,
     copyEntireChat, regenerateLastResponse,
     copySessionId, filterSessions
═══════════════════════════════════════════════════ */
"use strict";

// ── Session store (localStorage) ──────────────────
const SESSIONS_KEY = "kt_sessions";

function getSessions() {
  try { return JSON.parse(localStorage.getItem(SESSIONS_KEY) || "{}"); } catch { return {}; }
}

function saveSessions(s) {
  try { localStorage.setItem(SESSIONS_KEY, JSON.stringify(s)); } catch {}
}

function genId() {
  return "sess_" + (crypto.randomUUID
    ? crypto.randomUUID().replace(/-/g,"").slice(0,20)
    : Math.random().toString(36).slice(2) + Date.now().toString(36));
}

// ── Active session state ───────────────────────────
let SESSION_ID    = null;
let isLoading     = false;
let lastQuestion  = "";
let lastContext   = null;   // { question, chunks } for regenerate

// ── DOM refs ───────────────────────────────────────
const messagesEl  = document.getElementById("chat-messages");
const inputEl     = document.getElementById("chat-input");
const sendBtn     = document.getElementById("send-btn");
const emptyEl     = document.getElementById("chat-empty");
const suggestEl   = document.getElementById("suggestions");
const regenBtn    = document.getElementById("regen-btn");

// ── Init ───────────────────────────────────────────
function initializeChatPage() {
  const sessions = getSessions();
  const ids      = Object.keys(sessions);

  if (ids.length) {
    // Load the most recent session
    const recent = ids.sort((a,b) => (sessions[b].updatedAt||0) - (sessions[a].updatedAt||0))[0];
    loadSession(recent);
  } else {
    startNewChat();
  }
  renderSidebar();
}

// ── Session management ─────────────────────────────
function startNewChat() {
  const id = genId();
  const sessions = getSessions();
  sessions[id] = { id, title: "New chat", messages: [], createdAt: Date.now(), updatedAt: Date.now() };
  saveSessions(sessions);
  loadSession(id);
  renderSidebar();
}

function loadSession(id) {
  SESSION_ID = id;
  const sessions = getSessions();
  const s = sessions[id];

  // Clear messages area
  messagesEl.querySelectorAll(".kt-msg-user,.kt-msg-bot").forEach(el => el.remove());
  hideEmpty();

  if (!s || !s.messages.length) {
    showEmpty();
    showSuggestions();
    if (regenBtn) regenBtn.style.display = "none";
  } else {
    hideSuggestions();
    s.messages.forEach(m => {
      if (m.role === "user")      renderUserBubble(m.content);
      else                        renderBotBubble(m.content, m.sources || []);
    });
    if (regenBtn) regenBtn.style.display = "flex";
  }

  // Update UI indicators
  const shortId = id.slice(-8);
  const el1 = document.getElementById("session-display");
  const el2 = document.getElementById("session-display-footer");
  if (el1) el1.textContent = shortId;
  if (el2) el2.textContent = shortId;

  // Mark active in sidebar
  document.querySelectorAll(".kt-session-card").forEach(c => {
    c.classList.toggle("active", c.dataset.id === id);
  });
}

function renderSidebar(filter = "") {
  const sessions  = getSessions();
  const ids       = Object.keys(sessions)
    .sort((a,b) => (sessions[b].updatedAt||0) - (sessions[a].updatedAt||0));

  const now       = Date.now();
  const DAY       = 86400000;
  const todayIds  = [];
  const yestIds   = [];
  const olderIds  = [];

  for (const id of ids) {
    const s = sessions[id];
    if (filter && !s.title.toLowerCase().includes(filter.toLowerCase())) continue;
    const age = now - (s.updatedAt || 0);
    if (age < DAY)       todayIds.push(id);
    else if (age < 2*DAY) yestIds.push(id);
    else                  olderIds.push(id);
  }

  const total = todayIds.length + yestIds.length + olderIds.length;
  const emptyEl2 = document.getElementById("session-empty");
  if (emptyEl2) emptyEl2.style.display = total ? "none" : "block";

  function renderGroup(groupIds, listId, labelId) {
    const list  = document.getElementById(listId);
    const label = document.getElementById(labelId);
    if (!list) return;
    if (label) label.style.display = groupIds.length ? "block" : "none";
    list.innerHTML = groupIds.map(id => {
      const s = sessions[id];
      const preview = s.messages.length
        ? (s.messages[s.messages.length-1].content||"").slice(0,60)
        : "No messages yet";
      const active = id === SESSION_ID ? "active" : "";
      return `<button class="kt-session-card ${active}" data-id="${id}" onclick="loadSession('${id}')">
        <div class="kt-session-title">${escHtml(s.title)}</div>
        <div class="kt-session-preview">${escHtml(preview)}</div>
        <div class="kt-session-date">${timeAgo(s.updatedAt)}</div>
      </button>`;
    }).join("");
  }

  renderGroup(todayIds,  "session-list-today",     "group-today-label");
  renderGroup(yestIds,   "session-list-yesterday",  "group-yesterday-label");
  renderGroup(olderIds,  "session-list-older",      "group-older-label");
}

function filterSessions(val) { renderSidebar(val); }

function clearAllSessions() {
  if (!confirm("Delete all conversation history? This cannot be undone.")) return;
  try { localStorage.removeItem(SESSIONS_KEY); } catch {}
  startNewChat();
}

// ── Send ───────────────────────────────────────────
function sendSuggestion(btn) {
  const icon = btn.querySelector("i");
  const text = (icon
    ? btn.textContent.replace(icon.textContent,"")
    : btn.textContent).trim();
  if (inputEl) { inputEl.value = text; autoResize(inputEl); }
  sendMessage();
}

function handleKeyDown(e) {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendMessage(); }
}

function autoResize(el) {
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 160) + "px";
}

async function sendMessage() {
  const question = (inputEl?.value || "").trim();
  if (!question || isLoading) return;

  setLoading(true);
  inputEl.value = "";
  autoResize(inputEl);
  hideEmpty();
  hideSuggestions();
  lastQuestion = question;

  renderUserBubble(question);
  const typingId = renderTyping();

  // Persist user message
  persistMessage("user", question, []);

  try {
    const res  = await fetch("/api/chat/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSION_ID, question }),
    });
    removeTyping(typingId);

    const data = await res.json();
    if (!res.ok) {
      const errText = data.detail || "Something went wrong. Please try again.";
      renderBotBubble(errText, []);
      persistMessage("assistant", errText, []);
    } else {
      renderBotBubble(data.answer, data.sources || []);
      persistMessage("assistant", data.answer, data.sources || []);
      lastContext = { question, answer: data.answer };
      if (regenBtn) regenBtn.style.display = "flex";
    }
  } catch (err) {
    removeTyping(typingId);
    const errText = "Connection error — check your network and try again.";
    renderBotBubble(errText, []);
    persistMessage("assistant", errText, []);
    showToast("Network error. Is the server running?");
  } finally {
    setLoading(false);
    inputEl?.focus();
  }
}

// Regenerate: resend last question
async function regenerateLastResponse() {
  if (!lastQuestion || isLoading) return;
  // Remove last bot bubble from DOM
  const botBubbles = messagesEl.querySelectorAll(".kt-msg-bot");
  if (botBubbles.length) botBubbles[botBubbles.length-1].remove();
  // Remove from store
  const sessions = getSessions();
  const s = sessions[SESSION_ID];
  if (s && s.messages.length && s.messages[s.messages.length-1].role === "assistant") {
    s.messages.pop();
    saveSessions(sessions);
  }
  // Re-send
  inputEl.value = lastQuestion;
  await sendMessage();
}

// ── Persist to localStorage ────────────────────────
function persistMessage(role, content, sources) {
  const sessions = getSessions();
  const s = sessions[SESSION_ID];
  if (!s) return;
  s.messages.push({ role, content, sources, ts: Date.now() });
  s.updatedAt = Date.now();
  // Auto-title from first user question
  if (role === "user" && s.title === "New chat") {
    s.title = content.slice(0, 48) + (content.length > 48 ? "…" : "");
  }
  saveSessions(sessions);
  renderSidebar();
}

// ── Render helpers ─────────────────────────────────
function renderUserBubble(text) {
  const row = document.createElement("div");
  row.className = "kt-msg-user";
  row.innerHTML = `<div class="kt-bubble-user">${escHtml(text)}</div>`;
  messagesEl.appendChild(row);
  scrollBottom();
}

function renderBotBubble(text, sources) {
  const row = document.createElement("div");
  row.className = "kt-msg-bot";
  row.innerHTML = `
    <div class="kt-bot-avatar"><i class="bi bi-robot"></i></div>
    <div class="kt-bubble-bot">
      ${mdToHtml(text)}
      ${renderSources(sources)}
    </div>`;
  messagesEl.appendChild(row);
  scrollBottom();
}

function renderSources(sources) {
  if (!sources?.length) return "";
  const chips = sources.map(s => {
    const ts = s.timestamp
      ? `<span class="kt-ts-pill"><i class="bi bi-clock" style="font-size:.7rem"></i>${escHtml(s.timestamp)}</span>`
      : "";
    return `<span class="kt-source-chip"><i class="bi bi-film" style="font-size:.75rem"></i>${escHtml(s.recording_name)}${ts}</span>`;
  }).join("");
  return `<div class="kt-sources"><div class="kt-sources-label">Sources</div>${chips}</div>`;
}

let _typingN = 0;
function renderTyping() {
  const id  = "typing-" + (++_typingN);
  const row = document.createElement("div");
  row.className = "kt-msg-bot";
  row.id = id;
  row.innerHTML = `
    <div class="kt-bot-avatar"><i class="bi bi-robot"></i></div>
    <div class="kt-bubble-bot" style="padding:14px 18px">
      <div class="kt-typing"><span></span><span></span><span></span></div>
    </div>`;
  messagesEl.appendChild(row);
  scrollBottom();
  return id;
}
function removeTyping(id) { document.getElementById(id)?.remove(); }

// ── Clear ──────────────────────────────────────────
async function clearChat() {
  const hasMsg = messagesEl.querySelector(".kt-msg-user,.kt-msg-bot");
  if (!hasMsg) return;
  if (!confirm("Clear this chat?")) return;

  try { await fetch(`/api/chat/history/${SESSION_ID}`, { method: "DELETE" }); } catch {}

  // Clear in store
  const sessions = getSessions();
  if (sessions[SESSION_ID]) {
    sessions[SESSION_ID].messages = [];
    sessions[SESSION_ID].title    = "New chat";
    saveSessions(sessions);
  }

  messagesEl.querySelectorAll(".kt-msg-user,.kt-msg-bot").forEach(el => el.remove());
  showEmpty();
  showSuggestions();
  if (regenBtn) regenBtn.style.display = "none";
  renderSidebar();
}

// ── Copy ───────────────────────────────────────────
async function copyEntireChat() {
  const sessions = getSessions();
  const msgs = sessions[SESSION_ID]?.messages || [];
  if (!msgs.length) { showToast("Nothing to copy."); return; }
  const text = msgs.map(m => `${m.role === "user" ? "You" : "KTBot"}: ${m.content}`).join("\n\n");
  try {
    await navigator.clipboard.writeText(text);
    showToast("Chat copied to clipboard.", "success");
  } catch { showToast("Copy failed — try manually selecting the text."); }
}

async function copySessionId() {
  try {
    await navigator.clipboard.writeText(SESSION_ID);
    showToast("Session ID copied.", "success");
  } catch { showToast("Copy failed."); }
}

// ── Markdown → HTML ────────────────────────────────
function mdToHtml(raw) {
  if (!raw) return "";
  const lines = raw.split(/\r?\n/);
  const out   = [];
  let inUl = false, inOl = false;

  const closeList = () => {
    if (inUl) { out.push("</ul>"); inUl = false; }
    if (inOl) { out.push("</ol>"); inOl = false; }
  };

  const inline = s => escHtml(s)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g,     "<em>$1</em>")
    .replace(/`([^`]+)`/g,     "<code>$1</code>");

  for (const line of lines) {
    const ol = line.match(/^(\d+)\.\s+(.*)/);
    const ul = line.match(/^[-•*]\s+(.*)/);
    if (ol) {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (!inOl) { out.push("<ol>"); inOl = true; }
      out.push(`<li>${inline(ol[2])}</li>`);
    } else if (ul) {
      if (inOl) { out.push("</ol>"); inOl = false; }
      if (!inUl) { out.push("<ul>"); inUl = true; }
      out.push(`<li>${inline(ul[1])}</li>`);
    } else {
      closeList();
      out.push(line.trim() === "" ? "<br>" : `<p>${inline(line)}</p>`);
    }
  }
  closeList();
  return out.join("");
}

// ── UI state ───────────────────────────────────────
function setLoading(val) {
  isLoading = val;
  if (sendBtn)  { sendBtn.disabled = val; sendBtn.innerHTML = val
    ? '<span class="spinner-border" style="width:16px;height:16px;border-width:2px"></span>'
    : '<i class="bi bi-arrow-up"></i>'; }
  if (inputEl) inputEl.disabled = val;
}

function scrollBottom() { requestAnimationFrame(() => { messagesEl.scrollTop = messagesEl.scrollHeight; }); }
function hideEmpty()       { emptyEl?.style.setProperty("display","none"); }
function showEmpty()       { emptyEl?.style.removeProperty("display"); }
function hideSuggestions() { suggestEl?.style.setProperty("display","none"); }
function showSuggestions() { suggestEl?.style.removeProperty("display"); }

// ── Toast ──────────────────────────────────────────
function showToast(msg, type = "error") {
  const bg = type === "success" ? "var(--green)" : "var(--red)";
  const t  = Object.assign(document.createElement("div"), { textContent: msg });
  Object.assign(t.style, {
    position:"fixed", bottom:"20px", right:"20px", zIndex:"9999",
    background:bg, color:"#fff", padding:"11px 18px",
    borderRadius:"12px", fontSize:".875rem", fontWeight:"600",
    boxShadow:"0 8px 28px rgba(0,0,0,.35)", maxWidth:"320px",
    animation:"msgIn .2s ease",
  });
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3800);
}

// ── Utils ──────────────────────────────────────────
function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g,"&amp;").replace(/</g,"&lt;")
    .replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}

function timeAgo(ts) {
  if (!ts) return "";
  const diff = Date.now() - ts;
  if (diff < 60000)  return "just now";
  if (diff < 3600000) return Math.floor(diff/60000) + "m ago";
  if (diff < 86400000) return Math.floor(diff/3600000) + "h ago";
  return Math.floor(diff/86400000) + "d ago";
}

// ── Bootstrap ──────────────────────────────────────
document.addEventListener("DOMContentLoaded", initializeChatPage);