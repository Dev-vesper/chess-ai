"use strict";

// cburnett SVG piece set (the classic Lichess set) served from jsDelivr.
const PIECE_BASE = "https://cdn.jsdelivr.net/gh/lichess-org/lila@master/public/piece/cburnett/";
// Unicode glyphs are only used as alt text / offline fallback if the CDN is unreachable.
const GLYPH = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const FILES = ["a", "b", "c", "d", "e", "f", "g", "h"];
const RANKS = ["1", "2", "3", "4", "5", "6", "7", "8"];

function pieceImage(colorChar, type) {
  const img = document.createElement("img");
  img.className = "piece " + (colorChar === "w" ? "white" : "black");
  img.src = PIECE_BASE + colorChar + type.toUpperCase() + ".svg";
  img.alt = GLYPH[type];
  img.draggable = false;
  img.addEventListener("error", () => {
    if (!img.isConnected) return;
    const span = document.createElement("span");
    span.className = img.className + " glyph-fallback";
    span.textContent = GLYPH[type];
    img.replaceWith(span);
  }, { once: true });
  return img;
}

const $ = (id) => document.getElementById(id);
const boardEl = $("board");
const boardWrapEl = document.querySelector(".board-wrap");
const promotionEl = $("promotion");
const promotionChoices = $("promotionChoices");
const statusPill = $("statusPill");
const hintEl = $("hint");
const movelistEl = $("movelist");
const engineAnalysisEl = $("engineAnalysis");
const priorAnalysisEl = $("priorAnalysis");
const undoBtn = $("undoBtn");
const newWhiteBtn = $("newWhite");
const newBlackBtn = $("newBlack");
const flipBtn = $("flipBtn");
const depthSelect = $("depthSelect");
const topKInput = $("topK");
const tauInput = $("tau");
const timeLimitInput = $("timeLimit");
const topKVal = $("topKVal");
const tauVal = $("tauVal");
const timeLimitVal = $("timeLimitVal");
const humanTag = $("humanTag");
const engineTag = $("engineTag");
const deviceInfo = $("deviceInfo");
const toastEl = $("toast");

let state = null;
let selected = null;
let flipped = false;
let busy = false;
let thinking = false;
let pendingPromo = null;
let toastTimer = null;

/* ---------------- helpers ---------------- */

async function api(path, body) {
  const opts = body === undefined
    ? { method: "GET" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  let res;
  try {
    res = await fetch(path, opts);
  } catch (err) {
    throw new Error("Cannot reach the server. Is play.web_server still running?");
  }
  let data = null;
  try { data = await res.json(); } catch (err) { /* ignore */ }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (HTTP ${res.status})`);
  return data;
}

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fmtScore(s) {
  if (Math.abs(s) >= 99000) return s > 0 ? "+M" : "-M";
  return (s > 0 ? "+" : "") + Number(s).toFixed(1);
}

function parseFen(fen) {
  const pieces = {};
  const placement = fen.split(" ")[0];
  let rank = 7;
  let file = 0;
  for (const ch of placement) {
    if (ch === "/") { rank--; file = 0; }
    else if (ch >= "1" && ch <= "8") { file += Number(ch); }
    else {
      pieces[FILES[file] + RANKS[rank]] = { type: ch.toLowerCase(), color: ch === ch.toUpperCase() ? "w" : "b" };
      file++;
    }
  }
  return pieces;
}

function showToast(msg) {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  requestAnimationFrame(() => toastEl.classList.add("show"));
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toastEl.classList.remove("show");
    setTimeout(() => { toastEl.hidden = true; }, 200);
  }, 3200);
}

function currentSettings() {
  return {
    depth: parseInt(depthSelect.value, 10),
    top_k: parseInt(topKInput.value, 10),
    tau: parseFloat(tauInput.value),
    time_limit: parseFloat(timeLimitInput.value),
  };
}

function updateSettingLabels() {
  topKVal.textContent = topKInput.value;
  tauVal.textContent = Number(tauInput.value).toFixed(1);
  const tl = parseFloat(timeLimitInput.value);
  timeLimitVal.textContent = tl > 0 ? tl.toFixed(0) + "s" : "no limit";
}

function syncControlsFromState() {
  if (!state || !state.settings) return;
  const s = state.settings;
  depthSelect.value = String(s.depth);
  topKInput.value = String(s.top_k);
  tauInput.value = String(s.tau);
  timeLimitInput.value = String(s.time_limit);
  updateSettingLabels();
}

/* ---------------- rendering ---------------- */

function render() {
  renderBoard();
  renderMoves();
  renderAnalysis();
  renderStatus();
  renderControls();
}

function renderBoard() {
  if (!state) return;
  const pieces = parseFen(state.fen);
  const blackBottom = (state.human_color === "black") !== flipped;
  const rankOrder = blackBottom ? [1, 2, 3, 4, 5, 6, 7, 8] : [8, 7, 6, 5, 4, 3, 2, 1];
  const fileOrder = blackBottom ? [7, 6, 5, 4, 3, 2, 1, 0] : [0, 1, 2, 3, 4, 5, 6, 7];
  const humanColorChar = state.human_color === "white" ? "w" : "b";
  const interactive = state.human_turn && !busy && !thinking && !state.status.over && !pendingPromo;
  const targets = selected && state.legal[selected] ? state.legal[selected] : [];
  const last = state.last_move;

  const frag = document.createDocumentFragment();
  for (let ri = 0; ri < 8; ri++) {
    for (let fi = 0; fi < 8; fi++) {
      const fileIdx = fileOrder[fi];
      const rank = rankOrder[ri];
      const sq = FILES[fileIdx] + RANKS[rank - 1];
      const light = (fileIdx + rank) % 2 === 0;
      const el = document.createElement("div");
      el.className = "sq " + (light ? "light" : "dark");
      el.dataset.square = sq;

      if (last && (last.from === sq || last.to === sq)) el.classList.add("last");
      if (selected === sq) el.classList.add("selected");
      if (state.check_square === sq) el.classList.add("check");

      const piece = pieces[sq];
      const mine = piece && piece.color === humanColorChar;
      const isTarget = targets.includes(sq);
      if (isTarget) {
        el.classList.add("target");
        if (piece) el.classList.add("capture");
      }
      if (interactive && (isTarget || (mine && state.legal[sq] && state.legal[sq].length))) {
        el.classList.add("playable");
      }

      if (piece) {
        el.appendChild(pieceImage(piece.color, piece.type));
      }

      if (ri === 7) {
        const c = document.createElement("span");
        c.className = "coord file";
        c.textContent = FILES[fileIdx];
        el.appendChild(c);
      }
      if (fi === 0) {
        const c = document.createElement("span");
        c.className = "coord rank";
        c.textContent = String(rank);
        el.appendChild(c);
      }
      frag.appendChild(el);
    }
  }
  boardEl.replaceChildren(frag);
}

function renderMoves() {
  if (!state || !state.history.length) {
    movelistEl.innerHTML = '<span class="empty">No moves yet</span>';
    return;
  }
  const h = state.history;
  let html = "";
  for (let i = 0; i < h.length; i += 2) {
    const num = i / 2 + 1;
    const white = h[i];
    const black = h[i + 1];
    const wLast = i === h.length - 1 ? " last" : "";
    const bLast = i + 1 === h.length - 1 ? " last" : "";
    html += `<div class="mv-row"><span class="mv-num">${num}.</span>` +
            `<span class="mv-san${wLast}">${esc(white.san)}</span>` +
            `<span class="mv-san${bLast}">${black ? esc(black.san) : ""}</span></div>`;
  }
  movelistEl.innerHTML = html;
  movelistEl.scrollTop = movelistEl.scrollHeight;
}

function renderAnalysis() {
  if (!state) return;
  if (state.engine) {
    const e = state.engine;
    if (e.mode === "model") {
      const rows = e.info.map((m) =>
        `<tr class="${m.uci === e.uci ? "chosen" : ""}">` +
        `<td>${esc(m.san)}</td><td>${(m.prior * 100).toFixed(1)}%</td></tr>`).join("");
      engineAnalysisEl.innerHTML =
        `<div class="analysis-block">` +
        `<div class="analysis-title"><span>Model played ${esc(e.san)} (no search)</span>` +
        `<span class="meta">raw policy argmax</span></div>` +
        `<table class="atbl"><thead><tr><th>Move</th><th>Prior</th></tr></thead>` +
        `<tbody>${rows}</tbody></table></div>`;
    } else {
      const rows = e.info.map((m) =>
        `<tr class="${m.uci === e.uci ? "chosen" : ""}">` +
        `<td>${esc(m.san)}</td><td>${fmtScore(m.score)}</td>` +
        `<td>${(m.prior * 100).toFixed(1)}%</td><td>${fmtScore(m.combined)}</td></tr>`).join("");
      const meta = e.info.length
        ? `combined ${fmtScore(e.score)} · λ ${Number(e.lam).toFixed(1)}`
        : esc(e.note || "no analysis");
      engineAnalysisEl.innerHTML =
        `<div class="analysis-block">` +
        `<div class="analysis-title"><span>Engine played ${esc(e.san)}</span>` +
        `<span class="meta">${meta}</span></div>` +
        `<table class="atbl"><thead><tr><th>Move</th><th>Score</th><th>Prior</th><th>Combined</th></tr></thead>` +
        `<tbody>${rows}</tbody></table></div>`;
    }
  } else {
    engineAnalysisEl.innerHTML = '<span class="empty">No engine move yet.</span>';
  }

  if (state.prior_top && state.prior_top.length && state.human_turn) {
    const rows = state.prior_top.map((m) =>
      `<tr><td>${esc(m.san)}</td><td>${(m.prior * 100).toFixed(1)}%</td></tr>`).join("");
    priorAnalysisEl.innerHTML =
      `<div class="analysis-block">` +
      `<div class="analysis-title"><span>Model prior — your position</span>` +
      `<span class="meta">top ${state.prior_top.length}</span></div>` +
      `<table class="atbl"><thead><tr><th>Move</th><th>Prior</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  } else {
    priorAnalysisEl.innerHTML = "";
  }
}

function resultText(st) {
  if (!st.status.over) return "";
  const reason = st.status.reason || "";
  const label = reason.charAt(0).toUpperCase() + reason.slice(1);
  if (st.status.result === "1/2-1/2") return `Draw — ${reason}`;
  const winner = st.status.result === "1-0" ? "white" : "black";
  return `${label} — ${winner === st.human_color ? "you win!" : "engine wins"}`;
}

function renderStatus() {
  let text = "Loading…";
  let cls = "";
  if (state) {
    if (thinking) { text = "Engine is thinking…"; cls = "thinking"; }
    else if (busy) { text = "Please wait…"; cls = "thinking"; }
    else if (state.status.over) { text = resultText(state); cls = "over"; }
    else if (state.human_turn) {
      text = state.in_check ? "Your move — check!" : "Your move";
      cls = "your-turn";
    } else { text = "Engine's turn"; cls = "thinking"; }
  }
  statusPill.textContent = text;
  statusPill.className = "status-pill" + (cls ? " " + cls : "");

  if (!state) hintEl.textContent = "Loading…";
  else if (state.status.over) hintEl.textContent = "Game over. Start a new game or undo your last move.";
  else if (thinking) hintEl.textContent = "Engine is computing its move…";
  else if (busy) hintEl.textContent = "Sending move…";
  else if (state.human_turn) hintEl.textContent = state.in_check ? "You are in check — pick a legal move." : "Click a piece, then a highlighted square.";
  else hintEl.textContent = "Engine's turn.";

  humanTag.textContent = state ? (state.human_color === "white" ? "White" : "Black") : "—";
  engineTag.textContent = state
    ? (state.settings.depth === 0 ? "model only" : `depth ${state.settings.depth} · top-k ${state.settings.top_k}`)
    : "—";
}

function renderControls() {
  const locked = busy || thinking || !state;
  undoBtn.disabled = locked || !state.can_undo || state.status.over;
  newWhiteBtn.disabled = locked;
  newBlackBtn.disabled = locked;
  depthSelect.disabled = locked;
  topKInput.disabled = locked;
  tauInput.disabled = locked;
  timeLimitInput.disabled = locked;
}

/* ---------------- promotion ---------------- */

function showPromotion() {
  const colorClass = pendingPromo.color === "w" ? "white" : "black";
  promotionChoices.replaceChildren(...["q", "r", "b", "n"].map((t) => {
    const btn = document.createElement("button");
    btn.className = "promo-btn";
    btn.type = "button";
    btn.dataset.piece = t;
    btn.setAttribute("aria-label", "Promote to " + t);
    const img = document.createElement("img");
    img.className = "piece " + colorClass;
    img.src = PIECE_BASE + pendingPromo.color + t.toUpperCase() + ".svg";
    img.alt = GLYPH[t];
    img.draggable = false;
    btn.appendChild(img);
    return btn;
  }));
  promotionEl.hidden = false;
  const first = promotionChoices.querySelector("button");
  if (first) first.focus();
}

function hidePromotion() {
  promotionEl.hidden = true;
  pendingPromo = null;
}

/* ---------------- actions ---------------- */

function onSquareClick(sq) {
  if (!state || busy || thinking || pendingPromo || state.status.over || !state.human_turn) return;
  const pieces = parseFen(state.fen);
  const humanColorChar = state.human_color === "white" ? "w" : "b";
  const piece = pieces[sq];
  const mine = piece && piece.color === humanColorChar;

  if (selected && state.legal[selected] && state.legal[selected].includes(sq)) {
    tryMove(selected, sq);
    return;
  }
  if (mine && state.legal[sq] && state.legal[sq].length) {
    selected = selected === sq ? null : sq;
  } else {
    selected = null;
  }
  renderBoard();
}

function tryMove(from, to) {
  const piece = parseFen(state.fen)[from];
  if (!piece) return;
  const promoRank = piece.color === "w" ? "8" : "1";
  if (piece.type === "p" && to[1] === promoRank) {
    pendingPromo = { from, to, color: piece.color };
    showPromotion();
    return;
  }
  sendMove(from, to, null);
}

async function sendMove(from, to, promotion) {
  if (busy || thinking || !state) return;
  busy = true;
  selected = null;
  hidePromotion();
  render();
  try {
    const res = await api("/api/move", { id: state.id, from, to, promotion });
    state = res.state;
    busy = false;
    render();
    if (!state.status.over && !state.human_turn) await engineMove();
  } catch (err) {
    busy = false;
    showToast(err.message);
    render();
  }
}

async function engineMove() {
  if (!state || state.status.over || state.human_turn) { render(); return; }
  thinking = true;
  render();
  try {
    const res = await api("/api/engine", { id: state.id });
    state = res.state;
    thinking = false;
    render();
  } catch (err) {
    thinking = false;
    showToast(err.message);
    render();
  }
}

async function newGame(color) {
  if (busy || thinking) return;
  busy = true;
  selected = null;
  hidePromotion();
  render();
  try {
    const res = await api("/api/new", { color, ...currentSettings() });
    state = res.state;
    try { sessionStorage.setItem("chessai_game_id", state.id); } catch (err) { /* ignore */ }
    busy = false;
    render();
    if (!state.status.over && !state.human_turn) await engineMove();
  } catch (err) {
    busy = false;
    showToast(err.message);
    render();
  }
}

async function undo() {
  if (!state || busy || thinking || !state.can_undo) return;
  busy = true;
  selected = null;
  render();
  try {
    const res = await api("/api/undo", { id: state.id });
    state = res.state;
    busy = false;
    render();
    if (!state.status.over && !state.human_turn) await engineMove();
  } catch (err) {
    busy = false;
    showToast(err.message);
    render();
  }
}

let settingsTimer = null;
function scheduleSettings() {
  updateSettingLabels();
  clearTimeout(settingsTimer);
  settingsTimer = setTimeout(async () => {
    if (!state) return;
    try {
      const res = await api("/api/settings", { id: state.id, ...currentSettings() });
      state = res.state;
      renderStatus();
    } catch (err) {
      showToast(err.message);
    }
  }, 150);
}

/* ---------------- wiring ---------------- */

// Piece glyph size must follow the rendered board width (percentages inside a
// custom property resolve against font-size in a font-size context, not width).
function updateSquareSize() {
  const w = boardWrapEl ? boardWrapEl.clientWidth : 0;
  if (w > 0) boardWrapEl.style.setProperty("--sq", (w / 8) + "px");
}
if (boardWrapEl) {
  updateSquareSize();
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(updateSquareSize).observe(boardWrapEl);
  } else {
    window.addEventListener("resize", updateSquareSize);
  }
}

boardEl.addEventListener("click", (e) => {
  const sqEl = e.target.closest(".sq");
  if (sqEl) onSquareClick(sqEl.dataset.square);
});

promotionChoices.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-piece]");
  if (!btn || !pendingPromo) return;
  const { from, to } = pendingPromo;
  const piece = btn.dataset.piece;
  hidePromotion();
  sendMove(from, to, piece);
});

promotionEl.addEventListener("click", (e) => {
  if (e.target === promotionEl) { hidePromotion(); renderBoard(); }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && pendingPromo) { hidePromotion(); renderBoard(); }
});

newWhiteBtn.addEventListener("click", () => newGame("white"));
newBlackBtn.addEventListener("click", () => newGame("black"));
undoBtn.addEventListener("click", undo);
flipBtn.addEventListener("click", () => { flipped = !flipped; renderBoard(); });
depthSelect.addEventListener("change", scheduleSettings);
topKInput.addEventListener("input", scheduleSettings);
tauInput.addEventListener("input", scheduleSettings);
timeLimitInput.addEventListener("input", scheduleSettings);

async function loadHealth() {
  try {
    const h = await api("/api/health");
    deviceInfo.textContent = `model: ${h.model} · device: ${h.device}`;
  } catch (err) {
    deviceInfo.textContent = "server unavailable";
  }
}

async function init() {
  updateSettingLabels();
  await loadHealth();
  let saved = null;
  try { saved = sessionStorage.getItem("chessai_game_id"); } catch (err) { /* ignore */ }
  if (saved) {
    try {
      const res = await api(`/api/state?id=${encodeURIComponent(saved)}`);
      state = res.state;
      syncControlsFromState();
      render();
      if (!state.status.over && !state.human_turn) await engineMove();
      return;
    } catch (err) {
      try { sessionStorage.removeItem("chessai_game_id"); } catch (e2) { /* ignore */ }
    }
  }
  await newGame("white");
}

init();
