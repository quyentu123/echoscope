
let _activeAbortController = null;
let _maLuot = null;

let _busyBtn = null, _busyBtnAt = 0;
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("button, .btn, input[type=submit]");
  if (b && !b.classList.contains("notice-close")) { _busyBtn = b; _busyBtnAt = Date.now(); }
}, true);
document.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || !e.target.matches || !e.target.matches("input")) return;
  const row = e.target.closest(".btn-row, .field-row");
  const b = row && row.querySelector("button");
  if (b) { _busyBtn = b; _busyBtnAt = Date.now(); }
}, true);
function _busyTarget() {
  const b = _busyBtn;
  if (!b || !document.body.contains(b)) return null;
  if (b._busyHold || Date.now() - _busyBtnAt < 400) return b;
  return null;
}
function _busyStart(b) {
  b._busyN = (b._busyN || 0) + 1;
  b._busyHold = true;
  clearTimeout(b._busyOff);
  if (b._busyN === 1 && !b._busyOn) {
    b._busyOn = setTimeout(() => {
      if (!b._busyN || b.classList.contains("is-loading")) return;
      b.classList.add(b.classList.contains("btn") ? "is-busy-btn" : "is-busy");
      b.setAttribute("aria-busy", "true");
    }, 150);
  }
}
function _busyEnd(b) {
  b._busyN = Math.max(0, (b._busyN || 0) - 1);
  if (b._busyN) return;
  b._busyOff = setTimeout(() => {
    if (b._busyN) return;
    clearTimeout(b._busyOn); b._busyOn = null;
    b._busyHold = false;
    b.classList.remove("is-busy", "is-busy-btn");
    b.removeAttribute("aria-busy");
    if (_busyBtn === b) _busyBtn = null;
  }, 80);
}
if (window.fetch && !window.fetch._busyWrapped) {
  const _origFetch = window.fetch.bind(window);
  window.fetch = function (...args) {
    const b = _busyTarget(), goi = _origFetch(...args).catch(e => { throw _loiMang(e); });
    if (!b) return goi;
    _busyStart(b);
    return goi.finally(() => _busyEnd(b));
  };
  window.fetch._busyWrapped = true;
}

function showPanelLoading(el, msg) {
  if (!el) return;
  let ov = el.querySelector(":scope > .panel-loading");
  if (!ov) {
    ov = document.createElement("div");
    ov.className = "panel-loading";
    ov.innerHTML = `<div class="panel-loading-box"><span class="panel-spin"></span><span class="panel-loading-msg"></span></div>`;
    el.appendChild(ov);
  }
  el.classList.add("is-panel-loading");
  ov.querySelector(".panel-loading-msg").textContent = msg || "Đang tải…";
  clearTimeout(el._plTimer);
  ov.classList.remove("show");
  el._plTimer = setTimeout(() => ov.classList.add("show"), 120);
}
function hidePanelLoading(el) {
  if (!el) return;
  clearTimeout(el._plTimer);
  el.classList.remove("is-panel-loading");
  const ov = el.querySelector(":scope > .panel-loading");
  if (ov) ov.remove();
}

function _loiMang(e) {
  if (!(e instanceof TypeError)) return e;
  const loi = new Error("Mất kết nối với EchoScope. Cách sửa: kiểm tra mạng, xem app còn đang mở không, rồi thử lại.");
  loi.matMang = true;
  return loi;
}
function _fetchAbortMessage(e) {
  return (e && e.name === "AbortError") ? new Error("Đã hủy thao tác.") : e;
}

async function _parseApiResponse(res) {
  let raw;
  try { raw = await res.text(); } catch (e) { throw _fetchAbortMessage(_loiMang(e)); }
  let data = {};
  try { data = JSON.parse(raw); } catch (e) { data = {}; }
  if (!res.ok) {
    console.error(`[${res.status}] ${res.url}`, raw.slice(0, 2000));
    let path = res.url;
    try { path = new URL(res.url).pathname; } catch (e) {}
    throw new Error(data.loi || `Máy chủ lỗi ${res.status} tại ${path}.`);
  }
  return data;
}

async function apiPost(url, body) {
  let res;
  try {
    res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(_maLuot ? { "X-Ma-Luot": _maLuot } : {}) },
      body: JSON.stringify(body || {}),
      ...(_activeAbortController ? { signal: _activeAbortController.signal } : {}),
    });
  } catch (e) { throw _fetchAbortMessage(e); }
  return await _parseApiResponse(res);
}

async function apiGet(url) {
  let res;
  try {
    res = await fetch(url, _activeAbortController ? { signal: _activeAbortController.signal } : undefined);
  } catch (e) { throw _fetchAbortMessage(e); }
  return await _parseApiResponse(res);
}

function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}

let _lastActionBtn = null;
let _lastActionAt = 0;
function clearStaleNotices(){
  document.querySelectorAll('.notice[data-dyn="1"]').forEach(n => { clearTimeout(n._timer); n.remove(); });
}
document.addEventListener("pointerdown", (e) => {
  const b = e.target.closest && e.target.closest("button, .btn, input[type=submit]");
  if (b && !b.classList.contains("notice-close") && !b.closest(".notice")) {
    _lastActionBtn = b; _lastActionAt = Date.now();
  }
}, true);
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest("button, .btn, input[type=submit]");
  if (b && !b.classList.contains("notice-close") && !b.closest(".notice")) clearStaleNotices();
}, true);
document.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && e.target && e.target.matches && e.target.matches("input, textarea")) {
    const row = e.target.closest(".btn-row, .field-row");
    const b = row && row.querySelector("button");
    if (b) { _lastActionBtn = b; _lastActionAt = Date.now(); clearStaleNotices(); }
  }
}, true);

function _noticeAnchor(btn) {
  return btn.closest(".btn-row, .toolbar, .field-row") || btn;
}

function datLoi(el, msg) {
  const [chinh, ...sua] = String(msg ?? "").split(/\s*Cách sửa:\s*/);
  el.textContent = "";
  const a = document.createElement("span");
  a.textContent = chinh;
  el.appendChild(a);
  if (sua.length) {
    const d = document.createElement("div"), b = document.createElement("b"), t = document.createElement("span");
    d.className = "cach-sua"; b.textContent = "Cách sửa:"; t.textContent = sua.join(" ");
    d.append(b, " ", t);
    el.appendChild(d);
  }
}

function showNotice(anchorEl, msg, type = "ok") {
  if (type === "ok") {
    const area = document.getElementById("toast-area");
    if (!area) return null;
    area.querySelectorAll(".toast.ok").forEach(t => t.remove());
    const t = document.createElement("div");
    t.className = "toast ok";
    t.textContent = msg;
    area.appendChild(t);
    setTimeout(() => t.remove(), 3000);
    return t;
  }
  const anchor = _noticeAnchor(anchorEl);
  let box = anchor.nextElementSibling;
  if (!box || !box.classList || !box.classList.contains("notice")) {
    box = document.createElement("div");
    anchor.insertAdjacentElement("afterend", box);
  }
  box.className = `notice notice-${type === "err" ? "err" : (type === "warn" ? "warn" : "ok")}`;
  box.dataset.dyn = "1";
  const icon = type === "err" ? "⚠" : (type === "warn" ? "!" : "✓");
  box.innerHTML = `<span class="notice-ico">${icon}</span><span class="notice-msg"></span><button type="button" class="notice-close" aria-label="Đóng">×</button>`;
  datLoi(box.querySelector(".notice-msg"), msg);
  box.querySelector(".notice-close").onclick = () => box.remove();
  clearTimeout(box._timer);
  if (type !== "err") box._timer = setTimeout(() => box.remove(), Math.max(7000, String(msg).length * 90));
  return box;
}

function toast(msg, type = "ok", anchorEl = null) {
  const btn = anchorEl || ((_lastActionBtn && document.body.contains(_lastActionBtn) && Date.now() - _lastActionAt < 10 * 60 * 1000) ? _lastActionBtn : null);
  if (btn) { showNotice(btn, msg, type); return; }
  const area = document.getElementById("toast-area");
  if (!area) return;
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = msg;
  area.appendChild(el);
  setTimeout(() => el.remove(), type === "err" ? 9000 : 4500);
}

function fmtPct(x) { return (x * 100).toFixed(1).replace(".", UI_DEC) + "%"; }

function fmtNum(x) {
  if (x === null || x === undefined) return "—";
  return typeof x === "number" ? x.toLocaleString(UI_LOCALE, { maximumFractionDigits: Number.isInteger(x) ? 0 : 3 }) : x;
}

function fmtElapsed(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  return String(Math.floor(s / 60)).padStart(2, "0") + ":" + String(s % 60).padStart(2, "0");
}

function fmtBytes(n) {
  if (n < 1024) return n + " B";
  if (n < 1024 * 1024) return (n / 1024).toFixed(1).replace(".", UI_DEC) + " KB";
  if (n < 1024 * 1024 * 1024) return (n / 1024 / 1024).toFixed(1).replace(".", UI_DEC) + " MB";
  return (n / 1024 / 1024 / 1024).toFixed(2).replace(".", UI_DEC) + " GB";
}

function escapeRegExpJs(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

function highlightTerms(escapedText, thuatNguList, escapeFn) {
  if (!thuatNguList || !thuatNguList.length) return escapedText;
  let html = escapedText;
  thuatNguList.forEach(t => {
    const surface = escapeFn(t.tu_tim_thay || "");
    if (!surface) return;
    const re = new RegExp(escapeRegExpJs(surface), "gi");
    const title = `${t.en} → ${t.vi}: ${t.giai_thich}`.replace(/"/g, "&quot;");
    html = html.replace(re, m => `<mark class="term" title="${title}">${m}</mark>`);
  });
  return html;
}

function termChipsHtml(thuatNguList, escapeFn) {
  if (!thuatNguList || !thuatNguList.length) return "";
  return `<div class="chip-row">` + thuatNguList.map(t =>
    `<span class="tag topo" title="${escapeFn(t.giai_thich)}">${escapeFn(t.en)} · ${escapeFn(t.vi)}</span>`).join("") + `</div>`;
}

async function runWithLoading(btn, fn) {
  if (!btn) return fn();
  _lastActionBtn = btn; _lastActionAt = Date.now();
  btn.classList.add("is-loading");
  btn.disabled = true;
  const controller = new AbortController();
  const prevController = _activeAbortController;
  _activeAbortController = controller;
  const maTruoc = _maLuot, ma = Date.now().toString(36) + Math.random().toString(36).slice(2, 12);
  _maLuot = ma;
  let lenhHuy = null;

  const group = document.createElement("span");
  group.className = "btn-run-group";
  btn.parentNode.insertBefore(group, btn);
  group.appendChild(btn);
  const cancelBtn = document.createElement("button");
  cancelBtn.type = "button";
  cancelBtn.className = "btn ghost btn-cancel";
  cancelBtn.textContent = "Hủy";
  cancelBtn.onclick = () => {
    if (lenhHuy) return;
    lenhHuy = fetch("/api/huy_luot", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ma }) })
      .then(r => r.json()).catch(() => null);
    controller.abort();
  };
  group.appendChild(cancelBtn);
  const elapsedEl = document.createElement("span");
  elapsedEl.className = "btn-elapsed";
  elapsedEl.textContent = "0s";
  group.appendChild(elapsedEl);
  const unwrap = () => { if (group.parentNode) { group.parentNode.insertBefore(btn, group); group.remove(); } };
  const start = Date.now();
  const timer = setInterval(() => { elapsedEl.textContent = Math.round((Date.now() - start) / 1000) + "s"; }, 1000);
  try {
    return await fn();
  } catch (e) {
    const err = _fetchAbortMessage(e);
    if (lenhHuy) {
      cancelBtn.disabled = true; cancelBtn.textContent = "Đang hủy…";
      const r = await Promise.race([lenhHuy, sleep(15000)]);
      unwrap();
      if (r && r.huy_duoc === false) {
        showNotice(btn, "Dữ liệu mới đã nạp xong trước khi kịp hủy. Đang tải lại trang để hiện đúng bộ đang dùng…", "warn");
        setTimeout(() => location.reload(), 2500);
        return;
      }
      if (!r || !r.ok) {
        showNotice(btn, "Chưa chắc đã hủy được vì app không trả lời. Cách sửa: tải lại trang để xem bộ dữ liệu đang dùng.", "warn");
        return;
      }
    }
    unwrap();
    showNotice(btn, err.message || String(err), "err");
  } finally {
    _activeAbortController = prevController;
    _maLuot = maTruoc;
    clearInterval(timer);
    unwrap();
    btn.classList.remove("is-loading");
    btn.disabled = false;
  }
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

function renderJobPanel(panel, job, titles = {}) {
  panel.style.display = "block";
  panel.classList.add("job-panel");
  const running = job.trang_thai === "running";
  const T = Object.assign({ running: "Đang chạy…", done: "Hoàn tất", cancelled: "Đã hủy", error: "Gặp lỗi" }, titles);
  const cur = job.buoc_hien_tai;
  const steps = job.ten_cac_buoc.map((name, i) => {
    let cls = "", ico = "○";
    if (job.trang_thai === "done" || i < cur) { cls = "done"; ico = "✓"; }
    else if (i === cur) {
      if (running) { cls = "current"; ico = '<span class="pp-spin"></span>'; }
      else { cls = "stopped"; ico = "✕"; }
    }
    const secs = job.thoi_gian_tung_buoc && job.thoi_gian_tung_buoc[i];
    const detail = (i === cur && running && job.chi_tiet) ? `<span class="pp-detail">${escapeHtml(job.chi_tiet)}</span>` : "";
    const timeTxt = (secs !== null && secs !== undefined && (cls === "done" || cls === "current" || cls === "stopped")) ? `<span class="pp-time">${secs < 60 ? secs.toFixed(1).replace(".", UI_DEC) + "s" : fmtElapsed(secs)}</span>` : "";
    return `<li class="pp-step ${cls}"><span class="pp-ico">${ico}</span><span class="pp-name">${escapeHtml(name)}</span>${detail}${timeTxt}</li>`;
  }).join("");
  const pct = (job.tien_do !== null && job.tien_do !== undefined && running) ? job.tien_do : (job.trang_thai === "done" ? 1 : Math.min(0.98, cur / Math.max(1, job.tong_so_buoc)));
  if (job.trang_thai === "done" && !T.keepOpen) {
    panel.classList.add("compact");
    panel.innerHTML = `<div class="pp-done"><span class="pp-done-title">✓ ${escapeHtml(T.done)}</span>
      <span class="pp-elapsed mono">${fmtElapsed(job.da_chay_giay)}</span>
      <details><summary>Xem ${job.ten_cac_buoc.length} bước</summary><ol class="pp-steps">${steps}</ol></details></div>`;
    return;
  }
  panel.classList.remove("compact");
  panel.innerHTML = `
    <div class="pp-head">
      <div class="pp-title ${job.trang_thai}">${escapeHtml(running && job.huy_yeu_cau ? "Đang hủy…" : (T[job.trang_thai] || ""))}</div>
      <div class="pp-right">
        <span class="pp-elapsed mono">${fmtElapsed(job.da_chay_giay)}</span>
        ${running ? `<button type="button" class="btn ghost small pp-cancel" ${job.huy_yeu_cau ? "disabled" : ""}>Hủy</button>` : ""}
      </div>
    </div>
    <div class="pp-bar"><div style="width:${Math.round(pct * 100)}%"></div></div>
    <ol class="pp-steps">${steps}</ol>
    ${job.trang_thai === "error" ? `<div class="notice notice-err" style="margin-top:10px;"><span class="notice-ico">⚠</span><span class="notice-msg"></span></div>` : ""}`;
  if (job.trang_thai === "error") datLoi(panel.querySelector(".notice-err .notice-msg"), job.loi || "Lỗi không xác định");
  const cb = panel.querySelector(".pp-cancel");
  if (cb) cb.onclick = async () => {
    cb.disabled = true; cb.textContent = "Đang hủy…";
    try {
      const r = await apiPost("/api/job_cancel", { job_id: job.job_id });
      if (r.job && r.job.trang_thai !== "running") renderJobPanel(panel, r.job, titles);
    } catch (e) { cb.disabled = false; cb.textContent = "Hủy"; showNotice(cb, e.message, "err"); }
  };
}

function _baoMatMang(panel, bat, lau) {
  const man = document.getElementById("man-cho");
  [panel, man && man.querySelector(".man-cho-hop")].forEach(cha => {
    if (!cha) return;
    let d = cha.querySelector(":scope > .mat-mang");
    if (!bat) { if (d) d.remove(); return; }
    if (!d) {
      d = document.createElement("div");
      d.className = "mat-mang"; d.setAttribute("role", "status");
      cha.appendChild(d);
    }
    d.textContent = lau ? "Mất kết nối, đang thử lại… Nếu app đã tắt, hãy mở lại app." : "Mất kết nối, đang thử lại…";
  });
}
function _choThuLai(ms) {
  return new Promise(xong => {
    const het = () => { clearTimeout(t); window.removeEventListener("online", het); document.removeEventListener("visibilitychange", het); xong(); };
    const t = setTimeout(het, ms);
    window.addEventListener("online", het);
    document.addEventListener("visibilitychange", het);
  });
}

async function followJob(jobId, panel, opts = {}) {
  let failCount = 0, matTu = 0;
  let job = null;
  let tick = null;
  let clientStart = Date.now();
  const elapsedTick = () => {
    const el = panel.querySelector(".pp-elapsed");
    if (el && job && job.trang_thai === "running") el.textContent = fmtElapsed((Date.now() - clientStart) / 1000);
  };
  tick = setInterval(elapsedTick, 250);
  try {
    while (true) {
      let s;
      try {
        s = await apiGet("/api/job_status?job_id=" + encodeURIComponent(jobId));
        failCount = 0;
        if (matTu) { matTu = 0; _baoMatMang(panel, false); }
      } catch (e) {
        if (e.matMang) {
          matTu = matTu || Date.now();
          _baoMatMang(panel, true, Date.now() - matTu > 30000);
          await _choThuLai(2000);
          continue;
        }
        if (++failCount >= 4) throw e;
        await sleep(1500);
        continue;
      }
      job = s.job;
      if (!job) throw new Error("Không tìm thấy tác vụ (máy chủ có thể đã khởi động lại). Hãy chạy lại.");
      clientStart = Date.now() - job.da_chay_giay * 1000;
      renderJobPanel(panel, job, opts.titles);
      if (opts.onTick) opts.onTick(job);
      if (job.trang_thai === "running") { await sleep(opts.interval || 700); continue; }
      return job;
    }
  } catch (e) {
    panel.style.display = "none";
    throw e;
  } finally {
    clearInterval(tick);
  }
}

const _MANG_GIA = (() => {
  const tam = [[90, 60], [210, 40], [320, 85], [150, 130], [270, 150], [400, 45], [60, 140], [390, 140]];
  const cham = tam.map(([x, y], i) => Array.from({ length: 9 }, (_, k) =>
    `<circle cx="${x + 20 * Math.cos(k * 0.7 + i)}" cy="${y + 20 * Math.sin(k * 0.7 + i)}" r="4" opacity="${0.5 + (k % 3) * 0.2}"/>`).join("")).join("");
  const day = tam.map(([x, y], i) => { const [a, b] = tam[(i * 3 + 1) % tam.length]; return `<line x1="${x}" y1="${y}" x2="${a}" y2="${b}"/>`; }).join("");
  return `<svg viewBox="0 0 460 190" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><g stroke="currentColor" opacity=".35">${day}</g><g fill="currentColor">${cham}</g></svg>`;
})();
function moManCho(vung) {
  dongManCho();
  const coSan = vung.style.display !== "none" && vung.offsetHeight > 0;
  const ov = document.createElement("div");
  ov.id = "man-cho";
  ov.className = "man-cho " + (coSan ? "phu" : "rong");
  ov.innerHTML = `${coSan ? "" : `<div class="man-cho-nen">${_MANG_GIA}</div>`}
    <div class="man-cho-hop" role="status"><span class="man-cho-xoay" aria-hidden="true"></span>
      <b class="man-cho-ten">Đang phân tích…</b><span class="small-text dim man-cho-buoc"></span>
      <span class="small-text dim">Kết quả sẽ hiện khi chạy xong.</span></div>`;
  if (coSan) {
    [...vung.children].forEach(c => { c.inert = true; });
    vung.classList.add("dang-cho");
    vung.appendChild(ov);
  } else vung.insertAdjacentElement("beforebegin", ov);
}
function capNhatManCho(job) {
  const ov = document.getElementById("man-cho");
  if (!ov || !job) return;
  const b = ov.querySelector(".man-cho-buoc"), chu = job.ten_cac_buoc[job.buoc_hien_tai] || "";
  if (b.dataset.goc !== chu) { b.dataset.goc = chu; b.textContent = chu; }
}
function dongManCho() {
  const ov = document.getElementById("man-cho");
  if (!ov) return;
  const v = ov.parentElement;
  ov.remove();
  if (v.classList.contains("dang-cho")) { v.classList.remove("dang-cho"); [...v.children].forEach(c => { c.inert = false; }); }
}
async function choPhanTichDangChay(vung, an = []) {
  const job = await latestJob("pipeline");
  if (!job || job.trang_thai !== "running") return;
  an.forEach(e => { e.style.display = "none"; });
  moManCho(vung);
  capNhatManCho(job);
  try { await followJob(job.job_id, document.createElement("div"), { onTick: capNhatManCho }); }
  finally { dongManCho(); an.forEach(e => { e.style.display = ""; }); }
}

async function latestJob(kind) {
  try {
    const s = await apiGet("/api/job_status?kind=" + encodeURIComponent(kind));
    return s.job;
  } catch (e) { return null; }
}

let _pillLan = 0;
async function refreshStatusPills() {
  const lan = ++_pillLan;
  const socialPill = document.getElementById("pill-social");
  if (!socialPill) return;
  try {
    const data = await apiGet("/api/current_summary");
    if (lan !== _pillLan) return;
    _maBo = data.ma_bo ?? null;
    document.getElementById("tab-doi")?.remove();
    document.documentElement.dataset.co = data.social ? "1" : "0";
    try { localStorage.setItem("ui_co_du_lieu", data.social ? "1" : "0"); } catch (e) {}
    document.documentElement.dataset.nhan = data.social && data.social.co_nhan === false ? "0" : "1";
    if (data.social) {
      const tl = data.social.ty_le_fake;
      socialPill.innerHTML = `Dữ liệu: <b>${Number(data.social.so_dong).toLocaleString(UI_LOCALE)} dòng · ${data.social.hoi_nhan ? "chờ xác nhận nhãn" : tl === null || tl === undefined ? "không có nhãn thật/giả" : String(tl).replace(".", UI_DEC) + "% tin giả"}</b>`;
      socialPill.classList.add("ready");
    } else {
      socialPill.innerHTML = `Dữ liệu: <b>trống</b>`;
      socialPill.classList.remove("ready");
    }
  } catch (e) { }
}

document.addEventListener("DOMContentLoaded", refreshStatusPills);

let _maBo;
async function kiemTabKhac() {
  if (_maBo === undefined || _activeAbortController) return false;
  const lan = _pillLan;
  let d;
  try { d = await apiGet("/api/current_summary"); } catch (e) { return false; }
  if (lan !== _pillLan || _activeAbortController || (d.ma_bo ?? null) === _maBo) return false;
  if (!document.getElementById("tab-doi")) {
    const b = document.createElement("div");
    b.id = "tab-doi"; b.className = "notice notice-warn tab-doi"; b.setAttribute("role", "alert");
    b.innerHTML = `<span class="notice-msg">Dữ liệu đã đổi ở tab khác. Số liệu trên trang này là của bộ cũ.</span><button type="button" class="btn small" onclick="location.reload()">Tải lại</button>`;
    document.querySelector("main").prepend(b);
  }
  return true;
}
window.addEventListener("focus", kiemTabKhac);
document.addEventListener("visibilitychange", () => { if (!document.hidden) kiemTabKhac(); });

async function chayDuLieuMau(btn) {
  const panel = btn.closest(".sample-box").querySelector(".sample-progress");
  btn.disabled = true;
  try {
    await apiPost("/api/load_sample", { kich_ban: "minh_hoa" });
    refreshStatusPills();
    const r = await apiPost("/api/build_pipeline_start", {});
    const job = await followJob(r.job_id, panel, { titles: { running: "Đang phân tích dữ liệu mẫu…", done: "Phân tích xong", error: "Phân tích gặp lỗi", cancelled: "Đã hủy" } });
    if (job.trang_thai === "done") { location.href = "/graph"; return; }
    if (job.trang_thai === "error") showNotice(btn, job.loi || "Phân tích gặp lỗi.", "err");
    refreshStatusPills();
  } catch (e) { showNotice(btn, e.message, "err"); }
  btn.disabled = false;
}

function fmtGiay(s) {
  const [giay, phut, gio] = UI_LANG === "en" ? ["sec", "min", "h"] : ["giây", "phút", "giờ"];
  if (s < 60) return `${Math.max(1, Math.round(s))} ${giay}`;
  return s < 3600 ? `${Math.round(s / 60)} ${phut}` : `${(s / 3600).toFixed(1).replace(".", UI_DEC)} ${gio}`;
}
function fmtKhoang(u) {
  const a = fmtGiay(u.tu), b = fmtGiay(u.den);
  return a === b ? a : `${a} ${UI_LANG === "en" ? "to" : "đến"} ${b}`;
}
async function hoiCachChay(btn, chon) {
  const macDinh = chon || { kieu: "goc", chia_nho: false };
  document.querySelectorAll(".plan-box").forEach(x => x.remove());
  let k;
  try { k = await apiGet("/api/pipeline_plan"); } catch (e) { return macDinh; }
  const tuChon = macDinh.kieu !== "goc" || macDinh.chia_nho;
  if (!k.chac_chan_khong_buong && (!k.lau || tuChon)) return macDinh;
  const box = document.createElement("div");
  box.className = "plan-box";
  box.setAttribute("role", "region");
  box.setAttribute("aria-label", "Chọn cách chạy");
  const nut = [];
  if (k.chac_chan_khong_buong) {
    box.innerHTML = `<div class="plan-title">Bộ dữ liệu này chắc chắn không có buồng âm vang.</div>
      <div class="plan-text">Buồng cần ít nhất 3 người tương tác thành vòng khép kín, mà bộ này không có vòng nào. Chỉ nên chạy nếu bạn muốn xem sơ đồ mạng.</div>`;
    nut.push(["Không chạy", null, ""], [`Vẫn chạy (khoảng ${fmtKhoang(k.uoc_tinh.goc)})`, macDinh, "ghost"]);
  } else {
    const theoCd = k.de_xuat === "chu_de", ut = k.uoc_tinh[k.de_xuat];
    const cd = theoCd && k.chu_de ? `<div class="chip-row">${k.chu_de.map(c => `<span class="tag"><span>${escapeHtml(c.ten)}</span> · ${fmtNum(c.so_dong)}</span>`).join("")}</div>` : "";
    const dt = k.dac_trung || {};
    box.innerHTML = `<div class="plan-title">Bộ dữ liệu lớn, chạy thường mất khoảng ${fmtKhoang(k.uoc_tinh.goc)}.</div>
      <div class="small-text dim">Ước tính cho bộ đang dùng: ${fmtNum(dt.so_dong)} dòng · ${fmtNum(dt.so_nguoi)} người dùng.</div>${k.nhanh_hon ? "" : `<div class="plan-text">Với bộ này, chạy theo chủ đề không nhanh hơn, nhưng tìm được thêm buồng nhỏ nằm lẫn trong cộng đồng lớn.</div>`}
      <div class="plan-text">${theoCd
        ? "Nên chạy theo chủ đề: EchoScope quét lần lượt từng chủ đề và cả mạng, rồi gộp thành một sơ đồ buồng duy nhất."
        : "Nên chạy nhanh: EchoScope chia cộng đồng bằng thư viện nhanh hơn và tìm thêm buồng nhỏ nằm lẫn trong cộng đồng lớn."}</div>${cd}
      ${theoCd && k.chu_de_do_ai ? `<div class="small-text dim">Chủ đề sẽ được gán tự động ở bước đầu khi chạy.</div>` : ""}
      <div class="small-text dim">Cách này so β₁ theo đầu người nên kết quả có thể khác cách chạy thường. Số liệu trong báo cáo nên dùng cùng một cách chạy.</div>
      ${k.co_igraph ? "" : `<div class="small-text plan-warn">Máy chưa cài igraph nên chưa nhanh được. Chạy lệnh <code>pip install igraph</code> rồi mở lại app.</div>`}`;
    nut.push([`${theoCd ? "Chạy theo chủ đề rồi gộp" : "Chạy nhanh"} (khoảng ${fmtKhoang(ut)})`, { kieu: k.de_xuat, chia_nho: true }, ""],
             ["Chạy thường", macDinh, "secondary"], ["Để sau", null, "ghost"]);
  }
  const hang = document.createElement("div");
  hang.className = "btn-row";
  box.appendChild(hang);
  const neo = _noticeAnchor(btn);
  neo.insertAdjacentElement("afterend", box);
  return new Promise(xong => {
    nut.forEach(([chu, giaTri, lop]) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "btn " + lop; b.textContent = chu;
      b.onclick = () => { box.remove(); xong(giaTri); };
      hang.appendChild(b);
    });
    hang.firstChild.focus();
  });
}
async function batDauPhanTich(btn, payload = {}, chon = null) {
  if (await kiemTabKhac()) { document.getElementById("tab-doi").scrollIntoView({ block: "center" }); return null; }
  const chia = await hoiCachChay(btn, chon);
  return chia === null ? null : apiPost("/api/build_pipeline_start", { ...payload, chia });
}

function toggleNav(force) {
  const sb = document.getElementById("sidebar"), btn = document.getElementById("nav-btn");
  if (!sb || !btn) return;
  const open = force === undefined ? !sb.classList.contains("open") : force;
  if (open === sb.classList.contains("open")) return;
  sb.classList.toggle("open", open);
  document.getElementById("nav-back").classList.toggle("open", open);
  btn.setAttribute("aria-expanded", String(open));
  if (open) sb.querySelector(".nav-item")?.focus(); else btn.focus();
}

document.addEventListener("keydown", e => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const el = e.target;
  if (!el.matches || !el.matches('[data-key][tabindex="0"]')) return;
  e.preventDefault();
  el.click();
});
function noiNhan(root = document) {
  let k = document.querySelectorAll("[data-nhan]").length;
  root.querySelectorAll(".field label.field-label:not([for])").forEach(l => {
    const c = l.closest(".field").querySelector("input:not([type=hidden]), select, textarea");
    if (!c || l.contains(c)) return;
    if (!c.id) { c.id = "o-nhap-" + (++k); c.dataset.nhan = "1"; }
    l.htmlFor = c.id;
  });
}
function dongBoTab() {
  document.querySelectorAll('[role="tab"]').forEach(b =>
    b.setAttribute("aria-selected", String(b.classList.contains("on") || b.classList.contains("active"))));
}
document.addEventListener("DOMContentLoaded", () => { noiNhan(); setTimeout(dongBoTab, 0); });
document.addEventListener("click", e => { if (e.target.closest && e.target.closest('[role="tab"]')) setTimeout(dongBoTab, 0); });

let _hopThoai = null;
function moHopThoai(el, dong) {
  _hopThoai = { el, dong, truoc: document.activeElement };
  const f = el.querySelector("input, button");
  if (f) f.focus();
}
function dongHopThoai() {
  const h = _hopThoai;
  _hopThoai = null;
  if (h && h.truoc && document.body.contains(h.truoc)) h.truoc.focus();
}
document.addEventListener("keydown", e => {
  if (!_hopThoai) return;
  if (e.key === "Escape") { e.preventDefault(); _hopThoai.dong(); return; }
  if (e.key !== "Tab") return;
  const ds = [..._hopThoai.el.querySelectorAll('button, input, select, textarea, a[href], [tabindex="0"]')]
    .filter(x => !x.disabled && x.offsetParent);
  if (!ds.length) return;
  const dau = ds[0], cuoi = ds[ds.length - 1], trong = _hopThoai.el.contains(document.activeElement);
  if (e.shiftKey && (document.activeElement === dau || !trong)) { e.preventDefault(); cuoi.focus(); }
  else if (!e.shiftKey && (document.activeElement === cuoi || !trong)) { e.preventDefault(); dau.focus(); }
});


function _markSettings(){
  const h = document.documentElement;
  document.querySelectorAll("#seg-lang button").forEach(b => b.classList.toggle("on", b.dataset.v === h.dataset.lang));
  const cur = currentTheme();
  document.querySelectorAll("#theme-list button").forEach(b => b.classList.toggle("on", b.dataset.v === cur));
  const sw = document.getElementById("theme-cur-sw"), nm = document.getElementById("theme-cur-name");
  if (sw) sw.className = "theme-sw sw-" + cur;
  if (nm) nm.textContent = THEME_NAME[cur] || cur;
}
function toggleSettings(force){
  const pop = document.getElementById("settings-pop"), btn = document.getElementById("settings-btn");
  if (!pop) return;
  const open = force === undefined ? !pop.classList.contains("open") : force;
  pop.classList.toggle("open", open);
  btn.setAttribute("aria-expanded", String(open));
  if (open){
    const r = btn.getBoundingClientRect();
    pop.style.left = Math.max(8, r.left) + "px";
    pop.style.bottom = Math.max(8, window.innerHeight - r.top + 8) + "px";
    _markSettings();
  }
}
const THEME_NAME = { dark: "Tối", light: "Sáng", pink: "Hồng" };
function currentTheme(){
  const h = document.documentElement;
  return h.dataset.tone === "pink" ? "pink" : (h.dataset.theme === "light" ? "light" : "dark");
}
function toggleThemeList(force){
  const list = document.getElementById("theme-list"), btn = document.getElementById("theme-btn");
  if (!list) return;
  const open = force === undefined ? !list.classList.contains("open") : force;
  list.classList.toggle("open", open);
  btn.setAttribute("aria-expanded", String(open));
}
function setTheme(t){
  t = THEME_NAME[t] ? t : "dark";
  const h = document.documentElement;
  h.dataset.theme = t === "dark" ? "dark" : "light";
  if (t === "pink") h.dataset.tone = "pink"; else delete h.dataset.tone;
  try { localStorage.setItem("ui_theme", t); } catch (e) {}
  _markSettings();
  toggleThemeList(false);
  document.dispatchEvent(new CustomEvent("themechange", { detail: { theme: t } }));
}
function setLang(l){
  l = l === "en" ? "en" : "vi";
  if (l === document.documentElement.dataset.lang){ _markSettings(); return; }
  try { localStorage.setItem("ui_lang", l); } catch (e) {}
  location.reload();
}
document.addEventListener("mousedown", e => {
  const pop = document.getElementById("settings-pop");
  if (pop && pop.classList.contains("open") && !e.target.closest("#settings-pop, #settings-btn")) toggleSettings(false);
});
document.addEventListener("keydown", e => { if (e.key === "Escape") { toggleSettings(false); toggleNav(false); } });

document.addEventListener("click", e => {
  const head = e.target.closest(".sec-head");
  if (!head || !head.parentElement.classList.contains("sec")) return;
  const interactive = e.target.closest("input, select, textarea, a, button, label, .sec-right");
  if (head.parentElement.tagName === "DETAILS") return;
  if (interactive) return;
  head.parentElement.classList.toggle("collapsed");
});

const DragTick = { on: false, key: "", state: false, start: null, done: new Set() };
function _tickKey(cb){
  if (!cb || cb.type !== "checkbox" || cb.disabled || /all/i.test(cb.id || "")) return "";
  const cls = (cb.className || "").trim();
  if (cls) return "c:" + cls;
  const m = (cb.getAttribute("onchange") || "").match(/^\s*([\w$]+)/);
  return m ? "f:" + m[1] : "";
}
function _tickAt(el){
  if (!el || !el.closest) return null;
  if (el.matches && el.matches("input[type=checkbox]")) return el;
  const row = el.closest("label, tr, .file-row, .src-option");
  if (!row) return null;
  const cbs = [...row.querySelectorAll("input[type=checkbox]")].filter(c => _tickKey(c) === DragTick.key);
  return cbs.length === 1 ? cbs[0] : null;
}
document.addEventListener("mousedown", e => {
  if (e.button !== 0) return;
  const lab = e.target.closest && e.target.closest("label");
  const cb = e.target.matches && e.target.matches("input[type=checkbox]") ? e.target
    : (lab ? (lab.control || lab.querySelector("input[type=checkbox]")) : null);
  const key = _tickKey(cb);
  if (!key) return;
  e.preventDefault();
  Object.assign(DragTick, { on: true, key, state: !cb.checked, start: lab || cb, done: new Set([cb]) });
  document.body.classList.add("drag-ticking");
  cb.click();
});
document.addEventListener("mouseover", e => {
  if (!DragTick.on) return;
  const cb = _tickAt(e.target);
  if (!cb || DragTick.done.has(cb) || _tickKey(cb) !== DragTick.key) return;
  DragTick.done.add(cb);
  if (cb.checked !== DragTick.state) cb.click();
});
document.addEventListener("click", e => {
  if (e.isTrusted && DragTick.start){ e.preventDefault(); e.stopPropagation(); DragTick.start = null; }
}, true);
document.addEventListener("mouseup", () => {
  if (!DragTick.on) return;
  DragTick.on = false;
  document.body.classList.remove("drag-ticking");
  setTimeout(() => { DragTick.start = null; }, 0);
  document.dispatchEvent(new Event("dragtickend"));
});
