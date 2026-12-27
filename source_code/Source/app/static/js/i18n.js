(function () {
  const root = document.documentElement;
  window.UI_LANG = root.dataset.lang || "vi";
  window.t = s => s;
  window.UI_LOCALE = window.UI_LANG === "en" ? "en-US" : "vi-VN";
  window.UI_DEC = window.UI_LANG === "en" ? "." : ",";
  window.soTP = v => typeof v === "number" ? String(v).replace(".", window.UI_DEC) : (v ?? "");
  if (window.UI_LANG !== "en" || !window.I18N_EN) return;

  const VI = /[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]/i;
  const exact = new Map(Object.entries(window.I18N_EN.exact || {}));
  const pats = (window.I18N_EN.pat || []).map(([src, en, anchor]) => ({ re: new RegExp("^" + src + "$", "s"), en, anchor }));
  const cache = new Map();
  let frag = null;

  function buildFrag() {
    const keys = [...exact.keys()].filter(k => k.length >= 6 && VI.test(k) && k.includes(" ")).sort((a, b) => b.length - a.length);
    const esc = k => k.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
    frag = keys.length ? new RegExp("(?<![\\p{L}\\p{N}])(?:" + keys.map(esc).join("|") + ")(?![\\p{L}\\p{N}])", "gu") : /$^/;
  }

  function enNum(v) {
    return String(v).replace(/(?<![\d.,])(\d{1,3}(?:\.\d{3})+|\d+)(,\d+)?(?![\d.,]*\d)/g, (all, int, dec) => {
      if (!dec && !/^[1-9]\d{0,2}(\.\d{3})+$/.test(int)) return all;
      if (dec && dec.length === 4 && !int.includes(".") && int !== "0" && int !== "-0") return all;
      return int.replace(/\./g, ",") + (dec ? "." + dec.slice(1) : "");
    });
  }

  function viaPattern(core, depth) {
    for (const p of pats) {
      if (p.anchor && !core.includes(p.anchor)) continue;
      const m = core.match(p.re);
      if (!m) continue;
      const out = p.en.replace(/\{(\d+)\}/g, (_, i) => enNum(tr(m[+i + 1] || "", depth + 1))).replace(/ {2,}/g, " ").trim();
      if (!VI.test(out.replace(/“[^”]*”/g, ""))) return out;
    }
    return undefined;
  }

  function whole(core, depth) {
    let out = exact.get(core);
    if (out !== undefined) return out;
    const tail = core.match(/^(.*?)([.:!?…]+)$/s);
    if (tail && exact.has(tail[1])) return exact.get(tail[1]) + tail[2];
    out = viaPattern(core, depth);
    if (out !== undefined) return out;
    if (tail) { const o2 = viaPattern(tail[1], depth); if (o2 !== undefined) return o2 + tail[2]; }
    return undefined;
  }

  function translateCore(core, depth) {
    let out = whole(core, depth);
    if (out !== undefined) return out;
    const splitBy = (text, sep) => {
      const segs = text.split(sep);
      return segs.map((x, i) => i % 2 ? x : (VI.test(x) ? tr(x, depth + 1) : x)).join("");
    };
    const SENT = /(?<=[.!?…])( )(?=[\p{Lu}\d(])/u;
    if (SENT.test(core) && depth < 3) {
      const r = splitBy(core, /(?<=[.!?…])( )(?=[\p{Lu}\d(])/u);
      if (r !== core) return r;
    }
    if (/ · | — |; | \| /.test(core) && depth < 3) {
      const r = splitBy(core, /( · | — |; | \| )/);
      if (r !== core) return r;
    }
    if (/, /.test(core) && depth < 3) {
      const r = splitBy(core, /(, )/);
      if (r !== core) return r;
    }
    if (!frag) buildFrag();
    let r = core.replace(frag, k => exact.get(k));
    if (VI.test(r)) return undefined;
    return r !== core ? r : undefined;
  }

  const asciiKeys = new Map(Object.entries(window.I18N_EN.ascii || {}));
  function tr(s, depth = 0) {
    if (!s || depth > 4) return s;
    if (!VI.test(s)) {
      const k = asciiKeys.size && s.trim();
      return (k && asciiKeys.has(k)) ? s.replace(k, asciiKeys.get(k)) : s;
    }
    const hit = cache.get(s);
    if (hit !== undefined) return hit;
    const m = s.match(/^([\s·•|,;:—–)\-]*)([\s\S]*?)([\s·•|,;—–(\-]*)$/);
    const core = m[2].replace(/\s+/g, " ");
    const out = translateCore(core, depth);
    const res = out === undefined ? s : m[1] + out + m[3];
    if (cache.size > 20000) cache.clear();
    cache.set(s, res);
    return res;
  }
  window.t = s => tr(String(s));

  const SKIP_TAGS = new Set(["SCRIPT", "STYLE", "TEXTAREA", "NOSCRIPT"]);
  const ATTRS = ["placeholder", "title", "aria-label", "alt"];
  const inSkipArea = el => !!(el && el.closest && el.closest(".no-i18n, [contenteditable='true']"));
  const skipEl = el => !el || SKIP_TAGS.has(el.tagName) || inSkipArea(el);

  function doText(n) {
    const p = n.parentElement;
    if (skipEl(p)) return;
    const v = n.nodeValue, r = tr(v);
    if (r !== v) n.nodeValue = r;
  }
  function doAttrs(el) {
    if (!el || el.tagName === "SCRIPT" || el.tagName === "STYLE" || inSkipArea(el)) return;
    for (const a of ATTRS) {
      const v = el.getAttribute && el.getAttribute(a);
      if (v && VI.test(v)) { const r = tr(v); if (r !== v) el.setAttribute(a, r); }
    }
    if (el.tagName === "INPUT" && (el.type === "button" || el.type === "submit") && VI.test(el.value)) el.value = tr(el.value);
  }
  function walk(node) {
    if (node.nodeType === 3) { doText(node); return; }
    if (node.nodeType !== 1 || skipEl(node)) return;
    doAttrs(node);
    const w = document.createTreeWalker(node, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
      acceptNode: x => (x.nodeType === 1 && inSkipArea(x)) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT,
    });
    let x;
    while ((x = w.nextNode())) { if (x.nodeType === 3) doText(x); else doAttrs(x); }
  }

  new MutationObserver(recs => {
    for (const r of recs) {
      if (r.type === "childList") r.addedNodes.forEach(walk);
      else if (r.type === "characterData") doText(r.target);
      else if (r.type === "attributes") doAttrs(r.target);
    }
  }).observe(root, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATTRS });
  document.addEventListener("DOMContentLoaded", () => { walk(document.body); document.title = tr(document.title); });

  for (const f of ["alert", "confirm", "prompt"]) {
    const orig = window[f].bind(window);
    window[f] = (msg, ...rest) => orig(tr(String(msg ?? "")), ...rest);
  }
  const patchCtx = obj => {
    if (!obj || obj.__i18n) return obj;
    for (const f of ["fillText", "strokeText", "measureText"]) {
      const orig = obj[f];
      if (typeof orig !== "function") continue;
      obj[f] = function (text, ...rest) { return orig.call(this, typeof text === "string" ? tr(text) : text, ...rest); };
    }
    try { obj.__i18n = true; } catch (e) {}
    return obj;
  };
  if (window.CanvasRenderingContext2D) patchCtx(CanvasRenderingContext2D.prototype);
  if (window.HTMLCanvasElement) {
    const orig = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
      const c = orig.call(this, type, ...rest);
      return type === "2d" && c && !Object.getPrototypeOf(c).__i18n ? patchCtx(c) : c;
    };
  }
})();
