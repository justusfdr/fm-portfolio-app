/*!
 * LTPTour - onboarding tour engine (vanilla JS, no dependencies). Pairs with tour.css.
 *
 *   LTPTour.start(steps, options) -> handle | null
 *   LTPTour.stop([root])
 *   LTPTour.state([root])  -> {active, index, phase, position, total}
 *   LTPTour.reset([storageKey], [root])   clears the "seen" flag
 *
 * step:    {target, title, body, placement?, padding?, onBeforeShow?, nextLabel?, icon?}
 *          target: CSS selector, element, or function(root) -> element. Leave it out
 *          (null) for a centred step without spotlight. A step whose target cannot be
 *          found is skipped silently.
 *          placement: 'auto' | 'top' | 'bottom' | 'left' | 'right' | 'center'
 *          onBeforeShow({step, index, root}) may return a promise (waited for up to 2 s).
 * options: {storageKey, force, labels:{next,back,done,skip}, onStart, onEnd(reason, index),
 *           root, offsetTop (px or function(root) -> px, e.g. a sticky header),
 *           padding, mobileBreakpoint (640), css (string), vars ({'--tour-accent': ...})}
 *
 * root: the document to render into. The engine may run in another window (e.g. a
 * same-origin Streamlit component iframe rendering into window.parent.document); all
 * timing, scrolling, layout and media queries then use root.defaultView, and the CSS
 * is copied into root.head once (from options.css, LTPTour.css, or the
 * <style id="ltp-tour-css"> in the engine's own document).
 *
 * Step sequence: card fades out (120 ms) -> page scrolls so target (+card) fit -> wait
 * for the scroll position to settle -> spotlight glides (400 ms, ease-in-out) -> card is
 * measured, placed and fades in with a short slide (180 ms). While a step is open the
 * spotlight and card follow the target on scroll, resize and layout changes, without
 * transitions.
 */
(function (global) {
  "use strict";

  var VERSION = "1.0.0";
  var CTRL = "__ltpTourCtrl";
  var STYLE_ID = "ltp-tour-css";
  var DUR = { out: 120, glide: 400, overlay: 220 };
  var MARGIN = 12;       // keep the card this far inside the viewport
  var GAP = 16;          // space between spotlight and card
  var ARROW_INSET = 20;  // keep the arrow this far from the card corners
  var lastCtrl = null;
  var uid = 0;

  function clamp(v, lo, hi) { return hi < lo ? lo : Math.max(lo, Math.min(hi, v)); }
  function lerp(a, b, t) { return a + (b - a) * t; }
  function easeInOut(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function isEl(x) { return !!x && x.nodeType === 1; }
  function assign(a, b) { if (b) for (var k in b) if (Object.prototype.hasOwnProperty.call(b, k)) a[k] = b[k]; return a; }
  function warn() { try { console.warn.apply(console, ["[LTPTour]"].concat([].slice.call(arguments))); } catch (e) {} }

  /* ------------------------------------------------------------------ css */
  function ownCss() {
    try {
      var n = global.document && global.document.getElementById(STYLE_ID);
      if (!n) return "";
      if (n.tagName === "STYLE") return n.textContent;
      if (n.sheet) return [].map.call(n.sheet.cssRules, function (r) { return r.cssText; }).join("\n");
    } catch (e) {}
    return "";
  }
  function injectCss(root, opts) {
    if (root.getElementById(STYLE_ID)) return;
    var css = opts.css || api.css || ownCss();
    if (!css) { warn("no CSS found: pass options.css, set LTPTour.css or add <style id=\"" + STYLE_ID + "\">"); return; }
    var st = root.createElement("style");
    st.id = STYLE_ID;
    st.textContent = css;
    (root.head || root.documentElement).appendChild(st);
  }

  /* -------------------------------------------------------------- storage */
  function viewOf(root) { return (root && root.defaultView) || global; }
  function readSeen(win, key) { if (!key) return false; try { return win.localStorage.getItem(key) === "1"; } catch (e) { return false; } }
  function writeSeen(win, key) { if (!key) return; try { win.localStorage.setItem(key, "1"); } catch (e) {} }
  function clearSeen(win, key) { if (!key) return; try { win.localStorage.removeItem(key); } catch (e) {} }

  /* ============================================================ controller */
  function Controller(steps, opts) {
    var self = this;
    var root = opts.root || global.document;
    var win = viewOf(root);
    var labels = assign({ next: "Next", back: "Back", done: "Done", skip: "Skip tour" }, opts.labels);
    var bp = opts.mobileBreakpoint || 640;
    var id = "ltp-tour-" + (++uid) + "-" + Math.random().toString(36).slice(2, 7);

    var listeners = [];              // [target, type, fn, capture] - kept on the controller for forced cleanup
    var timeouts = new Set(), rafs = new Set(), intervals = [];
    var el = {};
    var token = 0;                   // bumps on every navigation; stale async work checks it and stops
    var phase = "idle";              // idle | out | prep | scroll | glide | open | end
    var idx = -1, want = -1;
    var avail = [];
    var cur = { x: 0, y: 0, w: 0, h: 0, r: 0 };   // what the spotlight shows right now (viewport px)
    var spotEl = null, spotStep = null, spotFixed = false, radiusCache = { node: null, r: 12 };
    var side = null, cardSize = { w: 360, h: 200 }, cardShown = false, hidePromise = null;
    var ro = null, prevFocus = null, unlockScroll = null, ending = false, followQueued = false, needRemeasure = false;
    var mqReduce = null;
    try { mqReduce = win.matchMedia("(prefers-reduced-motion: reduce)"); } catch (e) {}

    self.torn = false;
    self.beat = Date.now();
    self.ownerWin = global;
    self.listeners = listeners;
    self.intervals = intervals;

    /* ---------------------------------------------------------- timing */
    function now() { try { return win.performance.now(); } catch (e) { return Date.now(); } }
    function later(ms) {
      return new Promise(function (res) {
        var t = win.setTimeout(function () { timeouts.delete(t); res(); }, ms);
        timeouts.add(t);
      });
    }
    // next animation frame; falls back to a timer when rAF is throttled (hidden tab/pane)
    function nextFrame() {
      return new Promise(function (res) {
        var done = false, r, t;
        r = win.requestAnimationFrame(function () { rafs.delete(r); if (done) return; done = true; win.clearTimeout(t); timeouts.delete(t); res(); });
        rafs.add(r);
        t = win.setTimeout(function () { timeouts.delete(t); if (done) return; done = true; win.cancelAnimationFrame(r); rafs.delete(r); res(); }, 100);
        timeouts.add(t);
      });
    }
    function reduced() { return !!(mqReduce && mqReduce.matches); }
    // runs onFrame(easedProgress) once per frame for dur ms; resolves false when superseded
    async function animate(dur, onFrame, my) {
      if (dur <= 0) { onFrame(1); return true; }
      var t0 = now();
      for (;;) {
        await nextFrame();
        if (my !== token || self.torn) return false;
        var p = clamp((now() - t0) / dur, 0, 1);
        if (onFrame(easeInOut(p)) === false) return true;
        if (p >= 1) return true;
      }
    }

    /* ---------------------------------------------------------- events */
    function on(t, type, fn, o) {
      var capture = !!(o && (o === true || o.capture));
      t.addEventListener(type, fn, o || false);
      listeners.push([t, type, fn, capture]);
    }
    function off(t, type, fn) {
      for (var i = listeners.length - 1; i >= 0; i--) {
        var l = listeners[i];
        if (l[0] === t && l[1] === type && l[2] === fn) { t.removeEventListener(type, fn, l[3]); listeners.splice(i, 1); }
      }
    }

    /* ---------------------------------------------------------- geometry */
    function vW() { var d = root.documentElement; return Math.min(win.innerWidth, (d && d.clientWidth) || win.innerWidth); }
    function vH() { return win.innerHeight; }
    function isSheet() { return vW() < bp; }
    function insetTop() {
      var o = opts.offsetTop, v = 0;
      try { v = typeof o === "function" ? +o(root) : +o; } catch (e) {}
      return v > 0 ? v : 0;
    }
    function padOf(step) {
      var p = step && step.padding != null ? step.padding : (opts.padding != null ? opts.padding : 8);
      return +p || 0;
    }
    function radiusOf(node, pad) {
      if (radiusCache.node !== node) {
        var br = 0;
        try { br = parseFloat(win.getComputedStyle(node).borderTopLeftRadius) || 0; } catch (e) {}
        radiusCache = { node: node, r: clamp(br + pad * 0.75, 6, 24) };
      }
      return radiusCache.r;
    }
    function rectOf(node, step) {
      var r = node.getBoundingClientRect(), p = padOf(step);
      var w = r.width + 2 * p, h = r.height + 2 * p;
      return { x: r.left - p, y: r.top - p, w: w, h: h, r: Math.min(radiusOf(node, p), w / 2, h / 2) };
    }
    function blankRect() { return { x: vW() / 2, y: vH() / 2, w: 0, h: 0, r: 0 }; }
    // content that scrolls under a sticky header (offsetTop) is cut off there, so is its spotlight
    function clipTop(r) {
      var t = insetTop();
      if (!t || r.y >= t) return r;
      var h = Math.max(0, r.h - (t - r.y));
      return { x: r.x, y: t, w: r.w, h: h, r: Math.min(r.r, h / 2) };
    }
    function liveRect(node, step, fixed) {
      if (!node) return blankRect();
      var r = rectOf(node, step);
      return fixed ? r : clipTop(r);
    }
    function setSpot(r) {
      cur = r;
      var s = el.spot.style;
      s.transform = "translate3d(" + r.x + "px," + r.y + "px,0)";
      s.width = Math.max(0, r.w) + "px";
      s.height = Math.max(0, r.h) + "px";
      s.borderRadius = Math.max(0, r.r) + "px";
      el.spot.classList.toggle("is-flat", r.w > 0 && r.h < 12);
    }
    function inFixedLayer(node) {
      for (var p = node; p && p.nodeType === 1; p = p.parentElement) {
        var pos = win.getComputedStyle(p).position;
        if (pos === "fixed" || pos === "sticky") return true;
      }
      return false;
    }

    /* ---------------------------------------------------------- scrolling */
    function docScroller() { return root.scrollingElement || root.documentElement; }
    function isDocScroller(sc) { return sc === root.scrollingElement || sc === root.documentElement || sc === root.body; }
    function scrollParentOf(node) {
      for (var p = node.parentElement; p && p !== root.body && p !== root.documentElement; p = p.parentElement) {
        var cs = win.getComputedStyle(p);
        if (/(auto|scroll|overlay)/.test(cs.overflowY) && p.scrollHeight > p.clientHeight + 1) return p;
      }
      return docScroller();
    }
    function getTop(sc) { return isDocScroller(sc) ? (win.pageYOffset || docScroller().scrollTop || 0) : sc.scrollTop; }
    function setTop(sc, y) { if (isDocScroller(sc)) win.scrollTo(win.pageXOffset, y); else sc.scrollTop = y; }
    function maxTop(sc) { return isDocScroller(sc) ? Math.max(0, docScroller().scrollHeight - vH()) : Math.max(0, sc.scrollHeight - sc.clientHeight); }
    // CSS scroll-behavior:smooth would turn every frame of our own animation into a smooth scroll
    function lockBehavior(sc) {
      var n = isDocScroller(sc) ? root.documentElement : sc, prev = n.style.scrollBehavior;
      n.style.scrollBehavior = "auto";
      var undo = function () { n.style.scrollBehavior = prev; if (unlockScroll === undo) unlockScroll = null; };
      unlockScroll = undo;
      return undo;
    }
    // where to scroll so the target (plus the card, when it goes above/below) fits
    function scrollPlan(node, step, size, sheet) {
      if (!node || inFixedLayer(node)) return null;
      var sc = scrollParentOf(node), b = rectOf(node, step), vh = vH();
      var vTop = insetTop() + MARGIN, vBot = vh - MARGIN - (sheet ? size.h + MARGIN : 0);
      if (!isDocScroller(sc)) {
        var sr = sc.getBoundingClientRect();
        vTop = Math.max(vTop, sr.top + MARGIN);
        vBot = Math.min(vBot, sr.bottom - MARGIN);
      }
      var avail = vBot - vTop, pl = step.placement || "auto";
      var cardNeed = (sheet || pl === "center" || pl === "left" || pl === "right") ? 0 : size.h + GAP;
      var top = b.y, bot = b.y + b.h, visible = top >= vTop && bot <= vBot, dy;
      if (b.h + cardNeed <= avail) {
        var roomBelow = vBot - bot >= cardNeed, roomAbove = top - vTop >= cardNeed;
        if (visible && (roomBelow || roomAbove)) dy = 0;
        else if (pl === "top") dy = (top - cardNeed) - (vTop + (avail - b.h - cardNeed) / 2);
        else dy = top - (vTop + (avail - b.h - cardNeed) / 2);
      } else if (b.h <= avail) {
        dy = visible ? 0 : top - (vTop + (avail - b.h) / 2);
      } else {
        dy = top - vTop;
      }
      var from = getTop(sc), to = clamp(from + dy, 0, maxTop(sc));
      return Math.abs(to - from) < 1 ? null : { sc: sc, from: from, to: to };
    }
    async function runScroll(plan, my) {
      var sc = plan.sc, from = plan.from, to = plan.to, last = from, user = false;
      // the spotlight stays glued to the content it currently marks
      var shift = !!spotEl && !spotFixed && (isDocScroller(sc) || sc.contains(spotEl));
      var raw = { x: cur.x, y: cur.y, w: cur.w, h: cur.h, r: cur.r };
      var move = function (d) { raw.y -= d; setSpot(clipTop(raw)); };
      var step = function (y) {
        setTop(sc, y);
        var real = getTop(sc);
        if (shift) move(real - last);
        last = real;
      };
      var stopUser = function () { user = true; };
      on(root, "wheel", stopUser, { passive: true, capture: true });
      on(root, "touchstart", stopUser, { passive: true, capture: true });
      var undo = lockBehavior(sc);
      try {
        var dur = reduced() ? 0 : clamp(240 + Math.abs(to - from) * 0.3, 320, 720);
        await animate(dur, function (e) { if (user) return false; step(from + (to - from) * e); }, my);
      } finally {
        undo();
        off(root, "wheel", stopUser);
        off(root, "touchstart", stopUser);
      }
      if (my !== token) return;
      await settled(sc, my, shift ? function () { var y = getTop(sc); if (y !== last) { move(y - last); last = y; } } : null);
    }
    // wait until the scroll position has been still for 3 frames (max 1 s)
    async function settled(sc, my, onMove) {
      var t0 = now(), last = getTop(sc), still = 0;
      while (still < 3 && now() - t0 < 1000) {
        await nextFrame();
        if (my !== token) return;
        var y = getTop(sc);
        if (onMove) onMove();
        if (Math.abs(y - last) < 0.5) still++; else { still = 0; last = y; }
      }
    }

    /* ---------------------------------------------------------- steps */
    function resolveEl(st) {
      if (!st || st.target == null) return null;
      var n = null;
      try {
        n = typeof st.target === "function" ? st.target(root)
          : typeof st.target === "string" ? root.querySelector(st.target) : st.target;
      } catch (e) { n = null; }
      if (!isEl(n) || !n.isConnected) return null;
      var r = n.getBoundingClientRect();
      return r.width === 0 && r.height === 0 ? null : n;
    }
    function availIdx() { var a = []; for (var i = 0; i < steps.length; i++) if (avail[i]) a.push(i); return a; }
    function nextAvail(from, dir) {
      for (var k = from + dir; k >= 0 && k < steps.length; k += dir) if (avail[k]) return k;
      return -1;
    }

    /* ---------------------------------------------------------- dom */
    function build() {
      var c = root.createElement("div");
      c.className = "ltp-tour" + (reduced() ? " is-reduced" : "");
      c.setAttribute("data-ltp-tour", VERSION);
      if (opts.vars) for (var k in opts.vars) c.style.setProperty(k, opts.vars[k]);
      c.innerHTML =
        '<div class="ltp-tour-block"></div>' +
        '<div class="ltp-tour-spot is-blank"></div>' +
        '<div class="ltp-tour-pos">' +
          '<div class="ltp-tour-card" role="dialog" aria-modal="true" tabindex="-1" aria-labelledby="' + id + '-t" aria-describedby="' + id + '-b">' +
            '<div class="ltp-tour-arrow" aria-hidden="true"></div>' +
            '<div class="ltp-tour-icon" hidden></div>' +
            '<div class="ltp-tour-head"><span class="ltp-tour-count"></span><button type="button" class="ltp-tour-skip"></button></div>' +
            '<div class="ltp-tour-live" aria-live="polite" aria-atomic="true">' +
              '<h2 class="ltp-tour-title" id="' + id + '-t"></h2>' +
              '<div class="ltp-tour-body" id="' + id + '-b"></div>' +
            '</div>' +
            '<div class="ltp-tour-foot">' +
              '<div class="ltp-tour-dots" aria-hidden="true"></div>' +
              '<div class="ltp-tour-btns"><button type="button" class="ltp-tour-btn" data-act="back"></button><button type="button" class="ltp-tour-btn is-primary" data-act="next"></button></div>' +
            '</div>' +
          '</div>' +
        '</div>';
      var q = function (s) { return c.querySelector(s); };
      el = {
        root: c, block: q(".ltp-tour-block"), spot: q(".ltp-tour-spot"), pos: q(".ltp-tour-pos"), card: q(".ltp-tour-card"),
        icon: q(".ltp-tour-icon"), count: q(".ltp-tour-count"), skip: q(".ltp-tour-skip"), title: q(".ltp-tour-title"),
        body: q(".ltp-tour-body"), dots: q(".ltp-tour-dots"), back: q('[data-act="back"]'), next: q('[data-act="next"]')
      };
      root.body.appendChild(c);
    }
    function render(i, node) {
      var st = steps[i], list = availIdx(), pos = list.indexOf(i), total = list.length;
      if (pos < 0) { pos = 0; total = Math.max(total, 1); }
      el.title.textContent = st.title || "";
      el.body.innerHTML = st.body || "";
      if (st.icon) { el.icon.innerHTML = st.icon; el.icon.hidden = false; } else { el.icon.innerHTML = ""; el.icon.hidden = true; }
      el.count.textContent = (pos + 1) + " / " + total;
      el.count.setAttribute("aria-label", "Step " + (pos + 1) + " of " + total);
      if (el.dots.children.length !== total) el.dots.innerHTML = new Array(total + 1).join("<i></i>");
      for (var k = 0; k < el.dots.children.length; k++) el.dots.children[k].classList.toggle("is-on", k === pos);
      var first = pos === 0, last = pos === total - 1;
      el.back.textContent = labels.back;
      el.back.hidden = first;
      el.next.textContent = last ? labels.done : (st.nextLabel || labels.next);
      el.skip.textContent = labels.skip;
      el.skip.hidden = last;
      el.card.setAttribute("data-step", String(i));
      el.root.classList.toggle("is-centered", !node);
    }
    function measure() {
      return { w: el.pos.offsetWidth || el.card.offsetWidth, h: el.card.offsetHeight };
    }

    /* ---------------------------------------------------------- placement */
    function computePlacement(box, size, step, keep) {
      var vw = vW(), vh = vH(), cw = size.w, ch = size.h, inset = insetTop();
      if (box && box.y < inset) inset = 0;           // target sits in the sticky header itself
      var top = inset + MARGIN, bottom = vh - MARGIN, left = MARGIN, right = vw - MARGIN;
      if (isSheet()) return { side: "sheet" };
      if (!box || (step && step.placement === "center")) {
        return { side: "center", x: (vw - cw) / 2, y: clamp((vh - ch) / 2, top, bottom - ch) };
      }
      var cx = box.x + box.w / 2;
      var visT = Math.max(box.y, top), visB = Math.min(box.y + box.h, bottom), cy = (visT + visB) / 2;
      var hx = clamp(cx - cw / 2, left, right - cw), vy = clamp(cy - ch / 2, top, bottom - ch);
      var C = {
        bottom: { fits: box.y + box.h + GAP + ch <= bottom && box.y + box.h + GAP >= top, x: hx, y: box.y + box.h + GAP },
        top: { fits: box.y - GAP - ch >= top && box.y - GAP <= bottom, x: hx, y: box.y - GAP - ch },
        right: { fits: box.x + box.w + GAP + cw <= right && visB - visT > 24, x: box.x + box.w + GAP, y: vy },
        left: { fits: box.x - GAP - cw >= left && visB - visT > 24, x: box.x - GAP - cw, y: vy }
      };
      var over = function () {
        return { side: "over", x: clamp(box.x + box.w - cw - 20, left, right - cw), y: clamp(visB - ch - 20, top, bottom - ch) };
      };
      var done = function (s) {
        var c = C[s], r = { side: s, x: c.x, y: c.y };
        if (s === "bottom" || s === "top") r.ax = clamp(cx - c.x, ARROW_INSET, cw - ARROW_INSET);
        else r.ay = clamp(cy - c.y, ARROW_INSET, ch - ARROW_INSET);
        return r;
      };
      if (keep === "over") return over();
      if (keep && C[keep]) return done(keep);            // follow mode: never flip sides
      var pref = step && C[step.placement] ? step.placement : null;
      var opp = { bottom: "top", top: "bottom", left: "right", right: "left" };
      var order = pref ? [pref, opp[pref], "bottom", "top", "right", "left"] : ["bottom", "top", "right", "left"];
      for (var i = 0; i < order.length; i++) if (C[order[i]].fits) return done(order[i]);
      return over();
    }
    function applyPlacement(pl) {
      el.card.setAttribute("data-side", pl.side);
      el.pos.style.transform = pl.side === "sheet" ? "" : "translate3d(" + Math.round(pl.x) + "px," + Math.round(pl.y) + "px,0)";
      if (pl.ax != null) el.card.style.setProperty("--ltp-ax", Math.round(pl.ax) + "px");
      if (pl.ay != null) el.card.style.setProperty("--ltp-ay", Math.round(pl.ay) + "px");
      var off = reduced() ? [0, 0] : ({ bottom: [0, -7], top: [0, 7], right: [-7, 0], left: [7, 0] }[pl.side] || [0, 8]);
      el.card.style.setProperty("--ltp-fx", off[0] + "px");
      el.card.style.setProperty("--ltp-fy", off[1] + "px");
    }

    /* ---------------------------------------------------------- follow mode */
    function follow(full) {
      if (self.torn || phase !== "open") return;
      var node = spotEl;
      if (node && !node.isConnected) {             // re-rendered by the host app: find it again
        node = spotEl = resolveEl(spotStep);
        if (node) { observe(node); spotFixed = inFixedLayer(node); }
      }
      setSpot(liveRect(node, spotStep, spotFixed));
      var pl = computePlacement(node ? cur : null, cardSize, spotStep, full ? null : side);
      side = pl.side;
      applyPlacement(pl);
    }
    function queueFollow(remeasure, full) {
      if (remeasure) needRemeasure = true;
      if (full) needFull = true;
      if (followQueued) return;
      followQueued = true;
      var r = win.requestAnimationFrame(function () {
        rafs.delete(r);
        followQueued = false;
        if (phase !== "open") return;
        var sheet = isSheet();
        if (el.root.classList.contains("is-sheet") !== sheet) { el.root.classList.toggle("is-sheet", sheet); needRemeasure = needFull = true; }
        if (needRemeasure) cardSize = measure();
        var f = needFull;
        needRemeasure = needFull = false;
        follow(f);
        // a width change (rotation, breakpoint) pushed the target out of view: show the step again.
        // Height-only resizes (mobile URL bar) never pull the page back.
        if (f && vW() !== shownW && spotEl && !spotFixed && (cur.y + cur.h < insetTop() + 8 || cur.y > vH() - 8)) go(idx, 1);
      });
      rafs.add(r);
    }
    var needFull = false, shownW = 0;
    var observed = [];
    function observe(node) {
      if (!ro || !node) return;
      try { ro.observe(node); observed.push(node); } catch (e) {}
    }
    function unobserveTargets() {
      if (!ro) return;
      for (var i = 0; i < observed.length; i++) if (observed[i] !== el.card && observed[i] !== root.documentElement) { try { ro.unobserve(observed[i]); } catch (e) {} }
      observed = observed.filter(function (n) { return n === el.card || n === root.documentElement; });
    }

    /* ---------------------------------------------------------- card */
    function hideCard() {
      if (!el.card.classList.contains("is-in")) return hidePromise || Promise.resolve();
      el.card.classList.remove("is-in");
      el.card.classList.add("is-out");
      var p = later(DUR.out).then(function () {
        if (hidePromise === p) { el.card.classList.remove("is-out"); hidePromise = null; }
      });
      hidePromise = p;
      return p;
    }
    function showCard() {
      el.card.classList.remove("is-out");
      void el.card.offsetWidth;                   // commit the start offset before the transition
      el.card.classList.add("is-in");
      cardShown = true;
    }

    /* ---------------------------------------------------------- navigation */
    async function go(i, dir) {
      var my = ++token;
      want = i;
      if (cardShown) { cardShown = false; hideCard(); }
      if (hidePromise) { phase = "out"; await hidePromise; if (my !== token) return; }
      if (el.card.classList.contains("is-out")) el.card.classList.remove("is-out");

      // resolve the step (skip missing targets in the direction of travel)
      var node = null, guard = 0;
      for (;;) {
        if (++guard > steps.length * 2 + 2) return finish("done");
        if (i < 0) { i = Math.max(idx, 0); dir = 1; }
        if (i >= steps.length) return finish("done");
        var s = steps[i];
        if (typeof s.onBeforeShow === "function") {
          try {
            var ret = s.onBeforeShow({ step: s, index: i, root: root });
            if (ret && typeof ret.then === "function") await Promise.race([ret, later(2000)]);
          } catch (e) { warn("onBeforeShow failed", e); }
          if (my !== token) return;
        }
        if (s.target == null) { node = null; avail[i] = true; break; }
        node = resolveEl(s);
        if (node) { avail[i] = true; break; }
        avail[i] = false;
        i += dir;
      }
      idx = want = i;
      var st = steps[i];

      // content first, measured while invisible
      phase = "prep";
      render(i, node);
      var sheet = isSheet();
      el.root.classList.toggle("is-sheet", sheet);
      cardSize = measure();
      unobserveTargets();
      observe(node);

      // scroll, then wait for it to come to rest
      var plan = scrollPlan(node, st, cardSize, sheet);
      if (plan) {
        phase = "scroll";
        await runScroll(plan, my);
        if (my !== token) return;
      }

      // spotlight glides to the target (reads the live rect every frame)
      phase = "glide";
      spotEl = node; spotStep = st; spotFixed = !!node && inFixedLayer(node);
      el.spot.classList.toggle("is-blank", !node);
      var from = cur, goal = function () { return liveRect(node, st, spotFixed); }, g0 = goal();
      var dist = Math.abs(g0.x - from.x) + Math.abs(g0.y - from.y) + Math.abs(g0.w - from.w) + Math.abs(g0.h - from.h);
      var ok = await animate(reduced() || dist < 1 ? 0 : DUR.glide, function (e) {
        var t = goal();
        setSpot({ x: lerp(from.x, t.x, e), y: lerp(from.y, t.y, e), w: lerp(from.w, t.w, e), h: lerp(from.h, t.h, e), r: lerp(from.r, t.r, e) });
      }, my);
      if (!ok || my !== token) return;

      // card: final position first, then fade + short slide
      setSpot(goal());
      if (isSheet() !== sheet) { el.root.classList.toggle("is-sheet", isSheet()); cardSize = measure(); }
      var pl = computePlacement(node ? cur : null, cardSize, st, null);
      side = pl.side;
      applyPlacement(pl);
      phase = "open";
      shownW = vW();
      showCard();
      try { el.next.focus({ preventScroll: true }); } catch (e) {}
      if (typeof opts.onStep === "function") { try { opts.onStep(i, st); } catch (e) { warn(e); } }
    }
    function next() {
      if (ending || self.torn) return;
      var j = nextAvail(want, 1);
      if (j < 0) finish("done"); else go(j, 1);
    }
    function back() {
      if (ending || self.torn) return;
      var j = nextAvail(want, -1);
      if (j >= 0) go(j, -1);
    }

    /* ---------------------------------------------------------- keyboard & focus */
    function trapTab(e) {
      var f = [].filter.call(el.card.querySelectorAll("button, [href], input, select, textarea, [tabindex]:not([tabindex='-1'])"), function (n) {
        return !n.hidden && !n.disabled && n.getClientRects().length > 0;
      });
      if (!f.length) { e.preventDefault(); el.card.focus({ preventScroll: true }); return; }
      var i = f.indexOf(root.activeElement);
      if (e.shiftKey) { if (i <= 0) { e.preventDefault(); f[f.length - 1].focus({ preventScroll: true }); } }
      else if (i === -1 || i === f.length - 1) { e.preventDefault(); f[0].focus({ preventScroll: true }); }
    }
    function onKey(e) {
      if (self.torn || ending || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === "Escape" || e.key === "Esc") { e.preventDefault(); e.stopPropagation(); finish("skip"); }
      else if (e.key === "ArrowRight") { e.preventDefault(); e.stopPropagation(); next(); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); back(); }
      else if (e.key === "Tab") trapTab(e);
    }

    /* ---------------------------------------------------------- lifecycle */
    function bind() {
      on(root, "keydown", onKey, true);
      on(root, "scroll", function () { if (phase === "open") follow(false); }, { passive: true, capture: true });
      on(win, "resize", function () { queueFollow(true, true); });
      on(el.block, "click", function (e) { e.preventDefault(); e.stopPropagation(); });
      on(el.next, "click", function () { next(); });
      on(el.back, "click", function () { back(); });
      on(el.skip, "click", function () { finish("skip"); });
      if (mqReduce) {
        var mq = function () { el.root.classList.toggle("is-reduced", reduced()); };
        if (mqReduce.addEventListener) on(mqReduce, "change", mq);
      }
      var RO = win.ResizeObserver || global.ResizeObserver;
      if (RO) {
        ro = new RO(function () { queueFollow(true, false); });
        observe(el.card);
        observe(root.documentElement);
      }
      // safety net for layout shifts that neither scroll nor resize anything we observe
      intervals.push(win.setInterval(function () {
        if (phase !== "open" || !spotEl) return;
        var r = liveRect(spotEl, spotStep, spotFixed);
        if (Math.abs(r.x - cur.x) > 0.5 || Math.abs(r.y - cur.y) > 0.5 || Math.abs(r.w - cur.w) > 0.5 || Math.abs(r.h - cur.h) > 0.5) queueFollow(false, false);
      }, 300));
      // heartbeat on the engine's own window: lets a later start() detect an engine whose iframe is gone
      self.beatId = global.setInterval(function () { self.beat = Date.now(); }, 1000);
    }
    function teardown() {
      if (self.torn) return;
      self.torn = true;
      token++;
      phase = "idle";
      for (var i = 0; i < listeners.length; i++) { var l = listeners[i]; try { l[0].removeEventListener(l[1], l[2], l[3]); } catch (e) {} }
      listeners.length = 0;
      if (ro) { try { ro.disconnect(); } catch (e) {} }
      timeouts.forEach(function (t) { win.clearTimeout(t); }); timeouts.clear();
      rafs.forEach(function (r) { win.cancelAnimationFrame(r); }); rafs.clear();
      intervals.forEach(function (t) { win.clearInterval(t); });
      try { global.clearInterval(self.beatId); } catch (e) {}
      if (unlockScroll) unlockScroll();
      if (el.root && el.root.parentNode) el.root.parentNode.removeChild(el.root);
      if (root[CTRL] === self) root[CTRL] = null;
      if (lastCtrl === self) lastCtrl = null;
      if (prevFocus && prevFocus.isConnected && typeof prevFocus.focus === "function") {
        try { prevFocus.focus({ preventScroll: true }); } catch (e) {}
      }
    }
    async function finish(reason) {
      if (ending || self.torn) return;
      ending = true;
      token++;
      phase = "end";
      if (reason === "done" || reason === "skip") writeSeen(win, opts.storageKey);
      cardShown = false;
      if (el.card) { el.card.classList.remove("is-in"); el.card.classList.add("is-out"); }
      if (el.root) el.root.classList.remove("is-on");
      await later(reduced() ? 60 : DUR.overlay + 30);
      teardown();
      if (typeof opts.onEnd === "function") { try { opts.onEnd(reason, idx); } catch (e) { warn(e); } }
    }

    self.start = function () {
      prevFocus = root.activeElement;
      if (typeof opts.onStart === "function") { try { opts.onStart(); } catch (e) { warn(e); } }
      injectCss(root, opts);
      build();
      bind();
      for (var i = 0; i < steps.length; i++) {
        var s = steps[i] || {};
        avail[i] = s.target == null || typeof s.onBeforeShow === "function" || !!resolveEl(s);
      }
      var first = avail.indexOf(true);
      if (first < 0) { teardown(); return false; }
      setSpot(blankRect());
      void el.root.offsetWidth;
      el.root.classList.add("is-on");
      go(first, 1);
      return true;
    };
    self.teardown = teardown;
    self.finish = finish;
    self.alive = function () {
      try { if (self.ownerWin.closed) return false; } catch (e) { return false; }
      return Date.now() - self.beat < 3500;
    };
    self.state = function () {
      var list = availIdx();
      return { active: !self.torn && !ending, index: idx, phase: phase, position: list.indexOf(idx) + 1, total: list.length, side: side };
    };
    self.handle = {
      stop: function () { finish("stop"); },
      next: next,
      back: back,
      goTo: function (i) { if (!ending && !self.torn && i >= 0 && i < steps.length) go(i, i >= want ? 1 : -1); },
      state: self.state
    };
  }

  /* ------------------------------------------------------------ cleanup of a dead engine */
  function forceCleanup(root, ex) {
    try { ex.teardown(); } catch (e) {}
    try {
      (ex.listeners || []).forEach(function (l) { try { l[0].removeEventListener(l[1], l[2], l[3]); } catch (e) {} });
      (ex.intervals || []).forEach(function (t) { try { viewOf(root).clearInterval(t); } catch (e) {} });
    } catch (e) {}
    [].forEach.call(root.querySelectorAll(".ltp-tour"), function (n) { n.parentNode && n.parentNode.removeChild(n); });
    root[CTRL] = null;
  }

  /* ================================================================ api */
  var api = {
    version: VERSION,
    css: null,
    start: function (steps, options) {
      var opts = assign({ storageKey: "ltp-tour-seen", force: false }, options);
      var root = opts.root || global.document;
      if (!root || !root.body || !Array.isArray(steps) || !steps.length) return null;
      opts.root = root;
      var ex = root[CTRL];
      if (ex && !ex.torn) {
        if (ex.alive()) return ex.handle;              // already running here: starting twice is a no-op
        forceCleanup(root, ex);                        // left behind by an engine whose window is gone
      } else if (root.querySelector(".ltp-tour")) {
        [].forEach.call(root.querySelectorAll(".ltp-tour"), function (n) { n.parentNode.removeChild(n); });
      }
      if (!opts.force && readSeen(viewOf(root), opts.storageKey)) return null;
      var c = new Controller(steps, opts);
      root[CTRL] = c;
      lastCtrl = c;
      return c.start() ? c.handle : null;
    },
    stop: function (root) {
      var c = root ? root[CTRL] : (lastCtrl || (global.document && global.document[CTRL]));
      if (c && !c.torn) c.finish("stop");
    },
    isActive: function (root) {
      var c = root ? root[CTRL] : lastCtrl;
      return !!(c && !c.torn);
    },
    state: function (root) {
      var c = root ? root[CTRL] : lastCtrl;
      return c && !c.torn ? c.state() : { active: false, index: -1, phase: "idle", position: 0, total: 0 };
    },
    reset: function (storageKey, root) { clearSeen(viewOf(root || global.document), storageKey || "ltp-tour-seen"); }
  };

  global.LTPTour = api;
})(typeof window !== "undefined" ? window : this);
