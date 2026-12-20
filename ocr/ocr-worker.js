/* =========================================================
 * ocr/ocr-worker.js —— 本地 OCR 流水线（全在浏览器内，图片不出本机）
 *   1) PP-OCRv4 det  文本行检测
 *   2) PP-OCRv4 rec  文本识别（CTC）
 *   3) Pix2Text MFD  公式区域检测（YOLOv8）
 *   4) Pix2Text MFR 1.5 (int8) 公式识别 → LaTeX
 *   5) 行内/独立公式混排合并 → 带 $...$ / $$...$$ 的 Markdown 文本
 *
 * 协议（跟主线程）：
 *   → { type:'init', id }                        初始化并加载全部模型
 *   → { type:'recognize', id, width, height, rgba }   rgba 为 ArrayBuffer(RGBA)
 *   ← { type:'init-progress', id, percent }
 *   ← { type:'ready', id }
 *   ← { type:'result', id, markdown, stats }
 *   ← { type:'error', id, message }
 * ========================================================= */

import * as ort from './vendor/ort.wasm.min.mjs';

ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;

const SESS = { det: null, rec: null, mfd: null, enc: null, dec: null };
let DICT = null;
let TOK = null;            // { id2tok, byteDec }
let READY = false;
let INIT_PROMISE = null;

/* 进度权重（MB），与文件实际大小一致 */
const MODEL_SPECS = [
  { key: 'det', url: './models/ocr/det.onnx', mb: 4.53 },
  { key: 'rec', url: './models/ocr/rec.onnx', mb: 10.32 },
  { key: 'mfd', url: './models/mfd/mfd.onnx', mb: 42.51 },
  { key: 'enc', url: './models/mfr/encoder_model.onnx', mb: 22.01 },
  { key: 'dec', url: './models/mfr/decoder_model.onnx', mb: 28.72 }
];
const TOTAL_MB = MODEL_SPECS.reduce(function (a, s) { return a + s.mb; }, 0);

function post(msg) { self.postMessage(msg); }

function fetchBuffer(url, onProgress) {
  return fetch(url).then(function (res) {
    if (!res.ok) throw new Error('模型文件加载失败 HTTP ' + res.status + '：' + url.replace(location.origin, ''));
    const total = Number(res.headers.get('content-length')) || 0;
    if (!res.body || !res.body.getReader || !total) return res.arrayBuffer();
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    function pump() {
      return reader.read().then(function (r) {
        if (r.done) {
          const out = new Uint8Array(loaded);
          let off = 0;
          for (let i = 0; i < chunks.length; i++) { out.set(chunks[i], off); off += chunks[i].length; }
          return out.buffer;
        }
        chunks.push(r.value);
        loaded += r.value.length;
        if (onProgress) onProgress(loaded, total);
        return pump();
      });
    }
    return pump();
  });
}

function loadTokenizer() {
  const base = new URL('./models/', import.meta.url).href;
  return Promise.all([
    fetch(base + 'ocr/keys.txt').then(function (r) { if (!r.ok) throw new Error('字典加载失败'); return r.text(); }),
    fetch(base + 'mfr/tokenizer.json').then(function (r) { if (!r.ok) throw new Error('tokenizer 加载失败'); return r.json(); })
  ]).then(function (arr) {
    const dict = arr[0].split(/\r?\n/);
    while (dict.length && dict[dict.length - 1] === '') dict.pop();
    dict.push(' ');                      // 与 PP-OCR 的 index-1 对齐
    DICT = dict;

    const vocab = (arr[1].model && arr[1].model.vocab) || {};
    const id2tok = [];
    Object.keys(vocab).forEach(function (k) { id2tok[vocab[k]] = k; });

    /* GPT2 风格 byte-level 映射：可见字符 ↔ 字节 */
    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (bs.indexOf(b) < 0) { bs.push(b); cs.push(256 + n); n++; }
    }
    const byteDec = {};
    for (let i = 0; i < bs.length; i++) byteDec[String.fromCharCode(cs[i])] = bs[i];
    TOK = { id2tok: id2tok, byteDec: byteDec };
  });
}

function ensureInit(onProgress) {
  if (READY) return Promise.resolve();
  if (INIT_PROMISE) return INIT_PROMISE;
  let doneMb = 0;
  let lastPct = -1;
  const chain = MODEL_SPECS.reduce(function (p, spec) {
    return p.then(function () {
      const url = new URL(spec.url, import.meta.url).href;
      return fetchBuffer(url, function (loaded, total) {
        if (onProgress) {
          const pct = Math.min(99, Math.floor((doneMb + spec.mb * Math.min(1, loaded / total)) / TOTAL_MB * 100));
          if (pct !== lastPct) { lastPct = pct; onProgress(pct); }
        }
      }).then(function (buf) {
        return ort.InferenceSession.create(buf, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      }).then(function (sess) {
        SESS[spec.key] = sess;
        doneMb += spec.mb;
        if (onProgress) {
          const pct = Math.min(99, Math.floor(doneMb / TOTAL_MB * 100));
          if (pct !== lastPct) { lastPct = pct; onProgress(pct); }
        }
      });
    });
  }, Promise.resolve());

  INIT_PROMISE = chain.then(loadTokenizer).then(function () {
    READY = true;
    if (onProgress) onProgress(100);
  }).catch(function (e) {
    INIT_PROMISE = null;
    READY = false;
    throw e;
  });
  return INIT_PROMISE;
}

/* =========================================================
 * 张量提取：从 RGBA 里按矩形做双线性缩放 + 归一化，输出 NCHW
 *   mode: 'raw'  → v/255
 *         'pm05' → (v/255 - 0.5) / 0.5
 * ========================================================= */
function extractTensor(src, W, H, rect, dw, dh, mode, bgr) {
  const x1 = rect.x1, y1 = rect.y1;
  const sw = rect.x2 - rect.x1, sh = rect.y2 - rect.y1;
  const out = new Float32Array(3 * dw * dh);
  const plane = dw * dh;
  const inv = mode === 'pm05';
  for (let y = 0; y < dh; y++) {
    let fy = y1 + (y + 0.5) * sh / dh - 0.5;
    let y0 = Math.floor(fy);
    let wy = fy - y0;
    if (y0 < 0) { y0 = 0; wy = 0; }
    let y1i = y0 + 1;
    if (y0 > H - 1) y0 = H - 1;
    if (y1i > H - 1) y1i = H - 1;
    const row0 = y0 * W, row1 = y1i * W;
    for (let x = 0; x < dw; x++) {
      let fx = x1 + (x + 0.5) * sw / dw - 0.5;
      let x0 = Math.floor(fx);
      let wx = fx - x0;
      if (x0 < 0) { x0 = 0; wx = 0; }
      let x1i = x0 + 1;
      if (x0 > W - 1) x0 = W - 1;
      if (x1i > W - 1) x1i = W - 1;
      const i00 = (row0 + x0) * 4, i10 = (row0 + x1i) * 4;
      const i01 = (row1 + x0) * 4, i11 = (row1 + x1i) * 4;
      const w00 = (1 - wx) * (1 - wy), w10 = wx * (1 - wy), w01 = (1 - wx) * wy, w11 = wx * wy;
      let r = src[i00] * w00 + src[i10] * w10 + src[i01] * w01 + src[i11] * w11;
      let g = src[i00 + 1] * w00 + src[i10 + 1] * w10 + src[i01 + 1] * w01 + src[i11 + 1] * w11;
      let b = src[i00 + 2] * w00 + src[i10 + 2] * w10 + src[i01 + 2] * w01 + src[i11 + 2] * w11;
      r *= 0.00392156862745098; g *= 0.00392156862745098; b *= 0.00392156862745098;
      if (inv) { r = (r - 0.5) * 2; g = (g - 0.5) * 2; b = (b - 0.5) * 2; }
      const o = y * dw + x;
      if (bgr) { out[o] = b; out[plane + o] = g; out[2 * plane + o] = r; }
      else { out[o] = r; out[plane + o] = g; out[2 * plane + o] = b; }
    }
  }
  return out;
}

/* ---------- 文本行检测（DBNet 概率图 → 连通域 → 行框） ---------- */
async function detectLines(src, W, H) {
  const scale = Math.min(1, 1280 / Math.max(W, H));
  const dw = Math.max(32, Math.ceil(W * scale / 32) * 32);
  const dh = Math.max(32, Math.ceil(H * scale / 32) * 32);
  const t = extractTensor(src, W, H, { x1: 0, y1: 0, x2: W, y2: H }, dw, dh, 'raw', true);
  const out = await SESS.det.run({ x: new ort.Tensor('float32', t, [1, 3, dh, dw]) });
  const prob = out[SESS.det.outputNames[0]];
  const ph = prob.dims[2], pw = prob.dims[3];
  const data = prob.data;
  const THR = 0.3;
  const seen = new Uint8Array(pw * ph);
  const stack = new Int32Array(pw * ph);
  const raw = [];
  for (let y = 0; y < ph; y++) {
    for (let x = 0; x < pw; x++) {
      const idx = y * pw + x;
      if (seen[idx] || data[idx] <= THR) continue;
      let sp = 0; stack[sp++] = idx; seen[idx] = 1;
      let minx = x, maxx = x, miny = y, maxy = y;
      while (sp > 0) {
        const k = stack[--sp];
        const ky = (k / pw) | 0, kx = k - ky * pw;
        if (kx < minx) minx = kx;
        if (kx > maxx) maxx = kx;
        if (ky < miny) miny = ky;
        if (ky > maxy) maxy = ky;
        if (kx > 0) { const nk = k - 1; if (!seen[nk] && data[nk] > THR) { seen[nk] = 1; stack[sp++] = nk; } }
        if (kx < pw - 1) { const nk = k + 1; if (!seen[nk] && data[nk] > THR) { seen[nk] = 1; stack[sp++] = nk; } }
        if (ky > 0) { const nk = k - pw; if (!seen[nk] && data[nk] > THR) { seen[nk] = 1; stack[sp++] = nk; } }
        if (ky < ph - 1) { const nk = k + pw; if (!seen[nk] && data[nk] > THR) { seen[nk] = 1; stack[sp++] = nk; } }
      }
      const bw = maxx - minx + 1, bh = maxy - miny + 1;
      if (bw < 3 || bh < 3) continue;
      const sx = W / pw, sy = H / ph;
      const ex = bw * 0.35, ey = bh * 0.18;
      raw.push({
        x1: Math.max(0, (minx - ex) * sx),
        y1: Math.max(0, (miny - ey) * sy),
        x2: Math.min(W, (maxx + 1 + ex) * sx),
        y2: Math.min(H, (maxy + 1 + ey) * sy)
      });
    }
  }
  /* 同一行相邻碎块合并（竖向重叠 > 50%，横向间隙 < 1.2 倍行高） */
  let merged = true;
  while (merged) {
    merged = false;
    outer:
    for (let i = 0; i < raw.length; i++) {
      for (let j = i + 1; j < raw.length; j++) {
        const a = raw[i], b = raw[j];
        const ah = a.y2 - a.y1, bh = b.y2 - b.y1;
        const ov = Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1);
        const gap = Math.max(a.x1, b.x1) - Math.min(a.x2, b.x2);
        if (ov > 0.5 * Math.min(ah, bh) && gap < 1.2 * Math.max(ah, bh)) {
          raw[i] = { x1: Math.min(a.x1, b.x1), y1: Math.min(a.y1, b.y1), x2: Math.max(a.x2, b.x2), y2: Math.max(a.y2, b.y2) };
          raw.splice(j, 1);
          merged = true;
          break outer;
        }
      }
    }
  }
  raw.sort(function (a, b) { return a.y1 - b.y1 || a.x1 - b.x1; });
  return raw;
}

/* ---------- 文本段识别（PP-OCRv4 rec + CTC） ---------- */
async function recognizeTextBox(src, W, H, box) {
  const cw = box.x2 - box.x1, ch = box.y2 - box.y1;
  if (cw < 4 || ch < 5) return { text: '', conf: 0 };
  const th = 48;
  let rw = Math.round(cw * th / ch);
  rw = Math.max(8, Math.min(320, rw));
  const t = extractTensor(src, W, H, box, rw, th, 'pm05', true);
  const out = await SESS.rec.run({ x: new ort.Tensor('float32', t, [1, 3, th, rw]) });
  const o = out[SESS.rec.outputNames[0]];
  const d = o.dims;                 // [1, T, C]
  const T = d[1], C = d[2];
  const data = o.data;
  let text = '', last = 0, confSum = 0, cnt = 0;
  for (let tt = 0; tt < T; tt++) {
    const off = tt * C;
    let best = 0, bv = -1e9;
    for (let c = 0; c < C; c++) {
      const v = data[off + c];
      if (v > bv) { bv = v; best = c; }
    }
    if (best === 0) { last = 0; continue; }
    if (best === last) continue;
    last = best;
    const ch2 = DICT[best - 1];
    if (ch2 != null) text += ch2;
    confSum += bv;
    cnt++;
  }
  return { text: text.trim(), conf: cnt ? confSum / cnt : 0 };
}

/* ---------- 公式区域检测（Pix2Text MFD / YOLOv8） ---------- */
async function detectFormulas(src, W, H) {
  const SZ = 768;
  const pH = src;
  const scale = Math.min(SZ / W, SZ / H);
  const nw = Math.max(1, Math.round(W * scale)), nh = Math.max(1, Math.round(H * scale));
  const padX = Math.floor((SZ - nw) / 2), padY = Math.floor((SZ - nh) / 2);
  const tmp = new Uint8ClampedArray(SZ * SZ * 4);
  for (let i = 0; i < SZ * SZ; i++) { tmp[i * 4] = 114; tmp[i * 4 + 1] = 114; tmp[i * 4 + 2] = 114; tmp[i * 4 + 3] = 255; }
  const invX = W / nw, invY = H / nh;
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(H - 1, Math.max(0, Math.round((y + 0.5) * invY - 0.5)));
    for (let x = 0; x < nw; x++) {
      const sx = Math.min(W - 1, Math.max(0, Math.round((x + 0.5) * invX - 0.5)));
      const si = (sy * W + sx) * 4, di = ((y + padY) * SZ + (x + padX)) * 4;
      tmp[di] = src[si]; tmp[di + 1] = src[si + 1]; tmp[di + 2] = src[si + 2]; tmp[di + 3] = 255;
    }
  }
  const t = extractTensor(tmp, SZ, SZ, { x1: 0, y1: 0, x2: SZ, y2: SZ }, SZ, SZ, 'raw', true);
  const out = await SESS.mfd.run({ images: new ort.Tensor('float32', t, [1, 3, SZ, SZ]) });
  const o = out[SESS.mfd.outputNames[0]];
  const d = o.dims;                 // [1, 4+nc, N]
  const N = d[2], ch = d[1];
  const boxes = [];
  for (let i = 0; i < N; i++) {
    let best = -1, cls = -1;
    for (let c = 4; c < ch; c++) {
      const s = o.data[c * N + i];
      if (s > best) { best = s; cls = c - 4; }
    }
    if (best < 0.25) continue;
    const cx = o.data[i], cy = o.data[N + i], bw = o.data[2 * N + i], bh = o.data[3 * N + i];
    const x1 = (cx - bw / 2 - padX) / scale, y1 = (cy - bh / 2 - padY) / scale;
    const x2 = (cx + bw / 2 - padX) / scale, y2 = (cy + bh / 2 - padY) / scale;
    if (x2 - x1 < 6 || y2 - y1 < 6) continue;
    boxes.push({ x1: Math.max(0, x1), y1: Math.max(0, y1), x2: Math.min(W, x2), y2: Math.min(H, y2), score: best, cls: cls });
  }
  /* NMS */
  boxes.sort(function (a, b) { return b.score - a.score; });
  const keep = [];
  for (let i = 0; i < boxes.length; i++) {
    const b = boxes[i];
    let ok = true;
    for (let j = 0; j < keep.length; j++) {
      const k = keep[j];
      const ix = Math.max(0, Math.min(b.x2, k.x2) - Math.max(b.x1, k.x1));
      const iy = Math.max(0, Math.min(b.y2, k.y2) - Math.max(b.y1, k.y1));
      const inter = ix * iy;
      const a1 = (b.x2 - b.x1) * (b.y2 - b.y1), a2 = (k.x2 - k.x1) * (k.y2 - k.y1);
      if (inter / (a1 + a2 - inter) > 0.3) { ok = false; break; }
    }
    if (ok) keep.push(b);
  }
  return keep;
}

/* ---------- 公式识别（Pix2Text MFR 1.5 量化版） ---------- */
function bytesToText(str) {
  const bytes = [];
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    const b = TOK.byteDec[ch];
    if (b !== undefined) bytes.push(b);
    else {
      const enc = new TextEncoder().encode(ch);
      for (let k = 0; k < enc.length; k++) bytes.push(enc[k]);
    }
  }
  return new TextDecoder('utf-8').decode(new Uint8Array(bytes));
}

function decodeMfrTokens(ids) {
  let s = '';
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    if (id === 0 || id === 1 || id === 2 || id === 3) continue;   // 特殊 token
    const t = TOK.id2tok[id];
    if (t) s += t;
  }
  return bytesToText(s);
}

function cleanLatex(s) {
  s = String(s || '').replace(/\s+/g, ' ').trim();
  if (!s) return '';
  s = s.replace(/\s*([{}^_])\s*/g, '$1');
  s = s.replace(/\s*([=+\-*/<>])\s*/g, '$1');
  s = s.replace(/\\mathrm\{([A-Za-z0-9])\}/g, '$1');
  s = s.replace(/\\displaystyle/g, '');
  s = s.replace(/\s+/g, ' ').trim();
  return s;
}

async function recognizeFormulaBox(src, W, H, box) {
  const pad = 4;
  const r = {
    x1: Math.max(0, box.x1 - pad), y1: Math.max(0, box.y1 - pad),
    x2: Math.min(W, box.x2 + pad), y2: Math.min(H, box.y2 + pad)
  };
  if (r.x2 - r.x1 < 4 || r.y2 - r.y1 < 4) return '';
  const S = 384;
  const t = extractTensor(src, W, H, r, S, S, 'pm05', false);
  const eo = await SESS.enc.run({ pixel_values: new ort.Tensor('float32', t, [1, 3, S, S]) });
  const hs = eo[SESS.enc.outputNames[0]];
  const START = 2, EOS = 2, MAXTOK = 96;
  const ids = [START];
  for (let step = 0; step < MAXTOK; step++) {
    const ii = new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]);
    const d = await SESS.dec.run({ input_ids: ii, encoder_hidden_states: hs });
    const lg = d[SESS.dec.outputNames[0]];
    const dims = lg.dims;
    const V = dims[dims.length - 1], T = ids.length;
    const off = (T - 1) * V;
    let best = 0, bv = -1e9;
    for (let i = 0; i < V; i++) {
      const v = lg.data[off + i];
      if (v > bv) { bv = v; best = i; }
    }
    if (best === EOS) break;
    ids.push(best);
  }
  const latex = cleanLatex(decodeMfrTokens(ids.slice(1)));
  return latex;
}

/* =========================================================
 * 混排合并
 * ========================================================= */
function mathRatio(text) {
  const s = String(text || '').replace(/\s+/g, '');
  if (!s) return 0;
  let m = 0;
  for (let i = 0; i < s.length; i++) {
    if ('0123456789=+-*/^_()[]{}<>√∫∑≤≥±×÷·'.indexOf(s[i]) >= 0) m++;
  }
  return m / s.length;
}

function looksLikeTex(tex) {
  return !!tex && /\\[A-Za-z]+|[\^_{}]|(=)/.test(tex);
}

function joinMixed(pieces) {
  /* pieces: [{t:'text'|'math', v}] → 字符串；中文紧贴，英文/数字相邻留空格 */
  let out = '';
  let hasText = false;
  for (let i = 0; i < pieces.length; i++) {
    const p = pieces[i];
    if (p.t === 'math') {
      if (out && /[A-Za-z0-9]$/.test(out)) out += ' ';
      out += '$' + p.v + '$';
      if (i + 1 < pieces.length && pieces[i + 1].t === 'text' && /^[A-Za-z0-9]/.test(pieces[i + 1].v)) out += ' ';
    } else {
      if (p.v) hasText = true;
      out += p.v;
    }
  }
  return { text: out.trim(), hasText: hasText };
}

async function recognizePage(src, W, H, stats) {
  const lineBoxes = await detectLines(src, W, H);
  stats.lines = lineBoxes.length;
  const formulaBoxes = await detectFormulas(src, W, H);

  /* 公式归属：与某文本行竖向重叠 ≥ 35% → 行内公式；否则独立公式 */
  const attached = new Map();
  const standalone = [];
  for (let i = 0; i < formulaBoxes.length; i++) {
    const f = formulaBoxes[i];
    const fh = f.y2 - f.y1;
    let bestLine = -1, bestRatio = 0;
    for (let li = 0; li < lineBoxes.length; li++) {
      const l = lineBoxes[li];
      const ov = Math.min(f.y2, l.y2) - Math.max(f.y1, l.y1);
      if (ov <= 0) continue;
      const ratio = ov / Math.min(fh, l.y2 - l.y1);
      if (ratio > bestRatio) { bestRatio = ratio; bestLine = li; }
    }
    if (bestRatio >= 0.35) {
      if (!attached.has(bestLine)) attached.set(bestLine, []);
      attached.get(bestLine).push(f);
    } else {
      standalone.push(f);
    }
  }

  const elements = [];   // { y, x, kind:'line'|'block', text }
  const pushBlock = async function (f) {
    const tex = await recognizeFormulaBox(src, W, H, f);
    if (tex) {
      stats.formulas++;
      elements.push({ y: (f.y1 + f.y2) / 2, x: f.x1, kind: 'block', tex: tex });
      return true;
    }
    stats.formulaFails++;
    return false;
  };

  /* 独立公式 */
  for (let i = 0; i < standalone.length; i++) {
    const ok = await pushBlock(standalone[i]);
    if (!ok) {
      /* 失败的独立公式降级为普通文字 */
      const r = await recognizeTextBox(src, W, H, standalone[i]);
      if (r.text) elements.push({ y: (standalone[i].y1 + standalone[i].y2) / 2, x: standalone[i].x1, kind: 'line', text: r.text });
    }
  }

  /* 文本行 */
  for (let li = 0; li < lineBoxes.length; li++) {
    const line = lineBoxes[li];
    const fs = attached.get(li) || [];
    const lineH = line.y2 - line.y1;
    const minSeg = Math.max(4, lineH * 0.2);
    if (fs.length) {
      fs.sort(function (a, b) { return a.x1 - b.x1; });
      const pieces = [];
      let cursor = line.x1;
      for (let fi = 0; fi < fs.length; fi++) {
        const f = fs[fi];
        const fx1 = Math.max(line.x1, f.x1), fx2 = Math.min(line.x2, f.x2);
        if (fx2 <= fx1) continue;
        if (fx1 - cursor >= minSeg) {
          const seg = { x1: cursor, y1: line.y1, x2: fx1, y2: line.y2 };
          const r = await recognizeTextBox(src, W, H, seg);
          if (r.text) pieces.push({ t: 'text', v: r.text });
        }
        const tex = await recognizeFormulaBox(src, W, H, f);
        if (tex) {
          stats.formulas++;
          pieces.push({ t: 'math', v: tex });
        } else {
          stats.formulaFails++;
          /* 公式识别失败 → 该段按普通文字识别 */
          const fb = await recognizeTextBox(src, W, H, { x1: fx1, y1: line.y1, x2: fx2, y2: line.y2 });
          if (fb.text) pieces.push({ t: 'text', v: fb.text });
        }
        cursor = Math.max(cursor, fx2);
      }
      if (line.x2 - cursor >= minSeg) {
        const r = await recognizeTextBox(src, W, H, { x1: cursor, y1: line.y1, x2: line.x2, y2: line.y2 });
        if (r.text) pieces.push({ t: 'text', v: r.text });
      }
      if (!pieces.length) continue;
      const joined = joinMixed(pieces);
      const mathOnly = !joined.hasText && pieces.length >= 1 && pieces.every(function (p) { return p.t === 'math'; });
      if (mathOnly && pieces.length === 1) {
        elements.push({ y: (line.y1 + line.y2) / 2, x: line.x1, kind: 'block', tex: pieces[0].v });
      } else {
        elements.push({ y: (line.y1 + line.y2) / 2, x: line.x1, kind: 'line', text: joined.text });
      }
    } else {
      const r = await recognizeTextBox(src, W, H, line);
      let text = r.text;
      const ambiguous = !text || r.conf < 0.55 || mathRatio(text) > 0.25;
      if (ambiguous && lineH >= 12) {
        const tex = await recognizeFormulaBox(src, W, H, line);
        if (tex && looksLikeTex(tex)) {
          stats.formulas++;
          if (!text || mathRatio(text) > 0.25) {
            elements.push({ y: (line.y1 + line.y2) / 2, x: line.x1, kind: 'block', tex: tex });
            continue;
          }
        }
      }
      if (text) elements.push({ y: (line.y1 + line.y2) / 2, x: line.x1, kind: 'line', text: text });
    }
  }

  elements.sort(function (a, b) { return a.y - b.y || a.x - b.x; });
  let out = '';
  for (let i = 0; i < elements.length; i++) {
    const el = elements[i];
    if (el.kind === 'block') {
      if (out && !/\n\n$/.test(out)) out += '\n\n';
      out += '$$' + el.tex + '$$\n\n';
    } else {
      if (out && !/\n$/.test(out)) out += '\n';
      out += el.text + '\n';
    }
  }
  out = out.replace(/[ \t]+\n/g, '\n').replace(/\n{3,}/g, '\n\n').trim();
  return out;
}

/* =========================================================
 * 消息入口
 * ========================================================= */
self.onmessage = function (ev) {
  const msg = ev.data || {};
  const id = msg.id;
  if (msg.type === 'init') {
    ensureInit(function (pct) { post({ type: 'init-progress', id: id, percent: pct }); })
      .then(function () { post({ type: 'ready', id: id }); })
      .catch(function (e) {
        post({ type: 'error', id: id, message: (e && e.message) || String(e) });
      });
    return;
  }
  if (msg.type === 'recognize') {
    ensureInit(null).then(function () {
      const src = new Uint8ClampedArray(msg.rgba);
      const stats = { lines: 0, formulas: 0, formulaFails: 0 };
      return recognizePage(src, msg.width, msg.height, stats).then(function (markdown) {
        if (!markdown) throw new Error('未识别到文字');
        post({ type: 'result', id: id, markdown: markdown, stats: stats });
      });
    }).catch(function (e) {
      post({ type: 'error', id: id, message: (e && e.message) || String(e) });
    });
  }
};
