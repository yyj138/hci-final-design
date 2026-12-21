/* 手写多数字识别画板：三层画布（网格背景 / 笔迹 / 识别框覆盖层） */
(() => {
  const W = 960, H = 560;
  const DPR = Math.max(1, Math.min(window.devicePixelRatio || 1, 2));

  const drawCanvas = document.getElementById('drawCanvas');
  const bgCanvas = document.getElementById('bgCanvas');
  const overlayCanvas = document.getElementById('overlayCanvas');
  const hint = document.getElementById('canvasHint');
  const sizeSlider = document.getElementById('sizeSlider');
  const sizeValue = document.getElementById('sizeValue');
  const btnEraser = document.getElementById('btnEraser');
  const btnUndo = document.getElementById('btnUndo');
  const btnClear = document.getElementById('btnClear');
  const btnRecognize = document.getElementById('btnRecognize');
  const resultText = document.getElementById('resultText');
  const resultCount = document.getElementById('resultCount');
  const digitList = document.getElementById('digitList');
  const statusEl = document.getElementById('boardStatus');

  const ctx = drawCanvas.getContext('2d');
  const bctx = bgCanvas.getContext('2d');
  const octx = overlayCanvas.getContext('2d');

  for (const [canvas, c] of [[drawCanvas, ctx], [bgCanvas, bctx], [overlayCanvas, octx]]) {
    canvas.width = W * DPR;
    canvas.height = H * DPR;
    c.setTransform(DPR, 0, 0, DPR, 0, 0);
  }

  const state = { strokes: [], current: null, tool: 'pen', color: '#1f2937', size: 10, busy: false };
  const PALETTE = ['#3056d3', '#0f9d76', '#d97706', '#dc2626', '#7c3aed', '#0891b2', '#be185d', '#4d7c0f'];

  /* ---------- 背景网格与书写参考线 ---------- */
  function drawBackground() {
    bctx.clearRect(0, 0, W, H);
    bctx.fillStyle = '#ffffff';
    bctx.fillRect(0, 0, W, H);
    bctx.fillStyle = '#dfe6f2';
    for (let y = 16; y < H; y += 22) {
      for (let x = 16; x < W; x += 22) {
        bctx.beginPath();
        bctx.arc(x, y, 1.05, 0, Math.PI * 2);
        bctx.fill();
      }
    }
    bctx.save();
    bctx.strokeStyle = '#e6ecf6';
    bctx.lineWidth = 1.5;
    bctx.setLineDash([8, 8]);
    bctx.beginPath();
    bctx.moveTo(24, H * 0.74);
    bctx.lineTo(W - 24, H * 0.74);
    bctx.stroke();
    bctx.restore();
  }

  /* ---------- 笔迹渲染 ---------- */
  function paintStroke(c, s, flatten) {
    if (!s.points.length) return;
    const width = s.tool === 'eraser' ? s.size * 2.4 : s.size;
    c.save();
    c.lineCap = 'round';
    c.lineJoin = 'round';
    if (s.tool === 'eraser') {
      if (flatten) {
        c.strokeStyle = '#ffffff';
        c.fillStyle = '#ffffff';
      } else {
        c.globalCompositeOperation = 'destination-out';
        c.strokeStyle = 'rgba(0,0,0,1)';
        c.fillStyle = 'rgba(0,0,0,1)';
      }
    } else {
      c.strokeStyle = s.color;
      c.fillStyle = s.color;
    }
    c.lineWidth = width;

    const pts = s.points;
    if (pts.length === 1) {
      c.beginPath();
      c.arc(pts[0].x, pts[0].y, width / 2, 0, Math.PI * 2);
      c.fill();
    } else {
      c.beginPath();
      c.moveTo(pts[0].x, pts[0].y);
      for (let i = 1; i < pts.length - 1; i++) {
        const mx = (pts[i].x + pts[i + 1].x) / 2;
        const my = (pts[i].y + pts[i + 1].y) / 2;
        c.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
      }
      const last = pts[pts.length - 1];
      c.lineTo(last.x, last.y);
      c.stroke();
    }
    c.restore();
  }

  function redraw() {
    ctx.clearRect(0, 0, W, H);
    for (const s of state.strokes) paintStroke(ctx, s, false);
  }

  function exportImage() {
    const c = document.createElement('canvas');
    c.width = W;
    c.height = H;
    const x = c.getContext('2d');
    x.fillStyle = '#ffffff';
    x.fillRect(0, 0, W, H);
    for (const s of state.strokes) paintStroke(x, s, true);
    return c.toDataURL('image/png');
  }

  /* ---------- 指针事件 ---------- */
  function toCanvasPos(e) {
    const rect = drawCanvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) * W) / rect.width,
      y: ((e.clientY - rect.top) * H) / rect.height,
    };
  }

  drawCanvas.addEventListener('pointerdown', (e) => {
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    drawCanvas.setPointerCapture(e.pointerId);
    state.current = { tool: state.tool, color: state.color, size: state.size, points: [toCanvasPos(e)] };
    state.strokes.push(state.current);
    hint.classList.add('hide');
    clearOverlay();
    setStatus('书写中…');
    redraw();
  });

  drawCanvas.addEventListener('pointermove', (e) => {
    if (!state.current) return;
    const p = toCanvasPos(e);
    const pts = state.current.points;
    const last = pts[pts.length - 1];
    if (Math.hypot(p.x - last.x, p.y - last.y) < 1.2) return;
    pts.push(p);
    redraw();
  });

  const endStroke = (e) => {
    if (!state.current) return;
    if (e && e.pointerId !== undefined) {
      try { drawCanvas.releasePointerCapture(e.pointerId); } catch (_) { /* ignore */ }
    }
    state.current = null;
    if (state.strokes.length) setStatus('已修改，点击“识别数字”更新结果');
  };
  drawCanvas.addEventListener('pointerup', endStroke);
  drawCanvas.addEventListener('pointercancel', endStroke);

  /* ---------- 工具栏 ---------- */
  document.querySelectorAll('.swatch').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.swatch').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.color = btn.dataset.color;
      if (state.tool === 'eraser') toggleEraser(false);
    });
  });

  sizeSlider.addEventListener('input', () => {
    state.size = Number(sizeSlider.value);
    sizeValue.textContent = sizeSlider.value;
  });

  function toggleEraser(force) {
    state.tool = force === undefined ? (state.tool === 'pen' ? 'eraser' : 'pen') : (force ? 'eraser' : 'pen');
    btnEraser.classList.toggle('on', state.tool === 'eraser');
    drawCanvas.style.cursor = state.tool === 'eraser' ? 'cell' : 'crosshair';
  }
  btnEraser.addEventListener('click', () => toggleEraser());

  btnUndo.addEventListener('click', () => {
    if (!state.strokes.length) return;
    state.strokes.pop();
    clearOverlay();
    redraw();
    if (!state.strokes.length) hint.classList.remove('hide');
    setStatus(state.strokes.length ? '已撤销最后一笔' : '画板已清空');
  });

  btnClear.addEventListener('click', () => {
    if (!state.strokes.length) return;
    state.strokes = [];
    state.current = null;
    clearOverlay();
    redraw();
    hint.classList.remove('hide');
    resetResult();
    setStatus('画板已清空');
  });

  window.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      btnUndo.click();
    }
  });

  /* ---------- 结果显示 ---------- */
  function setStatus(text, isError = false) {
    statusEl.textContent = text;
    statusEl.classList.toggle('error', isError);
  }

  function clearOverlay() {
    octx.clearRect(0, 0, W, H);
  }

  function resetResult() {
    resultText.textContent = '—';
    resultCount.textContent = '0 位';
    digitList.innerHTML = '<p class="empty-tip">识别后这里会显示每一位数字的置信度与模型输入预览。</p>';
  }

  function roundRect(c, x, y, w, h, r) {
    c.beginPath();
    c.moveTo(x + r, y);
    c.arcTo(x + w, y, x + w, y + h, r);
    c.arcTo(x + w, y + h, x, y + h, r);
    c.arcTo(x, y + h, x, y, r);
    c.arcTo(x, y, x + w, y, r);
    c.closePath();
  }

  function drawOverlay(digits) {
    clearOverlay();
    digits.forEach((d, i) => {
      const [x, y, w, h] = d.box;
      const color = PALETTE[i % PALETTE.length];
      const pad = 8;
      octx.save();
      octx.strokeStyle = color;
      octx.lineWidth = 2.5;
      roundRect(octx, x - pad, y - pad, w + pad * 2, h + pad * 2, 8);
      octx.stroke();

      const label = `${d.digit}`;
      octx.font = 'bold 18px Consolas, "JetBrains Mono", monospace';
      const tw = octx.measureText(label).width + 14;
      const ly = y - pad - 26 < 0 ? y + h + pad + 6 : y - pad - 26;
      octx.fillStyle = color;
      roundRect(octx, x - pad, ly, tw, 24, 6);
      octx.fill();
      octx.fillStyle = '#ffffff';
      octx.textBaseline = 'middle';
      octx.fillText(label, x - pad + 7, ly + 12.5);
      octx.restore();
    });
  }

  function renderResult(data, ms) {
    resultText.textContent = data.result;
    resultCount.textContent = `${data.count} 位`;
    drawOverlay(data.digits);

    digitList.innerHTML = '';
    data.digits.forEach((d, i) => {
      const item = document.createElement('div');
      item.className = 'digit-item';
      item.style.animationDelay = `${i * 40}ms`;

      const img = document.createElement('img');
      img.className = 'digit-thumb';
      img.src = d.thumb;
      img.alt = `第 ${i + 1} 位输入预览`;

      const main = document.createElement('div');
      main.className = 'digit-main';
      const top = document.createElement('div');
      top.className = 'digit-top';
      const idx = document.createElement('span');
      idx.className = 'digit-index';
      idx.textContent = `第 ${i + 1} 位`;
      const val = document.createElement('span');
      val.className = 'digit-value';
      val.textContent = d.digit;
      top.append(idx, val);
      const bar = document.createElement('div');
      bar.className = 'digit-bar';
      const fill = document.createElement('i');
      fill.style.width = `${Math.min(100, d.prob * 100).toFixed(1)}%`;
      bar.appendChild(fill);
      main.append(top, bar);

      const prob = document.createElement('span');
      prob.className = 'digit-prob';
      prob.textContent = `${(d.prob * 100).toFixed(1)}%`;

      item.append(img, main, prob);
      digitList.appendChild(item);
    });
    setStatus(`识别完成 · 共 ${data.count} 位 · 用时 ${Math.round(ms)} ms`);
  }

  async function recognize() {
    if (state.busy) return;
    if (!state.strokes.length) {
      setStatus('画板是空的，请先写几个数字', true);
      return;
    }
    state.busy = true;
    const original = btnRecognize.innerHTML;
    btnRecognize.classList.add('loading');
    btnRecognize.textContent = '识别中…';
    setStatus('正在分割并识别…');

    const t0 = performance.now();
    try {
      const resp = await fetch('/api/recognize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: exportImage() }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '识别失败');
      if (!data.count) {
        resetResult();
        clearOverlay();
        setStatus(data.message || '没有检测到数字', true);
      } else {
        renderResult(data, performance.now() - t0);
      }
    } catch (err) {
      setStatus(err.message || '请求失败，请检查服务是否已启动', true);
    } finally {
      state.busy = false;
      btnRecognize.classList.remove('loading');
      btnRecognize.innerHTML = original;
    }
  }

  btnRecognize.addEventListener('click', recognize);

  drawBackground();
})();