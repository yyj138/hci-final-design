/* CIFAR-100 图像分类页面逻辑 */
(() => {
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('fileInput');
  const dropEmpty = document.getElementById('dropEmpty');
  const dropPreview = document.getElementById('dropPreview');
  const previewImg = document.getElementById('previewImg');
  const btnPick = document.getElementById('btnPick');
  const btnSample = document.getElementById('btnSample');
  const btnClassify = document.getElementById('btnClassify');
  const statusEl = document.getElementById('classifyStatus');
  const trueLabelEl = document.getElementById('trueLabel');
  const top1Name = document.getElementById('top1Name');
  const top1Prob = document.getElementById('top1Prob');
  const probList = document.getElementById('probList');

  const state = { pending: null, busy: false };

  function setStatus(text, isError = false) {
    statusEl.textContent = text;
    statusEl.classList.toggle('error', isError);
  }

  function clearResult() {
    top1Name.textContent = '—';
    top1Prob.textContent = '';
    probList.innerHTML = '<p class="empty-tip">分类后这里会显示 Top-5 类别的概率条形图。</p>';
  }

  function showPreview(src) {
    previewImg.onload = () => {
      previewImg.classList.toggle('pixel', previewImg.naturalWidth <= 64);
    };
    previewImg.src = src;
    dropEmpty.hidden = true;
    dropPreview.hidden = false;
  }

  function acceptFile(file) {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setStatus('请选择图片文件（JPG / PNG / WEBP）', true);
      return;
    }
    state.pending = { type: 'file', file, trueLabel: '' };
    trueLabelEl.textContent = '';
    showPreview(URL.createObjectURL(file));
    clearResult();
    btnClassify.disabled = false;
    setStatus(`已选择：${file.name}，点击“开始分类”`);
  }

  fileInput.addEventListener('change', () => acceptFile(fileInput.files[0]));
  btnPick.addEventListener('click', (e) => { e.stopPropagation(); fileInput.value = ''; fileInput.click(); });
  dropzone.addEventListener('click', () => { fileInput.value = ''; fileInput.click(); });

  ['dragenter', 'dragover'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  }));
  ['dragleave', 'drop'].forEach((ev) => dropzone.addEventListener(ev, (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
  }));
  dropzone.addEventListener('drop', (e) => acceptFile(e.dataTransfer.files[0]));

  btnSample.addEventListener('click', async (e) => {
    e.stopPropagation();
    btnSample.disabled = true;
    setStatus('正在抽取测试集样本…');
    try {
      const resp = await fetch('/api/sample');
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '抽取样本失败');
      state.pending = { type: 'base64', data: data.image, trueLabel: data.name };
      showPreview(data.image);
      clearResult();
      trueLabelEl.textContent = `真实标签：${data.name}`;
      btnClassify.disabled = false;
      setStatus('已抽取 CIFAR-100 测试集样本，点击“开始分类”');
    } catch (err) {
      setStatus(err.message || '抽取样本失败', true);
    } finally {
      btnSample.disabled = false;
    }
  });

  function renderResult(data, ms) {
    const top = data.top5[0];
    top1Name.textContent = top.name;
    top1Prob.textContent = `置信度 ${(top.prob * 100).toFixed(1)}%`;

    if (state.pending.trueLabel) {
      const hit = state.pending.trueLabel === top.name;
      trueLabelEl.textContent = `真实标签：${state.pending.trueLabel} · ${hit ? '预测正确' : '预测错误'}`;
      trueLabelEl.style.color = hit ? 'var(--ok)' : '#dc2626';
      trueLabelEl.style.fontWeight = '600';
    }

    probList.innerHTML = '';
    data.top5.forEach((item, i) => {
      const row = document.createElement('div');
      row.className = `prob-row${i === 0 ? ' top1' : ''}`;
      row.style.animationDelay = `${i * 50}ms`;

      const head = document.createElement('div');
      head.className = 'prob-head';
      const left = document.createElement('span');
      const rank = document.createElement('span');
      rank.className = 'prob-rank';
      rank.textContent = `#${i + 1}`;
      const name = document.createElement('span');
      name.className = 'prob-name';
      name.textContent = item.name;
      left.append(rank, name);
      const val = document.createElement('span');
      val.className = 'prob-val';
      val.textContent = `${(item.prob * 100).toFixed(2)}%`;
      head.append(left, val);

      const track = document.createElement('div');
      track.className = 'prob-track';
      const fill = document.createElement('i');
      fill.style.width = `${Math.max(1, item.prob * 100).toFixed(1)}%`;
      track.appendChild(fill);

      row.append(head, track);
      probList.appendChild(row);
    });
    setStatus(`分类完成 · 用时 ${Math.round(ms)} ms`);
  }

  btnClassify.addEventListener('click', async () => {
    if (state.busy || !state.pending) return;
    state.busy = true;
    const original = btnClassify.innerHTML;
    btnClassify.disabled = true;
    btnClassify.textContent = '分类中…';
    setStatus('LeNet-5 正在推理…');

    const t0 = performance.now();
    try {
      let resp;
      if (state.pending.type === 'file') {
        const fd = new FormData();
        fd.append('file', state.pending.file);
        resp = await fetch('/api/classify', { method: 'POST', body: fd });
      } else {
        resp = await fetch('/api/classify', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: state.pending.data }),
        });
      }
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || '分类失败');
      renderResult(data, performance.now() - t0);
    } catch (err) {
      setStatus(err.message || '请求失败，请检查服务是否已启动', true);
    } finally {
      state.busy = false;
      btnClassify.disabled = false;
      btnClassify.innerHTML = original;
    }
  });
})();