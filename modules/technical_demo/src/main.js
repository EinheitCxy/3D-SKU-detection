import { SAMPLE_TASK, COS_BASE, LIDAR_CATALOG, lidarSceneUrl, ROUTES, viewerUrl, requestExample, stages } from './demo-model.js';
import { createPipelineScene } from './pipeline-scene.js';

const $ = id => document.getElementById(id);
const params = new URLSearchParams(location.search);
const presentations = [
  { title: '沿货架，拍一段视频。', text: '连续的视角，记录整个场景。', badge: '42.9 s · 真实拍摄' },
  { title: '把不同视角，留下来。', text: '点击选择帧，打开原图看细节。', badge: '29 张 · 重建输入图片' },
  { title: '从商品区域，取出空间点。', text: '同一个商品：图片中的位置，三维中的形状。', badge: '70 个展示采样点' },
  { title: '三次观测，一个商品。', text: '帧 9、10、11，关联到同一个 Global ID。', badge: '跨帧匹配' },
  { title: '查看陈列边缘和商品。', text: '查看闭合轮廓、点击商品或圈选面积。', badge: '三维场景' },
];
let route = Object.hasOwn(ROUTES, params.get('route')) ? params.get('route') : 'promptda';
let activeStage = 0, selectedFrame = 9;
let taskID = params.get('taskID')?.trim() || SAMPLE_TASK;
let activeLidar, lidarCatalogRequested = false;
let sample, pipeline, viewerObserver, toastTimer;
let viewerLoaded = false, viewerReady = false, pendingHighlight = false;
let showingOutput = false, expanded = false, matched = false, objectOnly = true;

function updateSampleInfo() {
  const summary = sample ? `DA3 · ${sample.frames.length} 帧 · ${sample.objectCount} 对象` : '正在读取样例…';
  $('sample-summary').textContent = summary;
  $('sample-info').textContent = activeLidar ? `${activeLidar.label} · PromptDA · ${activeLidar.frames} 帧` :
    taskID === SAMPLE_TASK ? summary : `任务 ${taskID}`;
}

function toast(message) {
  clearTimeout(toastTimer); $('toast').textContent = message; $('toast').hidden = false;
  toastTimer = setTimeout(() => { $('toast').hidden = true; }, 4000);
}
function updateAddress() {
  const url = new URL(location.href);
  url.searchParams.set('taskID', taskID); url.searchParams.set('route', route);
  url.searchParams.set('step', String(activeStage + 1));
  history.replaceState(null, '', url);
}

const buttons = stages(route).map((stage, index) => {
  const button = document.createElement('button'); button.type = 'button'; button.id = `step-${index}`;
  button.setAttribute('role', 'tab'); button.setAttribute('aria-controls', 'stage-panel');
  const number = document.createElement('span'); number.className = 'step-number'; number.textContent = `0${index + 1}`;
  const name = document.createElement('span'); name.className = 'step-name'; name.textContent = stage.name;
  const english = document.createElement('small'); english.textContent = stage.en;
  button.append(number, name, english);
  button.addEventListener('click', () => selectStage(index));
  button.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? 4 : (index + (event.key === 'ArrowRight' ? 1 : 4)) % 5;
    selectStage(next); buttons[next].focus();
  });
  $('steps').append(button); return button;
});

function renderTechnicalDetails() {
  const stage = stages(route)[activeStage];
  $('stage-explanation').textContent = stage.text;
  $('stage-note').textContent = activeStage === 0
    ? '本片每隔 1.5 秒取一帧，共 29 帧。'
    : activeStage === 2 ? '橙点从本次 DA3 发布的商品几何中抽样。' : stage.note;
  $('stage-input').textContent = stage.input; $('stage-output').textContent = stage.output;
  $('stage-details').replaceChildren(...stage.details.map(text => { const li = document.createElement('li'); li.textContent = text; return li; }));
}
function selectStage(index) {
  if (!Number.isInteger(index) || index < 0 || index >= 5) return;
  if (index !== 0) $('scan-video').pause();
  if (expanded && index !== 4) setExpanded(false);
  if (index !== 4 && activeLidar) {
    clearLidarSelection();
    viewerLoaded = viewerReady = false;
    viewerObserver?.disconnect();
    $('viewer-frame').removeAttribute('src');
  }
  activeStage = index;
  buttons.forEach((button, i) => {
    button.setAttribute('aria-selected', String(i === index)); button.tabIndex = i === index ? 0 : -1;
    button.classList.toggle('completed', i < index); $(`media-${i}`).hidden = i !== index;
  });
  $('stage-panel').setAttribute('aria-labelledby', `step-${index}`);
  $('stage-en').textContent = stages(route)[index].en;
  $('stage-title').textContent = presentations[index].title;
  $('stage-text').textContent = presentations[index].text;
  $('stage-badge').textContent = presentations[index].badge;
  $('stage-count').textContent = `0${index + 1} / 05`;
  $('previous').disabled = index === 0; $('next').disabled = index === 4;
  $('next').textContent = index === 4 ? '已到最后一步' : `${stages(route)[index + 1].name} →`;
  $('technical-details').open = false;
  renderTechnicalDetails();
  if (index === 2 && sample && !pipeline) {
    try { pipeline = createPipelineScene($('pipeline-canvas'), sample); pipeline.setObjectOnly(objectOnly); }
    catch (error) { $('webgl-error').hidden = false; $('webgl-error').textContent = `点云无法显示：${error.message}`; }
  }
  pipeline?.setStage(index);
  if (index === 4) {
    loadLidarCatalog();
    if (!viewerLoaded) loadViewer();
  }
  updateAddress();
}
$('previous').addEventListener('click', () => selectStage(activeStage - 1));
$('next').addEventListener('click', () => selectStage(activeStage + 1));
$('video-to-frames').addEventListener('click', () => selectStage(1));
$('play-video').addEventListener('click', () => $('scan-video').play().catch(error => toast(`视频无法播放：${error.message}`)));
$('scan-video').addEventListener('play', () => { $('play-video').hidden = true; });
$('scan-video').addEventListener('pause', () => { $('play-video').hidden = false; });
$('scan-video').addEventListener('error', () => { $('play-video').hidden = true; toast('扫描视频加载失败，请检查媒体连接。'); });

function openImage(id) {
  const frame = sample?.frames[id]; if (!frame) return;
  $('dialog-image').src = `/sample/${frame.texture}`;
  $('dialog-image').alt = `FRAME ${id} 原图`;
  $('dialog-label').textContent = `FRAME ${String(id).padStart(2, '0')} · 重建源图片`;
  $('image-dialog').showModal();
}
$('close-image').addEventListener('click', () => $('image-dialog').close());
$('image-dialog').addEventListener('click', event => { if (event.target === $('image-dialog')) $('image-dialog').close(); });
function showFrame(index) {
  if (!sample) return;
  selectedFrame = Math.min(Math.max(index, 0), sample.frames.length - 1);
  const indices = [...new Set([Math.max(0, selectedFrame - 1), selectedFrame, Math.min(sample.frames.length - 1, selectedFrame + 1)])];
  $('image-gallery').replaceChildren(...indices.map(id => {
    const button = document.createElement('button'); button.className = `gallery-photo${id === selectedFrame ? ' current' : ''}`;
    button.setAttribute('aria-label', `打开帧 ${id} 原图`);
    const img = document.createElement('img'); img.src = `/sample/${sample.frames[id].texture}`; img.alt = `重建输入帧 ${id}`;
    const caption = document.createElement('span'); caption.textContent = `FRAME ${String(id).padStart(2, '0')}`;
    button.append(img, caption); button.addEventListener('click', () => openImage(id)); return button;
  }));
  $('frame-caption').textContent = `FRAME ${String(selectedFrame).padStart(2, '0')} / ${sample.frames.length - 1}`;
  $('frame-prev').disabled = selectedFrame === 0; $('frame-next').disabled = selectedFrame === sample.frames.length - 1;
  for (const button of $('filmstrip').children) button.setAttribute('aria-pressed', String(Number(button.dataset.frame) === selectedFrame));
  $('filmstrip').querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: 'nearest', inline: 'nearest' });
}
$('frame-prev').addEventListener('click', () => showFrame(selectedFrame - 1));
$('frame-next').addEventListener('click', () => showFrame(selectedFrame + 1));

function projection(observation, withPoints = true) {
  const frame = document.createElement('div'); frame.className = 'projection-frame';
  const img = document.createElement('img'); img.src = `/sample/${observation.texture}`;
  img.alt = `帧 ${observation.image_id} 中对象 #${sample.globalId} 的位置`; img.loading = 'lazy';
  frame.append(img);
  if (withPoints) {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', `0 0 ${observation.size.join(' ')}`); svg.setAttribute('aria-hidden', 'true');
    for (const [x, y] of observation.projected) {
      const circle = document.createElementNS(svg.namespaceURI, 'circle');
      circle.setAttribute('cx', x); circle.setAttribute('cy', y); circle.setAttribute('r', '8'); svg.append(circle);
    }
    frame.append(svg);
  }
  return frame;
}
function renderMedia(data) {
  const globalLabel = `#${data.globalId}`;
  $('sample-global-id').textContent = globalLabel;
  $('sample-crop-image').src = `/sample/${data.observations[0].thumbnail}`;
  $('sample-crop-image').alt = `对象 ${globalLabel} 的商品特写`;
  $('highlight-example').textContent = `定位 ${globalLabel}`;
  updateSampleInfo();
  for (const frame of data.frames) {
    const button = document.createElement('button'); button.dataset.frame = frame.id;
    button.setAttribute('aria-label', `选择帧 ${frame.id}`); button.setAttribute('aria-pressed', String(frame.id === selectedFrame));
    const img = document.createElement('img'); img.src = `/frames/frame-${String(frame.id).padStart(2, '0')}.jpg`; img.alt = ''; img.loading = 'lazy';
    const label = document.createElement('span'); label.textContent = String(frame.id).padStart(2, '0');
    button.append(img, label); button.addEventListener('click', () => showFrame(frame.id)); $('filmstrip').append(button);
  }
  showFrame(selectedFrame);
  $('sample-projection').append(projection(data.observations[0]));
  for (const observation of data.observations) {
    const card = document.createElement('figure'); card.className = 'observation-card';
    const head = document.createElement('figcaption'); head.textContent = `FRAME ${String(observation.image_id).padStart(2, '0')}`;
    const media = projection(observation);
    const crop = document.createElement('img'); crop.className = 'observation-thumb'; crop.src = `/sample/${observation.thumbnail}`;
    crop.alt = `帧 ${observation.image_id} 的商品特写`; crop.loading = 'lazy';
    const label = document.createElement('span'); label.className = 'object-label'; label.dataset.local = observation.object_id;
    label.textContent = `检测 ID ${observation.object_id}`;
    card.append(head, media, crop, label); $('observation-cards').append(card);
  }
}
$('isolate-points').addEventListener('click', () => {
  objectOnly = !objectOnly; pipeline?.setObjectOnly(objectOnly);
  $('isolate-points').setAttribute('aria-pressed', String(objectOnly));
  $('isolate-points').textContent = objectOnly ? '只看这个商品' : '查看整个场景';
  $('sample-count').textContent = objectOnly ? '70 POINTS' : 'SCENE + 70 POINTS';
});
$('reset-points').addEventListener('click', () => pipeline?.resetView());
$('match-toggle').addEventListener('click', () => {
  if (!sample) return;
  matched = !matched; $('media-3').classList.toggle('matched', matched);
  $('match-toggle').setAttribute('aria-pressed', String(matched));
  $('match-toggle').textContent = matched ? '查看关联前' : '关联同一个商品 →';
  const label = `GLOBAL ID ${sample.globalId}`;
  $('match-status').textContent = matched ? `已关联 · ${label}` : '3 次观测';
  $('match-result-count').textContent = matched ? '1' : '3';
  $('match-result-title').textContent = matched ? '个商品实例' : '次观测';
  $('match-result-subtitle').textContent = matched ? `${label} · 三张观测` : '从不同角度看到同一个商品';
  for (const badge of document.querySelectorAll('.object-label')) badge.textContent = matched ? label : `检测 ID ${badge.dataset.local}`;
});

function showCode() {
  const requestTaskID = taskID === SAMPLE_TASK ? '<Omnio taskID>' : taskID;
  const output = { global_skus: ['<含 global_id / is_deduplicated 的逐帧 SKU JSON>', '…'], scene_surfel_url: `${COS_BASE}/${requestTaskID === taskID ? encodeURIComponent(taskID) : requestTaskID}/scene.sfp`, scene_glb: $('export-glb').checked ? '<GLB bytes>' : null };
  $('code-example').textContent = JSON.stringify(showingOutput ? output : requestExample(requestTaskID, route, $('export-glb').checked), null, 2);
}
$('route').value = route;
$('route').addEventListener('change', () => { route = $('route').value; renderTechnicalDetails(); updateAddress(); showCode(); });
$('export-glb').addEventListener('change', showCode);
for (const [id, output] of [['input-tab', false], ['output-tab', true]]) $(id).addEventListener('click', () => {
  showingOutput = output; $('input-tab').setAttribute('aria-selected', String(!output)); $('output-tab').setAttribute('aria-selected', String(output));
  $('code-example').setAttribute('aria-labelledby', id); showCode();
});
let footprintLabel = '';
function clearLidarSelection() {
  if (!activeLidar) return;
  activeLidar.input.checked = false;
  activeLidar = undefined;
}
async function loadLidarCatalog() {
  if (lidarCatalogRequested) return;
  lidarCatalogRequested = true;
  try {
    const response = await fetch(LIDAR_CATALOG);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    const rows = data.scenes.map(scene => {
      lidarSceneUrl(scene.id);
      const row = document.createElement('label');
      const input = document.createElement('input');
      input.type = 'checkbox';
      input.autocomplete = 'off';
      const caption = document.createElement('span');
      caption.textContent = scene.label;
      const meta = document.createElement('small');
      meta.textContent = `${scene.frames} 帧 · ${(scene.bytes / (1024 ** 2)).toFixed(1)} MiB`;
      row.append(input, caption, meta);
      input.addEventListener('change', () => {
        const checked = input.checked;
        clearLidarSelection();
        if (checked) activeLidar = { ...scene, input };
        pendingHighlight = false;
        loadViewer();
      });
      return row;
    });
    $('lidar-options').replaceChildren(...rows);
    if (rows.length) $('lidar-gallery').hidden = $('open-lidar').hidden = false;
  } catch (error) {
    lidarCatalogRequested = false;
    if (error.message !== 'HTTP 404') toast(`LiDAR 场景列表读取失败：${error.message}`);
  }
}
function loadViewer() {
  let url;
  try {
    url = activeLidar ? `/viewer.html?lidar_scene=${activeLidar.id}` : viewerUrl(taskID, location.href);
  } catch (error) { toast(error.message); return; }
  viewerLoaded = true; viewerReady = false;
  $('viewer-status').textContent = '正在加载场景…';
  $('highlight-example').disabled = $('draw-area').disabled = true;
  footprintLabel = '';
  $('area-result').textContent = '水平测量';
  updateSampleInfo();
  $('taskID').value = taskID; viewerObserver?.disconnect();
  $('viewer-frame').src = url; $('open-viewer').href = url; updateAddress(); showCode();
}
$('viewer-frame').addEventListener('load', () => {
  if (!viewerLoaded) return;
  viewerObserver?.disconnect();
  try {
    const doc = $('viewer-frame').contentDocument;
    if (!doc) { $('viewer-status').textContent = '独立 Viewer · 加载状态见画面'; return; }
    const refresh = () => {
      if (doc.querySelector('.load-error') || doc.title === 'Error response') $('viewer-status').textContent = '场景加载失败 · 请检查连接后重试';
      else if (doc.body.dataset.ready === 'true') $('viewer-status').textContent = '真实场景已载入 · 点击商品，或绘制面积';
      else $('viewer-status').textContent = doc.querySelector('.loading-message')?.textContent ?? '正在加载场景…';
    };
    viewerObserver = new MutationObserver(refresh); viewerObserver.observe(doc.body, { subtree: true, childList: true, characterData: true }); refresh();
  } catch { $('viewer-status').textContent = '独立 Viewer · 加载状态见画面'; }
});
function sendViewer(type, data = {}) {
  if (viewerReady) $('viewer-frame').contentWindow.postMessage({ source: 'retail-demo', type, ...data }, location.origin);
}
function highlightExample() {
  if (sample) sendViewer('highlight', { id: sample.globalId });
}
window.addEventListener('message', event => {
  if (event.origin !== location.origin || event.source !== $('viewer-frame').contentWindow || event.data?.source !== 'retail-demo-viewer') return;
  const { type, data } = event.data;
  if (type === 'ready') {
    if (data.taskID !== (activeLidar ? `lidar:${activeLidar.id}` : taskID)) return;
    viewerReady = true; $('highlight-example').disabled = Boolean(activeLidar) || taskID !== SAMPLE_TASK;
    $('draw-area').disabled = data.measurement !== null; $('draw-area').title = data.measurement ?? '点两点测长度，闭合后计算面积和周长';
    footprintLabel = data.footprintLabel || (data.measurement ? '该场景不支持米制测量' : '水平测量');
    $('area-result').textContent = footprintLabel;
    if (pendingHighlight) { highlightExample(); pendingHighlight = false; }
  }
  if (type === 'area') {
    $('area-result').textContent = data.label || (data.active ? `${data.vertices.length} 个顶点 · 点两点测长度` : footprintLabel);
    $('highlight-example').disabled = Boolean(activeLidar) || data.active || taskID !== SAMPLE_TASK || !viewerReady;
  }
});
$('highlight-example').addEventListener('click', highlightExample);
$('inspect-match').addEventListener('click', () => {
  if (activeLidar || taskID !== SAMPLE_TASK) { clearLidarSelection(); taskID = SAMPLE_TASK; viewerLoaded = false; viewerReady = false; }
  pendingHighlight = true; selectStage(4);
  if (viewerReady) { highlightExample(); pendingHighlight = false; }
});
$('draw-area').addEventListener('click', () => sendViewer('measure'));
$('open-lidar').addEventListener('click', () => { selectStage(4); $('lidar-gallery').open = true; });
$('task-form').addEventListener('submit', event => { event.preventDefault(); const value = $('taskID').value.trim(); if (!value) return; clearLidarSelection(); taskID = value; pendingHighlight = false; loadViewer(); });
$('reset-sample').addEventListener('click', () => { clearLidarSelection(); taskID = SAMPLE_TASK; pendingHighlight = false; loadViewer(); });
function setExpanded(value) {
  expanded = value; $('viewer').classList.toggle('expanded', value); document.body.classList.toggle('viewer-expanded', value);
  $('expand-viewer').textContent = value ? '返回 ✕' : '放大 ⤢'; $('expand-viewer').setAttribute('aria-pressed', String(value));
}
$('expand-viewer').addEventListener('click', () => setExpanded(!expanded));
window.addEventListener('keydown', event => { if (event.key === 'Escape') setExpanded(false); });
$('share').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(location.href); toast('演示链接已复制，包含当前步骤与任务。'); }
  catch { toast('请复制地址栏中的演示链接。'); }
});
$('open-profiling').addEventListener('click', () => { $('profiling').open = true; });
const profileTabs = [...document.querySelectorAll('[data-profile]')];
function showProfile(button) {
  for (const tab of profileTabs) {
    const active = button === tab; tab.setAttribute('aria-selected', String(active)); tab.tabIndex = active ? 0 : -1;
    $(`profile-${tab.dataset.profile}`).hidden = !active;
  }
}
profileTabs.forEach((button, index) => {
  button.addEventListener('click', () => showProfile(button));
  button.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault(); const next = event.key === 'Home' ? 0 : event.key === 'End' ? 2 : (index + (event.key === 'ArrowRight' ? 1 : 2)) % 3;
    showProfile(profileTabs[next]); profileTabs[next].focus();
  });
});
window.addEventListener('pagehide', () => { $('scan-video').pause(); viewerObserver?.disconnect(); pipeline?.dispose(); });
showCode();
const initialStep = Number(params.get('step') || '1');
selectStage(Number.isInteger(initialStep) && initialStep >= 1 && initialStep <= 5 ? initialStep - 1 : 0);
loadLidarCatalog();
fetch('/sample.json').then(async response => {
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  sample = await response.json(); renderMedia(sample);
  if (activeStage === 2) selectStage(2);
}).catch(error => toast(`样例图片与点数据加载失败：${error.message}`));
