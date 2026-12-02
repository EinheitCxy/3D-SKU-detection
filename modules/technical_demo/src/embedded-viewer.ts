import { loadScenePackage } from '../../viewer_web/src/scene-package-loader';
import { loadSurfels } from '../../viewer_web/src/surfel-loader';
import { createViewerScene, type ViewerCameraView, type ViewerSceneController } from '../../viewer_web/src/scene';
import { scannerCaptureSide } from '../../viewer_web/src/capture-view';
import { createAreaMeasurementPanel, displayMeasurementText, manualMeasurementText } from '../../viewer_web/src/area-measurement-panel';
import type { ViewerBundle } from '../../viewer_web/src/bundle-loader';
import { COS_BASE, lidarSceneUrl, SAMPLE_SCENE, SAMPLE_TASK } from './demo-model.js';

const $ = (id: string) => document.getElementById(id)!;
let bundle: ViewerBundle | undefined;
let controller: ViewerSceneController | undefined;
let panel: ReturnType<typeof createAreaMeasurementPanel> | undefined;
let selection: string | null = null;
let measuring = false;
const params = new URLSearchParams(location.search);
const surfaceReview = location.pathname.startsWith('/surface-review/');
const repaired = surfaceReview && location.pathname !== '/surface-review/original';
const lidarId = surfaceReview ? null : params.get('lidar_scene');
document.body.classList.toggle('lidar-page', lidarId !== null);
const taskID = lidarId === null ? (surfaceReview ? SAMPLE_TASK : params.get('recognition_task_id') || SAMPLE_TASK) : `lidar:${lidarId}`;
const download = new AbortController();
const select = $('object-select') as HTMLSelectElement;
const emit = (type: string, data: unknown) => window.parent.postMessage({ source: 'retail-demo-viewer', type, data }, location.origin);

function reviewUrl(variant: 'original' | 'repaired', view?: ViewerCameraView) {
  const query = new URLSearchParams();
  if (selection) query.set('gid', selection);
  if (view) query.set('view', [...view.position, ...view.target].map(value => value.toFixed(6)).join(','));
  return '/surface-review/' + variant + (query.size ? '?' + query.toString() : '');
}

function readCameraView(): ViewerCameraView | undefined {
  const fields = params.get('view')?.split(',');
  if (fields?.length !== 6 || fields.some(field => !field || !Number.isFinite(Number(field)))) return;
  const [x, y, z, tx, ty, tz] = fields.map(Number);
  if (Math.hypot(x - tx, y - ty, z - tz) < 0.01) return;
  return { position: [x, y, z], target: [tx, ty, tz] };
}

function captureCameraView(extrinsic: number[][]): ViewerCameraView {
  // R|t is world-to-camera. Orbit around a point along this capture's optical axis.
  const center = (axis: number) => -extrinsic.reduce((value, row) => value + row[axis] * row[3], 0);
  const position: [number, number, number] = [center(0), center(1), center(2)];
  const [x, y, z] = extrinsic[2];
  return { position, target: [position[0] + 2 * x, position[1] + 2 * y, position[2] + 2 * z] };
}

function updateReviewLinks() {
  if (!surfaceReview) return;
  for (const variant of ['original', 'repaired'] as const) {
    ($('surface-' + variant) as HTMLAnchorElement).href = reviewUrl(variant);
  }
}

function choose(id: string | null, focus = false) {
  if (!controller || !bundle || measuring) return;
  if (id !== null && !Object.hasOwn(bundle.objects, id)) return;
  selection = id;
  controller.selectGlobalId(id);
  select.value = id ?? '';
  $('observations').replaceChildren();
  const object = id === null ? null : bundle.objects[id];
  $('selected-name').textContent = object ? `#${id} · ${object.ordered_skus[0]?.sku_name ?? '未分类'}` : '点击场景中的商品，查看跨帧观测';
  $('selection-detail').textContent = object ? `${object.observations.length} 次观测 · ${object.point_ranges.reduce((n, [a, b]) => n + b - a, 0).toLocaleString()} 个商品点` : '拖动旋转 · 滚轮缩放 · 点击高亮';
  if (object) for (const observation of object.observations) {
    const figure = document.createElement('figure');
    const img = document.createElement('img');
    img.src = bundle.resolveAssetUrl(observation.thumbnail);
    img.alt = `对象 ${id} 在帧 ${observation.image_id} 中的观测`;
    const caption = document.createElement('figcaption');
    caption.textContent = `帧 ${observation.image_id} / 对象 ${observation.object_id} · ${observation.removed ? '去重观测' : '计数保留'}`;
    figure.append(img, caption);
    $('observations').append(figure);
  }
  if (focus && id !== null) controller.focusGlobalId(id);
  updateReviewLinks();
  emit('selection', { id, observations: object?.observations.length ?? 0 });
}

function startArea() {
  if (!controller || !panel) return;
  const reason = controller.getAreaMeasurementAvailability();
  const toggle = panel.element.querySelector<HTMLButtonElement>('button')!;
  if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
  if (reason) return;
  controller.startAreaMeasurement();
}

select.addEventListener('change', () => choose(select.value || null));
$('focus-object').addEventListener('click', () => { if (selection) controller?.focusGlobalId(selection); });
$('clear-selection').addEventListener('click', () => choose(null));
for (const preset of ['fit', 'top', 'isometric'] as const) $('view-' + preset).addEventListener('click', () => controller?.setViewPreset(preset));
window.addEventListener('message', event => {
  if (event.origin !== location.origin || event.source !== window.parent || event.data?.source !== 'retail-demo') return;
  if (event.data.type === 'highlight') {
    if (measuring) controller?.stopAreaMeasurement();
    choose(String(event.data.id), true);
  }
  if (event.data.type === 'measure') startArea();
});

async function main() {
  const sceneUrl = lidarId !== null ? lidarSceneUrl(lidarId) : surfaceReview && !repaired ? '/surface-review/original.sfp' :
    taskID === SAMPLE_TASK ? SAMPLE_SCENE : `${COS_BASE}/${encodeURIComponent(taskID)}/scene.sfp`;
  const response = await fetch(sceneUrl, { signal: download.signal });
  if (!response.ok) throw new Error(`场景下载失败：HTTP ${response.status}`);
  $('load-status').textContent = '正在下载、解压场景与源照片…';
  bundle = await loadScenePackage(await response.blob());
  if (download.signal.aborted) { bundle.disposeAssets?.(); return; }
  $('load-status').textContent = '正在创建 Surfel 纹理与三维场景…';
  const surfels = await loadSurfels(bundle);
  if (download.signal.aborted) { surfels.textures.dispose(); surfels.depths.dispose(); return; }
  const texturedBundle = { ...bundle, surfels };
  const captureSide = scannerCaptureSide(texturedBundle);
  controller = createViewerScene($('canvas-host'), texturedBundle, {
    focusDisplay: taskID === SAMPLE_TASK || lidarId !== null,
    captureSide,
  });
  if (lidarId !== null) {
    const picker = $('view-capture') as HTMLSelectElement;
    const frames = surfels.metadata.frames;
    const cameraFor = (id: string | null) => frames.find(frame => String(frame.image_id) === id);
    for (const frame of frames) picker.add(new Option(`机位 ${frame.image_id}`, String(frame.image_id)));
    picker.hidden = false;
    picker.addEventListener('change', () => {
      const frame = cameraFor(picker.value);
      if (frame) controller?.setCameraView(captureCameraView(frame.extrinsic));
      picker.value = '';
    });
    const sharedView = readCameraView();
    const frame = cameraFor(params.get('frame'));
    if (sharedView) controller.setCameraView(sharedView);
    else if (frame || (!captureSide && bundle.manifest.scene_scope !== 'orbit_display' && bundle.manifest.display_footprint?.status !== 'estimated')) {
      controller.setCameraView(captureCameraView((frame ?? frames[0]).extrinsic));
    }
  }
  controller.setPointPickHandler(id => choose(id));
  for (const id of Object.keys(bundle.objects).sort((a, b) => Number(a) - Number(b))) {
    const option = document.createElement('option');
    option.value = id;
    option.textContent = `#${id} · ${bundle.objects[id].ordered_skus[0]?.sku_name ?? '未分类'}`;
    select.append(option);
  }
  panel = createAreaMeasurementPanel({
    ...controller,
    setAreaMeasurementHandler(handler) {
      controller!.setAreaMeasurementHandler(handler === null ? null : state => {
        handler(state);
        emit('area', { ...state, label: manualMeasurementText(state) });
      });
    },
  }, active => {
    measuring = active;
    for (const control of document.querySelectorAll<HTMLButtonElement | HTMLSelectElement>(
      '.scene-controls button, .scene-controls select',
    )) control.disabled = active;
    $('mode-hint').textContent = active ? '俯视圈选 · 点击顶点，Enter 闭合，Backspace 撤销，Esc 退出' : '点击高亮 · 拖动旋转 · 滚轮缩放';
  }, bundle.manifest.display_footprint);
  $('measure-tools').append(panel.element);
  if (surfaceReview) {
    document.body.classList.add('surface-review-page');
    document.title = repaired ? '5180 · 自动表面修复' : '5180 · 原始场景';
    $('surface-review').hidden = false;
    $('surface-' + (repaired ? 'repaired' : 'original')).setAttribute('aria-current', 'page');
    for (const variant of ['original', 'repaired'] as const) {
      const link = $('surface-' + variant) as HTMLAnchorElement;
      link.addEventListener('click', () => { link.href = reviewUrl(variant, controller?.getCameraView()); });
    }
    for (const id of ['310', '317', '346', '331', '333', '319', '315']) {
      if (!Object.hasOwn(bundle.objects, id)) continue;
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = '#' + id;
      button.addEventListener('click', () => choose(id, true));
      $('surface-examples').append(button);
    }
    const view = readCameraView();
    choose(params.get('gid') ?? '331', !view);
    if (view) controller.setCameraView(view);
    updateReviewLinks();
  }
  const objectLabel = bundle.manifest.scene_scope === 'orbit_display' ? '个可点选目标' : lidarId === null ? '对象' : '个跨帧检测目标';
  $('scene-counts').textContent = `${bundle.manifest.backend.toUpperCase()} · ${bundle.manifest.frame_count} 帧 · ${Object.keys(bundle.objects).length} ${objectLabel} · ${(bundle.pointCount / 1e6).toFixed(2)}M 点`;
  $('load-status').hidden = true;
  document.body.dataset.ready = 'true';
  const footprint = bundle.manifest.display_footprint;
  emit('ready', { taskID, frames: bundle.manifest.frame_count, objects: Object.keys(bundle.objects).length,
    measurement: controller.getAreaMeasurementAvailability(), footprintLabel: footprint ? displayMeasurementText(footprint) : '' });
}

main().catch(error => {
  if (download.signal.aborted) return;
  controller?.dispose(); bundle?.disposeAssets?.();
  $('load-status').className = 'load-error';
  $('load-status').textContent = `场景加载失败：${error.message}`;
  emit('error', error.message);
});
window.addEventListener('pagehide', () => {
  download.abort(); panel?.dispose(); controller?.dispose(); bundle?.disposeAssets?.();
});
