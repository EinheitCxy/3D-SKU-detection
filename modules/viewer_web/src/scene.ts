import {
  ACESFilmicToneMapping,
  AxesHelper,
  Box3,
  BufferGeometry,
  Color,
  DynamicDrawUsage,
  Float32BufferAttribute,
  Fog,
  Group,
  Int8BufferAttribute,
  Matrix3,
  Matrix4,
  OrthographicCamera,
  PerspectiveCamera,
  Plane,
  Points,
  Raycaster,
  Scene,
  ShaderMaterial,
  SRGBColorSpace,
  UniformsLib,
  UniformsUtils,
  Uint8BufferAttribute,
  Vector2,
  Vector3,
  WebGLRenderer,
} from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { createSurfelRenderer } from "./surfel-renderer";
import { captureViewFit, scannerCaptureSide } from "./capture-view";
export { captureSideDirection } from "./capture-view";
import { createRenderLoop } from "./render-loop";
import type { ViewerBundle } from "./bundle-loader";
import type { ObjectIndex } from "./contracts";
import type { Manifest } from "./contracts";
import { AreaMeasurement, type AreaPoint, type AreaMeasurementState } from "./area-measurement";
import { createDisplayFootprintOverlay } from "./display-footprint";
import { POINTS_LAYER, createViewerPipeline } from "./edl";
import { focusedCameraPosition } from "./focus";
import {
  applyVisibilityUpdates,
  buildPointRangeLookup,
  buildVisibilityDelta,
  firstVisiblePointGlobalId,
} from "./point-picking";
import { cachedSelectionBox } from "./selection-bounds";
import {
  applySelectionColors,
  mergePointRanges,
  queueSelectionAttributeUpdates,
  type PointRange,
} from "./selection-colors";

const CLICK_THRESHOLD_PX = 6;
const MIN_POINT_SIZE = 0.004;
const MAX_POINT_SIZE = 0.07;
export const DEFAULT_POINT_SIZE = MIN_POINT_SIZE;
export const DEFAULT_SURFEL_SIZE = MIN_POINT_SIZE;
const MAX_SPLAT_PIXELS = 64;
const FOG_NEAR_RADII = 1;
const FOG_FAR_RADII = 8;
const LIGHT_DIRECTION = new Vector3(0.45, 0.75, 0.5).normalize();
const VIEW_TRANSITION_MS = 420;
const SELECTION_BOX_PADDING_RATIO = 0.02;

export interface ViewerCameraView {
  readonly position: readonly [number, number, number];
  readonly target: readonly [number, number, number];
}

export interface ViewerSceneController {
  getAreaMeasurementAvailability(): string | null;
  startAreaMeasurement(): void;
  stopAreaMeasurement(): void;
  closeAreaMeasurement(): void;
  undoAreaMeasurement(): void;
  clearAreaMeasurement(): void;
  setAreaMeasurementHandler(handler: ((state: AreaMeasurementState) => void) | null): void;
  setDisplayOutlineOnly(enabled: boolean): void;
  setRenderMode(mode: "points" | "surfel"): void;
  setSourceSelection(enabled: boolean): void;
  selectGlobalId(globalId: string | null): void;
  selectGlobalIds(globalIds: ReadonlySet<string>): void;
  focusGlobalId(globalId: string): void;
  setPointSize(pointSize: number): void;
  getPointSize(): number;
  setVisibleGlobalIds(ids: ReadonlySet<string>): void;
  setViewPreset(preset: "fit" | "top" | "isometric"): void;
  getCameraView(): ViewerCameraView;
  setCameraView(view: ViewerCameraView): void;
  setPointPickHandler(handler: ((globalId: string) => void) | null): void;
  dispose(): void;
}

export interface PointPointerPress {
  readonly pointerId: number;
  readonly clientX: number;
  readonly clientY: number;
}

export interface PointPointerRelease extends PointPointerPress {
  readonly button: number;
  readonly isPrimary: boolean;
}

interface FocusAnimation {
  readonly startedAt: number;
  readonly durationMs: number;
  readonly fromPosition: Vector3;
  readonly toPosition: Vector3;
  readonly fromTarget: Vector3;
  readonly toTarget: Vector3;
}

export function isPointClickRelease(press: PointPointerPress | null, release: PointPointerRelease): boolean {
  return press !== null
    && release.isPrimary
    && release.button === 0
    && release.pointerId === press.pointerId
    && Math.hypot(release.clientX - press.clientX, release.clientY - press.clientY) <= CLICK_THRESHOLD_PX;
}

export function selectionRangesForGlobalIds(objects: ObjectIndex, globalIds: ReadonlySet<string>): readonly PointRange[] {
  return [...globalIds]
    .flatMap((globalId) => objects[globalId]?.point_ranges ?? [])
    .filter(([start, end]) => end > start)
    .sort((left, right) => left[0] - right[0] || left[1] - right[1]);
}

export function viewPresetDirection(preset: "fit" | "top" | "isometric"): Vector3 {
  if (preset === "top") return new Vector3(0, 1, 0);
  if (preset === "isometric") return new Vector3(1, Math.SQRT2, 1).normalize();
  return new Vector3(0, 0, 1);
}

export function areaMeasurementAvailability(manifest: Manifest): string | null {
  if (!manifest.measurement || manifest.measurement.coordinate_unit !== "m") {
    return "此数据包缺少米制尺度信息，请重新导出支持面积测量的数据包。";
  }
  if (manifest.measurement.orientation_status !== "fitted") {
    return "此数据包尚未确定水平方向，无法测量水平占地面积。";
  }
  const m = manifest.world_to_view;
  const rows = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
  const rigid = rows.every((row, i) => rows.every((other, j) =>
    Math.abs(row.reduce((sum, value, k) => sum + value * other[k], 0) - (i === j ? 1 : 0)) < 1e-5));
  const matrix = new Matrix4().fromArray(m).transpose();
  if (!rigid || Math.abs(matrix.determinant() - 1) > 1e-5
    || m.slice(12).some((value, i) => Math.abs(value - (i === 3 ? 1 : 0)) > 1e-8)) {
    return "场景变换含缩放或畸变，无法直接按平方米测量。";
  }
  return null;
}

export function horizontalPointAtNdc(camera: OrthographicCamera, x: number, y: number, height: number): AreaPoint | null {
  const raycaster = new Raycaster();
  raycaster.setFromCamera(new Vector2(x, y), camera);
  const hit = raycaster.ray.intersectPlane(new Plane(new Vector3(0, 1, 0), -height), new Vector3());
  return hit === null ? null : [hit.x, hit.z];
}

export function createViewerScene(
  container: HTMLElement,
  bundle: ViewerBundle,
  { focusDisplay = false, captureSide = scannerCaptureSide(bundle),
    limitSourceAngle = captureSide !== null || bundle.manifest.scene_scope === "orbit_display" }: {
    focusDisplay?: boolean; captureSide?: Vector3 | null; limitSourceAngle?: boolean;
  } = {},
): ViewerSceneController {
  const scene = new Scene();
  const background = new Color("#ffffff");
  scene.background = background;
  const perspectiveCamera = new PerspectiveCamera(50, 1, 0.01, 10000);
  const measurementCamera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 10000);
  measurementCamera.up.set(0, 0, -1);
  let camera: PerspectiveCamera | OrthographicCamera = perspectiveCamera;
  const renderer = new WebGLRenderer({
    antialias: true,
    powerPreference: "high-performance",
  });
  renderer.outputColorSpace = SRGBColorSpace;
  renderer.toneMapping = ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.setClearColor(background);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  container.append(renderer.domElement);

  const perspectiveControls = new OrbitControls(perspectiveCamera, renderer.domElement);
  perspectiveControls.enableDamping = true;
  perspectiveControls.screenSpacePanning = true;
  const measurementControls = new OrbitControls(measurementCamera, renderer.domElement);
  measurementControls.enableRotate = false;
  measurementControls.enableDamping = false;
  measurementControls.screenSpacePanning = true;
  measurementControls.enabled = false;
  let controls: OrbitControls<PerspectiveCamera> | OrbitControls<OrthographicCamera> = perspectiveControls;
  const measurement = new AreaMeasurement();
  let measurementHandler: ((state: AreaMeasurementState) => void) | null = null;
  let measurementHover: AreaPoint | null = null;
  const overlay = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  overlay.classList.add("area-measurement-overlay");
  overlay.setAttribute("aria-hidden", "true");
  container.append(overlay);
  renderer.domElement.tabIndex = 0;
  renderer.domElement.setAttribute("aria-label", "三维场景；圈选时按 Enter 闭合，Backspace 撤销，Escape 退出");
  const worldGroup = new Group();
  const w2v = bundle.manifest.world_to_view;
  worldGroup.matrix.set(
    w2v[0], w2v[1], w2v[2], w2v[3], w2v[4], w2v[5], w2v[6], w2v[7],
    w2v[8], w2v[9], w2v[10], w2v[11], w2v[12], w2v[13], w2v[14], w2v[15],
  );
  worldGroup.matrixAutoUpdate = false;
  scene.add(worldGroup);
  const viewToWorld = worldGroup.matrix.clone().invert();

  let renderMode: "points" | "surfel" = bundle.surfels ? "surfel" : "points";
  let points: Points | null = null;
  let pointMaterial: ShaderMaterial | undefined;
  let pointColorAttribute: Uint8BufferAttribute | undefined;
  const pointVisibilityAttribute = new Uint8BufferAttribute(
    new Uint8Array(bundle.pointCount).fill(1), 1,
  ).setUsage(DynamicDrawUsage);
  const surfels = bundle.surfels ? createSurfelRenderer(renderer, camera, bundle, worldGroup.matrix,
    pointVisibilityAttribute, { limitSourceAngle }) : null;
  const bounds = bundle.manifest.display_bounds;
  const box = new Box3(
    new Vector3(bounds[0], bounds[1], bounds[2]),
    new Vector3(bounds[3], bounds[4], bounds[5]),
  );
  const worldBox = box.clone().applyMatrix4(worldGroup.matrix);
  const sceneCenter = worldBox.getCenter(new Vector3());
  const footprint = bundle.manifest.display_footprint;
  const footprintOverlay = createDisplayFootprintOverlay(footprint);
  const footprintY = footprint?.plane_y;
  const displayBounds = focusDisplay && footprint && footprintY !== undefined
    ? new Box3().setFromPoints(footprint.outline_xz.map(([x, z]) => new Vector3(x, footprintY, z)))
    : null;
  const measurementY = footprintY ?? sceneCenter.y;
  let displayOutlineOnly = false;
  const sceneSpan = Math.max(worldBox.getSize(new Vector3()).length(), 1);
  const sceneRadius = Math.max(sceneSpan * 0.5, 1);
  let measurementHeight = sceneSpan;
  worldGroup.add(new AxesHelper(sceneSpan * 0.2));
  camera.far = Math.max(sceneRadius * 20, 100);
  measurementCamera.far = camera.far;
  camera.updateProjectionMatrix();
  scene.fog = new Fog(background, sceneRadius * FOG_NEAR_RADII, sceneRadius * FOG_FAR_RADII);
  let pipeline: ReturnType<typeof createViewerPipeline> | null = null;

  let selectedGlobalIdForCamera: string | null = null;
  let pickHandler: ((globalId: string) => void) | null = null;
  let visibleGlobalIds = new Set(Object.keys(bundle.objects));
  let previousVisibleGlobalIds = new Set(visibleGlobalIds);
  let primaryPointerPress: PointPointerPress | null = null;
  let focusAnimation: FocusAnimation | null = null;
  const renderLoop = createRenderLoop(animate);
  controls.addEventListener("change", renderLoop.request);
  measurementControls.addEventListener("change", renderLoop.request);
  let previousTintedRanges: readonly PointRange[] = [];
  const pointSizes = { points: DEFAULT_POINT_SIZE, surfel: DEFAULT_SURFEL_SIZE };
  let currentPointSize = pointSizes[renderMode];
  surfels?.setRadius(pointSizes.surfel);
  const pointRangeLookup = buildPointRangeLookup(bundle.objects);
  const selectionBoxCache = new Map<string, Box3 | null>();
  const raycaster = new Raycaster();
  raycaster.layers.enable(POINTS_LAYER);
  const pointer = new Vector2();
  const updateRaycasterThreshold = () => {
    raycaster.params.Points.threshold = currentPointSize * sceneSpan;
  };
  updateRaycasterThreshold();

  const resize = () => {
    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);
    perspectiveCamera.aspect = width / height;
    perspectiveCamera.updateProjectionMatrix();
    measurementCamera.left = -measurementHeight * width / height / 2;
    measurementCamera.right = -measurementCamera.left;
    measurementCamera.top = measurementHeight / 2;
    measurementCamera.bottom = -measurementCamera.top;
    measurementCamera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    pipeline?.setPixelRatio(renderer.getPixelRatio());
    pipeline?.setSize(width, height);
    pointMaterial?.uniforms.uResolution.value.copy(renderer.getDrawingBufferSize(new Vector2()));
    const physicalSize = renderer.getDrawingBufferSize(new Vector2());
    surfels?.setSize(physicalSize.x, physicalSize.y);
    renderLoop.request();
  };
  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(container);
  resize();
  if (renderMode === "points") ensurePoints();

  function ensurePoints(): void {
    if (points) return;
    points = createPoints(bundle, worldGroup.matrix, pointVisibilityAttribute);
    points.layers.set(POINTS_LAYER);
    worldGroup.add(points);
    pointMaterial = points.material as ShaderMaterial;
    pointColorAttribute = points.geometry.getAttribute("aColor") as Uint8BufferAttribute;
    // Selection and visibility can change before the first switch to points.
    applySelectionColors(pointColorAttribute.array as Uint8Array, bundle.colors!, [], previousTintedRanges);
    pointMaterial.uniforms.uSize.value = pointSizes.points;
    pipeline = createViewerPipeline(renderer, scene, camera);
    resize();
  }


  const onPointerDown = (event: PointerEvent) => {
    if (event.isPrimary && event.button === 0) {
      if (measurement.state.active) renderer.domElement.focus({ preventScroll: true });
      primaryPointerPress = {
        pointerId: event.pointerId,
        clientX: event.clientX,
        clientY: event.clientY,
      };
    }
  };
  const onPointerCancel = (event: PointerEvent) => {
    if (event.isPrimary && primaryPointerPress?.pointerId === event.pointerId) {
      primaryPointerPress = null;
    }
  };
  const onPointerUp = (event: PointerEvent) => {
    const press = primaryPointerPress;
    if (event.isPrimary && press?.pointerId === event.pointerId) {
      primaryPointerPress = null;
    }
    if (!isPointClickRelease(press, event)) return;
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    if (measurement.state.active) {
      const state = measurement.state;
      if (state.closed) return;
      const first = state.vertices[0];
      const projected = first ? new Vector3(first[0], measurementY, first[1]).project(camera) : null;
      if (state.vertices.length >= 3 && projected !== null
        && Math.hypot((projected.x - pointer.x) * rect.width / 2, (projected.y - pointer.y) * rect.height / 2) <= 10) {
        measurement.close();
      } else {
        const point = horizontalPointAtNdc(measurementCamera, pointer.x, pointer.y, measurementY);
        if (point) measurement.addPoint(point);
      }
      publishMeasurement();
      return;
    }
    if (displayOutlineOnly) return;
    raycaster.setFromCamera(pointer, camera);
    const surfelHit = renderMode === "surfel" ? surfels?.pick((event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height) : null;
    const hitIndices = renderMode === "surfel" ? (surfelHit == null ? [] : [surfelHit])
      : points ? raycaster.intersectObject(points, false).flatMap((hit) => hit.index === undefined ? [] : [hit.index]) : [];
    const globalId = firstVisiblePointGlobalId(
      hitIndices,
      pointRangeLookup,
      visibleGlobalIds,
    );
    if (globalId !== null) pickHandler?.(globalId);
  };
  renderer.domElement.addEventListener("pointerdown", onPointerDown);
  renderer.domElement.addEventListener("pointerup", onPointerUp);
  renderer.domElement.addEventListener("pointercancel", onPointerCancel);
  const onPointerMove = (event: PointerEvent) => {
    if (!measurement.state.active || measurement.state.closed) return;
    const rect = renderer.domElement.getBoundingClientRect();
    measurementHover = horizontalPointAtNdc(measurementCamera,
      (event.clientX - rect.left) / rect.width * 2 - 1,
      -(event.clientY - rect.top) / rect.height * 2 + 1, measurementY);
    drawMeasurement();
  };
  const onKeyDown = (event: KeyboardEvent) => {
    if (!measurement.state.active) return;
    if (event.key === "Enter") measurement.close();
    else if (event.key === "Backspace" || event.key === "Delete") measurement.undo();
    else if (event.key === "Escape") { stopAreaMeasurement(); event.preventDefault(); return; }
    else return;
    event.preventDefault();
    publishMeasurement();
  };
  renderer.domElement.addEventListener("pointermove", onPointerMove);
  renderer.domElement.addEventListener("keydown", onKeyDown);
  controls.addEventListener("start", () => {
    focusAnimation = null;
  });

  function animate(time: number): boolean {
    if (focusAnimation !== null) {
      const progress = Math.min((time - focusAnimation.startedAt) / focusAnimation.durationMs, 1);
      const eased = 1 - (1 - progress) ** 3;
      camera.position.lerpVectors(focusAnimation.fromPosition, focusAnimation.toPosition, eased);
      controls.target.lerpVectors(focusAnimation.fromTarget, focusAnimation.toTarget, eased);
      if (progress === 1) focusAnimation = null;
    }
    controls.update();
    if (displayOutlineOnly) renderer.clear();
    else if (renderMode === "surfel") surfels?.render();
    else pipeline?.composer.render();
    const depth = renderMode === "surfel" ? surfels?.frontDepthTexture : pipeline?.frontDepthTexture;
    footprintOverlay?.render(renderer, camera, displayOutlineOnly ? null : depth ?? null, renderMode === "surfel");
    drawMeasurement();
    return (!displayOutlineOnly && renderMode === "points") || focusAnimation !== null;
  }
  renderLoop.request();
  if (bundle.manifest.scene_scope === "orbit_display") setViewPreset("isometric", false);
  else if (captureSide) setViewPreset("fit", false);
  else if (displayBounds) frameDisplay(false);
  else setViewPreset(footprintOverlay === null ? "fit" : "isometric", false);

  return {
    getAreaMeasurementAvailability() { return areaMeasurementAvailability(bundle.manifest); },
    startAreaMeasurement() {
      const unavailable = areaMeasurementAvailability(bundle.manifest);
      if (unavailable !== null) throw new Error(unavailable);
      if (!measurement.state.active) {
        focusAnimation = null;
        primaryPointerPress = null;
        perspectiveControls.enabled = false;
        controls = measurementControls;
        controls.enabled = true;
        camera = measurementCamera;
        measurementCamera.zoom = 1;
        const measurementBounds = displayBounds ?? worldBox;
        const size = measurementBounds.getSize(new Vector3());
        const center = measurementBounds.getCenter(new Vector3());
        measurementHeight = 1.15 * Math.max(size.z, size.x / perspectiveCamera.aspect, 0.1);
        measurementControls.target.copy(center);
        measurementCamera.position.copy(center).add(new Vector3(0, sceneRadius * 4, 0));
        measurementCamera.lookAt(center);
        measurementCamera.updateMatrixWorld();
        controls.update();
        pipeline?.setCamera(camera);
        surfels?.setCamera(camera);
        resize();
      }
      measurement.start();
      renderer.domElement.style.cursor = "crosshair";
      publishMeasurement();
    },
    stopAreaMeasurement,
    closeAreaMeasurement() { measurement.close(); publishMeasurement(); },
    undoAreaMeasurement() { measurement.undo(); publishMeasurement(); },
    clearAreaMeasurement() { measurement.clear(); publishMeasurement(); },
    setAreaMeasurementHandler(handler) { measurementHandler = handler; handler?.(measurement.state); },
    setDisplayOutlineOnly(enabled) {
      if (footprintOverlay === null) return;
      displayOutlineOnly = enabled;
      if (displayBounds && !measurement.state.active) frameDisplay(enabled);
      renderLoop.request();
    },
    setSourceSelection(enabled) {
      surfels?.setSourceSelection(enabled);
      renderLoop.request();
    },
    setRenderMode(mode) {
      if (mode === "points" && !bundle.colors) throw new Error("数据包缺少原始点云颜色");
      if (mode === "surfel" && !surfels) throw new Error("数据包缺少 Surfel 数据");
      if (mode === "points") ensurePoints();
      renderMode = mode;
      currentPointSize = pointSizes[mode];
      updateRaycasterThreshold();
      if (points) points.visible = mode === "points";
      renderLoop.request();
    },
    selectGlobalId(globalId) {
      selectedGlobalIdForCamera = globalId;
      updateSelectionPointTint(globalId === null ? new Set() : new Set([globalId]));
    },
    selectGlobalIds(globalIds) {
      selectedGlobalIdForCamera = null;
      updateSelectionPointTint(globalIds);
    },
    focusGlobalId(globalId) {
      if (measurement.state.active) return;
      const pointBox = computeSelectionBox(globalId);
      if (pointBox === null) return;
      pointBox.applyMatrix4(worldGroup.matrix);
      const target = pointBox.getCenter(new Vector3());
      const targetRadius = Math.max(pointBox.getSize(new Vector3()).length() * 0.8, 0.15);
      const distance = Math.max(
        targetRadius / Math.sin((perspectiveCamera.fov * Math.PI) / 360),
        0.45 * sceneRadius,
      );
      const focused = focusedCameraPosition(
        [camera.position.x, camera.position.y, camera.position.z],
        [controls.target.x, controls.target.y, controls.target.z],
        [target.x, target.y, target.z],
        distance * 1.1,
      );
      animateToView(new Vector3(...focused), target, VIEW_TRANSITION_MS);
      selectedGlobalIdForCamera = globalId;
    },
    getPointSize() { return pointSizes[renderMode]; },
    setPointSize(size) {
      currentPointSize = clamp(size, MIN_POINT_SIZE, MAX_POINT_SIZE);
      pointSizes[renderMode] = currentPointSize;
      if (renderMode === "points" && pointMaterial) pointMaterial.uniforms.uSize.value = currentPointSize;
      if (renderMode === "surfel") surfels?.setRadius(currentPointSize);
      updateRaycasterThreshold();
      renderLoop.request();
    },
    setVisibleGlobalIds(ids) {
      const next = new Set(ids);
      const delta = buildVisibilityDelta(bundle.objects, previousVisibleGlobalIds, next);
      const changedRanges = applyVisibilityUpdates(
        pointVisibilityAttribute.array as Uint8Array,
        delta.ranges,
      );
      queueVisibilityAttributeUpdates(pointVisibilityAttribute, changedRanges);
      previousVisibleGlobalIds = next;
      visibleGlobalIds = next;
      renderLoop.request();
    },
    setViewPreset(preset) {
      setViewPreset(preset, true);
    },
    getCameraView() {
      return {
        position: perspectiveCamera.position.clone().applyMatrix4(viewToWorld).toArray(),
        target: perspectiveControls.target.clone().applyMatrix4(viewToWorld).toArray(),
      };
    },
    setCameraView(view) {
      if (measurement.state.active) return;
      focusAnimation = null;
      perspectiveCamera.position.fromArray(view.position).applyMatrix4(worldGroup.matrix);
      perspectiveControls.target.fromArray(view.target).applyMatrix4(worldGroup.matrix);
      perspectiveControls.update();
      renderLoop.request();
    },
    setPointPickHandler(handler) {
      pickHandler = handler;
    },
    dispose() {
      renderLoop.dispose();
      perspectiveControls.removeEventListener("change", renderLoop.request);
      measurementControls.removeEventListener("change", renderLoop.request);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      renderer.domElement.removeEventListener("pointerup", onPointerUp);
      renderer.domElement.removeEventListener("pointercancel", onPointerCancel);
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("keydown", onKeyDown);
      perspectiveControls.dispose();
      measurementControls.dispose();
      overlay.remove();
      footprintOverlay?.dispose();
      pipeline?.dispose();
      surfels?.dispose();
      scene.traverse((object) => {
        (object as { geometry?: BufferGeometry }).geometry?.dispose();
        const material = (object as { material?: unknown }).material;
        (Array.isArray(material) ? material : [material]).forEach((item) => {
          (item as { dispose?: () => void } | undefined)?.dispose?.();
        });
      });
      renderer.dispose();
      renderer.domElement.remove();
    },
  };

  function publishMeasurement(): void {
    measurementHover = null;
    measurementHandler?.(measurement.state);
    drawMeasurement();
  }

  function stopAreaMeasurement(): void {
    measurement.stop();
    measurementControls.enabled = false;
    perspectiveControls.enabled = true;
    controls = perspectiveControls;
    camera = perspectiveCamera;
    pipeline?.setCamera(camera);
    surfels?.setCamera(camera);
    renderer.domElement.style.cursor = "";
    primaryPointerPress = null;
    publishMeasurement();
    renderLoop.request();
  }

  function drawMeasurement(): void {
    const state = measurement.state;
    overlay.replaceChildren();
    overlay.style.display = state.active ? "block" : "none";
    if (!state.active) return;
    const width = container.clientWidth, height = container.clientHeight;
    overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
    const project = (point: AreaPoint) => {
      const p = new Vector3(point[0], measurementY, point[1]).project(camera);
      return [(p.x + 1) * width / 2, (1 - p.y) * height / 2] as const;
    };
    if (footprintOverlay === null && footprint?.outline_xz.length) {
      const automatic = document.createElementNS(overlay.namespaceURI, "polygon");
      automatic.setAttribute("class", "display-footprint-outline");
      automatic.setAttribute("points", footprint.outline_xz.map(p => project(p).join(",")).join(" "));
      automatic.setAttribute("stroke", "#0284c7");
      automatic.setAttribute("stroke-width", "2");
      automatic.setAttribute("fill", footprint.status === "estimated" ? "rgba(2,132,199,0.13)" : "none");
      if (footprint.status === "needs_review") automatic.setAttribute("stroke-dasharray", "5 4");
      overlay.append(automatic);
    }
    const positions = state.vertices.map(project);
    if (positions.length) {
      const outline = document.createElementNS(overlay.namespaceURI, state.closed ? "polygon" : "polyline");
      outline.setAttribute("points", positions.map(p => p.join(",")).join(" "));
      outline.setAttribute("fill", state.closed ? "rgba(217,119,6,0.2)" : "none");
      outline.setAttribute("stroke", "#d97706");
      outline.setAttribute("stroke-width", "2");
      overlay.append(outline);
    }
    if (!state.closed && measurementHover !== null && positions.length) {
      const preview = document.createElementNS(overlay.namespaceURI, "polyline");
      preview.setAttribute("points", [positions[positions.length - 1], project(measurementHover)].map(p => p.join(",")).join(" "));
      preview.setAttribute("fill", "none");
      preview.setAttribute("stroke", "#d97706");
      preview.setAttribute("stroke-width", "1.5");
      preview.setAttribute("stroke-dasharray", "5 4");
      overlay.append(preview);
    }
    positions.forEach(([x, y], index) => {
      const dot = document.createElementNS(overlay.namespaceURI, "circle");
      dot.setAttribute("cx", String(x)); dot.setAttribute("cy", String(y));
      dot.setAttribute("r", index === 0 ? "6" : "4");
      dot.setAttribute("fill", "#fff"); dot.setAttribute("stroke", "#b65b19");
      dot.setAttribute("stroke-width", "2");
      const label = document.createElementNS(overlay.namespaceURI, "text");
      label.setAttribute("x", String(x + 9)); label.setAttribute("y", String(y - 8));
      label.setAttribute("fill", "#7c3c0b"); label.setAttribute("font-size", "12");
      label.textContent = String(index + 1);
      overlay.append(dot, label);
    });
  }

  function computeSelectionBox(globalId: string): Box3 | null {
    return cachedSelectionBox(selectionBoxCache, globalId, () => {
      const axes: number[][] = [[], [], []];
      const ranges = bundle.objects[globalId]?.point_ranges ?? [];
      for (const [start, end] of ranges) {
        for (let index = start * 3; index < end * 3; index += 3) {
          axes[0].push(bundle.positions[index]);
          axes[1].push(bundle.positions[index + 1]);
          axes[2].push(bundle.positions[index + 2]);
        }
      }
      if (axes[0].length === 0) return null;
      const min = axes.map((axis) => quantile(axis.sort((left, right) => left - right), 0.01));
      const max = axes.map((axis) => quantile(axis.sort((left, right) => left - right), 0.99));
      const pointBox = new Box3(
        new Vector3(min[0], min[1], min[2]),
        new Vector3(max[0], max[1], max[2]),
      );
      pointBox.expandByScalar(pointBox.getSize(new Vector3()).length() * SELECTION_BOX_PADDING_RATIO);
      return pointBox;
    });
  }

  function updateSelectionPointTint(globalIds: ReadonlySet<string>): void {
    const ranges = selectionRangesForGlobalIds(bundle.objects, globalIds);
    surfels?.select(ranges);
    if (pointColorAttribute && bundle.colors) {
      const changed = applySelectionColors(
        pointColorAttribute.array as Uint8Array,
        bundle.colors,
        previousTintedRanges,
        ranges,
      );
      queueSelectionAttributeUpdates(pointColorAttribute, changed);
    }
    previousTintedRanges = ranges;
    renderLoop.request();
  }

  function frameDisplay(outlineOnly: boolean): void {
    if (!displayBounds) return;
    const target = displayBounds.getCenter(new Vector3());
    const size = displayBounds.getSize(new Vector3());
    if (!outlineOnly) {
      size.y = Math.min(Math.hypot(size.x, size.z), Math.max(0, worldBox.max.y - target.y));
      target.y += size.y / 2;
    }
    const direction = target.clone().sub(sceneCenter).setY(0);
    if (direction.lengthSq() === 0) direction.copy(viewPresetDirection("isometric")).setY(0);
    direction.normalize().setY(outlineOnly ? 1.3 : 0.8).normalize();
    const tanHalfFov = Math.tan((perspectiveCamera.fov * Math.PI) / 360);
    const distance = Math.max(
      0.65 * size.length() / (tanHalfFov * Math.min(1, perspectiveCamera.aspect)),
      0.35,
    );
    focusAnimation = null;
    controls.target.copy(target);
    camera.position.copy(target).addScaledVector(direction, distance);
    camera.lookAt(target);
    controls.update();
  }

  function setViewPreset(preset: "fit" | "top" | "isometric", animateView: boolean): void {
    if (measurement.state.active) return;
    const topBounds = preset === "top" && selectedGlobalIdForCamera === null ? displayBounds : null;
    const target = selectedGlobalIdForCamera === null
      ? topBounds?.getCenter(new Vector3()) ?? sceneCenter
      : computeSelectionBox(selectedGlobalIdForCamera)
        ?.applyMatrix4(worldGroup.matrix)
        .getCenter(new Vector3()) ?? sceneCenter;
    const direction = viewPresetDirection(preset);
    const tanHalfFov = Math.tan((perspectiveCamera.fov * Math.PI) / 360);
    let distance = Math.max(sceneRadius / tanHalfFov * (preset === "top" ? 1.15 : 1.5), 1);
    const fittedSide = captureSide ?? (bundle.manifest.scene_scope === "orbit_display" ? viewPresetDirection("fit") : null);
    if (fittedSide && preset !== "top" && selectedGlobalIdForCamera === null) {
      const fit = captureViewFit(fittedSide, preset, worldBox.getSize(new Vector3()), perspectiveCamera.fov, perspectiveCamera.aspect);
      direction.copy(fit.direction);
      distance = fit.distance;
    }
    if (topBounds && footprint) {
      const size = topBounds.getSize(new Vector3());
      let [width, height] = [size.x, size.z];
      // An exactly vertical OrbitControls camera inherits an arbitrary azimuth.
      // Fix its heading so that the projected rectangle fits the actual viewport.
      direction.set(0, 1, .001);
      if (footprint.status === "estimated" && footprint.outline_xz.length === 4) {
        const ring = footprint.outline_xz;
        const edges = ring.map(([x, z], i) => new Vector3(ring[(i + 1) % 4][0] - x, 0, ring[(i + 1) % 4][1] - z));
        const long = edges.reduce((a, b) => a.lengthSq() >= b.lengthSq() ? a : b).normalize();
        const horizontal = ring.map(([x, z]) => x * long.x + z * long.z);
        const vertical = ring.map(([x, z]) => -x * long.z + z * long.x);
        width = Math.max(...horizontal) - Math.min(...horizontal);
        height = Math.max(...vertical) - Math.min(...vertical);
        direction.set(-.001 * long.z, 1, .001 * long.x);
      }
      const clearance = Math.min(1.5, Math.max(0, worldBox.max.y - target.y));
      distance = Math.max(.60 * Math.max(height, width / perspectiveCamera.aspect) / tanHalfFov + clearance, .35);
    }
    const offset = direction.normalize().multiplyScalar(distance);
    const position = target.clone().add(offset);
    if (animateView) animateToView(position, target, VIEW_TRANSITION_MS);
    else {
      controls.target.copy(target);
      camera.position.copy(position);
      camera.lookAt(target);
      controls.update();
    }
  }

  function animateToView(position: Vector3, target: Vector3, durationMs: number): void {
    focusAnimation = {
      startedAt: performance.now(),
      durationMs: Math.max(durationMs, 1),
      fromPosition: camera.position.clone(),
      toPosition: position.clone(),
      fromTarget: controls.target.clone(),
      toTarget: target.clone(),
    };
    renderLoop.request();
  }
}

const POINT_VERTEX_SHADER = /* glsl */ `
attribute vec3 aColor; attribute vec3 aNormal; attribute float aVisible;
uniform float uSize; uniform vec2 uResolution; uniform mat3 uNormalMatrix;
varying vec3 vColor; varying vec3 vNormal; varying float vVisible;
#include <fog_pars_vertex>
vec3 srgbToLinear(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
void main() { vColor = srgbToLinear(aColor); vNormal = uNormalMatrix * aNormal; vVisible = aVisible; vec4 mvPosition = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mvPosition; gl_PointSize = clamp(uSize * uResolution.y * projectionMatrix[1][1] / gl_Position.w, 1.0, ${MAX_SPLAT_PIXELS.toFixed(1)});
#include <fog_vertex>
}
`;

const POINT_FRAGMENT_SHADER = /* glsl */ `
uniform vec3 uLightDir; varying vec3 vColor; varying vec3 vNormal; varying float vVisible;
#include <fog_pars_fragment>
void main() { if (vVisible < 0.5) discard; vec2 centered = gl_PointCoord - vec2(0.5); if (dot(centered, centered) > 0.25) discard; float halfLambert = dot(normalize(vNormal), uLightDir) * 0.5 + 0.5; gl_FragColor = vec4(vColor * (0.6 + 0.4 * halfLambert), 1.0);
#include <fog_fragment>
}
`;

export function createPoints(bundle: ViewerBundle, worldMatrix: Matrix4, visibility?: Uint8BufferAttribute): Points {
  if (bundle.colors === null) throw new Error("Points mode requires per-point RGB");
  const geometry = new BufferGeometry();
  geometry.setAttribute("position", new Float32BufferAttribute(bundle.positions, 3));
  geometry.setAttribute(
    "aColor",
    new Uint8BufferAttribute(bundle.colors, 3, true).setUsage(DynamicDrawUsage),
  );
  geometry.setAttribute(
    "aVisible",
    visibility ?? new Uint8BufferAttribute(
      new Uint8Array(bundle.positions.length / 3).fill(1),
      1,
      false,
    ).setUsage(DynamicDrawUsage),
  );
  geometry.setAttribute("aNormal", new Int8BufferAttribute(bundle.normals, 3, true));
  const material = new ShaderMaterial({
    uniforms: UniformsUtils.merge([
      UniformsLib.fog,
      {
        uSize: { value: DEFAULT_POINT_SIZE },
        uResolution: { value: new Vector2(1, 1) },
        uNormalMatrix: { value: new Matrix3().setFromMatrix4(worldMatrix) },
        uLightDir: { value: LIGHT_DIRECTION.clone() },
      },
    ]),
    vertexShader: POINT_VERTEX_SHADER,
    fragmentShader: POINT_FRAGMENT_SHADER,
    fog: true,
  });
  return new Points(geometry, material);
}

function quantile(sorted: readonly number[], q: number): number {
  const position = (sorted.length - 1) * q;
  const base = Math.floor(position);
  const rest = position - base;
  return base + 1 < sorted.length ? sorted[base] + rest * (sorted[base + 1] - sorted[base]) : sorted[base];
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(value, max));
}

function queueVisibilityAttributeUpdates(attribute: Uint8BufferAttribute, changed: readonly PointRange[]): void {
  if (changed.length === 0) return;
  const pending = attribute.updateRanges.map(({ start, count }) => [start, start + count] as PointRange);
  attribute.clearUpdateRanges();
  for (const [start, end] of mergePointRanges([...pending, ...changed])) attribute.addUpdateRange(start, end - start);
  attribute.needsUpdate = true;
}
