import type { AreaMeasurementState } from "./area-measurement";
import type { DisplayFootprint } from "./contracts";

interface AreaMeasurementController {
  startAreaMeasurement(): void;
  stopAreaMeasurement(): void;
  closeAreaMeasurement(): void;
  undoAreaMeasurement(): void;
  clearAreaMeasurement(): void;
  getAreaMeasurementAvailability(): string | null;
  setAreaMeasurementHandler(handler: ((state: AreaMeasurementState) => void) | null): void;
  setDisplayOutlineOnly(enabled: boolean): void;
}

const reviewReasons: Readonly<Record<string, string>> = {
  target_outline_disconnected: "轮廓分成多段",
  target_outline_has_unresolved_holes: "轮廓内有未确认的空洞",
  target_outline_invalid: "轮廓边界无效",
  target_extent_too_large: "目标范围过大",
  insufficient_target_depth: "目标深度范围不足",
  metric_horizontal_plane_unavailable: "缺少米制水平面",
  no_confirmed_target_points: "未找到可确认的目标点",
  insufficient_view_coverage: "拍摄视角覆盖不足",
  unconfirmed_target_boundary: "部分边界缺少视角确认",
  camera_loop_incomplete: "相机轨迹未完整环绕目标陈列",
  insufficient_display_sides: "缺少两侧相向的商品观测",
  display_sides_discontinuous: "商品外缘中断或偏离直边",
  display_ends_disagree: "两侧商品的末端位置不一致",
  unconfirmed_display_ends: "短端缺少连续商品或端板深度支持",
};

function footprintDetails(footprint: DisplayFootprint): string {
  if (footprint.status === "needs_review") return reviewReasons[footprint.reason] ?? footprint.reason;
  if (footprint.length_m === undefined || footprint.width_m === undefined) return "";
  return `外接矩形长×宽 ${footprint.length_m.toFixed(2)} × ${footprint.width_m.toFixed(2)} m`;
}

export function displayMeasurementText(footprint: DisplayFootprint): string {
  const title = footprint.status === "estimated" ? `陈列占地 ${footprint.area_m2.toFixed(2)} m²` : "陈列占地待复核";
  return [title, footprintDetails(footprint)].filter(Boolean).join(" · ");
}

export function manualMeasurementText(state: AreaMeasurementState): string {
  if (state.lengthM === null) return "";
  if (state.closed && state.areaM2 !== null) {
    return `水平面积 ${state.areaM2.toFixed(4)} m² · 周长 ${state.lengthM.toFixed(3)} m`;
  }
  return `水平路径长 ${state.lengthM.toFixed(3)} m`;
}

export function createAreaMeasurementPanel(
  controller: AreaMeasurementController,
  onActiveChange: (active: boolean) => void,
  displayFootprint?: DisplayFootprint,
): { element: HTMLElement; dispose(): void } {
  const element = document.createElement("section");
  element.className = "area-measurement";
  element.setAttribute("aria-label", "手工圈选水平面积");
  const toggle = makeButton("圈选面积");
  const panel = document.createElement("div");
  panel.id = "area-measurement-panel";
  panel.className = "area-measurement-panel";
  panel.hidden = displayFootprint === undefined;
  toggle.setAttribute("aria-controls", panel.id);
  toggle.setAttribute("aria-expanded", String(!panel.hidden));
  toggle.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    toggle.setAttribute("aria-expanded", String(!panel.hidden));
  });
  const instructions = document.createElement("p");
  instructions.textContent = "俯视图中点两点测水平距离，继续点选可累计路径长度。点击起点或“闭合区域”计算面积和周长。";
  const availability = controller.getAreaMeasurementAvailability();
  const unavailable = document.createElement("p");
  unavailable.className = "area-measurement-error";
  unavailable.textContent = availability;
  unavailable.hidden = availability === null;
  const summary = document.createElement("p");
  summary.className = "area-measurement-summary";
  summary.setAttribute("aria-live", "polite");
  const error = document.createElement("p");
  error.className = "area-measurement-error";
  error.setAttribute("role", "alert");
  const actions = document.createElement("div");
  actions.className = "area-measurement-actions";
  const start = makeButton("开始圈选");
  const close = makeButton("闭合区域");
  const undo = makeButton("撤销");
  const redraw = makeButton("重画");
  const stop = makeButton("退出测量");
  start.addEventListener("click", () => controller.startAreaMeasurement());
  close.addEventListener("click", () => controller.closeAreaMeasurement());
  undo.addEventListener("click", () => controller.undoAreaMeasurement());
  redraw.addEventListener("click", () => {
    controller.clearAreaMeasurement();
    controller.startAreaMeasurement();
  });
  stop.addEventListener("click", () => controller.stopAreaMeasurement());
  actions.append(start, close, undo, redraw, stop);
  let title = "圈选面积";
  if (displayFootprint) {
    const result = document.createElement("p");
    result.className = "area-measurement-summary";
    const has3d = displayFootprint.plane_y !== undefined;
    const detail = footprintDetails(displayFootprint);
    if (displayFootprint.status === "estimated") {
      title = `陈列占地 · ${displayFootprint.area_m2.toFixed(2)} m²`;
      const legend = has3d ? "蓝线为占地轮廓，虚线标出被遮挡的边。" : "进入俯视后查看蓝色轮廓。";
      result.textContent = detail ? `${detail}。 ${legend}` : legend;
    } else {
      title = "陈列占地 · 待复核";
      result.textContent = displayFootprint.outline_xz.length ? `${detail}。蓝色虚线为候选轮廓。` : detail;
    }
    panel.append(result);
    if (has3d) {
      const outlineToggle = makeButton("仅看轮廓");
      outlineToggle.setAttribute("aria-pressed", "false");
      outlineToggle.addEventListener("click", () => {
        const enabled = outlineToggle.getAttribute("aria-pressed") !== "true";
        controller.setDisplayOutlineOnly(enabled);
        outlineToggle.setAttribute("aria-pressed", String(enabled));
      });
      actions.prepend(outlineToggle);
    }
  }
  panel.append(instructions, unavailable, summary, error, actions);
  element.append(toggle, panel);
  const render = (state: AreaMeasurementState) => {
    const enabled = availability === null;
    toggle.textContent = state.active ? "圈选面积 · 测量中" : title;
    start.disabled = !enabled || state.active;
    start.textContent = state.vertices.length > 0 ? "开始新测量" : "开始圈选";
    close.disabled = !enabled || !state.active || state.closed || state.vertices.length < 3;
    undo.disabled = !enabled || !state.active || state.vertices.length === 0;
    redraw.disabled = !enabled || (!state.active && state.vertices.length === 0);
    stop.disabled = !state.active;
    summary.textContent = `顶点：${state.vertices.length}`;
    const measurementText = manualMeasurementText(state);
    if (enabled && measurementText) summary.textContent += ` · ${measurementText}`;
    error.textContent = state.error;
    error.hidden = state.error === null;
    onActiveChange(state.active);
  };
  render({ active: false, vertices: [], closed: false, areaM2: null, lengthM: null, error: null });
  controller.setAreaMeasurementHandler(render);
  return { element, dispose: () => controller.setAreaMeasurementHandler(null) };
}

function makeButton(label: string): HTMLButtonElement {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  return button;
}
