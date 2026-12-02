import { describe, expect, it } from "vitest";
import { DynamicDrawUsage, Matrix4, OrthographicCamera, PerspectiveCamera, ShaderMaterial, Uint8BufferAttribute, Vector3 } from "three";
import { DEFAULT_SURFEL_SIZE, areaMeasurementAvailability, captureSideDirection, horizontalPointAtNdc, viewPresetDirection, createPoints, isPointClickRelease, selectionRangesForGlobalIds } from "../../modules/viewer_web/src/scene";
import { surfelRadiusForSize } from "../../modules/viewer_web/src/surfel-renderer";
import { captureViewFit, scannerCaptureSide } from "../../modules/viewer_web/src/capture-view";
import { polygonArea } from "../../modules/viewer_web/src/area-measurement";
import type { Manifest } from "../../modules/viewer_web/src/contracts";

describe("point-only scene", () => {
  it("starts Surfels at the approved client coverage radius", () => {
    expect(surfelRadiusForSize(DEFAULT_SURFEL_SIZE)).toBeCloseTo(1.05);
  });
  it("accepts only a short primary point click", () => {
    const press = { pointerId: 7, clientX: 100, clientY: 200 };
    expect(isPointClickRelease(press, { pointerId: 7, clientX: 104, clientY: 203, button: 0, isPrimary: true })).toBe(true);
    expect(isPointClickRelease(press, { pointerId: 7, clientX: 107, clientY: 200, button: 0, isPrimary: true })).toBe(false);
  });

  it("keeps one dynamic point geometry and tints minimal point ranges", () => {
    const points = createPoints({ positions: new Float32Array([0, 0, 0, 1, 1, 1]), colors: new Uint8Array([1, 2, 3, 4, 5, 6]), normals: new Int8Array([0, 0, 127, 0, 0, 127]) } as never, new Matrix4());
    expect((points.geometry.getAttribute("aColor") as Uint8BufferAttribute).usage).toBe(DynamicDrawUsage);
    expect((points.geometry.getAttribute("aVisible") as Uint8BufferAttribute).count).toBe(2);
    expect(points.children).toHaveLength(0);
    expect(selectionRangesForGlobalIds({ "1": { point_ranges: [[0, 2]] }, "2": { point_ranges: [[2, 5]] } } as never, new Set(["1", "2"]))).toEqual([[0, 2], [2, 5]]);
  });

  it("reuses visibility set before point mode and keeps source RGB immutable", () => {
    const colors = new Uint8Array([10, 20, 30]);
    const visibility = new Uint8BufferAttribute(new Uint8Array([0]), 1).setUsage(DynamicDrawUsage);
    const points = createPoints({ positions: new Float32Array([0, 0, 0]), colors,
      normals: new Int8Array([0, 0, 127]) } as never, new Matrix4(), visibility);
    expect(points.geometry.getAttribute("aVisible")).toBe(visibility);
    const displayedColors = points.geometry.getAttribute("aColor").array as Uint8Array;
    displayedColors[0] = 200;
    expect(colors[0]).toBe(10);
    points.geometry.dispose();
    (points.material as ShaderMaterial).dispose();
  });

  it("keeps custom fog includes on standalone preprocessor lines", () => {
    const points = createPoints({ positions: new Float32Array([0, 0, 0]), colors: new Uint8Array([1, 2, 3]), normals: new Int8Array([0, 0, 127]) } as never, new Matrix4());
    const material = points.material as ShaderMaterial;
    for (const include of ["#include <fog_vertex>", "#include <fog_fragment>"]) {
      const lines = (include === "#include <fog_vertex>" ? material.vertexShader : material.fragmentShader).split("\n");
      expect(lines.filter((line) => line.trim() === include)).toHaveLength(1);
      expect(lines.some((line) => line.includes(include) && line.trim() !== include)).toBe(false);
    }
  });
});

it("separates front, top, and diagonal preset angles", () => {
  const front = viewPresetDirection("fit");
  const top = viewPresetDirection("top");
  const iso = viewPresetDirection("isometric");
  expect(front.toArray()).toEqual([0, 0, 1]);
  expect(top.toArray()).toEqual([0, 1, 0]);
  expect(iso.y).toBeCloseTo(Math.SQRT1_2);
  expect(iso.x).toBeCloseTo(iso.z);
});

it("frames a one-sided scan from the captured side and detects opposing coverage", () => {
  const towardX = [[0, 0, -1, 0], [0, 1, 0, 0], [1, 0, 0, 0]];
  const opposite = [[0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]];
  const transform = new Matrix4().makeTranslation(3, 7, 11).transpose().elements;
  expect(captureSideDirection([towardX, towardX], transform)?.distanceTo(new Vector3(-1, 0, 0))).toBeLessThan(1e-7);
  expect(captureSideDirection([towardX, opposite], transform)).toBeNull();
  const surfels = { metadata: { frames: [{ extrinsic: towardX }, { extrinsic: towardX }] } };
  const manifest = { backend: "PromptDA", world_to_view: transform };
  expect(scannerCaptureSide({ surfels, manifest } as never)?.x).toBe(-1);
  expect(scannerCaptureSide({ surfels, manifest: { ...manifest, backend: "DA3" } } as never)).toBeNull();
  expect(scannerCaptureSide({ manifest } as never)).toBeNull();
});

it("fits the full shelf into portrait and landscape viewports from its photographed side", () => {
  const side = new Vector3(-0.8, 0, 0.6);
  const size = new Vector3(6, 2, 1);
  for (const preset of ["fit", "isometric"] as const) for (const aspect of [0.6, 1.8]) {
    const { direction, distance } = captureViewFit(side, preset, size, 50, aspect);
    expect(direction.dot(side)).toBeGreaterThan(0.7);
    const camera = new PerspectiveCamera(50, aspect, 0.01, 100);
    camera.position.copy(direction).multiplyScalar(distance);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();
    for (const x of [-3, 3]) for (const y of [-1, 1]) for (const z of [-0.5, 0.5]) {
      const ndc = new Vector3(x, y, z).project(camera);
      expect(Math.max(Math.abs(ndc.x), Math.abs(ndc.y))).toBeLessThan(1);
    }
  }
});

describe("horizontal measurement coordinates", () => {
  const manifest: Manifest = {
    schema_version: "3.0.0", dataset_name: "metric scene", backend: "DA3", frame_count: 1,
    display_bounds: [0, 0, 0, 2, 1, 3], world_to_view: new Matrix4().elements,
    measurement: { coordinate_unit: "m", horizontal_plane: "viewer_xz", orientation_status: "fitted" },
  };

  it("requires metric units and a fitted horizontal orientation without scaling", () => {
    expect(areaMeasurementAvailability(manifest)).toBeNull();
    expect(areaMeasurementAvailability({ ...manifest, measurement: undefined })).not.toBeNull();
    expect(areaMeasurementAvailability({ ...manifest, measurement: { ...manifest.measurement!, coordinate_unit: "unknown" } })).not.toBeNull();
    expect(areaMeasurementAvailability({ ...manifest, measurement: { ...manifest.measurement!, orientation_status: "not_found" } })).not.toBeNull();
    expect(areaMeasurementAvailability({ ...manifest, world_to_view: new Matrix4().makeScale(2, 2, 2).elements })).not.toBeNull();
    const transform = new Matrix4().makeRotationX(0.6).setPosition(10, 20, -30);
    expect(areaMeasurementAvailability({ ...manifest, world_to_view: transform.clone().transpose().elements })).toBeNull();
  });

  it("measures a 2 by 3 rectangle independently of the horizontal plane height", () => {
    const camera = new OrthographicCamera(-1, 1, 1.5, -1.5, 0.01, 100);
    camera.up.set(0, 0, -1);
    camera.position.set(10, 20, 30);
    camera.lookAt(10, 0, 30);
    camera.updateMatrixWorld();
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    for (const height of [-4, 0, 3]) {
      const points = corners.map(([x, y]) => horizontalPointAtNdc(camera, x, y, height)!);
      expect(polygonArea(points)).toBeCloseTo(6);
      expect(points[0][0]).toBeCloseTo(9);
      expect(points[0][1]).toBeCloseTo(31.5);
    }
    camera.zoom = 2;
    camera.updateProjectionMatrix();
    const zoomed = corners.map(([x, y]) => horizontalPointAtNdc(camera, x, y, 0)!);
    expect(polygonArea(zoomed)).toBeCloseTo(1.5);
  });
});
