import { Matrix4, Vector3 } from "three";
import type { ViewerBundle } from "./bundle-loader";

export function captureSideDirection(extrinsics: readonly number[][][], worldToView: readonly number[]): Vector3 | null {
  const transform = new Matrix4().fromArray(worldToView).transpose();
  const towardCamera = new Vector3();
  for (const extrinsic of extrinsics) {
    const [x, y, z] = extrinsic[2];
    const horizontal = new Vector3(-x, -y, -z).transformDirection(transform).setY(0);
    if (horizontal.lengthSq() >= 0.16) towardCamera.add(horizontal.normalize());
  }
  // An orbit or overhead recording has no single shelf front.
  return extrinsics.length && towardCamera.length() / extrinsics.length >= 0.85
    ? towardCamera.normalize() : null;
}

export function scannerCaptureSide(bundle: ViewerBundle): Vector3 | null {
  if (!bundle.surfels || bundle.manifest.backend.toLowerCase() !== "promptda") return null;
  return captureSideDirection(bundle.surfels.metadata.frames.map(frame => frame.extrinsic), bundle.manifest.world_to_view);
}

/** Fit all eight corners from the photographed side, including depth along the viewing direction. */
export function captureViewFit(side: Vector3, preset: "fit" | "isometric", size: Vector3, fov: number, aspect: number) {
  const yUp = new Vector3(0, 1, 0);
  const direction = side.clone();
  if (preset === "isometric") direction.applyAxisAngle(yUp, Math.PI / 7).setY(0.6).normalize();
  const right = yUp.clone().cross(direction).normalize();
  const up = direction.clone().cross(right);
  const half = size.clone().multiplyScalar(0.5);
  const corner = new Vector3();
  const tanHalfFov = Math.tan(fov * Math.PI / 360);
  let distance = 1;
  for (const x of [-half.x, half.x]) for (const y of [-half.y, half.y]) for (const z of [-half.z, half.z]) {
    corner.set(x, y, z);
    const lateral = Math.abs(right.dot(corner)) / aspect;
    const vertical = Math.abs(up.dot(corner));
    distance = Math.max(distance, direction.dot(corner) + 1.12 * Math.max(lateral, vertical) / tanHalfFov);
  }
  return { direction, distance };
}
