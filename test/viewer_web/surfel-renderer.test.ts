import { describe, expect, it } from "vitest";
import { Vector3 } from "three";
import { nearbyCapturePhoto, surfelRasterScale } from "../../modules/viewer_web/src/surfel-renderer";

describe("Surfel subpixel coverage", () => {
  it("samples four subpixels on standard laptop and full-HD canvases", () => {
    expect(surfelRasterScale(1100, 700, 1, 8192)).toBe(2);
    expect(surfelRasterScale(1920, 1080, 1, 4096)).toBe(2);
  });

  it("uses native coverage for high-DPI canvases or when supersampling exceeds the GPU or pixel budget", () => {
    expect(surfelRasterScale(1500, 900, 2, 8192)).toBe(1);
    expect(surfelRasterScale(2400, 600, 1, 4096)).toBe(1);
    expect(surfelRasterScale(2560, 1440, 1, 8192)).toBe(1);
  });
});

describe("nearby Scanner capture texture", () => {
  const facing = new Vector3(0, 0, 1);
  const captures = [0, 0.4].map(x => ({ center: new Vector3(x, 0, 0), forward: facing }));

  it("uses the actual capture near its optical centre and fades continuously before switching images", () => {
    expect(nearbyCapturePhoto(captures, captures[0].center, facing)).toEqual({ frame: 0, weight: 1, distance: 0 });
    expect(nearbyCapturePhoto(captures, new Vector3(0.2, 0, 0), facing)).toBeNull();
    const left = nearbyCapturePhoto(captures, new Vector3(0.19, 0, 0), facing)!;
    const right = nearbyCapturePhoto(captures, new Vector3(0.21, 0, 0), facing)!;
    expect([left.frame, right.frame]).toEqual([0, 1]);
    expect(left.weight).toBeLessThan(0.11);
    expect(left.weight).toBeCloseTo(right.weight);
  });

  it("leaves distant and reverse-angle viewpoints on their existing surface textures", () => {
    expect(nearbyCapturePhoto(captures, new Vector3(0, 0, 1), facing)).toBeNull();
    expect(nearbyCapturePhoto(captures, captures[0].center, facing.clone().negate())).toBeNull();
  });
});
