import { Mesh, MeshBasicMaterial, Scene, Shape, ShapeGeometry, Vector2 } from "three";
import type { OrthographicCamera, PerspectiveCamera, Texture, WebGLRenderer } from "three";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import type { DisplayFootprint } from "./contracts";

const BLUE = "#0284c7";
const PLANE_LIFT_M = 0.004;

export function createDisplayFootprintOverlay(footprint?: DisplayFootprint) {
  if (footprint?.plane_y === undefined) return null;
  const { outline_xz: outline, plane_y: planeY, status } = footprint;
  const y = planeY + PLANE_LIFT_M;
  const estimated = status === "estimated";
  const scene = new Scene();
  const depthUniforms = {
    uSceneDepth: { value: null as Texture | null },
    uDepthSize: { value: new Vector2() },
    uCameraNear: { value: 0.01 },
    uCameraFar: { value: 100 },
    uOrthographic: { value: false },
    uLinearSceneDepth: { value: false },
    uHasSceneDepth: { value: false },
  };

  function compareDepth(material: LineMaterial | MeshBasicMaterial, discardWhen: "occluded" | "visible"): void {
    // Both render modes draw the cloud offscreen. Sample the existing front-depth
    // texture while drawing the contour over the composed color buffer.
    material.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, depthUniforms);
      shader.fragmentShader = shader.fragmentShader.replace("#include <common>", `
        #include <common>
        #include <packing>
        uniform sampler2D uSceneDepth;
        uniform vec2 uDepthSize;
        uniform float uCameraNear, uCameraFar;
        uniform bool uOrthographic, uLinearSceneDepth, uHasSceneDepth;
        float viewDistance(float depth) {
          return uOrthographic ? -orthographicDepthToViewZ(depth, uCameraNear, uCameraFar)
            : -perspectiveDepthToViewZ(depth, uCameraNear, uCameraFar);
        }
        bool footprintOccluded() {
          if (!uHasSceneDepth) return false;
          float depth = texture2D(uSceneDepth, gl_FragCoord.xy / uDepthSize).r;
          float front = uLinearSceneDepth ? depth : viewDistance(depth);
          return front > 0.0 && front + 0.02 < viewDistance(gl_FragCoord.z);
        }
      `).replace("#include <clipping_planes_fragment>", `
        #include <clipping_planes_fragment>
        if (${discardWhen === "visible" ? "!" : ""}footprintOccluded()) discard;
      `);
    };
    material.customProgramCacheKey = () => `display-footprint-${discardWhen}`;
  }

  const lineGeometry = new LineGeometry().setPositions([...outline, outline[0]].flatMap(([x, z]) => [x, y, z]));
  const lineStyle = {
    color: BLUE, linewidth: 3, transparent: true, depthTest: false, depthWrite: false,
    toneMapped: false, fog: false,
  };
  const dashedMaterial = new LineMaterial({ ...lineStyle, dashed: true, dashSize: 0.075, gapSize: 0.045, opacity: 0.68 });
  const dashed = new Line2(lineGeometry, dashedMaterial).computeLineDistances();
  dashed.renderOrder = 2;
  scene.add(dashed);

  if (estimated) {
    compareDepth(dashedMaterial, "visible");
    const solidMaterial = new LineMaterial(lineStyle);
    compareDepth(solidMaterial, "occluded");
    const solid = new Line2(lineGeometry, solidMaterial);
    solid.renderOrder = 1;
    scene.add(solid);

    const shape = new Shape(outline.map(([x, z]) => new Vector2(x, -z)));
    const fillGeometry = new ShapeGeometry(shape).rotateX(-Math.PI / 2).translate(0, y, 0);
    const fillMaterial = new MeshBasicMaterial({
      color: "#38bdf8", opacity: 0.17, transparent: true,
      depthTest: false, depthWrite: false, toneMapped: false, fog: false,
    });
    compareDepth(fillMaterial, "occluded");
    scene.add(new Mesh(fillGeometry, fillMaterial));
  }

  return {
    render(renderer: WebGLRenderer, camera: PerspectiveCamera | OrthographicCamera,
      depth: Texture | null, linearDepth: boolean) {
      depthUniforms.uSceneDepth.value = depth;
      depthUniforms.uHasSceneDepth.value = depth !== null;
      depthUniforms.uLinearSceneDepth.value = linearDepth;
      depthUniforms.uOrthographic.value = "isOrthographicCamera" in camera;
      depthUniforms.uCameraNear.value = camera.near;
      depthUniforms.uCameraFar.value = camera.far;
      renderer.getDrawingBufferSize(depthUniforms.uDepthSize.value);
      const autoClear = renderer.autoClear;
      renderer.autoClear = false;
      try {
        renderer.render(scene, camera);
      } finally {
        renderer.autoClear = autoClear;
      }
    },
    dispose() {
      const geometries = new Set<LineGeometry | ShapeGeometry>();
      for (const object of scene.children) {
        const mesh = object as Mesh<LineGeometry | ShapeGeometry, MeshBasicMaterial | LineMaterial>;
        geometries.add(mesh.geometry);
        mesh.material.dispose();
      }
      for (const geometry of geometries) geometry.dispose();
    },
  };
}
