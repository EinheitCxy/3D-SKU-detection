import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/** Published scene geometry; the 70 orange points are an illustrative object sample. */
export function createPipelineScene(host, sample) {
  const motionPreference = matchMedia('(prefers-reduced-motion: reduce)');
  const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
  renderer.setClearColor('#f4fbff');
  const canvas = renderer.domElement;
  canvas.style.display = 'block';
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-label', '真实场景展示抽样；橙色为对象 199。拖拽旋转、滚轮缩放，方向键平移。');
  host.append(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, .001, 100);
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = !motionPreference.matches;
  controls.dampingFactor = .12;
  controls.screenSpacePanning = true;
  controls.listenToKeyEvents(canvas);

  // A screen-space circle keeps sparse, genuine samples legible when zoomed out.
  const sprite = document.createElement('canvas');
  sprite.width = sprite.height = 32;
  const spriteContext = sprite.getContext('2d');
  spriteContext.fillStyle = '#fff';
  spriteContext.beginPath();
  spriteContext.arc(16, 16, 15, 0, Math.PI * 2);
  spriteContext.fill();
  const pointTexture = new THREE.CanvasTexture(sprite);

  const blue = new THREE.Color('#199bcf');
  const orange = new THREE.Color('#ed8c27');
  const positions = [], colors = [];
  for (const point of sample.cloud) {
    positions.push(point[0], point[1], point[2]);
    colors.push(...(String(point[3]) === '199' ? orange : blue).toArray());
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  const material = new THREE.PointsMaterial({
    size: 4.5, sizeAttenuation: false, map: pointTexture, alphaTest: .25,
    vertexColors: true, transparent: true, opacity: .72,
  });
  const cloud = new THREE.Points(geometry, material);
  scene.add(cloud);

  const selectedGeometry = new THREE.BufferGeometry().setFromPoints(sample.sampled.map(point => new THREE.Vector3(...point)));
  const selectedMaterial = new THREE.PointsMaterial({
    size: 6.5, sizeAttenuation: false, map: pointTexture, alphaTest: .25,
    color: orange,
  });
  const selected = new THREE.Points(selectedGeometry, selectedMaterial);
  scene.add(selected);

  // Only the camera uses robust bounds. Every exported display point is retained.
  function framingBox(points, trim) {
    const axes = [0, 1, 2].map(axis => points.map(point => point[axis]).sort((a, b) => a - b));
    return new THREE.Box3(
      new THREE.Vector3(...axes.map(values => values[Math.floor((values.length - 1) * trim)])),
      new THREE.Vector3(...axes.map(values => values[Math.ceil((values.length - 1) * (1 - trim))])),
    );
  }
  const sceneBox = framingBox(sample.cloud, .01);
  const objectBox = framingBox(sample.sampled, 0);
  geometry.computeBoundingBox();
  const fullSceneBox = geometry.boundingBox.clone().union(objectBox);
  let objectOnly = false, visible = false, disposed = false, frame = 0;
  let width = 0, height = 0;

  function canRender() {
    return visible && !document.hidden && width > 0 && height > 0 && !disposed;
  }
  function requestRender() {
    if (frame || !canRender()) return;
    frame = requestAnimationFrame(() => {
      frame = 0;
      if (!canRender()) return;
      const changed = controls.update();
      renderer.render(scene, camera);
      if (changed && controls.enableDamping) requestRender();
    });
  }
  function resetView() {
    // Flush the old gesture before changing the target and scale.
    const damping = controls.enableDamping;
    controls.enableDamping = false;
    controls.update();
    const box = objectOnly ? objectBox : sceneBox;
    const center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(box.getSize(new THREE.Vector3()).length() / 2, .001);
    const verticalHalfFov = THREE.MathUtils.degToRad(camera.fov / 2);
    const halfFov = Math.min(verticalHalfFov, Math.atan(Math.tan(verticalHalfFov) * camera.aspect));
    const distance = radius / Math.sin(halfFov) * 1.12;
    const completeBox = objectOnly ? objectBox : fullSceneBox;
    const furthest = completeBox.getSize(new THREE.Vector3()).length()
      + completeBox.getCenter(new THREE.Vector3()).distanceTo(center);
    camera.near = Math.max(radius / 1000, .00001);
    camera.far = Math.max(distance + furthest * 2, radius * 50);
    camera.position.copy(center).addScaledVector(new THREE.Vector3(.28, .22, 1).normalize(), distance);
    camera.updateProjectionMatrix();
    controls.target.copy(center);
    controls.minDistance = radius * .08;
    controls.maxDistance = radius * 20;
    controls.update();
    controls.enableDamping = damping;
    controls.saveState();
    requestRender();
  }
  function updateVisibility() {
    controls.enabled = canRender();
    if (!canRender()) {
      cancelAnimationFrame(frame);
      frame = 0;
    } else requestRender();
  }
  function onMotionPreference() {
    controls.enableDamping = !motionPreference.matches;
    requestRender();
  }
  function focusCanvas() { canvas.focus({ preventScroll: true }); }
  controls.addEventListener('change', requestRender);
  canvas.addEventListener('pointerdown', focusCanvas);
  document.addEventListener('visibilitychange', updateVisibility);
  motionPreference.addEventListener('change', onMotionPreference);

  const resize = new ResizeObserver(() => {
    const bounds = host.getBoundingClientRect();
    width = bounds.width;
    height = bounds.height;
    if (width > 0 && height > 0) {
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      resetView();
    }
    updateVisibility();
  });
  resize.observe(host);
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    updateVisibility();
  });
  observer.observe(host);

  return {
    setStage(index) {
      material.opacity = index === 3 ? .4 : .72;
      requestRender();
    },
    setObjectOnly(value) {
      objectOnly = Boolean(value);
      cloud.visible = !objectOnly;
      selectedMaterial.size = objectOnly ? 8 : 6.5;
      canvas.setAttribute('aria-label', `${objectOnly ? '对象 199 的 70 个真实采样点' : '真实场景展示抽样；橙色为对象 199'}。拖拽旋转、滚轮缩放，方向键平移。`);
      resetView();
    },
    resetView,
    dispose() {
      disposed = true;
      cancelAnimationFrame(frame);
      resize.disconnect();
      observer.disconnect();
      document.removeEventListener('visibilitychange', updateVisibility);
      motionPreference.removeEventListener('change', onMotionPreference);
      canvas.removeEventListener('pointerdown', focusCanvas);
      controls.removeEventListener('change', requestRender);
      controls.dispose();
      geometry.dispose();
      material.dispose();
      selectedGeometry.dispose();
      selectedMaterial.dispose();
      pointTexture.dispose();
      renderer.dispose();
      canvas.remove();
    },
  };
}
