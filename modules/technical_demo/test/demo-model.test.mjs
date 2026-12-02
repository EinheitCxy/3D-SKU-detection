import { test } from 'node:test';
import assert from 'node:assert/strict';
import { SAMPLE_SCENE, SAMPLE_TASK, lidarSceneUrl, viewerUrl, requestExample, stages } from '../src/demo-model.js';

test('Omnio taskID reaches the existing Viewer query without changing its value', () => {
  const id = 'task + /汉字?&';
  const url = new URL(viewerUrl(id, 'http://localhost:5180/?route=promptda'));
  assert.equal(url.origin, 'http://localhost:5180');
  assert.equal(url.pathname, '/viewer.html');
  assert.equal(url.searchParams.get('recognition_task_id'), id);
  assert.equal(url.searchParams.has('taskID'), false);
});

test('an explicit Viewer URL is used as configured, with no replacement on failure', () => {
  const url = new URL(viewerUrl(SAMPLE_TASK, 'https://demo.example/?viewer=https%3A%2F%2Fviewer.example%2F%3Frender%3Dsurfel'));
  assert.equal(url.origin, 'https://viewer.example');
  assert.equal(url.searchParams.get('render'), 'surfel');
  assert.equal(url.searchParams.get('scene'), `https://demo.example${SAMPLE_SCENE}`);
  assert.throws(() => viewerUrl('a', 'http://demo/?viewer=javascript%3Aalert(1)'), /HTTP/);
});

test('the three request examples reflect backend routing and optional GLB', () => {
  const rgb = requestExample('Omnio-123', 'da3', false);
  const calibrated = requestExample('Omnio-123', 'calibrated', false);
  const lidar = requestExample('Omnio-123', 'promptda', true);
  assert.equal(rgb.taskID, 'Omnio-123');
  assert.equal('task_id' in rgb, false);
  assert.equal('cameras' in rgb, false);
  assert.equal('cameras' in calibrated, true);
  assert.equal('intrinsics' in calibrated.cameras, true);
  assert.equal('extrinsics' in calibrated.cameras.frames['1'], true);
  assert.equal('depths' in calibrated, false);
  assert.equal('depths' in lidar && 'confidences' in lidar, true);
  assert.equal(rgb.export_glb, false);
  assert.equal(lidar.export_glb, true);
  assert.match(stages('promptda')[2].note, /DA3 和 SAM3.1 PVS/);
  assert.deepEqual(stages('promptda').map(stage => stage.name), ['视频', '图片', 'Sample 点', '匹配', '可视化']);
  for (const route of ['promptda', 'calibrated', 'da3']) {
    for (const stage of stages(route)) assert.ok(stage.input && stage.output && stage.details.length === 3);
  }
});

test('LiDAR scene IDs resolve only to local SFP files', () => {
  assert.equal(lidarSceneUrl('6e04b276'), '/lidar-scenes/6e04b276.sfp');
  assert.throws(() => lidarSceneUrl('../secret'), /LiDAR/);
  assert.throws(() => lidarSceneUrl('https://elsewhere.example/scene.sfp'), /LiDAR/);
});
