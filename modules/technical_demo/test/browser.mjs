import assert from 'node:assert/strict';
import { writeFile } from 'node:fs/promises';
import { chromium } from '/usr/local/lib/python3.10/dist-packages/playwright/driver/package/index.mjs';

const report = { errors: [], scene_requests: [], api_posts: [], video_statuses: [], checks: {} };
const browser = await chromium.launch({ headless: true, args: ['--no-sandbox', '--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan', '--enable-features=Vulkan', '--use-vulkan=native'] });
try {
  const context = await browser.newContext({ viewport: { width: 1536, height: 1120 }, deviceScaleFactor: 1, reducedMotion: 'reduce' });
  const page = await context.newPage();
  await page.addInitScript(() => window.addEventListener('message', event => {
    if (event.data?.source === 'retail-demo-viewer' && event.data.type === 'area') window.latestArea = event.data.data;
  }));
  page.on('pageerror', error => report.errors.push(String(error)));
  page.on('request', request => {
    if (request.url().endsWith('/scene.sfp')) report.scene_requests.push(request.url());
    if (request.method() === 'POST') report.api_posts.push(request.url());
  });
  page.on('response', response => { if (response.url().endsWith('/media/scan.webm')) report.video_statuses.push(response.status()); });
  const sampleResponse = await context.request.get('http://127.0.0.1:5180/sample.json');
  assert.ok(sampleResponse.ok());
  const { globalId } = await sampleResponse.json();
  await page.goto('http://127.0.0.1:5180/', { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForFunction(() => document.querySelectorAll('#filmstrip button').length === 29);
  assert.equal(await page.locator('#viewer-frame').getAttribute('src'), null);
  assert.equal(report.scene_requests.length, 0);
  assert.equal(await page.locator('#technical-details').getAttribute('open'), null);
  assert.equal(await page.locator('#profiling').getAttribute('open'), null);
  assert.equal(await page.locator('#api-details').getAttribute('open'), null);
  assert.equal(await page.locator('#viewer').isVisible(), false);
  await page.locator('#play-video').click();
  await page.waitForFunction(() => document.querySelector('#scan-video').currentTime > .5, {}, { timeout: 30000 });
  report.video_duration = await page.locator('#scan-video').evaluate(video => video.duration);
  assert.ok(report.video_duration > 42 && report.video_duration < 44);
  await page.locator('#scan-video').evaluate(video => { video.currentTime = 21; });
  await page.waitForFunction(() => { const video = document.querySelector('#scan-video'); return !video.seeking && video.readyState >= 2 && video.currentTime >= 21; });
  await page.locator('#scan-video').evaluate(video => video.pause());
  assert.ok(report.video_statuses.includes(206));
  report.checks.real_video_playback_seek_and_no_early_sfp = true;
  await page.screenshot({ path: '/evidence/media-v3-step-1-video.png', fullPage: true });

  for (let index = 1; index < 4; index++) {
    await page.locator(`#step-${index}`).click();
    assert.equal(await page.locator(`#media-${index}`).isVisible(), true);
    assert.equal(await page.locator('#viewer').isVisible(), false);
    for (let other = 0; other < 5; other++) if (other !== index) assert.equal(await page.locator(`#media-${other}`).isVisible(), false);
    assert.equal(await page.locator('#stage-count').textContent(), `0${index + 1} / 05`);
    if (index === 1) {
      assert.equal(await page.locator('#scan-video').evaluate(video => video.paused), true);
      await page.locator('#filmstrip button[data-frame="14"]').click();
      assert.match(await page.locator('#frame-caption').textContent(), /14/);
      await page.locator('.gallery-photo.current').click();
      assert.equal(await page.locator('#image-dialog').isVisible(), true);
      await page.keyboard.press('Escape');
      assert.equal(await page.locator('#image-dialog').isVisible(), false);
      await page.locator('#frame-next').click();
      assert.match(await page.locator('#frame-caption').textContent(), /15/);
      await page.locator('#filmstrip button[data-frame="9"]').click();
      report.checks.gallery_29_frames_lightbox_and_navigation = true;
    }
    if (index === 2) {
      const cloud = page.locator('#pipeline-canvas canvas');
      await cloud.waitFor();
      report.renderer = await cloud.evaluate(canvas => {
        const gl = canvas.getContext('webgl2'), extension = gl.getExtension('WEBGL_debug_renderer_info');
        return extension ? gl.getParameter(extension.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
      });
      assert.ok(report.renderer);
      assert.match(await cloud.getAttribute('aria-label'), /70/);
      const bounds = await cloud.boundingBox();
      await page.mouse.move(bounds.x + bounds.width * .45, bounds.y + bounds.height * .5);
      await page.mouse.down(); await page.mouse.move(bounds.x + bounds.width * .65, bounds.y + bounds.height * .6, { steps: 8 }); await page.mouse.up();
      await page.locator('#isolate-points').click();
      assert.equal(await page.locator('#isolate-points').getAttribute('aria-pressed'), 'false');
      await page.locator('#isolate-points').click(); await page.locator('#reset-points').click();
      assert.ok(await page.locator('#sample-projection circle').count() > 0);
      report.checks.interactive_sample_cloud_and_isolation = true;
    }
    if (index === 3) {
      assert.equal(await page.locator('.observation-card').count(), 3);
      assert.equal(await page.locator('#match-result-count').textContent(), '3');
      await page.locator('#match-toggle').click();
      assert.equal(await page.locator('#match-result-count').textContent(), '1');
      assert.deepEqual(await page.locator('.object-label').allTextContents(), Array(3).fill('GLOBAL ID ' + globalId));
      report.checks.three_observations_one_instance = true;
    }
    await page.screenshot({ path: `/evidence/media-v3-step-${index + 1}.png`, fullPage: true });
  }
  assert.equal(report.scene_requests.length, 0);
  report.checks.four_distinct_stages_without_viewer_or_sfp = true;
  await page.locator('#inspect-match').click();
  assert.equal(await page.locator('#media-4').isVisible(), true);
  await page.waitForFunction(() => document.getElementById('viewer-status').textContent.includes('真实场景已载入'), {}, { timeout: 120000 });
  const frame = page.frames().find(item => item.url().includes('/viewer.html'));
  assert.ok(frame);
  await frame.waitForFunction(id => document.querySelector('#object-select').value === id, globalId);
  assert.equal(await frame.locator('#object-select option').count() - 1, 408);
  assert.equal(await frame.locator('#observations figure').count(), 3);
  assert.equal(report.scene_requests.length, 1);
  report.checks.lazy_viewer_and_queued_highlight = true;
  await page.waitForTimeout(500);
  await page.screenshot({ path: '/evidence/media-v3-step-5-viewer.png', fullPage: true });
  await frame.locator('#object-select').selectOption('106'); await frame.locator('#focus-object').click();
  await page.waitForTimeout(500); await frame.locator('#clear-selection').click();
  const canvas = frame.locator('.canvas-host canvas');
  let box = await canvas.boundingBox();
  await canvas.click({ position: { x: box.width / 2, y: box.height / 2 } });
  await frame.waitForFunction(() => document.querySelector('#object-select').value === '106');
  report.checks.native_canvas_pick = true;

  await page.locator('#draw-area').click();
  await page.waitForFunction(() => window.latestArea?.active === true);
  box = await canvas.boundingBox();
  for (const [x, y] of [[.42,.42],[.6,.42],[.6,.6],[.42,.6]]) await canvas.click({ position: { x: box.width * x, y: box.height * y } });
  await frame.getByRole('button', { name: '闭合区域', exact: true }).click();
  await page.waitForFunction(() => window.latestArea?.closed === true);
  const measured = await page.evaluate(() => window.latestArea);
  const width = Math.hypot(measured.vertices[1][0] - measured.vertices[0][0], measured.vertices[1][1] - measured.vertices[0][1]);
  const height = Math.hypot(measured.vertices[3][0] - measured.vertices[0][0], measured.vertices[3][1] - measured.vertices[0][1]);
  assert.ok(measured.areaM2 > 0 && Math.abs(width * height - measured.areaM2) < 1e-8);
  assert.match(await page.locator('#area-result').textContent(), new RegExp(measured.areaM2.toFixed(4)));
  assert.equal(await page.locator('#highlight-example').isEnabled(), false);
  report.area = measured;
  await page.screenshot({ path: '/evidence/media-v3-area.png', fullPage: true });
  await page.locator('#step-1').click(); await page.locator('#step-4').click();
  assert.equal(report.scene_requests.length, 1);
  assert.equal((await page.evaluate(() => window.latestArea)).areaM2, measured.areaM2);
  assert.equal(await frame.locator('.area-measurement-overlay polygon').count(), 1);
  report.checks.viewer_and_area_persist_across_steps_without_redownload = true;
  await frame.getByRole('button', { name: '撤销', exact: true }).click();
  await page.waitForFunction(() => window.latestArea?.closed === false);
  await frame.getByRole('button', { name: '闭合区域', exact: true }).click();
  await page.waitForFunction(() => window.latestArea?.closed === true);
  assert.equal((await page.evaluate(() => window.latestArea)).areaM2, measured.areaM2);
  await page.locator('#step-3').click(); await page.locator('#inspect-match').click();
  await page.waitForFunction(() => window.latestArea?.active === false);
  assert.equal(await frame.locator('#object-select').inputValue(), globalId);
  assert.equal((await page.evaluate(() => window.latestArea)).areaM2, measured.areaM2);
  assert.equal(report.scene_requests.length, 1);
  report.checks.match_focus_exits_measurement_preserving_polygon = true;
  await frame.getByRole('button', { name: '重画', exact: true }).click();
  box = await canvas.boundingBox();
  for (const [x,y] of [[.4,.4],[.6,.6],[.4,.6],[.6,.4]]) await canvas.click({ position: { x: box.width * x, y: box.height * y } });
  await frame.getByRole('button', { name: '闭合区域', exact: true }).click();
  await page.waitForFunction(() => window.latestArea?.error != null);
  assert.equal((await page.evaluate(() => window.latestArea)).areaM2, null);
  await frame.getByRole('button', { name: '重画', exact: true }).click();
  await frame.getByRole('button', { name: '退出测量', exact: true }).click();
  await frame.locator('.area-measurement > button').click();
  report.checks.area_calculation_undo_redraw_self_intersection = true;
  await page.locator('#technical-details > summary').click();
  await page.locator('#route').selectOption('calibrated');
  let example = JSON.parse(await page.locator('#code-example').textContent());
  assert.ok(example.cameras && !example.depths);
  await page.locator('#route').selectOption('da3');
  example = JSON.parse(await page.locator('#code-example').textContent()); assert.ok(!example.cameras);
  await page.locator('#route').selectOption('promptda');
  example = JSON.parse(await page.locator('#code-example').textContent()); assert.ok(example.cameras && example.depths && example.confidences);
  await page.locator('#technical-details > summary').click();
  await page.locator('#profiling > summary').click();
  for (const profile of ['model','matching','delivery']) {
    await page.locator(`#profile-tab-${profile}`).click(); assert.equal(await page.locator(`#profile-${profile}`).isVisible(), true);
  }
  await page.locator('#profiling > summary').click();
  await page.locator('#api-details > summary').click();
  await page.locator('#export-glb').check(); await page.locator('#output-tab').click();
  assert.equal(JSON.parse(await page.locator('#code-example').textContent()).scene_glb, '<GLB bytes>');
  await page.locator('#export-glb').uncheck();
  assert.equal(JSON.parse(await page.locator('#code-example').textContent()).scene_glb, null);
  await page.locator('#api-details > summary').click();
  await page.locator('#expand-viewer').click(); assert.equal(await page.locator('#expand-viewer').getAttribute('aria-pressed'), 'true');
  await page.keyboard.press('Escape'); assert.equal(await page.locator('#expand-viewer').getAttribute('aria-pressed'), 'false');
  report.checks.details_profiles_routes_and_glb = true;

  await page.setViewportSize({ width: 390, height: 844 });
  for (let index = 0; index < 5; index++) {
    await page.locator(`#step-${index}`).click();
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), `no page overflow on mobile step ${index + 1}`);
    await page.screenshot({ path: `/evidence/media-v3-mobile-${index + 1}.png`, fullPage: true });
  }
  report.checks.mobile_all_five_stages = true;
  await page.setViewportSize({ width: 1536, height: 1120 });
  await context.route('**/global-id-mapping/demo-missing-task/scene.sfp', route => route.fulfill({ status: 404, body: 'Missing', headers: { 'Access-Control-Allow-Origin': '*' } }));
  await frame.locator('#view-fit').click();
  await page.locator('.task-settings > summary').click();
  await page.locator('#taskID').fill('demo-missing-task'); await page.locator('#task-form button[type=submit]').click();
  await page.waitForFunction(() => document.getElementById('viewer-status').textContent.includes('场景加载失败'), {}, { timeout: 30000 });
  assert.equal(await page.locator('#draw-area').isEnabled(), false);
  assert.equal(report.api_posts.length, 0); assert.deepEqual(report.errors, []);
  report.checks.task_failure_visible = true;
  report.chrome = browser.version(); report.passed = true;
} finally {
  await writeFile('/evidence/browser-media-v3.json', JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report)); await browser.close();
}
