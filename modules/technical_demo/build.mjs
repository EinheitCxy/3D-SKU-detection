import { createRequire } from 'node:module';
import { copyFile, link, mkdir, readFile, rm } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { prepareSample, writeScenePackage } from './prepare-sample.mjs';

const require = createRequire(import.meta.url);
const { build } = require('esbuild');
const root = path.dirname(fileURLToPath(import.meta.url));
const dist = path.resolve(process.env.DEMO_DIST_DIR ?? path.join(root, 'dist'));
const bundle = path.resolve(root, '../../Output/technical-demo-5180/viewer');
async function currentGeneration(directory) {
  const { run_id: runId } = JSON.parse(await readFile(path.join(directory, 'CURRENT'), 'utf8'));
  if (typeof runId !== 'string' || !/^[a-f0-9]{32}$/.test(runId)) throw new Error('Invalid Demo Viewer generation');
  return path.join(directory, 'runs', runId);
}
await mkdir(dist, { recursive: true });
const original = await currentGeneration(bundle);
const sample = process.env.DEMO_REPAIRED_GENERATION
  ? path.resolve(process.env.DEMO_REPAIRED_GENERATION)
  : await currentGeneration(path.join(path.dirname(bundle), 'whole-display')).catch(error => {
    if (error.code === 'ENOENT') return original;
    throw error;
  });
await prepareSample(root, dist, sample);
if (sample !== original) {
  const review = path.join(dist, 'surface-review');
  await mkdir(review, { recursive: true });
  await rm(path.join(review, 'scene.sfp'), { force: true });
  await link(path.join(dist, 'scene.sfp'), path.join(review, 'scene.sfp'));
  await writeScenePackage(root, original, path.join(review, 'original.sfp'));
  await copyFile(path.join(sample, 'surface-repair.json'), path.join(review, 'report.json'));
} else {
  await Promise.all(['original.sfp', 'scene.sfp', 'report.json'].map(name =>
    rm(path.join(dist, 'surface-review', name), { force: true })));
}
await build({
  entryPoints: { main: path.join(root, 'src/main.js'), viewer: path.join(root, 'src/embedded-viewer.ts') },
  outdir: dist,
  bundle: true, format: 'esm', target: 'chrome130', minify: true,
  nodePaths: [path.dirname(path.dirname(path.dirname(require.resolve('three'))))],
  plugins: [{ name: 'masterdata-url', setup(build) {
    build.onResolve({ filter: /masterdata\.json\?url$/ }, () => ({ path: 'masterdata', namespace: 'demo-url' }));
    build.onLoad({ filter: /.*/, namespace: 'demo-url' }, () => ({ contents: 'export default "/viewer-masterdata.json"', loader: 'js' }));
  } }],
  define: { __DEMO_COS_BASE__: JSON.stringify(process.env.DEMO_COS_BASE ?? '') },
  logLevel: 'info',
});
await Promise.all(['index.html', 'viewer.html', 'style.css', 'viewer-embed.css'].map(name => copyFile(path.join(root, name), path.join(dist, name))));
