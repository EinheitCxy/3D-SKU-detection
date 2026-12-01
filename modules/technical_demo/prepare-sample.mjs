import { readFile, writeFile, mkdir, stat, rename, rm } from 'node:fs/promises';
import path from 'node:path';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';

const ffmpeg = process.env.FFMPEG_BIN || 'ffmpeg';

export async function writeScenePackage(root, directory, output) {
  const pending = output + '.pending';
  await rm(pending, { force: true });
  try {
    await promisify(execFile)('uv', [
      'run', '--offline', '--no-project', 'python',
      path.resolve(root, '../../src/surfel_delivery.py'), directory, pending,
    ]);
    await rename(pending, output);
  } finally {
    await rm(pending, { force: true });
  }
}

// Small presentation sample from an existing export; never reruns inference or matching.
export async function prepareSample(root, dist, directory) {
  const sourceVideo = path.resolve(root, '../../fd-videos/3.mp4');
  const previewVideo = path.join(dist, 'scan-preview.webm');
  const previewStat = await stat(previewVideo).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
  if (!previewStat || previewStat.mtimeMs < (await stat(sourceVideo)).mtimeMs) {
    // VP8 preview plays in the project's Chromium build, which excludes H.264.
    // Write a separate temporary file so an interrupted encode is never served.
    const temporaryVideo = path.join(dist, 'scan-preview.pending.webm');
    await promisify(execFile)(ffmpeg, ['-hide_banner', '-loglevel', 'error', '-y', '-threads', '1', '-i', sourceVideo,
      '-vf', 'scale=540:-2,fps=24', '-an', '-c:v', 'libvpx', '-deadline', 'good', '-cpu-used', '5', '-crf', '10', '-b:v', '1100k', '-threads', '2', temporaryVideo]);
    await rename(temporaryVideo, previewVideo);
  }
  const thumbs = path.join(dist, 'frames');
  await mkdir(thumbs, { recursive: true });
  const lastThumb = await stat(path.join(thumbs, 'frame-28.jpg')).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
  if (!lastThumb || lastThumb.mtimeMs < (await stat(path.join(directory, 'surfel-texture-28.jpg'))).mtimeMs) {
    await promisify(execFile)(ffmpeg, ['-hide_banner', '-loglevel', 'error', '-y', '-threads', '1', '-framerate', '1', '-i',
      path.join(directory, 'surfel-texture-%d.jpg'), '-vf', 'scale=180:-2', '-frames:v', '29', '-q:v', '5', '-threads', '1', '-start_number', '0', path.join(thumbs, 'frame-%02d.jpg')]);
  }
  const [manifest, objects, surfel] = await Promise.all(['manifest', 'objects', 'surfel'].map(async name => JSON.parse(await readFile(path.join(directory, name + '.json'), 'utf8'))));
  const bytes = await readFile(path.join(directory, 'positions.f32.bin'));
  const positions = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const point = index => Array.from(positions.subarray(index * 3, index * 3 + 3));
  const transform = (p, m) => [0, 1, 2].map(r => p.reduce((sum, value, c) => sum + value * m[r * 4 + c], m[r * 4 + 3]));
  const cloud = [];
  for (const [id, object] of Object.entries(objects)) {
    const indices = object.point_ranges.flatMap(([a, b]) => Array.from({ length: Math.min(6, b - a) }, (_, i) => a + Math.floor(i * (b - a) / Math.min(6, b - a))));
    for (const index of indices) cloud.push([...transform(point(index), manifest.world_to_view).map(v => +v.toFixed(4)), id]);
  }
  const match = Object.entries(objects).find(([, candidate]) => candidate.observations.some(
    observation => observation.image_id === 9 && observation.object_id === 3,
  ));
  if (!match || !match[1].point_ranges.length) throw new Error('Demo exemplar is missing from the scene');
  const [globalId, object] = match;
  const [start, end] = object.point_ranges[0];
  const sampled = Array.from({ length: 70 }, (_, i) => point(start + Math.floor(i * (end - start) / 70)));
  const frameById = new Map(surfel.frames.map(frame => [frame.image_id, frame]));
  const observations = object.observations.map(observation => {
    const frame = frameById.get(observation.image_id);
    const projected = sampled.map(p => {
      const camera = frame.extrinsic.map(row => row.slice(0, 3).reduce((sum, value, i) => sum + value * p[i], row[3]));
      if (camera[2] <= 0) return null;
      const pixel = frame.intrinsic.map(row => row.reduce((sum, value, i) => sum + value * camera[i], 0));
      const uv = [pixel[0] / pixel[2], pixel[1] / pixel[2], 1];
      const source = frame.processed_to_source.map(row => row.reduce((sum, value, i) => sum + value * uv[i], 0));
      return source.slice(0, 2).map(value => +(value / source[2]).toFixed(2));
    }).filter(p => p && p[0] >= 0 && p[1] >= 0 && p[0] < frame.source_size[0] && p[1] < frame.source_size[1]);
    return { ...observation, texture: frame.texture, size: frame.texture_size, projected };
  });
  await writeFile(path.join(dist, 'sample.json'), JSON.stringify({
    backend: manifest.backend, frames: surfel.frames.map(frame => ({ id: frame.image_id, texture: frame.texture })),
    objectCount: Object.keys(objects).length, observationsCount: Object.values(objects).reduce((n, entry) => n + entry.observations.length, 0),
    pointCount: positions.length / 3, globalId, object, observations, cloud,
    sampled: sampled.map(p => transform(p, manifest.world_to_view)),
    note: 'Published geometry subsample, not a historical matching trace. Projections do not independently validate matching.',
  }));
  await writeScenePackage(root, directory, path.join(dist, 'scene.sfp'));
  await writeFile(path.join(dist, '.sample-generation'), directory + '\n');
}
