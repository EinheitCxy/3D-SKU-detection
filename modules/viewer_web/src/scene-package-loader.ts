import { assertLittleEndian, type ViewerBundle } from "./bundle-loader";
import { validateManifest, validateObjectIndex, validateSkuMasterData } from "./contracts";
import { loadTaskSkuMasterData } from "./sku-masterdata-loader";
import { validateSurfelVersion } from "./surfel-loader";

type Bytes = Uint8Array<ArrayBuffer>;
type Members = ReadonlyMap<string, Bytes>;
interface PackageEntry { name: string; offset: number; size: number; raw_size: number; codec: "raw" | "deflate" }
const decoder = new TextDecoder("utf-8", { fatal: true });
const requiredNames = ["manifest.json", "objects.json", "surfel.json", "positions.f32.bin", "normals.i8.bin",
  "surfel-u.f16.bin", "surfel-v.f16.bin", "surfel-frame.u8.bin", "surfel-depth.f16.bin"];
const fixedNames = new Set([...requiredNames, "surfel-scale.f16.bin", "sku_masterdata.json"]);

/** Load the SFP1 container; decoded member order and point slots are preserved. */
export async function loadScenePackage(archive: Blob | ArrayBuffer): Promise<ViewerBundle> {
  assertLittleEndian();
  const entries = await unpackScenePackage(archive instanceof ArrayBuffer ? archive : await archive.arrayBuffer());
  const manifest = validateManifest(json(entries, "manifest.json"));
  const positionBytes = member(entries, "positions.f32.bin");
  if (positionBytes.byteLength % 12 !== 0) throw new Error("Invalid SFP positions shape");
  const alignedPositions = positionBytes.byteOffset % 4 === 0 ? positionBytes : positionBytes.slice();
  const positions = new Float32Array(alignedPositions.buffer, alignedPositions.byteOffset, alignedPositions.byteLength / 4);
  const pointCount = positions.length / 3;
  const normalBytes = member(entries, "normals.i8.bin");
  if (normalBytes.byteLength !== pointCount * 3) throw new Error("Invalid SFP normals shape");
  const normals = new Int8Array(normalBytes.buffer, normalBytes.byteOffset, normalBytes.byteLength);
  const objects = validateObjectIndex(json(entries, "objects.json"), pointCount);
  for (const object of Object.values(objects)) for (const observation of object.observations) member(entries, observation.thumbnail);
  const knownSkuIds = new Set(Object.values(objects).flatMap(object => object.ordered_skus.map(sku => sku.sku_id)));
  const skuMasterData = entries.has("sku_masterdata.json")
    ? validateSkuMasterData(json(entries, "sku_masterdata.json"), knownSkuIds)
    : await loadTaskSkuMasterData(objects);
  const assets = createAssets(entries);
  return { manifest, objects, skuMasterData, positions, normals, colors: null, pointCount,
    generationUrl: "sfp://scene/", readAssetBytes: assets.read, resolveAssetUrl: assets.resolve, disposeAssets: assets.dispose };
}

export async function unpackScenePackage(buffer: ArrayBuffer): Promise<Members> {
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength < 8 || decoder.decode(bytes.subarray(0, 4)) !== "SFP1") throw new Error("Invalid SFP1 header");
  const headerSize = new DataView(buffer).getUint32(4, true);
  if (headerSize > bytes.byteLength - 8) throw new Error("Truncated SFP header");
  let header: unknown;
  try { header = JSON.parse(decoder.decode(bytes.subarray(8, 8 + headerSize))); }
  catch (error) { throw new Error("Invalid SFP header JSON", { cause: error }); }
  if (!isRecord(header) || header.version !== 1 || !Array.isArray(header.entries)) throw new Error("Unsupported SFP version or entries");
  const payload = bytes.subarray(8 + headerSize);
  const names = new Set<string>();
  const descriptors: PackageEntry[] = header.entries.map((entry: unknown) => {
    if (!isRecord(entry) || typeof entry.name !== "string" || !allowedName(entry.name)
      || !integer(entry.offset) || !integer(entry.size) || !integer(entry.raw_size)
      || (entry.codec !== "raw" && entry.codec !== "deflate")) throw new Error("Invalid SFP entry descriptor");
    if (names.has(entry.name)) throw new Error(`Duplicate SFP member: ${entry.name}`);
    names.add(entry.name);
    if (entry.offset > payload.byteLength || entry.size > payload.byteLength - entry.offset) throw new Error(`SFP member exceeds payload: ${entry.name}`);
    if (entry.codec === "raw" && entry.size !== entry.raw_size) throw new Error(`SFP raw size mismatch: ${entry.name}`);
    return entry as unknown as PackageEntry;
  });
  const ordered = [...descriptors].sort((a, b) => a.offset - b.offset);
  for (let index = 1; index < ordered.length; index++) {
    if (ordered[index].offset < ordered[index - 1].offset + ordered[index - 1].size) throw new Error("Overlapping SFP members");
  }
  for (const name of requiredNames) if (!names.has(name)) throw new Error(`Missing SFP member: ${name}`);
  const entries = new Map<string, Bytes>();
  // Sequential inflation bounds transient memory; arrays own allocations rather than the archive.
  for (const entry of descriptors) {
    const content = payload.subarray(entry.offset, entry.offset + entry.size);
    entries.set(entry.name, entry.codec === "deflate" ? await inflate(content, entry.raw_size, entry.name) : content.slice());
  }
  const metadata = json(entries, "surfel.json");
  if (validateSurfelVersion(metadata) === 3 && !entries.has("surfel-scale.f16.bin")) throw new Error("Missing SFP member: surfel-scale.f16.bin");
  if (!isRecord(metadata) || !Array.isArray(metadata.frames)) throw new Error("Invalid SFP Surfel frames");
  for (const frame of metadata.frames) {
    if (!isRecord(frame) || typeof frame.texture !== "string" || !/^surfel-texture-\d+\.jpg$/.test(frame.texture)) throw new Error("Invalid SFP Surfel texture");
    member(entries, frame.texture);
  }
  return entries;
}

async function inflate(content: Bytes, size: number, name: string): Promise<Bytes> {
  const reader = new Blob([content]).stream().pipeThrough(new DecompressionStream("deflate")).getReader();
  const output = new Uint8Array(size);
  let offset = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value.byteLength > size - offset) throw new Error("decoded size mismatch");
      output.set(value, offset); offset += value.byteLength;
    }
    if (offset !== size) throw new Error("decoded size mismatch");
    return output;
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw new Error(`SFP DEFLATE decode failed: ${name}`, { cause: error });
  } finally { reader.releaseLock(); }
}

function createAssets(entries: Members) {
  const sources = new Map(entries);
  const urls = new Map<string, string>();
  let disposed = false;
  try {
    for (const [name, content] of sources) if (name.endsWith(".jpg")) {
      urls.set(name, URL.createObjectURL(new Blob([content], { type: "image/jpeg" })));
      sources.delete(name);
    }
    return {
      read(name: string) { if (disposed) throw new Error("SFP assets have been disposed"); return member(sources, name); },
      resolve(name: string) {
        if (disposed) throw new Error("SFP assets have been disposed");
        const known = urls.get(name);
        if (known !== undefined) return known;
        const url = URL.createObjectURL(new Blob([member(sources, name)], { type: "application/octet-stream" }));
        urls.set(name, url); return url;
      },
      dispose() {
        if (disposed) return;
        disposed = true;
        for (const url of urls.values()) URL.revokeObjectURL(url);
        urls.clear(); sources.clear();
      },
    };
  } catch (error) {
    for (const url of urls.values()) URL.revokeObjectURL(url);
    throw error;
  }
}

function json(entries: Members, name: string): unknown {
  try { return JSON.parse(decoder.decode(member(entries, name))); }
  catch (error) { throw new Error(`Invalid SFP JSON: ${name}`, { cause: error }); }
}
function member(entries: Members, name: string): Bytes {
  const content = entries.get(name);
  if (content === undefined) throw new Error(`Missing SFP member: ${name}`);
  return content;
}
function isRecord(value: unknown): value is Record<string, unknown> { return value !== null && typeof value === "object" && !Array.isArray(value); }
function integer(value: unknown): value is number { return Number.isSafeInteger(value) && (value as number) >= 0; }
function allowedName(name: string): boolean {
  return fixedNames.has(name) || /^surfel-texture-\d+\.jpg$/.test(name) || /^thumbs\/[^/]+\.jpg$/.test(name) && name !== "thumbs/.jpg";
}
