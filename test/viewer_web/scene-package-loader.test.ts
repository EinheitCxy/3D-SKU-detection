import { afterEach, describe, expect, it, vi } from "vitest";
import { loadScenePackage, unpackScenePackage } from "../../modules/viewer_web/src/scene-package-loader";

const encoder = new TextEncoder();
type Entry = { name: string; offset: number; size: number; raw_size: number; codec: string };
type Header = { version: number; entries: Entry[] };
const json = (value: unknown) => encoder.encode(JSON.stringify(value));
const bytes = (values: Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>) => new Uint8Array(values.buffer);

function members(): Map<string, Uint8Array<ArrayBuffer>> {
  return new Map([
    ["manifest.json", json({ schema_version: "3.0.0", dataset_name: "paired-scene", backend: "DA3", frame_count: 1,
      display_bounds: [0, 0, 0, 6, 6, 6], world_to_view: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] })],
    ["objects.json", json({
      "9": { ordered_skus: [{ sku_id: "B", sku_name: "Second" }], point_ranges: [[1, 2]],
        observations: [{ image_id: 7, object_id: 8, removed: false, thumbnail: "thumbs/9_7.jpg" }] },
      "2": { ordered_skus: [{ sku_id: "A", sku_name: "First" }], point_ranges: [[0, 1]],
        observations: [{ image_id: 7, object_id: 3, removed: false, thumbnail: "thumbs/2_7.jpg" }] },
    })],
    ["sku_masterdata.json", json(Object.fromEntries(["A", "B"].map(id => [id,
      { manufacturer: "M", brand: id, category: "C", is_posm: false }])))],
    ["positions.f32.bin", bytes(new Float32Array([1, 2, 3, 4, 5, 6]))],
    ["normals.i8.bin", new Uint8Array([0, 0, 127, 0, 127, 0])],
    ["surfel.json", json({ version: 3, point_count: 2, grid_size: [2, 1], frames: [
      { image_id: 7, texture: "surfel-texture-0.jpg", texture_size: [2, 1], source_size: [2, 1],
        intrinsic: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], extrinsic: [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]],
        processed_to_source: [[1, 0, 0], [0, 1, 0], [0, 0, 1]] },
    ] })],
    ["surfel-u.f16.bin", bytes(new Uint16Array([0x3c00, 0, 0, 0x3c00, 0, 0]))],
    ["surfel-v.f16.bin", bytes(new Uint16Array([0, 0x3c00, 0, 0, 0x3c00, 0]))],
    ["surfel-frame.u8.bin", new Uint8Array([0, 0])],
    ["surfel-depth.f16.bin", bytes(new Uint16Array([0x3c00, 0x4000]))],
    ["surfel-scale.f16.bin", bytes(new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0x3c00]))],
    ["surfel-texture-0.jpg", new Uint8Array([255, 216, 255, 217])],
    ["thumbs/9_7.jpg", new Uint8Array([255, 216, 9, 217])],
    ["thumbs/2_7.jpg", new Uint8Array([255, 216, 2, 217])],
  ]);
}

async function pack(source = members(), mutate?: (header: Header) => void, corruptName?: string): Promise<ArrayBuffer> {
  const header: Header = { version: 1, entries: [] };
  const payload: Uint8Array<ArrayBuffer>[] = [];
  let offset = 0;
  for (const [name, raw] of source) {
    const codec = name.endsWith(".jpg") ? "raw" : "deflate";
    const encoded = codec === "raw" ? raw : new Uint8Array(await new Response(new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate"))).arrayBuffer());
    if (name === corruptName) encoded.fill(255);
    header.entries.push({ name, offset, size: encoded.byteLength, raw_size: raw.byteLength, codec });
    payload.push(encoded); offset += encoded.byteLength;
  }
  mutate?.(header);
  const description = json(header);
  const prefix = new Uint8Array(8); prefix.set(encoder.encode("SFP1"));
  new DataView(prefix.buffer).setUint32(4, description.byteLength, true);
  return new Blob([prefix, description, ...payload]).arrayBuffer();
}

afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });

describe("SFP scene package", () => {
  it("preserves point slots, SKU ranges, frame links and thumbnail bytes without point colors", async () => {
    const fetcher = vi.fn(() => { throw new Error("self-contained package must not fetch master data"); });
    vi.stubGlobal("fetch", fetcher);
    const bundle = await loadScenePackage(new Blob([await pack()]));
    expect([...bundle.positions]).toEqual([1, 2, 3, 4, 5, 6]);
    expect(bundle.colors).toBeNull();
    expect(bundle.pointCount).toBe(2);
    expect(bundle.objects["9"].point_ranges).toEqual([[1, 2]]);
    expect(bundle.objects["9"].ordered_skus[0].sku_id).toBe("B");
    expect(bundle.objects["2"].point_ranges).toEqual([[0, 1]]);
    expect(bundle.objects["2"].observations[0].image_id).toBe(7);
    expect([...bundle.readAssetBytes!("surfel-frame.u8.bin")]).toEqual([0, 0]);
    expect(fetcher).not.toHaveBeenCalled();
    bundle.disposeAssets?.();
  });

  it("reuses object URLs and releases them once, including failure during URL creation", async () => {
    const create = vi.spyOn(URL, "createObjectURL");
    const revoke = vi.spyOn(URL, "revokeObjectURL");
    const bundle = await loadScenePackage(await pack());
    const first = bundle.resolveAssetUrl("thumbs/9_7.jpg");
    expect(bundle.resolveAssetUrl("thumbs/9_7.jpg")).toBe(first);
    expect([...new Uint8Array(await (await fetch(first)).arrayBuffer())]).toEqual([255, 216, 9, 217]);
    const allocated = create.mock.results.filter(result => result.type === "return").map(result => result.value);
    bundle.disposeAssets?.(); bundle.disposeAssets?.();
    expect(revoke.mock.calls.map(([url]) => url)).toEqual(allocated);
    expect(() => bundle.readAssetBytes!("surfel.json")).toThrow(/disposed/);
    create.mockReset(); revoke.mockClear();
    create.mockReturnValueOnce("blob:owned").mockImplementationOnce(() => { throw new Error("allocation failed"); });
    await expect(loadScenePackage(await pack())).rejects.toThrow("allocation failed");
    expect(revoke).toHaveBeenCalledExactlyOnceWith("blob:owned");
  });

  it("uses the existing external master-data source only when the package omits it", async () => {
    const source = members(); source.delete("sku_masterdata.json");
    const fetcher = vi.fn(async () => new Response(JSON.stringify({ A: ["M", "A", "C", false], B: ["M", "B", "C", false] })));
    vi.stubGlobal("fetch", fetcher);
    const bundle = await loadScenePackage(await pack(source));
    expect(fetcher).toHaveBeenCalledOnce();
    expect(String(fetcher.mock.calls[0][0])).toContain("masterdata");
    expect(bundle.skuMasterData.B.brand).toBe("B");
    bundle.disposeAssets?.();
  });

  it("does not mask invalid packaged master data with an external source", async () => {
    const source = members(); source.set("sku_masterdata.json", json({}));
    const fetcher = vi.fn(); vi.stubGlobal("fetch", fetcher);
    await expect(loadScenePackage(await pack(source))).rejects.toThrow(/sku_masterdata missing SKU ID/);
    expect(fetcher).not.toHaveBeenCalled();
  });

  it.each([
    ["version", (header: Header) => { header.version = 2; }, /version/],
    ["duplicate", (header: Header) => { header.entries.push({ ...header.entries[0] }); }, /Duplicate/],
    ["codec", (header: Header) => { header.entries[0].codec = "gzip"; }, /descriptor/],
    ["negative offset", (header: Header) => { header.entries[0].offset = -1; }, /descriptor/],
    ["out of bounds", (header: Header) => { header.entries[0].size = 1e9; }, /payload/],
    ["overlap", (header: Header) => { header.entries[1].offset = 0; }, /Overlapping/],
    ["raw size", (header: Header) => { header.entries.at(-1)!.raw_size++; }, /raw size/],
    ["decoded size", (header: Header) => { header.entries[0].raw_size++; }, /DEFLATE/],
    ["member name", (header: Header) => { header.entries[0].name = "../manifest.json"; }, /descriptor/],
  ] as const)("rejects malformed %s", async (_label, mutate, error) => {
    await expect(unpackScenePackage(await pack(members(), mutate))).rejects.toThrow(error);
  });

  it("rejects truncated headers and corrupt compression", async () => {
    await expect(unpackScenePackage(new ArrayBuffer(3))).rejects.toThrow(/header/);
    const truncated = await pack(); new DataView(truncated).setUint32(4, truncated.byteLength, true);
    await expect(unpackScenePackage(truncated)).rejects.toThrow(/Truncated/);
    await expect(unpackScenePackage(await pack(members(), undefined, "positions.f32.bin"))).rejects.toThrow(/DEFLATE.*positions/);
  });

  it.each(["positions.f32.bin", "surfel-scale.f16.bin", "surfel-texture-0.jpg", "thumbs/9_7.jpg"])("rejects missing referenced %s", async name => {
    const source = members(); source.delete(name);
    await expect(loadScenePackage(await pack(source))).rejects.toThrow(`Missing SFP member: ${name}`);
  });

  it("rejects SKU ranges beyond the retained point slots", async () => {
    const source = members();
    source.set("objects.json", json({ "1": { ordered_skus: [], point_ranges: [[0, 3]], observations: [] } }));
    await expect(loadScenePackage(await pack(source))).rejects.toThrow(/range.*out of bounds/);
  });
});
