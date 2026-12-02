export type ReadonlyRecord = Readonly<Record<string, unknown>>;

export interface CurrentPointer {
  readonly run_id: string;
}

export interface Manifest {
  readonly schema_version: "3.0.0";
  readonly dataset_name: string;
  readonly backend: string;
  readonly frame_count: number;
  readonly scene_scope?: "orbit_display";
  readonly display_bounds: readonly [number, number, number, number, number, number];
  readonly world_to_view: readonly number[];
  readonly measurement?: MeasurementMetadata;
  readonly display_footprint?: DisplayFootprint;
}

export type DisplayFootprint = ({
  readonly status: "estimated";
  readonly area_m2: number;
  /** Long and short sides of the minimum-area rectangle in Viewer XZ. */
  readonly length_m?: number;
  readonly width_m?: number;
  readonly reason: null;
} | {
  readonly status: "needs_review";
  readonly area_m2: null;
  readonly reason: string;
}) & {
  readonly outline_xz: readonly (readonly [number, number])[];
  /** Fitted plane height in the centered Viewer coordinate system. */
  readonly plane_y?: number;
};

export interface MeasurementMetadata {
  readonly coordinate_unit: "m" | "unknown";
  readonly horizontal_plane: "viewer_xz";
  readonly orientation_status: "fitted" | "not_found";
}

export interface OrderedSku {
  readonly sku_id: string;
  readonly sku_name: string;
}

export type PointRange = readonly [number, number];

export interface ObjectObservation {
  readonly image_id: number;
  readonly object_id: number;
  readonly removed: boolean;
  readonly thumbnail: string;
}

export interface ObjectIndexEntry {
  readonly ordered_skus: readonly OrderedSku[];
  readonly point_ranges: readonly PointRange[];
  readonly observations: readonly ObjectObservation[];
}

export type ObjectIndex = Readonly<Record<string, ObjectIndexEntry>>;

export interface SkuMasterData {
  readonly manufacturer: string | null;
  readonly brand: string | null;
  readonly category: string | null;
  readonly is_posm: boolean;
}

export type SkuMasterDataIndex = Readonly<Record<string, SkuMasterData>>;

const GLOBAL_ID = /^(0|[1-9][0-9]*)$/;

export function validateCurrent(value: unknown): CurrentPointer {
  const record = asRecord(value, "CURRENT");
  const runId = asNonEmptyString(record.run_id, "CURRENT run_id");
  return { run_id: runId };
}

export function validateManifest(value: unknown): Manifest {
  const record = asRecord(value, "manifest");
  if (record.schema_version !== "3.0.0") {
    throw contractError("manifest schema_version must be 3.0.0");
  }
  const datasetName = asNonEmptyString(record.dataset_name, "manifest dataset_name");
  const backend = asNonEmptyString(record.backend, "manifest backend");
  const frameCount = asNonNegativeInteger(record.frame_count, "manifest frame_count");
  const displayBounds = validateDisplayBounds(record.display_bounds);
  const worldToView = validateWorldToView(record.world_to_view);
  const measurement = "measurement" in record ? validateMeasurement(record.measurement) : undefined;
  const displayFootprint = "display_footprint" in record
    ? validateDisplayFootprint(record.display_footprint) : undefined;
  return {
    schema_version: "3.0.0",
    dataset_name: datasetName,
    backend,
    frame_count: frameCount,
    ...(record.scene_scope === "orbit_display" ? { scene_scope: "orbit_display" as const } : {}),
    display_bounds: displayBounds,
    world_to_view: worldToView,
    ...(measurement === undefined ? {} : { measurement }),
    ...(displayFootprint === undefined ? {} : { display_footprint: displayFootprint }),
  };
}

function validateDisplayFootprint(value: unknown): DisplayFootprint {
  const record = asRecord(value, "manifest display_footprint");
  if (!Array.isArray(record.outline_xz)) {
    throw contractError("display_footprint outline_xz must contain Viewer XZ vertices");
  }
  const outline = record.outline_xz.map((point): [number, number] => {
    if (!Array.isArray(point) || point.length !== 2
      || !point.every((value) => typeof value === "number" && Number.isFinite(value))) {
      throw contractError("display_footprint vertices must be finite XZ pairs");
    }
    return [point[0], point[1]];
  });
  if (outline.length !== 0 && outline.length < 3) {
    throw contractError("display_footprint needs at least three outline vertices");
  }
  const geometry: { outline_xz: typeof outline; plane_y?: number } = { outline_xz: outline };
  if ("plane_y" in record) {
    if (typeof record.plane_y !== "number" || !Number.isFinite(record.plane_y) || !outline.length) {
      throw contractError("display_footprint plane_y requires a finite height and an outline");
    }
    geometry.plane_y = record.plane_y;
  }
  if (record.status === "estimated" && typeof record.area_m2 === "number"
    && Number.isFinite(record.area_m2) && record.area_m2 > 0 && record.reason === null
    && outline.length >= 3) {
    const result = { status: "estimated" as const, area_m2: record.area_m2, reason: null, ...geometry };
    if (!("length_m" in record) && !("width_m" in record)) return result;
    const { length_m, width_m } = record;
    if (typeof length_m !== "number" || typeof width_m !== "number"
      || !Number.isFinite(length_m) || !Number.isFinite(width_m)
      || width_m <= 0 || length_m < width_m) {
      throw contractError("display_footprint length_m and width_m must be positive ordered lengths");
    }
    return { ...result, length_m, width_m };
  }
  if (record.status === "needs_review" && record.area_m2 === null) {
    return {
      status: "needs_review", area_m2: null, ...geometry,
      reason: asNonEmptyString(record.reason, "display_footprint reason"),
    };
  }
  throw contractError("display_footprint has an invalid status or area");
}

function validateMeasurement(value: unknown): MeasurementMetadata {
  const record = asRecord(value, "manifest measurement");
  if (record.coordinate_unit !== "m" && record.coordinate_unit !== "unknown") {
    throw contractError("manifest measurement coordinate_unit must be m or unknown");
  }
  if (record.horizontal_plane !== "viewer_xz") {
    throw contractError("manifest measurement horizontal_plane must be viewer_xz");
  }
  if (record.orientation_status !== "fitted" && record.orientation_status !== "not_found") {
    throw contractError("manifest measurement orientation_status must be fitted or not_found");
  }
  return {
    coordinate_unit: record.coordinate_unit,
    horizontal_plane: record.horizontal_plane,
    orientation_status: record.orientation_status,
  };
}

export function validateObjectIndex(value: unknown, pointCount: number): ObjectIndex {
  if (!Number.isSafeInteger(pointCount) || pointCount < 0) {
    throw contractError("point_count must be a non-negative safe integer");
  }
  const record = asRecord(value, "objects");
  const result: Record<string, ObjectIndexEntry> = {};
  const nonEmptyRanges: PointRange[] = [];
  for (const [globalId, rawEntry] of Object.entries(record)) {
    if (!GLOBAL_ID.test(globalId)) {
      throw contractError(`objects global ID key is invalid: ${globalId}`);
    }
    const entry = asRecord(rawEntry, `objects[${globalId}]`);
    const orderedSkus = validateOrderedSkus(entry.ordered_skus, `objects[${globalId}].ordered_skus`);
    const pointRanges = validatePointRanges(entry.point_ranges, pointCount, `objects[${globalId}].point_ranges`);
    const observations = validateObservations(entry.observations, `objects[${globalId}].observations`);
    for (const pointRange of pointRanges) {
      if (pointRange[1] > pointRange[0]) nonEmptyRanges.push(pointRange);
    }
    result[globalId] = { ordered_skus: orderedSkus, point_ranges: pointRanges, observations };
  }
  assertNonOverlappingRanges(nonEmptyRanges);
  return result;
}

function normalizeMasterDataLabel(value: string | null): string | null {
  return value !== null && /^(?:100)?[冲沖]劲$/.test(value) ? "其他" : value;
}

export function validateSkuMasterData(
  value: unknown,
  knownSkuIds: ReadonlySet<string>,
): SkuMasterDataIndex {
  const record = asRecord(value, "sku_masterdata");
  const result: Record<string, SkuMasterData> = {};
  for (const [skuId, rawData] of Object.entries(record)) {
    if (!knownSkuIds.has(skuId)) {
      throw contractError(`sku_masterdata SKU ID is not in objects: ${skuId}`);
    }
    const data = asRecord(rawData, `sku_masterdata[${skuId}]`);
    const manufacturer = asNullableString(data.manufacturer, `sku_masterdata[${skuId}].manufacturer`);
    result[skuId] = {
      manufacturer: manufacturer === "零眸智能" || manufacturer === "lingmouzhineng"
        ? "其他" : normalizeMasterDataLabel(manufacturer),
      brand: normalizeMasterDataLabel(asNullableString(data.brand, `sku_masterdata[${skuId}].brand`)),
      category: asNullableString(data.category, `sku_masterdata[${skuId}].category`),
      is_posm: asBoolean(data.is_posm, `sku_masterdata[${skuId}].is_posm`),
    };
  }
  for (const skuId of knownSkuIds) {
    if (result[skuId] === undefined) {
      throw contractError(`sku_masterdata missing SKU ID: ${skuId}`);
    }
  }
  return result;
}

function validateDisplayBounds(value: unknown): readonly [number, number, number, number, number, number] {
  const bounds = asArray(value, "manifest display_bounds");
  if (bounds.length !== 6 || bounds.some((item) => !isFiniteNumber(item))) {
    throw contractError("manifest display_bounds must contain six finite numbers");
  }
  const numericBounds = bounds as number[];
  return [
    numericBounds[0], numericBounds[1], numericBounds[2],
    numericBounds[3], numericBounds[4], numericBounds[5],
  ];
}

function validateWorldToView(value: unknown): readonly number[] {
  const matrix = asArray(value, "manifest world_to_view");
  if (matrix.length !== 16 || matrix.some((item) => !isFiniteNumber(item))) {
    throw contractError("manifest world_to_view must contain sixteen finite numbers");
  }
  return matrix as number[];
}

function validateOrderedSkus(value: unknown, label: string): readonly OrderedSku[] {
  return asArray(value, label).map((rawSku, index) => {
    const sku = asRecord(rawSku, `${label}[${index}]`);
    return {
      sku_id: asNonEmptyString(sku.sku_id, `${label}[${index}].sku_id`),
      sku_name: asNonEmptyString(sku.sku_name, `${label}[${index}].sku_name`),
    };
  });
}

function validatePointRanges(value: unknown, pointCount: number, label: string): readonly PointRange[] {
  return asArray(value, label).map((rawRange, index) => {
    const range = asArray(rawRange, `${label}[${index}]`);
    if (range.length !== 2 || range.some((item) => !Number.isSafeInteger(item))) {
      throw contractError(`${label}[${index}] must contain two safe integers`);
    }
    const start = range[0] as number;
    const end = range[1] as number;
    if (start < 0 || end < start || end > pointCount) {
      throw contractError(`${label}[${index}] point range is out of bounds`);
    }
    return [start, end] as const;
  });
}

function validateObservations(value: unknown, label: string): readonly ObjectObservation[] {
  return asArray(value, label).map((rawObservation, index) => {
    const observation = asRecord(rawObservation, `${label}[${index}]`);
    return {
      image_id: asNonNegativeInteger(observation.image_id, `${label}[${index}].image_id`),
      object_id: asNonNegativeInteger(observation.object_id, `${label}[${index}].object_id`),
      removed: asBoolean(observation.removed, `${label}[${index}].removed`),
      thumbnail: asNonEmptyString(observation.thumbnail, `${label}[${index}].thumbnail`),
    };
  });
}

function assertNonOverlappingRanges(ranges: readonly PointRange[]): void {
  const sorted = [...ranges].sort((left, right) => left[0] - right[0] || left[1] - right[1]);
  for (let index = 1; index < sorted.length; index += 1) {
    if (sorted[index][0] < sorted[index - 1][1]) {
      throw contractError("objects point ranges overlap");
    }
  }
}

function asRecord(value: unknown, label: string): ReadonlyRecord {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw contractError(`${label} must be an object`);
  }
  return value as ReadonlyRecord;
}

function asArray(value: unknown, label: string): readonly unknown[] {
  if (!Array.isArray(value)) throw contractError(`${label} must be an array`);
  return value;
}

function asNonEmptyString(value: unknown, label: string): string {
  if (typeof value !== "string" || value.trim().length === 0) {
    throw contractError(`${label} must be a non-empty string`);
  }
  return value;
}

function asNullableString(value: unknown, label: string): string | null {
  if (value === null) return null;
  return asNonEmptyString(value, label);
}

function asNonNegativeInteger(value: unknown, label: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw contractError(`${label} must be a non-negative safe integer`);
  }
  return value as number;
}

function asBoolean(value: unknown, label: string): boolean {
  if (typeof value !== "boolean") throw contractError(`${label} must be a boolean`);
  return value;
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function contractError(message: string): Error {
  return new Error(`Invalid viewer bundle: ${message}`);
}
