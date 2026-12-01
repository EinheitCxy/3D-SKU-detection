import { validateSkuMasterData, type ObjectIndex, type SkuMasterDataIndex } from "./contracts";
import masterDataUrl from "../masterdata.json?url";

export type CompactMasterData = Record<string, [string | null, string | null, string | null, boolean]>;
let sharedMasterData: Promise<CompactMasterData> | undefined;

export async function loadTaskSkuMasterData(objects: ObjectIndex, masterData?: CompactMasterData): Promise<SkuMasterDataIndex> {
  if (masterData === undefined) sharedMasterData ??= fetch(masterDataUrl).then(async response => {
    if (!response.ok) throw new Error(`SKU 主数据下载失败：HTTP ${response.status}`);
    return await response.json() as CompactMasterData;
  });
  const sharedData = masterData ?? await sharedMasterData!;
  const knownSkuIds = new Set(Object.values(objects).flatMap(object => object.ordered_skus.map(sku => sku.sku_id)));
  const selectedData = Object.fromEntries([...knownSkuIds].map(skuId => {
    const row = sharedData[skuId];
    if (row === undefined) throw new Error(`SKU 主数据缺少 SKU ID：${skuId}`);
    const [manufacturer, brand, category, is_posm] = row;
    return [skuId, { manufacturer, brand, category, is_posm }];
  }));
  return validateSkuMasterData(selectedData, knownSkuIds);
}
