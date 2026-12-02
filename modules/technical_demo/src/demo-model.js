export const SAMPLE_TASK = 'video3';
export const SAMPLE_SCENE = '/sample/scene.sfp';
export const LIDAR_CATALOG = '/lidar-scenes/index.json';
export const COS_BASE = typeof __DEMO_COS_BASE__ === 'string' && __DEMO_COS_BASE__
  ? __DEMO_COS_BASE__.replace(/\/$/, '')
  : '/global-id-mapping';
export const ROUTES = {
  promptda: { name: 'PromptDA + LiDAR', short: 'PromptDA', inputs: 'RGB + K/E + depth + confidence', config: '1008 长边 · FP16 · batch 2' },
  calibrated: { name: 'DA3 + K/E', short: 'DA3 + K/E', inputs: 'RGB + K/E', config: '504 长边 · 保留米制深度' },
  da3: { name: 'DA3', short: 'DA3', inputs: 'RGB', config: '模型同时预测深度与相机' },
};

export function viewerUrl(taskID, pageHref) {
  const page = new URL(pageHref);
  const configured = page.searchParams.get('viewer');
  const url = configured ? new URL(configured) : new URL('/viewer.html', page.origin);
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error('Viewer 地址必须使用 HTTP 或 HTTPS');
  if (configured && taskID === SAMPLE_TASK) {
    url.searchParams.delete('recognition_task_id');
    url.searchParams.set('scene', new URL(SAMPLE_SCENE, page).href);
  } else {
    url.searchParams.set('recognition_task_id', taskID);
  }
  return url.href;
}

export function lidarSceneUrl(id) {
  if (typeof id !== 'string' || !/^[a-f0-9]{8}$/.test(id)) throw new Error('无效的 LiDAR 场景 ID');
  return `/lidar-scenes/${id}.sfp`;
}

export function requestExample(taskID, route, exportGlb) {
  const payload = { taskID, images: ['<JPEG bytes>', '…'], skus: ['<逐帧 SKU JSON>', '…'] };
  if (route !== 'da3') payload.cameras = {
    intrinsics: '<原图 3×3 K>',
    frames: { '1': { extrinsics: '<4×4 OpenCV c2w，米>' }, '2': '…' },
  };
  if (route === 'promptda') {
    payload.depths = ['<uint16 PNG bytes>', '…'];
    payload.confidences = ['<uint8 PNG bytes>', '…'];
  }
  payload.export_glb = exportGlb;
  return payload;
}

export function stages(route) {
  const model = ROUTES[route];
  return [
    { name: '视频', en: 'CAPTURE', title: '沿着货架走一圈，记录连续视角。',
      text: '视频提供相邻视角与可重复的采样来源。Scanner 可以直接按 1 Hz 保存照片；有 LiDAR 时同时保存 depth 与 confidence，无 LiDAR 时只输出 RGB 和 K/E。',
      input: '手机视频 / Scanner 连续采集', output: '有序帧 + 可选的相机与 LiDAR 数据',
      details: ['视频按配置频率抽帧；Scanner 当前按秒命名，最多接入 180 帧。', '图片里的 optional scan_id / frame_id 关联同一次扫描与采样秒。', '视频与重建图片已核对为同一拍摄场景；历史逐帧时间表未确认。'],
      tags: ['RGB', '1 Hz · Scanner', '最多 180 帧'], note: '视频工作流先抽帧；3714 HTTP 服务实际接收的是 images 列表。' },
    { name: '图片', en: 'FRAME & DETECT', title: '每帧带上商品检测，保持空间数据对齐。',
      text: '上游检测与分类提供每张图片的商品框和 SKU 候选。重建节点接收 images 与同序 skus；相机、深度和 confidence 对应同一帧。',
      input: 'images[] + skus[] + 可选 cameras / depths / confidences', output: '逐帧 RGB、商品框、类别候选与相机数据',
      details: ['有完整帧标记时，各媒体按 frame_id 配对，SKU 跟随 RGB 一起重排。', '没有完整帧标记时保留输入顺序，调用方负责各列表一一对应。', 'JPEG 直接进入预处理；K 随缩放与像素中心偏移调整，c2w 转 w2c 一次。'],
      tags: ['bbox + SKU candidates', 'optional frame metadata', 'K / E'], note: '检测和分类发生在上游；3714 消费这些结果，不重新检测商品。' },
    { name: 'Sample 点', en: 'DEPTH → SAMPLE', title: route === 'promptda' ? 'LiDAR 引导稠密深度，在商品掩码内取点。' : route === 'calibrated' ? '真实 K/E 约束深度，保留正确尺度。' : '预测深度与相机，从像素进入三维空间。',
      text: route === 'promptda' ? 'PromptDA 输入 RGB 与米制 LiDAR 提示，confidence ≥ 1 筛选提示。输出 RGB 处理网格上的稠密深度；K/E 用于随后反投影，不是 PromptDA 网络输入。' : route === 'calibrated' ? 'DA3 使用 Scanner K/E 预测深度。已去除错误的轨迹尺度重复缩放；真实相机与米制深度一起用于统一坐标系。' : 'DA3 联合预测多视角深度和相机；将每个可用像素的深度通过内参反投影，并用相机位姿变换到世界坐标。',
      input: model.inputs, output: '共享深度 / K / E + SAM3.1 PVS 商品掩码 + 3D 样本点',
      details: [model.config, 'SAM3.1 PVS 按商品框生成掩码。空掩码的商品使用框内非重叠区域取点。', '反投影用 Xc = D × K⁻¹[u, v, 1]，再通过 c2w 变换到世界坐标。'],
      tags: [model.short, 'SAM3.1 PVS', '10–70 points / object'], note: '演示场景使用 DA3 和 SAM3.1 PVS 的复跑结果。' },
    { name: '匹配', en: 'PROJECT & ASSOCIATE', title: '把同一组 3D 点投到另一帧，关联商品实例。',
      text: '参考帧的商品点经过世界坐标投到目标帧，按命中商品框的点数筛选候选，再用深度、几何一致性和唯一性约束完成匹配。相邻帧连接成跨帧实例。',
      input: '参考商品 3D 点 + 目标相机 / 深度 / 商品框', output: 'global_id + is_deduplicated + 各帧观测',
      details: ['当前 pairing_3d 以相邻帧环连接，目标投影为 p ∼ Ktarget × Etarget × Xw。', '投影命中后检查深度、三维位置和目标唯一性。', '演示商品在帧 9、10、11 有三次观测，合并为同一个 Global ID。'],
      tags: ['3D → 2D projection', 'geometry checks', 'global_id'], note: '计数单位是跨帧合并后的商品实例。' },
    { name: '可视化', en: 'HIGHLIGHT & MEASURE', title: '点击定位商品，绘制目标范围，得到面积。',
      text: 'SFP 把压缩几何、相机和源 JPEG 交给浏览器。Three.js 展开 Surfel 并投影贴图；点击商品高亮同一 Global ID，查看跨帧观测，或在俯视图中绘制闭合区域。',
      input: '统一场景 + 对象索引 + 源照片', output: 'COS scene.sfp → Three.js · 可选 scene_glb',
      details: ['点击商品可以高亮实例并查看各帧观测。', '闭合轮廓标出整组纸品陈列的水平占地，面板显示面积和长宽。', '俯视图中点击两点测水平距离，闭合后显示面积和周长。'],
      tags: ['Click to highlight', 'Area · m²', 'COS · taskID'], note: 'export_glb 默认 false；勾选才额外生成外部工具可读取的 GLB bytes。' },
  ];
}
