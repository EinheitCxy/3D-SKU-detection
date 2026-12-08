# AGENTS.md

本仓库面向货架与地堆 SKU 的 DA3 三维重建、跨图匹配、去重、ground-footprint 计量和静态 Web Viewer。
当前运行契约见 [README.md](README.md) 和 [docs/3d_core.md](docs/3d_core.md)；执行相关任务时按需读取对应章节。

## 当前入口

- 在仓库根目录使用 `uv`；Python CLI 是 `main.py`，配置和依赖由根 `config.yaml`、`pyproject.toml`、`uv.lock` 管理。
- 默认重建和匹配 backend 为 `da3`，默认输出为根 `Output/`；相对 `--save_root` 值按仓库根解析。
- `src/` 是核心流水线与重建后端，`utils/` 是共享库，`test/` 是核心测试；`modules/` 放检测、分类、Viewer 和视频工作流。
- `services/mapping/` 是 Omnio BSON API、Scanner 本地路径 CLI 和 Docker 构建入口；App 位于 `stray-scanner/`。
- 完整视频工作流入口为 `scripts/3d/pipeline/video_to_viewer.sh`；运行参数、模型环境和产物契约以当前文档为准。
- `runtime/` 放运行环境、工具 cache 和临时产物；`frame_sampler/` 是独立嵌套仓库。

## 项目边界

- 本文件仅适用于 `/home/xingyu/3D_Recognization`，不为其他 checkout 建立信任。
- 以当前 checkout 的 Git remotes 为源码边界；发布前核验可见性和目标 remote/branch，历史可见性或分支保护快照不代表当前状态。
- `harbor-cn.lingmouai.com` 是本项目使用的 registry，只用于已授权的项目任务，不是全局可信目的地。
- force-push 或部署需要明确授权。

## 执行与验证原则

- 默认只运行与本次改动直接相关的最小 smoke test；没有行为改动时不额外跑测试。
- 不要新增或重复运行 SHA-256、hash、checksum、provenance 比对、全量回归、构建矩阵或多轮验证。
- 只有 Rick 明确要求，或当前故障直接涉及文件损坏、半写入缓存、对外 API/二进制格式错配时，才保留或执行相应的最小校验。
- 不要把“更严格校验”当作默认修复方式；优先直接定位和修复目标功能。
