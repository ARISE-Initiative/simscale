# SimReady Asset Loop

本目录属于 simscale fork 的实验模块。以下命令在本目录运行。

单 Agent 根据真实参考图开发程序化素材生成器，通过 MuJoCo 测试和 OpenUSD 基础属性检查反馈修订源码。当前适配直立带把手的容器，支持材质和物性变化，不生成贴图。

## 安装

需要 Python 3.10 以上。使用 uv 时可执行 `uv sync`。使用 pip 时可按以下方式安装依赖。

```bash
python -m venv .venv
# 激活虚拟环境后
python -m pip install numpy scipy trimesh manifold3d Pillow 'mujoco>=3.3,<4' 'usd-core>=24.5'
```

Linux 无显示器环境可配置 `MUJOCO_GL=osmesa` 并安装 OSMesa。Agent 模式还需要 Codex CLI 和本机配置的 `fyp_local` 模型提供方。请将凭据保存在本机配置中。

## 本地冒烟测试

```bash
python scripts/smoke.py
```

输出保存在 `runs/`，包括 MJCF、碰撞网格、OpenUSD、单帧渲染和评测报告。重复运行会使用新的输出目录。

## Agent 开发循环

```bash
python loop.py --out runs/mug-01 --count 12 --rounds 2
```

首次运行检索带许可信息的 Wikimedia Commons 图片，让模型分析并生成源码。流程在评测前暂停。将该轮目录与评测工具放入隔离环境执行，例如 `python worker.py runs/mug-01/round-1 12`。将 `feedback.json`、`overview.jpg`、`results.json` 和 `source.sha256` 放回对应目录后，使用相同参数加 `--resume` 继续。

生成器是模型输出的可执行 Python。请在无凭据、无网络的隔离环境评测。`--worker` 可直接在当前环境执行，参数本身不提供隔离。

## 验收范围

- 通用物理检查包含质量、惯量、碰撞与桌面稳定性。
- 容器检查包含开放容腔、把手连接和碰撞容腔采样。
- 每件资产导出 `asset.usdc`，检查刚体、质量、惯量、碰撞和材质绑定。

挂杆、抓取等任务目前不作为默认验收。局部凸包、容腔采样及摩擦值是近似模型，需要按品类和接触材料校准。基础检查通过并不代表完成 NVIDIA SimReady 全量认证。当前适配器只支持带把手的容器，扩展其他品类需要增加相应接口和检查。

来源与许可见 [NOTICE.md](NOTICE.md)。
