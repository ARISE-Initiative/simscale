# SimReady 釉面批处理：六风格试跑 + 单轮外部 Agent 规划

## 目录与环境

所有脚本都放在 `simready_batch/` 中：`glaze_agent.py`（规划器）、`glaze_run.py`、`glaze.py`、`compare.py`、`sample_ref.py`、`mj_batch.py` 和 `mj_test.py`。


请在一个**全新的工作目录**中运行。`webgen.zip` 不提交到 git，也不保留 vendor 副本：

```bash
mkdir work && cd work
curl -LO https://simscale-agentic.github.io/media/generators/webgen.zip
unzip webgen.zip -d src/
pip install mujoco==3.17.0 manifold3d==4.0.0 trimesh scipy numpy Pillow
export MUJOCO_GL=osmesa
python3 ../simready_batch/sample_ref.py 100   # 必须先运行，生成 ref/
```

## 1. 六风格试跑（远程）

```bash
python3 ../simready_batch/glaze_agent.py initial plan0.json
python3 ../simready_batch/glaze_run.py run0 plan0.json
```

`initial` 模式不调用模型，只生成固定计划：6 个风格各跑一次，种子为 123。运行结果会写入 `run0/feedback.json`、`run0/manifest.json` 和 `run0/overview.jpg`。

## 2. 单轮 Agent 规划（仅在本地机器）

1. 把 `run0/feedback.json` 复制到本地。
2. 在本地运行：

```bash
python3 glaze_agent.py feedback.json plan1.json --count 24 --offset 0
```

- 本地只需要 Python 标准库和 `codex` CLI。CLI 里需要预先配置 provider `fyp_local`。
- **凭据绝不复制到远程**，两台机器之间只传 `feedback.json` 和 `plan1.json`。
- 规划器调用 `codex exec`，参数为 `--ephemeral`、只读沙箱、关闭网页搜索。如果输出不符合格式，最多调用 2 次，仍失败就报错退出。
- `--count` 的范围是 12–100，每个风格至少出现 2 次。`--offset` 会原样写入计划，以保证结果可以对比。

## 3. 执行最终计划（远程）

把 `plan1.json` 传回远程，然后运行：

```bash
python3 ../simready_batch/glaze_run.py run1 plan1.json
```

注意：输出目录必须不存在，已有的计划文件也不会被覆盖。

## 限制

- **碰撞体只有凸包**：碰撞网格是凸包近似，不会表现凹形几何细节。
- **只能放在地面**：物体只能落地放置，不支持悬挂或墙挂。
- **Agent 只看数值**：Agent 只能看到 `feedback.json` 里的数字指标（通过率、对比度、色彩度、flat），看不到像素。`overview.jpg` 只给人看。
- **只规划风格和种子**：Agent 只决定 `styles` 序列和 `seed`，不能改几何、参考样本或代码。
- **不能自我修改**：Agent 没有工具权限，不能执行命令或读写文件，也不能改自己的提示词或脚本。
单机自动循环可在准备好 ref/ 和本地 FYP 后运行 python ../simready_batch/glaze_loop.py out_dir --count 24 --rounds 2。试跑不计入正式轮数。
