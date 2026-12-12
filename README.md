> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 氧化锆牙冠坯块微波致密透光值微批分片聚合与批不变系统 (`zirconia_crown`)

面向义齿加工车间微波烧结炉的氧化锆牙冠坯块（`puck_code`）致密化透光值（`translucency_tp`）批不变数值对齐与状态治理引擎。系统基于 Python 3.11 纯标准库构建，保障同一批牙冠坯块在逐条处理、微批切分、整批合批、乱序到达及多微波腔补位分片五种执行模式下，最终聚合并提交的透光值均值、方差、致密更新步进与工艺校验摘要完全一致。

## 本地运行与测试

无需安装第三方依赖，使用系统 Python 3.11 即可直接执行全量单元测试与命令行验证：

```bash
# 运行标准库 unittest 全量测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本地已安装 pytest，也可直接运行
pytest -q

# 运行端到端烧结批次演示（输出批间偏差、当前激活工艺版本、隔离数与对账摘要）
PYTHONPATH=src python3 -m zirconia_crown.cli demo

# 运行吞吐与内存伸缩基准
PYTHONPATH=src python3 -m zirconia_crown.cli bench --items 1000 --batch-size 32

# 运行五态批不变对拍与版本回滚脏批次隔离回放
PYTHONPATH=src python3 -m zirconia_crown.cli fault-replay

# 运行在线坏坯撤回、失效前缀暂扣、复核单与流式重算端到端回放
PYTHONPATH=src python3 -m zirconia_crown.cli retraction-replay

# 启动本地 HTTP API 服务（默认监听 18610 端口）
PYTHONPATH=src python3 -m zirconia_crown.cli serve --host 127.0.0.1 --port 18610
```

## 系统架构与子包职责

源码位于 `src/zirconia_crown/`，按严格单向依赖组织为 7 个领域子包与统一入口：

- `puck_collector`：微波烧结腔多托盘氧化锆坯块微批切分、空托位补齐掩码与半开升温时段 `[start, end)` 归属。
- `shade_aligner`：钇稳定剂摩尔占比（`yttria_mol_pct`）、预烧坯体密度（`green_density`）及微波功率（`mw_power_kw`）跨批缩放、测温失灵哨兵隔离与空位零贡献约束。
- `cavity_reducer`：多微波腔分片透光值确定性归约，基于规范 `puck_code` 排序与高精度十进制偏移累加，消除浮点结合律误差。
- `microwave_step`：致密化曲线微批步进累积、按有效坯块总数归一的全局梯度范数裁剪与按逻辑烧结步触发的磁控管老化衰减调度。
- `transluc_gate`：透光值批间偏差裁决、异常微裂腔片降权隔离、迟到分光光度复检撤回及工艺版本回滚后的旧版本脏微批拦断。
- `dental_ledger`：基于 SQLite WAL 模式的烧结工艺版本库、幂等批次提交记录、乐观锁检查点与异常腔片隔离台账。
- `crown_compare`：批前后透光值对账报告、五态等价对拍器以及 O(N) 吞吐与 `tracemalloc` 峰值内存基准。

## HTTP 接口说明

服务启动后暴露以下只读与写入接口：

- `GET /healthz`：服务存活与账本连接健康检查。
- `GET /routes`：返回所有已注册路由与方法清单。
- `POST /api/pucks/batches`：提交氧化锆坯块微波烧结批次，完成掩码清洗、跨腔归约、致密步进与偏差门禁，并幂等写入检查点。
- `GET /api/pucks/checkpoints`：查询当前激活工艺版本的最新致密检查点、提交批次计数与隔离腔片列表。
- `POST /api/pucks/versions/rollback`：将激活工艺配方回滚至目标版本号，并自动隔离后续到达的旧版本脏批次。
- `POST /api/pucks/reconcile`：对给定坯块样本执行逐条/微批/合批/乱序/分片五态对拍并输出偏差对账摘要。
- `POST /api/pucks/retractions`：分光室复检判废后在线撤回坏坯，精确重算台账统计并暂扣同版本失效前缀炉次（重试幂等、不重复扣减）。
- `POST /api/pucks/recompute`：按提交序流式重算指定配方版本，收敛后台账、致密检查点与复核单与剔除后重算一致。
- `GET /api/pucks/release-board`：系统判定的每炉次放行状态（失效前缀规则），新报工不阻塞、失效评估不放行。
- `GET /api/pucks/review-sheet?sinter_batch_id=...`：单炉台账值与剔除后重算值的复核单（含摘要与逐项偏差）。

## 容器化部署

如需在容器环境中启动 HTTP 服务，可使用项目根目录自带的镜像构建与编排文件：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18610/healthz
docker compose down --remove-orphans
```
