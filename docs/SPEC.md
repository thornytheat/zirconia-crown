# 规格说明书 (`zirconia_crown`)

## 1. 核心数据契约

### 1.1 坯块原始观测 (`PuckReading`)
| 字段 | 类型 | 含义与约束 |
| --- | --- | --- |
| `puck_code` | `str` | 氧化锆坯块唯一条码（规范排序与分片键） |
| `sinter_batch_id` | `str` | 烧结批次编号（幂等提交键） |
| `recipe_version` | `int` | 烧结工艺配方版本号（正整数） |
| `cavity_slot` | `int` | 微波腔体托盘槽位编号 |
| `soak_ts_s` | `int` | 保温采样时间戳（秒），按 `[start, end)` 归窗 |
| `yttria_mol_pct` | `float` | 氧化钇稳定剂摩尔百分比（常规 3.0–5.5） |
| `green_density` | `float` | 预烧素坯密度 g/cm³（常规 2.9–3.4） |
| `mw_power_kw` | `float` | 微波腔输入功率 kW（常规 0.5–6.0） |
| `soak_temp_c` | `float` | 红外测温值 °C（`<= -100`、`NaN`、`Inf` 视为传感器哨兵） |
| `translucency_tp` | `float` | 分光光度测得致密透光值 TP |
| `is_pad` | `bool` | 空托盘补齐标志，为 `True` 时强制零贡献 |

### 1.2 数值精度与不变性指标
- **五态等价容差**：逐条（`batch_size=1`）、微批（`batch_size=4`）、整批、随机乱序、多腔补位分片五种模式下，`mean_tp`、`var_tp`、`weighted_score` 与 `digest_sha256` 必须完全一致（绝对误差 `<= 1e-12`，规范摘要完全相等）。
- **零方差与极端输入保护**：当有效坯块某维特征方差为 `0` 时，缩放输出精确为 `0.0` 且不产生 `NaN`/`Inf`；极端 `mw_power_kw` 与 `soak_temp_c` 通过限幅对数缩放保持有限值。
- **迟到复检撤回**：已提交的 `puck_code` 在分光光度复检判定撤回后，其对批次透光总和与计数的影响必须精确扣减并记录撤回流水，禁止重复撤回。

## 2. 持久化表结构 (`dental_ledger`)
- `recipe_versions(version, name, target_tp, max_drift_tp, status, created_ts)`：管理工艺版本激活与回滚状态。
- `batch_commits(sinter_batch_id, recipe_version, valid_count, mean_tp, digest_sha256, committed_ts)`：主键保障批次提交幂等。
- `step_checkpoints(recipe_version, step_index, revision, densify_weight, power_bias, decay_factor, updated_ts)`：按 `(recipe_version)` 维护乐观锁版本号 `revision`。
- `quarantined_shards(sinter_batch_id, shard_id, recipe_version, reason, deviation_tp, recorded_ts)`：记录微裂或偏差超限被隔离的腔体分片。
- `retracted_pucks(puck_code, sinter_batch_id, recipe_version, old_tp, reason, recorded_ts)`：记录迟到复检撤回流水。

## 3. CLI 与 HTTP 协议规范
- `cli demo`：返回 JSON，包含 `active_version`、`batch_drift_tp`、`quarantine_count`、`reconcile_digest`、`five_mode_aligned`。
- `cli bench --items N --batch-size B`：返回 JSON，包含 `items`、`batch_size`、`elapsed_ms`、`throughput_items_per_sec`、`p95_batch_ms`、`peak_memory_kb`。
- `cli fault-replay`：返回 JSON，包含五态等价校验结果、异常微裂隔离计数、以及配方回滚后旧版本脏微批被拒验证结果。
- `http_api`：所有 JSON 接口响应统一设置 `Content-Type: application/json; charset=utf-8`，异常请求返回结构化 `{"error": "..."}` 与对应 HTTP 状态码（400/404/409）。

## 4. Phase-2 扩展钩子约定
- `TranslucencyGatePolicy` 预留 `channel_weights` 扩展参数位，后续支持多波长光谱透光通道加权门禁而不破坏现有调用签名。
- `LedgerStore` 预留只读快照导出接口位置，供后续冷归档与跨厂区审计对接。
