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
- **在线坏坯撤回（Phase-1 扩展）**：复检判废坯块必须能在报工后在线撤回：对持久化的 Decimal 充分统计量做 O(1) 精确扣减（含 `weighted_score` 与多集哈希），撤回后的 `mean_tp`、`var_tp`、`weighted_score` 与 `digest_sha256` 必须与沿用提交时缩放 profile 的剔除后重算完全一致；撤回重试幂等、只扣一次；所有写入按坯块所属 `recipe_version` 隔离，配方回滚不得改动另一版本的结果。
- **失效前缀释放规则**：撤回将本版本撤回批次及其后续提交标记为 `invalidated`（按单调提交序 `rowid` 判定，非时间戳）；系统仅对不含失效前缀的炉次放行，失效评估绝不放行，新报工不被阻塞（其炉次在重算完成前保持暂扣）。
- **流式重算一致性**：重算按提交序从检查点初值流式重放，台账（`batch_commits`）、致密检查点（`step_checkpoints`）与复核单必须与剔除后重算一致；重算期间若并发报工推进了检查点，整遍重算必须从初值重启（最多 4 遍），禁止把新步进拼接到被污染的轨迹上；重算支持非激活（已回滚）历史版本。

## 2. 持久化表结构 (`dental_ledger`)
- `recipe_versions(version, name, target_tp, max_drift_tp, status, created_ts)`：管理工艺版本激活与回滚状态。
- `batch_commits(sinter_batch_id, recipe_version, valid_count, mean_tp, var_tp, digest_sha256, committed_ts, assessment_status)`：主键保障批次提交幂等；`assessment_status` 取值 `valid|invalidated|recomputed|blocked`，旧库通过幂等迁移补列默认 `valid`。
- `step_checkpoints(recipe_version, step_index, revision, densify_weight, power_bias, decay_factor, updated_ts)`：按 `(recipe_version)` 维护乐观锁版本号 `revision`。
- `quarantined_shards(sinter_batch_id, shard_id, recipe_version, reason, deviation_tp, recorded_ts)`：记录微裂或偏差超限被隔离的腔体分片。
- `retracted_pucks(puck_code, sinter_batch_id, recipe_version, old_tp, reason, recorded_ts)`：记录迟到复检撤回流水，主键 `(puck_code, sinter_batch_id)` 保障撤回幂等。
- `batch_puck_entries(puck_code, sinter_batch_id, recipe_version, shard_id, translucency_tp, yttria_z, density_z, power_log_ratio, temp_delta_norm, weighted_score, feature_hash_hex)`：提交时落盘的每个洁净坯块对齐特征凭据，是在线撤回与离线重算可精确复现累加态的最小信息，主键 `(puck_code, sinter_batch_id)`。
- `batch_accum_states(sinter_batch_id, recipe_version, merged_state_json, shard_states_json, digest_sha256, quarantined_shard_ids)`：持久化每批合并/分片 Decimal 累加态的规范 JSON 与隔离分片号，支持 O(1) 撤回与流式重放。

## 3. CLI 与 HTTP 协议规范
- `cli demo`：返回 JSON，包含 `active_version`、`batch_drift_tp`、`quarantine_count`、`reconcile_digest`、`five_mode_aligned`。
- `cli bench --items N --batch-size B`：返回 JSON，包含 `items`、`batch_size`、`elapsed_ms`、`throughput_items_per_sec`、`p95_batch_ms`、`peak_memory_kb`。
- `cli fault-replay`：返回 JSON，包含五态等价校验结果、异常微裂隔离计数、以及配方回滚后旧版本脏微批被拒验证结果。
- `cli retraction-replay`：返回 JSON，端到端验证在线撤回幂等、失效前缀暂扣、复核单一致性与流式重算后全量放行。
- `http_api`：所有 JSON 接口响应统一设置 `Content-Type: application/json; charset=utf-8`，异常请求返回结构化 `{"error": "..."}` 与对应 HTTP 状态码（400/404/409）。
- `POST /api/pucks/retractions`：在线撤回判废坯块，body 含 `puck_code`、`sinter_batch_id`、`reason`、可选 `expected_tp`；未知坯块/批次返回 404，重复撤回返回 `applied=false, reason=already_retracted` 且不重复扣减。
- `POST /api/pucks/recompute`：流式重算指定版本（缺省为激活版本），返回每批重算结果、阻塞批次与释放汇总。
- `GET /api/pucks/release-board`：返回系统判定的每炉次可放行状态（失效前缀规则）与汇总计数。
- `GET /api/pucks/review-sheet?sinter_batch_id=...`：返回台账值与剔除后重算值的复核单，含 `consistent`、`digest_match` 与逐项偏差。

## 4. Phase-2 扩展钩子约定
- `TranslucencyGatePolicy` 预留 `channel_weights` 扩展参数位，后续支持多波长光谱透光通道加权门禁而不破坏现有调用签名。
- `LedgerStore` 预留只读快照导出接口位置，供后续冷归档与跨厂区审计对接。
