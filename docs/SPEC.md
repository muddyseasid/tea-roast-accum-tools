# 接口与数据契约规范 (SPEC)

## 1. 核心领域数据模型

### 1.1 茶青采样记录 (`LeafDrumSample`)
| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `harvest_lot` | `str` | 鲜叶采摘批次号，例如 `LOT-2026-A01` |
| `drum_id` | `str` | 杀青滚筒编号，例如 `DRUM-01` |
| `ts_ms` | `int` | 传感器采样毫秒时间戳 |
| `ox_index` | `float` | 茶多酚氧化度原始读数（可能带高基线偏置） |
| `moisture_pct` | `float` | 茶青含水率（0~100%） |
| `drum_temp_c` | `float` | 滚筒腔体温度（摄氏度） |
| `press_kpa` | `float` | 揉捻加压读数（千帕） |
| `grad_ox` | `float` | 多酚氧化梯度观测值 |
| `grad_press` | `float` | 揉捻压力梯度观测值 |
| `purge_cycle` | `bool` | 清筒吹扫掩码标志，为真时零贡献 |
| `empty_trough` | `bool` | 萎凋槽空槽标志，为真时零贡献 |

规范主键定义为三元组 `(harvest_lot, drum_id, ts_ms)`。

### 1.2 工艺版本配置 (`RuleEpochConfig`)
| 字段 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `rule_epoch` | `int` | `1` | 单调递增工艺版本号 |
| `recipe_name` | `str` | `"spring-green-v1"` | 杀青揉捻工艺配方名称 |
| `variance_floor` | `float` | `1e-9` | 零方差保护下界 |
| `scale_clip` | `float` | `8.0` | 标准化特征裁剪上界 |
| `grad_clip_norm` | `float` | `2.5` | 揉捻梯度 L2 范数限幅阈值 |
| `decay_rate` | `float` | `0.95` | 梯度按规范步号衰减因子 |
| `drift_threshold` | `float` | `1.85` | 过发酵红变/闷黄漂移裁决阈值 |
| `weight_temp` | `float` | `1.0` | 滚筒权重温度系数 |

## 2. SQLite WAL 账本表结构

- `tea_rule_epochs`：记录工艺版本历史、激活标志 `is_active`、创建时间及完整规则参数，同一时刻仅允许一个版本处于活跃状态。
- `drum_commits`：以 `batch_key` 为主键记录每次提交的幂等哈希、所属 `rule_epoch`、归约摘要、样本数与 `retracted` 撤回状态。
- `ferm_snapshots`：记录每个检查点的活跃 `rule_epoch`、累计有效样本数、全局多酚氧化均值、梯度向量、过发酵裁决状态与隔离滚筒清单。
- `tea_sample_store` / `batch_sample_index`：按 `(rule_epoch, canonical_key)` 持久化全部已接入样本（含掩码/未来标记与原始载荷）及批→键索引，构成采批跨分片/重启的规范并集；撤回按引用计数删除。
- `batch_release_records`：以 `batch_key` 为主键保存完整采批放行信封 JSON，保证重启与并发重试返回同一放行结果。
- `lot_release_state`：按 `(rule_epoch, harvest_lot)` 保存每采批最新发酵度/放行/排程结论；`service_meta` 保存单调水位、链式摘要等服务状态。

所有写事务均采用 `BEGIN IMMEDIATE`，并发换版或回滚须通过 `expected_epoch` 乐观锁比对；批次提交临界区另由编排层可重入锁串行化，同一 `batch_key` 的并发重试仅首个请求落账，其余重放持久化信封。

## 3. HTTP REST 接口契约

### 3.1 `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "tea-roast-accum",
  "active_epoch": 1,
  "commits": 3
}
```

### 3.2 `GET /routes`
返回 `200 OK` 与全部注册路由数组。

### 3.3 `POST /api/v1/tea/batches`
请求体：
```json
{
  "batch_key": "shift-01-b01",
  "watermark_ms": 1700000100000,
  "micro_batch_size": 4,
  "retract_keys": [],
  "samples": [
    {
      "harvest_lot": "LOT-01",
      "drum_id": "DRUM-01",
      "ts_ms": 1700000001000,
      "ox_index": 10000000.42,
      "moisture_pct": 61.5,
      "drum_temp_c": 218.0,
      "press_kpa": 42.3,
      "grad_ox": 0.14,
      "grad_press": -0.06,
      "purge_cycle": false,
      "empty_trough": false
    }
  ]
}
```
响应体返回 `200 OK`（若 `batch_key` 已提交则幂等返回 `idempotent_replay: true` 与原归约摘要；采批放行信封同样持久化，重启后并发重试返回逐字段一致的 `lot_releases` 与 `packing_plan`）。

#### 3.3.1 采批级发酵度与放行契约（lot-centric release）

请求在既有字段之外接受可选排程参数：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `packing_mode` | `str` | `auto`（默认，系统安排）/ `mixed`（强制混炒）/ `separate`（强制分炒）；`packing_policy` 兼容旧值 `canonical` 并按 `auto` 裁决，另兼容 `lot_mixed`/`lot_separate` 等别名 |
| `available_drums` | `str[]` 或 `int` | 可用滚筒 id 列表，或滚筒数量（生成 `DRUM-01..DRUM-n`）；缺省时取样本观测滚筒并回退为 `DRUM-01..04` |
| `drum_count` | `int` | `available_drums` 为数量时的等价显式写法 |
| `drum_capacity` / `max_lots_per_drum` | `int` | 混炒时单筒最多拼箱采批数；缺省不限（全部放行采批可同筒） |
| `packing` | `object` | 嵌套传参 `{mode, available_drums, drum_count, drum_capacity}` |

响应新增：

- `lot_releases`：按 `harvest_lot` 排序的数组（另提供 `lot_release_map` 字典与 `lot_results` 别名），每项包含：
  - `fermentation_degree`（别名 `fermentation`/`ferm_degree`/`drift_score`）：该采批全部有效样本并集按“单独整批处理”同一链路（规范排序 → 采批内锚点中心化缩放 → `10**8` 整数微归约 → 漂移公式）得到的发酵度；同一采批拆分、乱序、跨 `batch_key` 或与其他采批同筒均保持逐位/`1e-12` 内一致。
  - `release_status`：`released`（`< 0.75 * drift_threshold`）、`watch`（关注带，仍放行）、`blocked`（`> drift_threshold`）；布尔字段 `released` 与 `release`/`decision` 别名同步。
  - `active_count`、`masked_count`、`future_count`（空槽 `empty_trough`、清筒 `purge_cycle`、哨兵/非有限/越界掩码与超水位迟到样本均零贡献且不计入发酵度）、`drum_ids`、`drum_assessments`、`numeric_digest`。
- `release_summary`：`{released_lots, blocked_lots, released_count, blocked_count, all_released}`。
- `packing_plan`（别名 `packing`/`schedule`）：`resolved_mode`、`policy`、`assignments[]`（每采批 `drum_id`/`assigned_drum`、`mode`、`action`=`release_to_rolling`/`hold_for_rework`、`reasons[]`）、`drum_groups[]`、`drums_used`、`drums_required_mixed`、`drums_required_separate`、`mixed_bundle_scores`、`reason_codes[]`、中文 `explanation` 与 `tradeoff`（混炒省滚筒守节拍但筒级聚合误拦风险高；分炒一采批一筒误拦最少但多占滚筒）。`auto` 规则：仅一个放行采批或滚筒数少于采批数时混炒（容量不足附 `drum_shortage_forces_mixed`）；存在 `watch` 采批或混筒反事实聚合分进入关注带/越线且滚筒足够时分炒（`risk_isolation_separate`）；全部低漂移时混炒（`all_lots_within_tolerance` + `takt_preserved_mixed`）。
- `rolling_gate`：`{policy: "released_lots_only", included_lots, excluded_lots, grad_step}`；揉捻梯度累积器只接收 `released=true` 采批的精确梯度微总量，拦截采批不进入揉捻。

### 3.4 `GET /api/v1/tea/lots`

返回 `200 OK`：`{active_epoch, recipe_name, watermark_ms, lot_count, lots: [LotReleaseAssessment dict...], lot_releases: [...], packing_plan: PackingPlan dict|null}`，数据来自 SQLite `lot_release_state` 与 `service_meta`，进程重启后仍可查询。

### 3.4 `GET /api/v1/tea/ledger`
返回活跃工艺版本、历史版本表、最近提交记录与最新发酵快照。

### 3.5 `GET /api/v1/tea/audit`
返回最新过发酵裁决、各滚筒归一化权重、被隔离离群滚筒、水位截断统计与五态等价校验最大偏差。

### 3.6 `POST /api/v1/tea/rollback`
请求体：
```json
{
  "expected_epoch": 2,
  "target_epoch": 1,
  "reason": "drum-overheat-recovery"
}
```
乐观锁冲突返回 `409 Conflict`，成功返回 `200 OK` 及新的活跃版本与被隔离的旧代际编号。

## 4. 数值与性能验收基线

- 五态等价对拍（单条 / 微批 / 整批 / 乱序 / 分片）：最大数值差异 `< 1e-12`。
- 采批整批等价：同一 `harvest_lot` 无论整批一次提交、拆为多个 `batch_key` 分块、乱序到达或与其他采批混筒，接口返回的 `fermentation_degree` 与该采批单独整批处理一致（对拍最大差异 `<= 1e-12`，规范链路重算时为 `0.0`）。
- 掩码样本（清筒/空槽/失效值）与超水位迟到样本注入：对采批发酵度、归约统计量与梯度向量贡献严格为 `0.0`，计数单列且不进入分母。
- 放行闸门：`blocked` 采批的样本不进入揉捻梯度累积器（槽位微总量与仅放行采批的精确整数和一致）；`released`/`watch` 采批正常进入。
- 重启与并发：文件账本重开后，对同一 `batch_key` 的多线程/多连接并发重试全部返回 `200` 与同一放行信封，`drum_commits` 中该键仅一行，揉捻/归约不重复计数。
- 极端漂移得分（`[-1000, +1000]`）：权重全部有限且总和与 `1.0` 误差 `< 1e-12`。
- 基准内存：随输入条数线性或常数级受控增长，无历史全量二次缓存；采批接口在 600 条混合样本规模下耗时为数十毫秒级，`cli bench`（600/12）耗时与 `tracemalloc` 峰值相对初始快照不回归。

## 5. 二期演进预留契约

- `POST /api/v1/tea/batches` 预留可选字段 `packing_policy`（默认 `"canonical"`，现由 `lot_release` 解释为系统自动排程；显式 `mixed`/`separate` 已生效）与 `shadow_epoch`（默认 `null`），供后续接入动态微批拼箱与灰度影子版本双跑。
- `GET /api/v1/tea/audit` 预留 `reconcile_chain_digest` 字段，用于后续跨班次增量快照校验。
- `GET /api/v1/tea/lots` 与 `packing_plan.tradeoff` 为后续滚筒产能实时约束、动态拼箱与增量对账提供稳定扩展点。
