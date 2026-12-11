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

所有写事务均采用 `BEGIN IMMEDIATE`，并发换版或回滚须通过 `expected_epoch` 乐观锁比对。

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
响应体返回 `200 OK`（若 `batch_key` 已提交则幂等返回 `idempotent_replay: true` 与原归约摘要）。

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
- 掩码样本（清筒/空槽/失效值）注入：对归约统计量与梯度向量贡献严格为 `0.0`。
- 极端漂移得分（`[-1000, +1000]`）：权重全部有限且总和与 `1.0` 误差 `< 1e-12`。
- 基准内存：随输入条数线性或常数级受控增长，无历史全量二次缓存。

## 5. 二期演进预留契约

- `POST /api/v1/tea/batches` 预留可选字段 `packing_policy`（默认 `"canonical"`）与 `shadow_epoch`（默认 `null`），供后续接入动态微批拼箱与灰度影子版本双跑。
- `GET /api/v1/tea/audit` 预留 `reconcile_chain_digest` 字段，用于后续跨班次增量快照校验。
