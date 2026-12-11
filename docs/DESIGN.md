# 系统架构与数值对齐设计 (DESIGN)

## 1. 业务背景与核心挑战

在连续式茶叶杀青与揉捻车间中，来自不同鲜叶批次（`harvest_lot`）的茶青依次进入多台杀青滚筒（`drum_id`）与揉捻加压工位，高频传感器持续上报多酚氧化度读数（往往叠加高达 `1e7` 级设备基线偏置）、含水率、滚筒腔温、揉捻压力及清筒维护标志。

传统浮点顺序累加管线在车间生产中面临六类典型失真：
1. **切批与乱序漂移**：单条流式计算、微批处理、整批重算、乱序到达及按滚筒分片并行归约产生不可复现的浮点尾差。
2. **大基线数值相消**：传感读数处于高偏置窄波动区间时，直接计算平方和易发生有效精度丢失或负方差。
3. **掩码样本污染**：清筒吹扫、空槽待料或传感器故障哨兵值若混入计数分母，会稀释真实发酵梯度。
4. **极端得分上下溢**：异常红变或失温滚筒产生极大或极小漂移得分时，直接指数加权会溢出为 `inf` 或全零 `nan`。
5. **因果窗口越界**：时钟超前或补录的未来时间片样本混入当前统计窗口，破坏在线实时监控的因果边界。
6. **工艺换版串代与重复提交**：杀青揉捻工艺参数升级、回滚或网络重试时，旧版本梯度累积器与新版本状态发生串扰。

## 2. 分层无环模块依赖 (DAG)

```text
leaf_trough_intake       tea_epoch_ledger
        |                  /   |    |    \
        v                 v    |    |     \
  polyphenol_scaler <----+     |    |      |
        |                      v    |      |
        +------------> drum_batch_merge    |
                              |    |       |
                              v    v       |
                        roll_press_accum   |
                              |            v
                              +---> overferm_drift_gate
                                           |
                                           v
                                   roast_equiv_probe
```

每个子包仅包含 `__init__.py`、`types.py`、`api.py` 三个公开模块，禁止跨包引入私有实现或公共杂项文件。

## 3. 关键数值与状态一致性机制

### 3.1 定点整数微单位归约与规范键序
- `drum_batch_merge` 以 `MICRO_SCALE = 10**8` 将单条有效样本的归一化指标与加权项映射为精确 Python 任意精度整数。
- 每条样本通过规范主键 `(harvest_lot, drum_id, ts_ms)` 唯一标识，归约器以整数加法完成结合律与交换律闭合，并通过规范键排序输出最终统计量与确定性摘要。
- 由此保证单条、微批、整批、随机乱序、多滚筒分片五种切批形态在数值上完全一致（最大差值严格小于 `1e-12`）。

### 3.2 高基线平移中心化与零方差保护
- `polyphenol_scaler` 在计算方差前先以规范排序首条有效样本为平移锚点 `anchor`，在平移坐标系 `dx = x - anchor` 上执行二阶矩累积与均值修正，避免大偏置直接平方引发的精度塌陷。
- 当有效样本为空、仅 1 条样本或波动低于 `RuleEpochConfig.variance_floor` 时，返回安全零缩放值并标记退化状态，杜绝 `ZeroDivisionError` 或 `NaN`。

### 3.3 因果水位围栏与空槽掩码隔离
- `leaf_trough_intake` 严格执行 `ts_ms <= watermark_ms` 围栏；超前样本被划入 `future_quarantined` 列表，不参与当前任何统计分母与梯度贡献。
- 标记为 `purge_cycle`、`empty_trough` 或携带非有限数值/失效哨兵（如 `-9999.0`）的样本被置为 `active=False`，在缩放、归约、梯度累积与漂移裁决全程保持零贡献。

### 3.4 揉捻梯度代际隔离与工艺账本乐观锁
- `tea_epoch_ledger` 使用 SQLite WAL 模式维护 `tea_rule_epochs`、`drum_commits`、`ferm_snapshots` 三张核心表。
- 所有写操作使用 `BEGIN IMMEDIATE` 事务；工艺版本切换与回滚必须校验 `expected_epoch`，冲突时抛出版本冲突异常，避免并发覆盖。
- 活跃工艺版本 `rule_epoch` 向下传播至 `polyphenol_scaler`、`drum_batch_merge`、`roll_press_accum` 与 `overferm_drift_gate`。`roll_press_accum` 按 `rule_epoch` 独立存放状态槽，版本切换或回滚后旧代际梯度被严格隔离。

### 3.5 流式 O(N) 有界内存
- 在线归约与梯度更新仅保留按滚筒/批次汇总的固定大小整数槽位和固定长度滑动审计窗口，不缓存全量历史样本矩阵，保证内存随处理样本数呈受控线性或常数级驻留。

### 3.6 采批整批等价、放行闸门与混/分炒排程
- **问题定位**：旧批次接口以“单次提交”为缩放剖面拟合边界、以累计滚筒桶为裁决边界。同一采批拆成多个 `batch_key` 乱序到达时，锚点/方差随分片集合变化；不同采批混装同一滚筒时，滚筒聚合分把两批表型差异合并，导致正常采批被连带隔离。
- **采批并集与整批等价**：`tea_sample_store` 以 `(rule_epoch, canonical_key)` 持久化每个已分类样本，`batch_sample_index` 维护批→键引用计数（撤回按引用删除）。`lot_release.evaluate_lot_release` 对每个 `harvest_lot` 从规范并集重放与“单独整批”完全相同的链路（规范排序 → 采批内锚点平移剖面 → 定点微归约 → 漂移公式），因此分片数、到达顺序、跨批重放与同筒混装都不改变 `fermentation_degree`；进程内另设 `(epoch, lot) -> {canonical_key: sample}` 缓存避免热路径 JSON/SQL 重读，重启后首次触碰即从 SQLite 重建。
- **掩码/迟到隔离**：`empty_trough`、`purge_cycle`、哨兵/非有限/越界样本保持 `active=False` 零贡献；`ts_ms > watermark_ms` 的样本进入 `future_quarantined` 且不进入采批并集；`retract_keys` 同时撤回旧的整数增量与采批样本并集并重算受影响采批。
- **放行即揉捻闸门**：采批裁决为 `blocked`（发酵度 `> drift_threshold`）时，其样本不进入 `RollPressAccumulatorBank`；揉捻只消费 `released`/`watch` 采批的精确梯度微总量（`reduce_gradient_only_state` 仅转换两个梯度字段），响应与 `/audit` 的槽位可对账。
- **混/分炒排程**：`lot_release.plan_packing` 输入各采批整批裁决与可用滚筒池，输出确定性分配、滚筒组、混筒反事实聚合分与 `reason_codes`/中文说明。`auto` 在滚筒充足且存在关注带或混筒耦合风险时分炒（一采批一筒，最少误拦、多占滚筒）；全部低漂移或滚筒不足时混炒（最少滚筒、守住节拍，容量不足显式回落并标注风险）。强制策略与 `available_drums`/`drum_capacity` 可覆盖自动选择；计划同时返回两种方案的滚筒数与权衡。
- **重启与并发一致性**：编排层以单把可重入锁串行化“查提交→计算→落账”临界区，SQLite `BEGIN IMMEDIATE` 与 `batch_key` 主键提供跨线程/跨进程幂等；完整采批放行信封写入 `batch_release_records`，重启后的并发重试直接重放同一信封，保证放行结果逐字段一致且每键仅一次落账与揉捻计数。水位、链式摘要等服务状态写入 `service_meta` 并在启动时恢复。
- **性能约束**：采批链路对单提交为 O(N) 额外一次按采批分组的线性归约，持久化采用单事务 `executemany` 与批量 upsert；文档化的 `cli bench` 探针路径保持不变，600/12 规模耗时与 `tracemalloc` 峰值相对初始快照不回归。

## 4. 二期演进预留扩展点

1. **动态变长微批拼箱对齐**：`drum_batch_merge` 中 `packing_policy` 已贯通归约与 `lot_release.plan_packing` 排程（`auto`/`mixed`/`separate`），后续可按滚筒产能与含水率区间动态拼装微批，同时复用当前规范主键微单位归约保证结果不变。
2. **灰度双版本影子回滚隔离**：在 `tea_epoch_ledger` 与 `roll_press_accum` 中预留影子代际槽位接口，后续支持主版本在线裁决与候选版本影子并行累积，回滚时瞬时切换而无需重放全量历史。
3. **自适应离群滚筒降权与增量对账快照**：在 `overferm_drift_gate` 与 `ferm_snapshots` 之间预留滚筒历史漂移衰减系数与增量检查点哈希链，后续可实现软降权平滑恢复与跨班次快速对账。
