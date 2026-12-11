> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# tea-roast-accum

茶叶杀青滚筒揉捻发酵度批处理梯度累积与重排等价服务。系统面向制茶车间多滚筒杀青、揉捻加压与多酚氧化度在线监测场景，采用纯 Python 3.11 标准库实现从鲜叶摊青采样接入、高基线氧化度中心化缩放、整数微单位规范归约、揉捻压力梯度累积、过发酵漂移拦截到 SQLite WAL 工艺账本持久化的完整批处理数值对齐链路。

批次接口以**采批（`harvest_lot`）为放行单位**：同一采批无论被拆成多少微批/多个 `batch_key`、以何种乱序到达、或与其他采批混进同一滚筒，其发酵度都由该采批的规范样本并集按“单独整批处理”的同一链路重算，数值严格一致；只有裁决放行（`released=true`）的采批梯度才进入揉捻累积器。系统同时给出混炒/分炒滚筒排程与中文理由，并在 SQLite 中持久化采批样本并集与放行信封，进程重启后并发重试返回完全相同的放行结果。

## Local Verification & CLI

本项目零第三方依赖，在 Python 3.11+ 环境下直接运行测试与命令行工具：

```bash
# 运行全部单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接运行
pytest -q

# 运行端到端合成茶青批次演示，输出结构化 JSON 诊断摘要
PYTHONPATH=src python3 -m tea_roast_accum.cli demo

# 晨露叶/午晒叶混筒场景：逐采批整批等价放行、混/分炒排程理由与乱序拆分对拍
PYTHONPATH=src python3 -m tea_roast_accum.cli lot-demo

# 运行吞吐、P95 延迟与 tracemalloc 线性内存基准测试
PYTHONPATH=src python3 -m tea_roast_accum.cli bench --items 600 --batches 12

# 运行五态切批/重排等价对拍、迟到茶批撤回与工艺换版回滚演练
PYTHONPATH=src python3 -m tea_roast_accum.cli fault-replay

# 启动本地 HTTP 服务（默认 127.0.0.1:8000）
PYTHONPATH=src python3 -m tea_roast_accum.cli serve --host 127.0.0.1 --port 8000
```

## Architecture & Domain Modules

系统严格按无环依赖（DAG）划分为 8 个独立领域子包，跨包调用仅经过各子包公开门面（`__init__.py`、`types.py`、`api.py`）：

1. `leaf_trough_intake`：萎凋槽与杀青滚筒采样接入、因果水位截断（阻断未来窗口样本泄露）、清筒/空槽/失效哨兵掩码标记与 `(harvest_lot, drum_id, ts_ms)` 规范排序。
2. `polyphenol_scaler`：面向高基线茶多酚氧化度与含水率的锚点平移中心化缩放，内置零方差与空桶保护，避免大偏移相消与除零失真。
3. `drum_batch_merge`：基于 `10**8` 定点整数微单位累积器与规范主键排序的多滚筒分片归约，保证单条、微批、整批、乱序重排与多滚筒分片五态归约数值严格等价，支持迟到茶批幂等撤回与掩码零贡献隔离；另提供仅累积揉捻梯度微总量的轻量归约。
4. `roll_press_accum`：揉捻加压梯度微批累积器，执行定点整数累积、范数限幅、按规范步号衰减调度与工艺代际（`rule_epoch`）强隔离。
5. `overferm_drift_gate`：过发酵红变与闷黄漂移裁决网关，采用最大值平移稳定指数归一计算滚筒权重（抵御极端得分上下溢），自动隔离离群滚筒。
6. `tea_epoch_ledger`：基于 SQLite WAL 模式的工艺账本（`tea_rule_epochs`、`drum_commits`、`ferm_snapshots`、`tea_sample_store`、`batch_sample_index`、`batch_release_records`、`lot_release_state`、`service_meta`），采用 `BEGIN IMMEDIATE` 乐观锁保护换版与回滚，支持批键幂等重放、采批样本并集持久化与放行信封重放。
7. `roast_equiv_probe`：五态切批/重排等价对拍验证器、故障注入回放器与 `tracemalloc` O(N) 流式内存基线探针。
8. `lot_release`：采批级发酵度整批等价裁决（`evaluate_lot_release`）、放行/关注/拦截三态与仅放行揉捻闸门，以及混炒/分炒滚筒排程器（`plan_packing`），输出确定性分组、滚筒占用、权衡指标与中文理由。

顶层编排入口位于 `src/tea_roast_accum/orchestrator.py`（提交临界区由可重入锁串行化），命令行与 HTTP 适配层分别位于 `cli.py` 与 `http_api.py`。

## HTTP API & Extension Hooks

服务端通过标准库 `http.server.ThreadingHTTPServer` 暴露以下 JSON 接口：

- `GET /healthz`：服务存活与当前工艺账本状态检查。
- `GET /routes`：返回全部已注册路由与方法清单。
- `POST /api/v1/tea/batches`：提交茶青杀青揉捻采样批次（支持 `batch_key` 幂等键、`watermark_ms` 因果水位、`micro_batch_size` 微批切分、`retract_keys` 迟到批撤回，以及排程参数 `packing_policy`/`packing_mode`（`auto`/`mixed`/`separate`；默认 `canonical` 由系统自动安排）、`available_drums`（滚筒 id 数组或数量整数）、`drum_count`、`drum_capacity`/`max_lots_per_drum`，也可用嵌套 `packing` 对象传参）。响应在原有 `verdict`/`merged`/`grad_step` 之外新增：
  - `lot_releases`（与 `lot_release_map`、`lot_results` 同义）：每个采批的 `fermentation_degree`（发酵度/漂移分）、`release_status`（`released`/`watch`/`blocked`）、`released`、掩码与迟到计数、各滚筒明细与确定性摘要；
  - `release_summary`：放行/拦截采批清单；
  - `packing_plan`（与 `packing`、`schedule` 同义）：系统安排的 `resolved_mode`（`mixed`/`separate`）、滚筒分配 `assignments`、`drum_groups`、混炒/分炒滚筒数与 `tradeoff`、机器可读 `reason_codes` 与中文 `explanation`；
  - `rolling_gate`：仅放行采批进入揉捻的梯度步与纳入/排除清单。
  - 相同 `batch_key` 的并发重试或重启后重试返回持久化的同一放行信封（`idempotent_replay: true`）。
- `GET /api/v1/tea/lots`：查询当前工艺版本下全部采批的最新发酵度/放行结论与最近一次排程计划。
- `GET /api/v1/tea/ledger`：查询当前活跃工艺版本、历史提交记录与发酵快照。
- `GET /api/v1/tea/audit`：查询过发酵裁决结论、各滚筒归一化权重、隔离滚筒列表、采批放行与排程、揉捻槽位、水位推进与五态一致性诊断。
- `POST /api/v1/tea/rollback`：在乐观锁校验 `expected_epoch` 下切换或回滚工艺版本，隔离旧代际梯度累积状态。

关于二期演进预留扩展点（动态变长微批拼箱对齐、灰度双版本影子回滚隔离、自适应离群滚筒降权与增量对账快照），详见 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## Container Deployment

如需通过容器方式运行本服务，可使用项目自带的单服务配置（宿主机映射端口 `18463`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18463/healthz
docker compose down
```
