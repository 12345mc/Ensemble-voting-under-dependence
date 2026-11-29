# G07 通用五模型协议

主实验冻结为 `conservative-R`。容差为 `1/100`，每次真实查询计费 1，沿用通用认证器，固定析取搜索预算 16 节点和 4 次候选见证。达到可靠 PASS 自动结束。遇到 UNRESOLVED 继续查询并全量记录，保留到全查时的精确认证和故障分母。

| Pilot | 正常认证 | 非终止访问中的 UNRESOLVED | 轨迹范围 |
| --- | ---: | ---: | --- |
| 保守协议 | 256/256 | 174/2247 | 256 个原始 pilot 任务，四族各 64 个 |
| 原始精确预算 2,000 节点 | 8/12 | 5/111 | 四族各 3 个，另核验末边和近阈值状态 |
| 扩大预算 4,000 节点及 24 次候选见证 | 8/12 | 5/111 | 同一组 12 个任务 |

精确探针为测量后续状态，同时记录了未判定后的查询。表中的正常认证数按精确环境在首次 UNRESOLVED 随即截断计算。一般五模型 exact 子门禁为 BLOCKED。R3 和 Hidden Triple 继续使用已经验证的精确协议。[逐状态和资源证据](../artifacts/verification/G07/reference.json)

256 个任务中，96 个全信息增益至多为容差，160 个高于容差。自然混合 pilot 中，严格非均匀增益为 0/256。另冻结 16 个星形原子计数及保持边际的扰动任务，7 个有严格非均匀增益，作为单独压力层。[任务库清单](../artifacts/verification/G07/pilot_manifest.json)

## 正式预算和选型

冻结 1,536 个训练任务、384 个验证任务，以及规模为 384、384、256 的 ID、conditional、OOD 测试任务。外部冻结任务库继续使用 G05 的 20 个经验分布。M7 仅生成并校验测试任务库。

保留五个种子 `11,22,33,44,55`。每个种子 6,000 次已接纳的正常交互，每 2,000 次进行验证，探索退火至 0.05 的跨度为 3,000 次交互。与初始每种子 30,000 次相比，这一预算降低了五模型求解和验证开销。Pilot 首次状态访问的中位耗时为 0.256 秒，P95 为 0.419 秒。当所有访问均视为冷访问时，投影每种子的训练及验证求解约 1.5–2.4 小时。此估计使用 pilot 测量，单独报告真实缓存命中和耗时。[正式配置](../configs/general5_main.json)

使用种子 11、22 的验证结果比较学习率 0.0001、0.0003 和隐藏宽度 32、64。主回报固定为每次真实查询 -1，折扣为 1。势函数塑形延后到独立实验。checkpoint 取验证均值最低且全部认证成功的一次，并列时取更早的一次。最终比较使用相同的冻结评测协议和对照。主假设为 Graph DQN 的平均真实查询成本低于按验证集选出的最强非学习基线，同时报告相对于 Expected1 的结果。主统计为按 marginal profile 聚类的 2,000 次配对 bootstrap，报告 95% 置信区间。外部结果按源描述。

## 复核命令

从仓库根目录在具有扩展依赖的 PowerShell 运行。Pilot 日志文件使用新名称或在新的工作区生成。

```powershell
$Py = 'task_extention/.venv/Scripts/python.exe'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
& $Py -B task_extention/tools/main_pilot.py --workers 8 --node-budget 16 --witness-budget 4 --file conservative-g07.jsonl
& $Py -B task_extention/tools/main_pilot.py --workers 3 --node-budget 2000 --witness-budget 8 --limit 12 --stratified --file exact-probe-g07.jsonl
& $Py -B task_extention/tools/main_pilot.py --workers 3 --node-budget 4000 --witness-budget 24 --limit 12 --stratified --file exact-retry-g07.jsonl
& $Py -B task_extention/tools/record_gate.py G07 --script task_extention/tools/freeze_main.py --pytest task_extention/tests
```
