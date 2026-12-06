# 缺陷分类头迁移 + 缺测分流控制台（Flask + NumPy）

质检训练员调整缺陷标签时，在不丢失原有类别训练成果的前提下迁移多类线性分类头。
内置带 SGD 动量的 softmax 多类线性分类器；网页支持标签增删/重排、带标签编号的
小批样本实训一步、训练结果暂扣、暂扣期间申请迁移、结算后按稳定编号继承权重与动量。

**第二个页面（缺测分流，`/inspection`）**：质检员对缺测工件做分流判定——选本地
工件样例、勾选缺测项、设置补测次数上限并模拟各路传感器延迟/故障；用受理时已入账
的分类头快照判件，区间枚举一致即直接分流，否则按额度补测，仍判不出则转人工。

## 核心规则

- 每个标签有**稳定编号**（`L1`、`L2`…，单调递增、重排不变号、删除不复用）。
- 标签头 = 有序标签列表 + 权重矩阵 `W`（形状 `(D+1, K)`，末行为偏置）+ 动量缓冲 `M`（同形）。
- 一次实训 = 一个小批（≤64 条，每条 6 个特征）执行一步：
  `g = X_aᵀ(P − Y)/B`，`M ← μ·M + g`，`W ← W − lr·M`。
- 实训结果先进入 **暂扣区（staged）**，检查点 `W/M` 不变。
- 暂扣期间的标签调整只登记为**迁移申请（queued）**，不立即切换。
- 对暂扣步骤执行**提交**：候选 `W/M` 先入账成为“最新入账”状态，随后排队迁移作用其上；
  执行**丢弃**：候选作废，排队迁移直接作用于最后入账的检查点。
- 迁移换版时：保留标签按稳定编号复制 `W/M` 整列（无论怎么重排）；新标签 `W/M`
  全零起步；被删标签的列移除、退出训练。
- 所有写表单携带 `base_revision` / `base_schema_version`；换版或检查点推进后，
  旧表单返回 `409 stale_form` 且不修改检查点。

## 缺测分流规则（`/inspection` 页）

- 控制台选一个**本地工件样例**，勾选缺测通道（缺测区间由样例提供），设置
  **补测次数上限**，并可按通道模拟**传感器延迟与故障**。
- 受理时把**当前已入账分类头冻结为快照**（标签列序 + W + revision/schema）；
  之后在另一页实训或迁移，这件工件始终用受理时的分类头判件。
- 判件 = 软最大 logits 取 `argmax`；**同分取列序靠前的标签**。
- 对仍缺测的通道，在样例区间的候选网格上做笛卡尔积枚举：只要**区间内所有可能
  读数都判中同一标签**，立即给出判定并**停止发起补测**（零补测）。
- 仍有歧义才调用本地传感器补测：**每路最多一次、发起即扣次数、失败通道仍算
  缺测**；收到有效读数立即重判；额度用尽或通道全部尝试后仍有歧义 → **转人工**。
- 缺测实值只能从补测回包取得：样例公开数据不含 `true_values`，区间网格不会产生
  “真实读数”。
- 页面显示**所用检查点**（受理冻结头 vs 实时头，换版后给出漂移提示）、**实发
  补测记录**（通道、发起时刻、延迟/耗时、成功/故障、回包实值）与**判定用时**。

## 用 Docker Compose 启动（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

- 容器内 Gunicorn（单 worker + 8 线程），检查点持久化在命名卷 `qc-head-migration-data`
  的 `/app/data/checkpoint.json`，缺测案件持久化在同卷 `/app/data/inspection.json`，
  `docker compose down` 不丢数据；加 `-v` 或 `docker compose down -v` 可清除。
- 健康检查：`GET /api/health`。
- 首次启动若无检查点，会写入确定性种子（L1 划痕 / L2 凹陷 / L3 污渍 / L4 裂纹，
  并预置 12 步种子训练，示例批次准确率约 100%），便于立即体验。
- 页面入口：迁移页 `http://localhost:8000/`，缺测分流页 `http://localhost:8000/inspection`。

在容器内运行端到端验收（会调用 reset，建议对测试实例执行）：

```bash
docker compose exec qc-head-migration \
  python scripts/verify_flow.py --base-url http://127.0.0.1:8000
docker compose exec qc-head-migration \
  python scripts/verify_inspection.py --base-url http://127.0.0.1:8000
```

## 本地开发运行

需要 Python 3.11+ 与 Flask、NumPy（见 `requirements.txt`）：

```bash
python -m pip install -r requirements.txt
python run.py            # 默认 0.0.0.0:8000，可用 QC_PORT / QC_DATA_DIR / QC_CHECKPOINT 覆盖
```

独立端到端验收（脚本会自行在临时端口拉起临时服务、使用临时检查点）：

```bash
python scripts/verify_flow.py          # 迁移页 81 项（默认 :8011）
python scripts/verify_inspection.py    # 缺测分流页 74 项（默认 :8012）
```

## 网页操作流程

### 分类头迁移页（`/`）

1. 右/左卡片「标签编排」：添加标签、修改名称、↑/↓ 重排、✕ 删除；点击
   「申请迁移 / 应用标签调整」。
   - 若无暂扣步骤 → 立即换版；
   - 若有暂扣步骤 → 申请排队，状态条提示等待结算。
2. 「小批样本实训一步」：点击「填入示例批次」得到每类 2 条共 8 条样本，
   或手工添加行 / 粘贴 CSV（每行 `标签编号或L编号, 特征1..特征6`）；
   选择学习率与动量后点击训练。结果出现在琥珀色暂扣卡片（含损失/准确率/范数）。
3. 在暂扣卡片上选择「提交入账」或「丢弃暂扣结果」；若有排队迁移，同一请求内
   完成结算 + 换版。
4. 右侧「当前检查点」用 W / M 两个页签查看全部权重与动量（热力底色、列范数、
   悬停看全精度）；「活动与入账日志」记录全部关键动作。
5. 「重置演示检查点」可恢复确定性种子（有确认）。

### 缺测分流页（`/inspection`）

1. 左侧选择本地工件样例（4 个确定性样例，分别覆盖立即判定、补测定类、故障
   转人工、多路缺测额度受限），表格展示受理读数与样例提供的缺测区间。
2. 勾选缺测通道、设置补测次数上限（1..6），在传感器表按通道填写延迟毫秒、
   勾选故障开关。
3. 点击「受理并立即判件」：区间一致时直接判定（零补测）；有歧义则案件保持
   「待补测」。
4. 在右侧案件卡片点「按额度发起补测并自动重判」，观察实发补测记录、区间枚举
   结果、判定标签与判定用时；故障或额度用尽仍歧义时显示「转人工复核」。
5. 案件卡片并排展示**受理冻结头**与**实时检查点**；在另一页实训/迁移后本页
   出现漂移提示，但历史案件仍按冻结头判件。顶部下拉/流水可切换历史案件。

## HTTP API（JSON）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 控制台页面（Boot 状态内嵌于页面 JSON） |
| GET | `/api/health` | 健康检查 |
| GET | `/api/state` | 完整检查点状态（标签、W、M、staged、migration_request、events、版本号） |
| POST | `/api/train` | 一步实训并暂扣。体：`base_revision, base_schema_version, features[[6]...], label_ids[...], lr?, momentum?` |
| POST | `/api/staged/commit` | 提交暂扣步；若有排队迁移则随后自动换版 |
| POST | `/api/staged/discard` | 丢弃暂扣步；若有排队迁移则在原检查点上换版 |
| POST | `/api/migration/request` | 提交目标标签列表 `target_labels: [{id?: "L1"|null, name}]`；有暂扣则排队，否则立即切换 |
| POST | `/api/migration/cancel` | 取消排队中的迁移申请 |
| POST | `/api/reset` | 重建确定性种子检查点 |
| GET | `/inspection` | 缺测分流控制台页面（Boot 内嵌样例目录、案件、实时头摘要） |
| GET | `/api/inspection/samples` | 本地工件样例目录（不含补测真值） |
| GET | `/api/inspection/cases` | 全部缺测案件 + 实时检查点摘要 |
| GET | `/api/inspection/cases/<id>` | 单个案件详情（含冻结头、补测记录、事件流） |
| POST | `/api/inspection/accept` | 受理案件。体：`sample_id, missing_channels[], retry_budget, latency_ms?, fault_channels?`；受理即做首次区间判件 |
| POST | `/api/inspection/cases/<id>/retry` | 按额度发起补测并自动重判（同步执行模拟延迟；每路最多一次、发起即扣） |
| POST | `/api/inspection/reset` | 清空缺测案件记录（不影响分类头检查点） |

错误响应统一为 `{"ok": false, "error": {"code": ..., "message": ...}}`；
版本令牌过期为 `409 stale_form`，状态冲突（如已有暂扣、案件已结案）为
`409 staged_exists` / `409 case_closed`，参数问题为 `400 validation_error`，
未知案件为 `404 case_not_found`。

## 目录

```
app/
  classifier.py        # NumPy softmax + SGD 动量（唯一数学实现）
  seed.py              # 确定性种子检查点
  store.py             # 原子 JSON 检查点存储
  studio.py            # 状态机：暂扣/排队/结算/迁移继承/版本拒收
  routes.py            # 迁移页 Flask 路由与 JSON API
  samples.py           # 确定性本地工件样例（读数/缺测区间/补测真值）
  inspection.py        # 缺测分流状态机：受理冻结头/区间枚举/补测/转人工
  inspection_routes.py # 分流页 Flask 路由与 JSON API
  templates/index.html       # 迁移页
  templates/inspection.html  # 缺测分流页
  static/app.js         # 迁移页原生 JS（无 CDN 依赖）
  static/inspection.js  # 分流页原生 JS
  static/styles.css
scripts/verify_flow.py        # 迁移页 81 项端到端/数值一致性验收
scripts/verify_inspection.py  # 分流页 74 项端到端/独立复算验收
Dockerfile / docker-compose.yml / requirements.txt
docs/               # 实测输出存档（含分流页验收与 DOM 点击流）
DELIVERY.md         # 交付报告（功能、实测结果、待补项）
```
