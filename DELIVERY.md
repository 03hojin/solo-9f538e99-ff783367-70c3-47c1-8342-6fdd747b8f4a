# 交付报告：缺陷分类头迁移页（Flask + NumPy）

- 交付时间：2026-12-06
- 工作目录：`/workspace`（git 仓库，基线提交 `37c93b5`，分支 `main`）
- 交付形态：可运行的 Flask 单页控制台 + NumPy 分类器 + Docker Compose 启动件 + 端到端验收脚本与实测存档
- 改动状态：全部为新增文件（`git status` 可见未跟踪），**未执行 git commit**（任务未要求提交；需要的话可按仓库约定提交）

---

## 1. 需求逐条对照（完成的功能）

| # | 需求 | 实现位置 | 状态 |
| --- | --- | --- | --- |
| 1 | Flask + NumPy 分类头迁移页 | `app/`（Flask 3.1.1）、`app/classifier.py`（NumPy 2.2.6）、`app/templates/index.html` + `app/static/app.js` | ✅ |
| 2 | 内置带 SGD 动量的多类线性分类器 | softmax 交叉熵 + 动量 `M←μM+g`、`W←W−lrM`；含偏置行；`classifier.py:momentum_step` | ✅ |
| 3 | 网页可增删、重排标签 | 标签草稿编辑器：添加、改名、✕ 删除、↑/↓ 重排、脏标记、放弃草稿；`app.js` 标签卡片 | ✅ |
| 4 | 带标签编号的小批样本实训一步 | 样本表每行 6 特征 + 标签编号下拉（显示 `#序号 名称（稳定编号 Lx）`，提交稳定 id）；支持手工行、每类 2 条示例批次、CSV 粘贴；单批 ≤64；每次请求只走一个优化步 | ✅ |
| 5 | 训练结果可暂扣，检查点不变 | `POST /api/train` 只把候选 `W_after/M_after` 与诊断写入 `state.staged`；`revision` 不推进、`W/M` 不动；页面琥珀色暂扣卡展示损失/准确率/梯度范数 | ✅ |
| 6 | 暂扣期间可申请迁移，提交或丢弃后才切换 | `POST /api/migration/request` 在有 staged 时只写 `migration_request` 排队；`/api/staged/commit`、`/api/staged/discard` 结算后在**同一加锁临界区**内应用排队迁移 | ✅ |
| 7 | 保留标签按编号继承**最新入账**的权重和动量 | 迁移按稳定 id 复制 `W/M` 整列；提交路径先把候选步入账再迁移，故继承的是含本步的最新值；验收用独立复算逐列比对到 `1e-10` | ✅ |
| 8 | 新标签权重和动量都从零起步 | 新 id 单调分配（`L5` 起，不复用），新列在 `W` 与 `M` 中均为全零；页面矩阵与列范数可见 `0.0000` | ✅ |
| 9 | 删掉的标签退出训练 | 目标列表不含的旧 id 列被移除；训练/迁移接口对未知 id 返回 400；换版后前端自动修复引用已删编号的样本行 | ✅ |
| 10 | 页面可查当前权重和动量 | W/M 页签矩阵（7 行 × K 列，热力底色、悬停全精度、列 L2 范数、形状/版本元信息）；`GET /api/state` 返回完整数组 | ✅ |
| 11 | 换版后拒收旧训练表单，当前检查点保持原值 | 每个表单带 `base_revision/base_schema_version`；不匹配返回 `409 stale_form` 且不写状态；验收断言被拒后状态文档逐字节（排序 JSON）一致 | ✅ |
| 12 | Docker Compose 启动 | `Dockerfile`（python:3.12-slim + gunicorn + healthcheck）、`docker-compose.yml`（8000 端口、命名卷持久化、健康检查）、`.dockerignore`、`requirements.txt` | ✅（文件齐备；本机沙箱无 Docker 引擎，未实际 build/up，见 §4 待补项） |
| 13 | 交付前核对改动、试跑两种迁移、写明功能/实测/待补 | 见 §3 实测与 §5 核对；本报告 + `docs/verify-output.txt` + `docs/ui-dom-output.txt` | ✅ |

### 关键状态机

```
GET /                         渲染控制台（Boot JSON 内嵌完整状态 + 版本令牌）
POST /api/train ──► staged（暂扣；checkpoint W/M/revision 不变）
                      │
                      ├─ POST /api/migration/request ──► migration_request 排队（head 不变）
                      │
                      ├─ POST /api/staged/commit
                      │     候选 W/M 入账（step+1, revision+1）
                      │     └─ 若有排队申请：apply_migration（按 id 继承/零初始化/删除）
                      │              schema_version+1, revision+1，清空 staged/request
                      │
                      └─ POST /api/staged/discard
                            候选作废（日志留痕，W/M/step 不变）
                            └─ 若有排队申请：对“最后入账检查点”apply_migration
无 staged 时 POST /api/migration/request ──► 立即 apply_migration（换版）
POST /api/migration/cancel ──► 仅取消排队申请
POST /api/reset ──► 重建确定性种子检查点
```

并发与持久化：`Studio` 内 `threading.RLock` 串行化全部读-改-写；`JsonCheckpointStore`
先写 `checkpoint.json.tmp` + `fsync` 再 `os.replace` 原子落盘。Compose 固定
**1 个 Gunicorn worker + 8 线程**，单文件检查点 + 进程内锁即为并发边界；
命名卷 `/app/data` 持久化。

---

## 2. 启动方式

### Docker Compose（交付要求的主路径）

```bash
docker compose up --build        # 首次构建并启动
# 浏览器打开 http://localhost:8000
docker compose logs -f
docker compose down              # 停止；命名卷保留检查点
docker compose down -v           # 同时删除检查点卷（恢复种子）
```

### 本地（本次实测使用的路径）

沙箱系统 Python 3.11.2 无 pip/venv，实测时用 get-pip 引导后把
`Flask==3.1.1 numpy==2.2.6` 安装到隔离目录 `/tmp/qc-pylibs`，以
`PYTHONPATH=/tmp/qc-pylibs:/workspace python3 run.py` 启动；正式环境按
`requirements.txt` 安装即可（另含 `gunicorn==23.0.0` 供容器使用）。

```bash
python -m pip install -r requirements.txt
python run.py                    # 0.0.0.0:8000；QC_PORT / QC_DATA_DIR / QC_CHECKPOINT 可覆盖
python scripts/verify_flow.py    # 自起临时服务（:8011 + 临时检查点）跑 81 项验收
```

---

## 3. 实测结果（均为本轮真实运行输出）

### 3.1 端到端 + 数值一致性验收：**81 通过 / 0 失败**

命令：`PYTHONPATH=/tmp/qc-pylibs:/workspace python3 scripts/verify_flow.py --port 8011`
完整存档：`docs/verify-output.txt`（脚本自动拉起 `run.py` 子进程、等待健康检查、
用 urllib 打真实 HTTP，并 `import app.classifier` 独立复算优化步）。

覆盖与关键实测结论：

- **场景 0（9 项）**：`/` 200 且含核心文案与 Boot 数据；`app.js`/`styles.css` 200；
  `/api/health` 正常；种子标签 `[L1 划痕, L2 凹陷, L3 污渍, L4 裂纹]`；
  `W/M` 形状 `(7,4)`（6 特征+偏置）；`revision=1/schema=1/step=12`（确定性种子
  预置 12 步动量训练，种子 24 批准确率约 88%，`max|M|≈0.70`，确有训练成果可继承）；
  种子动量非零。
- **场景 A 提交后迁移（23 项）**：8 条带编号批次训练一步，按同一 NumPy 实现复算的
  候选指标为损失 `1.1081 → 1.0770`、批次准确率 `88% → 100%`（A6 断言损失下降）；
  暂扣期间 `W/M` 与 `revision` 完全不变；提交迁移目标
  `[L2 凹陷, L1 划痕, 新标签 锈斑, L3 污渍]`（删 L4、重排、新增），
  排队期间头仍是 L1..L4；`commit` 同一请求完成入账+换版，结果顺序
  `[L2,L1,L5,L3]`、`revision 1→3`、`schema 1→2`、`step 3→4`。
  继承比对（容差 1e-10）：新列 0 的 W/M 与**脚本独立复算的候选步**
  `momentum_step(S0.W, S0.M, batch, …)` 按旧编号列精确相等；
  L5 的 W/M 全零；L4 列消失；日志含 `train-committed`、`migration-switched`。
- **场景 B 丢弃后迁移（12 项）**：另一批次训练暂扣后排队目标
  `[L4,L3,L2,L1 + 新标签 毛刺]`；`discard` 后顺序 `[L4,L3,L2,L1,L5]`，
  `step` 仍为 3（候选未入账），`revision 1→2`（仅换版一次）；
  保留标签各列与**训练前原检查点** `S0.W/S0.M` 精确相等（证明候选被丢弃）；
  L5 全零。
- **场景 C 旧表单拒收（7 项）**：在 v2 检查点上重放 `base_revision=1/schema=1`
  的训练与迁移表单，均返回 `409 {"code":"stale_form",...}`；
  拒收前后 `GET /api/state` 的排序 JSON **完全一致**（C4）；
  当前令牌训练可暂扣，重复训练被 `409 staged_exists` 拒绝；清理丢弃正常。
- **场景 D 立即迁移/取消/校验（12 项）**：无暂扣时迁移立即生效；新 L5 零列；
  可对含 L5 的批次实训；暂扣中重排申请可取消且头不变；丢弃后 W 保持迁移检查点；
  未知标签 id、未知迁移 id、缺令牌、特征维度错、目标编号重复均返回 `400 validation_error`。
- **场景 E 持久化重启（6 项）**：检查点 JSON 原子落盘且文档状态正确；
  重启子进程后状态恢复；**在途的 staged + 排队迁移也能跨重启恢复**，
  页面 Boot JSON 内嵌在途状态；重启后丢弃仍能触发切换并分配 L5。

最终输出：

```
########################################################################
结果：81 通过 / 0 失败
全部验收检查通过 ✅
```

### 3.2 真实浏览器 DOM 点击流程（jsdom 26 + Node 22，对运行中的 Flask 服务）：**32 通过 / 0 失败**

脚本（在 `/tmp/qc-jsdom/dom_flow.mjs`，未放入交付树；输出存档
`docs/ui-dom-output.txt`）用 jsdom 加载真实 `http://127.0.0.1:8000/` 并执行
`app.js`，注入 fetch 垫片后模拟用户点击：

1. 首屏 4 个标签草稿行、示例批次 8 行、W 矩阵 7×4、日志 ≥4 条、稳定态卡片；
2. 点「实训」→ 琥珀暂扣卡出现、指标可见、训练按钮禁用、无前端错误；
3. 草稿中删除「裂纹」、把「凹陷」上移、添加并命名「锈斑」→ 脏标记与排队文案正确；
4. 点「申请迁移」→ 蓝色排队卡列出锈斑（新）与裂纹（删除样式）；
5. 点「提交入账并切换迁移」→ 矩阵列头变为
   `[凹陷(L2), 划痕(L1), 污渍(L3), 锈斑(L5)]`，无「裂纹」；
   L5 整列 W 显示 `0.0000`、列范数 `0.0000`；徽标 `revision=3 / v2`；
   日志出现「换版切换」；
6. 再训练→点「丢弃暂扣结果」→ 回到稳定态且日志出现「暂扣丢弃」；
7. 切到 M 页签正常；全程无未捕获脚本错误。

```
UI 测试结果：32 通过 / 0 失败
```

### 3.3 交付前静态核对

- `python3 -m py_compile` 对 `run.py`、`app/*.py`、`scripts/verify_flow.py` 全部通过；
- `node --check app/static/app.js` 通过（Node v22.23.4）；
- `docker-compose.yml` 经 PyYAML 解析通过：服务 `qc-head-migration`，
  端口 `8000:8000`，卷 `qc-checkpoint-data:/app/data`；
- Flask test client 冒烟：`/api/health` 200、`/` 200（9.5KB，含中文）、
  静态资源 200、初始状态形状正确；
- 手工启动 `run.py` 期间服务日志无 500/Traceback（jsdom 全流程请求均 200）；
- 按容器 CMD 形态用 `gunicorn==23.0.0 --workers 1 --threads 8 app.wsgi:app`
  实际启动验证：worker 正常 Boot，`/api/health`、`/`、`/api/state` 均 200；
- 错误路径核对：未知页面返回 HTML 404、未知 `/api/*` 返回 JSON 404、
  `GET /api/train` 返回 JSON 405、非法 JSON 体返回 400；
- 注入核对：把含 `</script><x>` 的标签名经迁移接口写入后，页面 Boot JSON 经
  `tojson` 以 `</>` 转义、可 `JSON.parse` 原样往返，HTML 中不存在
  可 breakout 的原始串；前端渲染另有 `esc()` 转义；
- 交付树内 `data/` 仅含 `.gitkeep`，实测检查点全部写在 `/tmp` 临时目录，
  不会把运行期数据带入交付；`__pycache__`、`.venv`、`checkpoint.json` 均已在 `.gitignore`。

---

## 4. 待补项 / 已知限制（如实说明）

1. **Docker Compose 未在本沙箱实际执行**：环境内没有 `docker`/`docker compose`
   二进制、没有 `/var/run/docker.sock`、无 podman/nerdctl/buildah 等运行时，
   且当前用户无 sudo/root，无法安装或启动引擎。`Dockerfile` 与
   `docker-compose.yml` 按标准写法交付并通过 YAML/配置层面核对，应用本身已用
   同版本 Flask/NumPy 在真实 HTTP 下完整实测。**需在有 Docker 的环境执行
   `docker compose up --build` 做首次镜像构建与启动确认**（预期 `python:3.12-slim`
   拉取 + pip 安装约 1–3 分钟；健康检查 `/api/health`）。
2. **单实例单用户工具**：状态集中在一个 JSON 检查点文件，Compose 刻意用
   1 worker + 线程锁；未做登录鉴权、CSRF、多副本/多进程共享存储。若未来要
   多副本，需要把检查点迁到 SQLite/Postgres 或加文件锁跨进程方案。
3. **特征与数据为演示规模**：固定 6 维质检特征（面积/长宽比/灰度均值/边缘强度/
   纹理粗糙度/圆度），示例批次与种子为确定性合成数据；尚未接入真实缺陷图像或
   特征管线，也没有样本持久化/数据集管理（批次只存在于暂扣记录与浏览器表格）。
4. **前端排序用 ↑/↓ 按钮**（稳定、可测试），未做 HTML5 拖拽排序；未提供
   浏览器截图/视觉回归（用 jsdom 点击与 DOM 断言替代了真实浏览器渲染）。
5. **验收脚本会调用 `/api/reset`**：对它自起的临时实例或 `--base-url` 指定的
   测试实例运行是安全的；不要对正在使用的生产检查点直接跑（会重建种子）。
   项目尚未引入 pytest/CI，`scripts/verify_flow.py` 即是端到端回归脚本，
   后续可加 GitHub Actions 与 `docker compose` 下的自动化。
6. 未做深度安全审计（输入校验已覆盖类型/维度/范围/枚举，但未做速率限制、
   审计签名等）；页面为中文单语言，未做 i18n。
7. 按要求本轮未创建 git 提交；所有改动目前在工作区未跟踪状态，等待确认后可提交
   （提交信息会按规范附带 Co-Authored-By 行）。

---

## 5. 复现实验的最短路径

```bash
# 方式一：Docker（在具备 Docker 的机器上）
docker compose up --build
curl -s http://127.0.0.1:8000/api/health
docker compose exec qc-head-migration \
  python scripts/verify_flow.py --base-url http://127.0.0.1:8000   # 注意会 reset 检查点

# 方式二：本地（本次实测方式）
python -m pip install -r requirements.txt
python scripts/verify_flow.py          # 81 项，自起临时服务
# 另开终端：python run.py 后浏览器访问 http://localhost:8000 手工体验
```

实测存档：`docs/verify-output.txt`（81/0）、`docs/ui-dom-output.txt`（32/0）。

---

# 第二轮交付：缺测分流控制台（补测判件页）

- 交付时间：2026-12-06（同一工作区，基线提交 `c11bf5e`，分支 `main`）
- 交付形态：在既有迁移控制台中新增第二个页面 `/inspection`（缺测分流）+ 独立
  状态机与持久化文档 + 4 个确定性本地工件样例 + 端到端验收脚本与 DOM 点击流存档；
- 与既有迁移页共存、同一 Docker Compose 启动件，**未执行 git commit**。

## 6. 需求逐条对照（缺测分流）

| # | 需求 | 实现位置 | 状态 |
| --- | --- | --- | --- |
| 1 | 控制台选本地工件样例、勾选缺测项、设补测上限、模拟各路延迟与故障 | `app/samples.py`（4 样例）、`app/templates/inspection.html`、`app/static/inspection.js` | ✅ |
| 2 | 缺测区间由样例提供，缺测实值只能从补测回包取得 | `samples.py` 的 `missing_intervals` 公开、`true_values` 不进公开目录与案件文档；`SensorService.call` 是唯一取值路径 | ✅（验收 0 节断言公开样例无 `true_values`） |
| 3 | 用受理时已入账的分类头判件 | `InspectionService._freeze_head()` 受理时冻结 labels/W/revision/schema 到案件；判决只读快照 | ✅ |
| 4 | 同分取列序靠前的标签 | `inspection.py:_classify_vector` 用 `np.argmax`（等值取最小下标）并显式记录 `tied_columns`；验收 VI5 人造同分验证 | ✅ |
| 5 | 区间内所有可能读数判中同一标签 → 立即判定、停止补测 | `_possible_labels` 对缺测通道候选网格做笛卡尔积枚举；`_evaluate_locked` 单标签即 `verdicted`，零补测 | ✅（场景 I，0 次补测） |
| 6 | 有歧义按额度本地传感器补测，每路最多一次、发起即扣、失败仍算缺测 | `run_retries`：发起前写 `pending` 记录并 `retry_used += 1` 持久化，再调用传感器；`attempted` 集合保证每路一次；失败通道不进 `resolved_channels` | ✅（场景 III/IV，并发测试无重复扣款） |
| 7 | 收到有效读数就重判；补测结束仍判不出转人工 | 每个回包后 `_evaluate_locked(trigger="retry_reply")`；无额度/无可调通道且多标签 → `manual` | ✅（场景 III、IV5） |
| 8 | 另一页实训/迁移后，本工件仍用受理时分类头 | 快照与实时头并存返回；验收场景 V 换版到 v2（L4→L5）后补测，案件快照仍 v1、W 逐元素不变、判决标签属旧头 | ✅ |
| 9 | 网页显示所用检查点、实发补测记录、判定用时 | 案件卡片并排「受理冻结头 vs 实时检查点」（漂移提示）、补测记录表（通道/时刻/延迟耗时/状态/回包实值）、`duration_ms` 与收口原因 | ✅ |
| 10 | Docker Compose 启动控制台 | 复用既有 `Dockerfile`/`docker-compose.yml`，新模块随 `COPY app` 入镜；卷内新增 `inspection.json`（已加 ignore） | ✅（文件齐备；沙箱无 Docker 引擎，未实际 build，见待补项 1） |
| 11 | 试跑补测后定类、故障转人工、补测中换版并核对 | `scripts/verify_inspection.py` 74 项 + jsdom 35 项；三类场景均实测通过 | ✅ |

### 分流状态机

```
POST /api/inspection/accept
   冻结当前已入账头（labels+W+rev/schema）→ 首次区间枚举
        ├─ 可能标签唯一 → status=verdicted（reason=unambiguous），零补测
        └─ 多标签歧义 → status=open
POST /api/inspection/cases/<id>/retry
   逐通道：发起即写 pending 并扣次数 → SensorService（sleep 延迟/故障回包）
        ├─ 成功：实值入 resolved_values → 立即重判
        │     ├─ 收敛 → verdicted（reason=resolved_by_retry）
        │     └─ 仍歧义且还有额度/通道 → 继续下一路
        └─ 故障：记录 failed，通道仍缺测 → 重判
   额度用尽或通道全部尝试后仍歧义 → status=manual（reason=budget_exhausted/all_channels_failed）
```

持久化：案件写入 `data/inspection.json`（与检查点同样的 tmp+fsync+os.replace
原子写），受理/发起/回包/定案均有案件级事件流；`InspectionService` 内
`threading.RLock` 串行化，模拟延迟在锁外 sleep，4 线程并发补测实测无重复扣款、
每路恰好一次。

## 7. 本轮实测结果（真实运行输出）

### 7.1 缺测分流端到端 + 独立 NumPy 复算：**74 通过 / 0 失败**

命令：`PYTHONPATH=/tmp/qc-pylibs:/workspace python3 scripts/verify_inspection.py --port 8022`
完整存档：`docs/inspection-verify-output.txt`（脚本自起 `run.py` 子进程、临时
数据目录，真实 HTTP；并用 `app.classifier.augment_bias` 独立复算枚举与判决）。

关键实测结论：

- **场景 I（10 项）立即判定**：WP-CLEAR-01 勾选 f2/f6 两路缺测，9 种区间组合
  全部判中 `L2 凹陷`，受理即 `verdicted`、`retry_used=0`、无补测记录；独立复算
  的组合数/标签计数与服务端完全一致。
- **场景 II（12 项）补测后定类**：WP-RETRY-02 受理枚举为 `{L1 划痕, L4 裂纹}`
  歧义；对通道 1 补测（配置 80ms 延迟），回包实值 `0.1200`（等于样例真值，证明
  实值只来自回包），实测耗时 80.1ms ≥ 配置延迟；重判后剩余区间收敛为单标签
  `L1 划痕`，仅用 1 次额度，事件流含 `retry-initiated/succeeded/case-finalized`。
- **场景 III（10 项）故障转人工**：WP-FAULT-03 两路均设故障，两次回包
  `sensor_fault`、都扣次数（`retry_used=2`），无 resolved 通道；独立复算确认
  仍有多标签歧义 → `manual/budget_exhausted`；已结案再补测返回 `409 case_closed`。
- **场景 IV（12 项）额度与一次性**：额度 1 时实发恰好 1 次；三路缺测+额度 2
  时第三路从未调用；未知样例/未勾选/非样例通道/额度越界/延迟超限/非法故障通道
  全部 `400`，未知案件 `404 case_not_found`。
- **场景 V（10 项）补测中换版**：受理 open 案件后在另一页迁移（删 L4、新增
  L5，schema v1→v2）；再补测时案件快照 revision/schema 不变、标签仍 L1..L4、
  W 与受理时逐元素相等、判决标签属于旧头集合；新受理案件则跟随新头（含 L5）。
- **场景 VI（8 项）持久化/同分/复位**：重启进程案件与补测记录完整恢复、页面
  Boot 内嵌案件；人造等偏置 logits 验证同分取最小列序；复位清空案件但不动
  分类头检查点。

### 7.2 真实浏览器 DOM 点击流（jsdom 26 + Node 22）

- 分流页：`docs/inspection-ui-dom-output.txt` —— **35 通过 / 0 失败**，覆盖
  样例切换、区间表、缺测勾选、延迟/故障录入、受理立即判定（含判定用时 ms）、
  补测定类（回包实值 0.1200、延迟 70ms、额度 1/2）、故障双失败转人工、换版后
  冻结头 v1/实时头 v2 漂移提示、历史案件下拉切换，全程无脚本错误。
- 迁移页回归：`docs/ui-dom-output.txt` —— **29 通过 / 0 失败**（原 32 项脚本
  按当前列序语义更新为 29 条断言；新增分流页导航断言）。

### 7.3 迁移页回归与静态核对

- 原验收脚本 `scripts/verify_flow.py` 重跑：**81 通过 / 0 失败**
  （存档 `docs/verify-output.txt`），新增模块未破坏既有状态机。
- `python3 -m py_compile run.py app/*.py scripts/*.py`、`node --check` 两个
  JS 文件全部通过；`docker-compose.yml` 经 PyYAML 解析通过。
- 按容器 CMD 形态实测 `gunicorn --workers 1 --threads 8 app.wsgi:app`：
  worker 正常 Boot，`/api/health`、`/inspection`、受理接口均 200。
- 并发核对：3 通道各 200ms 延迟、4 线程同时打 retry，最终 `retry_used=3`、
  通道 `[0,2,3]` 各一次无重复，各线程看到一致终态。
- 注入核对：页面 Boot JSON 经 `tojson` 转义，前端渲染统一 `esc()`。
- 交付树 `data/` 仍仅含 `.gitkeep`；`inspection.json` 已加入 `.gitignore`
  与 `.dockerignore`，运行期文件全部落在临时目录。

## 8. 本轮待补项 / 已知限制

1. **Docker Compose 仍未在本沙箱实际 build/up**：环境无 docker/podman 等引擎
   与 socket、无 root。Dockerfile/compose 仅新增随 `COPY app` 入镜的 Python/JS
   文件与卷内第二个 JSON 文档，配置层已核对，应用以同版本依赖在真实 HTTP 与
   gunicorn 下实测；**需在有 Docker 的环境执行 `docker compose up --build`
   做首次确认**（健康检查 `/api/health`，分流页 `/inspection`）。
2. 补测为**同步接口**：延迟在请求线程内 sleep，单 worker 8 线程下并发上限即
   8 个在途请求；任务未要求异步任务队列，如需长延迟/大规模并发应引入后台
   worker 与任务轮询。
3. 候选枚举为样例区间内固定网格（0.05/0.50/0.95 + 区间端点）的笛卡尔积，
   缺测通道多时有组合数上限（当前样例最多 3 路、27 组合）；若未来通道数增加，
   需要改成蒙特卡洛或解析边界判定。
4. 样例为确定性合成数据、4 个固定工件；尚未接真实传感器协议与真实质检特征管线。
5. 分流案件与分类头检查点是两个 JSON 文档（同一卷、各自原子写），未做跨文档
   事务；单实例工具下崩溃窗口只会丢失最后一次写，不影响已落盘案件。
6. 沿用单实例、无登录鉴权/CSRF/速率限制的既有边界；页面中文单语。
7. 本轮仍未创建 git 提交；全部改动在工作区（新增 `app/samples.py`、
   `app/inspection.py`、`app/inspection_routes.py`、`app/templates/inspection.html`、
   `app/static/inspection.js`、`scripts/verify_inspection.py` 与文档/ignore 微调），
   确认后可按规范提交（提交信息附 Co-Authored-By 行）。

## 9. 复现实验最短路径（第二轮）

```bash
# 分流页验收（自起临时服务 :8012 + 临时数据目录）
python scripts/verify_inspection.py
# 迁移页回归
python scripts/verify_flow.py
# Docker（具备引擎的机器）
docker compose up --build
# 浏览器：http://localhost:8000/inspection
```

实测存档：`docs/inspection-verify-output.txt`（74/0）、
`docs/inspection-ui-dom-output.txt`（35/0）、
`docs/verify-output.txt`（81/0）、`docs/ui-dom-output.txt`（29/0）。
