# Changelog

## Unreleased

### Added

- Team 模式支持资源串行：planner 为步骤声明 `resources`，调度器按资源冲突准入，
  写同一文件/目录的步骤自动排队，并发上限取 worker 数与 `max_parallel_tasks` 的较小值。
- 代码库 RAG：按 AST 函数/类/方法切块，增量索引（文件哈希），FTS5 关键词 + 向量双路召回、
  RRF 融合；`search_code` 返回带行号范围的代码块，新增 `taskpaw index [--rebuild]`。
- 长期记忆支持本地向量检索（可选）：fastembed + sqlite-vec，关键词与向量双路召回、
  RRF 融合；写入/更新/删除同步维护向量，扩展不可用时自动退回 Python 余弦，换模型后
  用 `taskpaw memory reindex` 重建，`taskpaw memory stats` 查看状态。
- 长期记忆支持按 id 原地更新：新增 `update_memory` 工具与 `MemoryManager.update()`，
  保留原 id/创建时间，内容哈希冲突时自动合并重复行；用户表达修正意图时提示模型先搜后改。
- 两级渐进式上下文压缩：先清理旧工具结果（保留消息与 `tool_call_id`，最近 N 轮与过小结果不动），
  仍超预算才摘要旧对话；`context_compressed` 事件新增 `stage` 与 `cleared_tool_results`。
- Plan 审批门：REPL 在规划完成后先确认（执行 / 取消 / 提修改意见），修改意见会触发重新规划
  （默认最多 2 次），取消则一个任务都不执行且 `stop_reason=plan_cancelled`。
- Plan 模式失败梯度：子任务重试（默认 3 次，预算耗尽/权限拒绝等确定性失败不重试）→
  失败子图局部重规划（默认 1 次）→ 依赖级联跳过 → 如实汇报。
- 资源感知调度：规划器为任务声明 `resources`（file/dir/workspace/service），
  写冲突自动补依赖边转为串行；`plan.max_parallel_tasks` 限制并发（0 不限，1 串行）。
- 子任务验收：任务结束先做声明的 `file:`/`dir:` 存在性检查，再由一次模型调用判断是否真的完成；
  不通过则带验收意见重试，可用 `plan.verify_tasks` 关闭。
- Plan 历史持久化：`~/.taskpaw/plans.db` 记录计划、任务状态与关键事件，
  新增 `taskpaw plan list|show|events`。
- 新增 `plan` 配置段：`max_task_retries`、`max_repairs`、`require_approval`、
  `max_plan_revisions`、`max_parallel_tasks`、`verify_tasks`、`keep_history`、
  `max_history_plans`。
- 新事件：`plan_ready`、`plan_approved`、`plan_cancelled`、`plan_revision_started`、
  `plan_serialized`、`plan_schedule`、`plan_task_retry`、`plan_repair_started`、
  `plan_repair_result`、`plan_repaired`。

### Fixed

- 被 LoopGuard 收尾的子任务不再被误记为已完成（现在按失败处理并进入重试/修复）。
- 失败子任务及其重试消耗的 token / turns 现在计入总账。
- Plan 失败时 `stop_reason` 为 `plan_failed`，不再误报 `end_turn`。
- 依赖失败任务的下游任务标记为「已跳过」，最终摘要区分完成 / 失败 / 跳过。

## v0.1.0

首个公开版本（fork 自 [PaiCLI-Python](https://github.com/itwanger/PaiCLI-Python)，MIT）。

### Added

- **LoopGuard 循环治理**：重复动作 / 重复错误连续 3 次提醒、5 次收尾；网络类瞬态错误豁免；
  停滞检测；整轮 token 预算；轮数上限 + 有可见进展时自动扩容。
- `done` 事件新增 `stop_reason`（`end_turn` / `turn_cap` / `hard_cap` / `repeated_action` /
  `repeated_error` / `stagnation` / `budget_exhausted`），CLI 与 REPL 会显式提示提前终止原因。
- GitHub Actions CI：`ruff check`、`ruff format --check`、`pytest`（Python 3.11 / 3.12）。

### Changed

- 项目重命名为 **TaskPawCLI**：包名 `taskpaw`、命令 `taskpaw`、环境变量 `TASKPAW_*`、
  用户数据目录 `~/.taskpaw`、项目配置目录 `.taskpaw/`。
- 合并两份重复的 ReAct 循环实现，统一走 `src/taskpaw/agent/query.py`，Plan / Team 子 Agent 复用同一套守卫。

### Fixed

- Windows 上任务 ID 可能重复（时间戳精度不足），现在附加随机后缀。
