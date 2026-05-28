# EvoHive 使用说明书

EvoHive 是一个后端答案进化引擎。它适合处理“一个模型直接回答容易浅、容易偏、难验证”的复杂问题。

它不是聊天机器人，不是前端白板，也不是模型训练平台。当前版本的核心是 CLI、SDK、HTTP API、WebSocket、进化引擎、评测系统和结果报告。

## 1. 一句话理解

普通 LLM 是:

```text
用户问题 -> 单模型直接回答
```

EvoHive 是:

```text
用户问题
-> 生成多个候选答案
-> 让答案竞争、交叉、变异
-> 用盲投陪审团评审
-> 低共识时触发少数派挑战和复投
-> 产出最终答案
-> 拆 claim 做验证
-> 给出成本、耗时、轨迹和安全门结果
```

## 2. 适合什么问题

适合:

- 产品策略、商业分析、投研分析、DeFi 研究、代码架构、复杂决策。
- 需要多视角、多轮比较、风险审查的问题。
- 需要解释“为什么这个答案更好”的场景。
- 需要记录成本、token、评审过程、答案来源和验证状态的场景。

不适合:

- 简单事实问答，比如“法国首都是哪里”。
- 一句话翻译、改写、小任务。
- 必须实时低延迟的问答。
- 医疗、法律、投资等高风险场景里的最终专业结论。EvoHive 只能辅助分析、提示风险，不能替代专业人士。

## 3. 安装和启动

安装:

```bash
git clone https://github.com/0xF69/EvoHive.git
cd EvoHive
pip install -e .
```

至少配置一个模型 API Key:

```bash
export DEEPSEEK_API_KEY="sk-xxx"
```

推荐额外配置:

```bash
export OPENAI_API_KEY="sk-xxx"      # embedding / 多模型
export GEMINI_API_KEY="xxx"
export GROQ_API_KEY="xxx"
export TAVILY_API_KEY="xxx"        # 搜索验证
```

## 4. 最常用命令

快速跑一题:

```bash
evohive evolve "帮我设计一个 AI 代码审查工具的商业化策略" -m fast
```

深度模式:

```bash
evohive evolve "分析一个 DeFi 借贷协议是否值得关注" -m deep
```

开启自适应角色编队:

```bash
evohive evolve "分析一个 DeFi 新项目能不能投" \
  -m fast \
  --role-planning
```

控制成本:

```bash
evohive evolve "给一个新消费品牌做三个月增长计划" \
  -m fast \
  --budget 0.5
```

跑准确率 benchmark:

```bash
evohive benchmark run datasets/mixed.jsonl \
  --mode fast \
  --population 6 \
  --generations 1 \
  --token-budget-control strict
```

阶段收尾自我审计:

```bash
evohive audit run --stage "当前阶段名称"
```

查看模型支持情况:

```bash
evohive models
```

查看历史运行:

```bash
evohive history
```

测试 Judge 稳定性:

```bash
evohive judge-test -p "你的问题" --rounds 5
```

## 5. 核心概念

### Problem

用户输入的问题。所有角色、答案、评审、验证都围绕它展开。

### Thinker

生成候选答案的 agent。每个 Thinker 有自己的身份、知识偏好和思考约束。

### Solution

某个 Thinker 或某次交叉/变异生成的答案。

### Population

当前一代的候选答案集合。`population_size` 越大，探索越广，但成本越高。

### Generation

进化轮次。每一代会评审、淘汰、交叉、变异。代数越多，答案有更多机会改进，但成本和耗时也更高。

### Fitness

答案的综合适应度。它来自 Judge 评分、Elo 排名、多样性、红队、辩论、压力测试等信号。

### Final Answer

最终胜出的答案。深度模式下还会做扩写。

## 6. 功能说明

### 6.1 答案进化引擎

作用:

把一个问题变成多个候选答案，然后通过选择、交叉、变异得到更强答案。

怎么跑:

```bash
evohive evolve "你的复杂问题" -m fast
```

关键参数:

- `--population` / `-n`: 候选答案数量。
- `--generations` / `-g`: 进化代数。
- `--survival-rate`: 每代保留比例。
- `--mutation-rate`: 变异概率。
- `--mode fast`: 快速探索。
- `--mode deep`: 更完整流程。

怎么看结果:

- `final_top_solutions`: 最终 Top 答案列表。
- `refined_top_solution`: 扩写后的最终答案。
- `generations_data`: 每代最高分、平均分、淘汰数量。

注意:

- 简单问题不需要完整进化。
- population 和 generations 越大，成本越高。

### 6.2 自适应角色编队

作用:

根据用户问题自动设计一组专家角色，而不是随机生成 agent。

例子:

DeFi 问题可能生成:

```text
链上数据分析师
Tokenomics 研究员
安全审查员
市场情绪分析师
反方审查员
```

怎么开启:

```bash
evohive evolve "分析一个 DeFi 新项目能不能投" --role-planning
```

相关参数:

- `--role-planning`: 开启角色编队。
- `--role-planner-model`: 指定角色规划模型。
- `--role-memory-path`: 指定角色记忆文件。

系统怎么防止乱编:

- AI 只能从内置角色库选择角色。
- 高风险场景必须包含风险/审查角色。
- 单个角色权重不能过高。
- 角色权重会归一化。
- 每次运行结果会写入角色记忆，后续相似问题可以参考历史表现。

输出怎么看:

- `role_plan`: 本次角色结构、权重、场景、风险等级。
- `role_id` / `role_weight`: 每个 solution 对应的角色来源。

### 6.3 角色记忆

作用:

记录“什么问题用了什么角色组合，最后效果如何”。

记录内容:

- 问题文本。
- 角色配比。
- 最终质量分。
- claim 支持率。
- safety gate 状态。
- 成本、调用次数、baseline 对比结果。

默认文件:

```text
evohive_role_memory.jsonl
```

它解决什么:

EvoHive 不用每次都从零组队。后续遇到相似问题，可以参考之前表现好的角色组合。

### 6.4 多模型编排

作用:

不同模型可以承担不同角色:

- Thinker: 生成答案。
- Judge: 评审答案。
- Red Team: 找漏洞。
- Swarm: 快速生成大量种子想法。

怎么指定:

```bash
evohive evolve "你的问题" \
  --thinker-model deepseek/deepseek-chat \
  --judge-model deepseek/deepseek-chat \
  --judge-models "deepseek/deepseek-chat,gemini/gemini-2.0-flash"
```

支持:

- LiteLLM 兼容模型。
- DeepSeek、OpenAI、Anthropic、Gemini、Groq、Mistral、xAI、Together、Fireworks、Cohere、Perplexity、SiliconFlow、Moonshot 等。

稳定性机制:

- 预飞行检查。
- Provider 断路器。
- 失败重试。
- 跨 Provider fallback。

### 6.5 Swarm 种子探索

作用:

先生成大量轻量想法，再聚类成代表方向。

适合:

- 很开放的问题。
- 需要广撒网找方向的问题。
- 想用 500 / 1000 个轻量 agent 先探索空间。

关键参数:

- `--swarm-count`: 生成多少种子。
- `--no-swarm`: 关闭 Swarm。
- `swarm_max_representatives`: 最多保留多少代表方向。

注意:

大规模 Swarm 不应该在前端展示每个 agent，而应该展示聚类、流向、代表样本和异常样本。

### 6.6 Judge 绝对评分

作用:

让 Judge 按多个维度给每个答案打分。

默认维度:

```text
可行性
创新性
具体性
成本效率
```

自定义:

```bash
evohive evolve "你的问题" \
  --judges "可行性:0.3,创新性:0.25,具体性:0.25,成本效率:0.2"
```

输出:

- `raw_fitness`: Judge 原始评分。
- `fitness`: 综合评分。

### 6.7 Judge 可靠性测试

作用:

测试某个 Judge 模型评分是否稳定。

命令:

```bash
evohive judge-test -p "你的问题" --rounds 5
```

输出:

- `consistency_score`: 一致性。
- `score_variance`: 分数方差。
- `rank_agreement`: 排名一致性。
- `verdict`: reliable / marginal / unreliable。

什么时候用:

当你换了新 Judge 模型，或者发现评审结果忽高忽低时。

### 6.8 盲投陪审团

作用:

解决“第一个裁判说什么，后面裁判跟着说”的从众问题。

机制:

```text
每个 Judge 独立看匿名方案 A/B
互相看不到投票
系统收集奇数张私密票
多数票决定赢家
```

特点:

- 不公开前一个裁判的结果。
- A/B 顺序会轮换，减少位置偏差。
- 最终必须给出赢家。

输出:

- `vote_counts`: 每个答案得票。
- `ballots`: 每张私密票。
- `confidence`: 综合置信度。

### 6.9 少数派挑战和复投

作用:

多数票不一定对。低共识时，让少数派观点反击一次，再重新投票。

触发场景:

比如初投是 2:1，说明争议大。

流程:

```text
初次盲投
-> 共识低
-> 生成少数派挑战
-> 裁判看挑战后复投
-> 用复投结果决定赢家
```

输出:

- `consensus`: high / medium / low。
- `vote_margin`: 得票差距。
- `challenge_report`: 少数派挑战内容。
- `initial_vote_counts`: 初投票数。
- `revote_counts`: 复投票数。

价值:

防止多个模型一起犯同一种错。

### 6.10 Pairwise Elo 排名

作用:

不是让 Judge 给所有答案绝对打分，而是两两对比，最后用 Elo 算整体排名。

适合:

- 多个方案质量接近。
- 绝对打分容易不稳定。

输出:

- 每个 solution 的 Elo 归一化分。
- 更新后的 `fitness`。

### 6.11 Swiss Tournament

作用:

减少全配对评审成本。

全配对是:

```text
N 个答案 -> N*(N-1)/2 次比较
```

Swiss Tournament 是:

```text
只让分数接近的答案比较几轮
近似得到排名
```

适合:

- population 很大。
- 全配对太贵。

默认:

大多数运行会启用 Swiss。

### 6.12 锦标赛选择和精英保留

作用:

每一代从当前答案中选出幸存者。

机制:

- Top 答案通过精英通道保留。
- 其他答案通过小组锦标赛竞争。
- 输掉的答案被淘汰。

输出:

- `is_alive`: 是否存活。
- `elimination_reason`: 淘汰原因。

### 6.13 交叉重组

作用:

把两个优秀答案里的关键“基因”抽出来，组合成新答案。

流程:

```text
提取 parent A 的关键点
提取 parent B 的关键点
强制组合
生成 child solution
```

输出:

- `parent_a_id`
- `parent_b_id`
- `gene_record`

价值:

不是简单总结两个答案，而是保留强片段，生成新方案。

### 6.14 变异

作用:

对答案做方向性扰动，避免所有答案越来越像。

变异方向包括:

- 假设反转。
- 受众切换。
- 极端放大。
- 约束注入。
- 类比迁移。

输出:

- `mutation_applied`

什么时候有用:

当答案趋同、没有新思路时。

### 6.15 淘汰反馈遗传记忆

作用:

记录上一代失败原因，提醒下一代不要犯同样错误。

例子:

```text
前代方案因为“缺少成本估算”和“执行步骤太泛”被淘汰。
下一代交叉时会注入这些失败原因。
```

参数:

- `--no-memory`: 关闭。
- `memory_window`: 记忆保留代数。

输出:

- `elimination_memories`
- `elimination_feedback`

### 6.16 反同质化和新血注入

作用:

防止所有答案越来越像。

机制:

- 检测答案相似度。
- 相似度过高的非精英答案会被移除。
- 被移除的位置用全新 Thinker 生成的新答案补上。

参数:

- `--no-diversity-guard`: 关闭反同质化。
- `homogeneity_threshold`: 相似度阈值。
- `fresh_blood_interval`: 新血注入频率。

### 6.17 Red Team 红队攻击

作用:

专门找 Top 答案的漏洞。

攻击方向:

- 核心假设。
- 数据支撑。
- 可行性。
- 成本估算。
- 竞争壁垒。
- 风险盲区。

参数:

- `--no-red-team`: 关闭。
- `--red-team-models`: 指定红队模型。

输出:

- `red_team_results`
- `red_team_vulnerability`

### 6.18 Debate 辩论淘汰赛

作用:

让 Top 答案互相攻击和防守，再由 Judge 判定胜负。

流程:

```text
A 攻击 B
B 防守
B 攻击 A
A 防守
Judge 判定赢家
```

参数:

- `--no-debate`: 关闭。

输出:

- `debate_results`
- `debate_elo`

注意:

deep 模式更适合开启。fast 模式通常会跳过。

### 6.19 Pressure Test 极端压力测试

作用:

把优秀答案放进极端条件里测试。

例子:

- 预算砍 90%。
- 团队只剩 1 人。
- 竞争对手复制方案。
- 市场需求下降。
- 数据来源失效。

参数:

- `--no-pressure`: 关闭。

输出:

- `pressure_test_results`
- `pressure_resilience`

### 6.20 Baseline 对照

作用:

用同一个模型直接回答一次，作为对照组。

目的:

回答一个关键问题:

```text
EvoHive 是否真的比单模型直接回答更好？
```

输出:

- `baseline_solution`
- `quality_comparison`

注意:

这不是绝对准确率，只是同题相对比较。

### 6.21 深度扩写

作用:

把最终 Top 1 答案扩成更完整的执行计划。

模式:

- fast: 通常跳过扩写。
- deep: 会尝试扩写。

输出:

- `refined_top_solution`

适合:

用户需要完整报告，而不是短答案。

### 6.22 多工具分章节扩写

作用:

先生成章节大纲，再分章节展开。

当前状态:

工具接口已存在，但部分外部工具仍是占位或可选接入。

适合:

长报告、咨询报告、执行计划。

### 6.23 方案对话模式

作用:

进化完成后，用户可以围绕最终方案继续追问。

默认:

deep 模式完成后可进入对话。

关闭:

```bash
evohive evolve "你的问题" --no-dialogue
```

适合:

- 追问风险。
- 要求改成另一个场景。
- 让方案更具体。
- 局部修改。

### 6.24 Web Search 上下文

作用:

为问题补充外部搜索上下文。

参数:

- `--no-search`: CLI 中关闭搜索。
- `enable_web_search`: SDK/API 中控制。

依赖:

- Tavily 或 Serper。

适合:

- 需要最新信息。
- 需要行业数据。
- 需要外部证据。

注意:

搜索会增加时间和成本。

### 6.25 Claim 抽取和验证

作用:

把最终答案拆成一条条 claim，再判断哪些有支持、哪些风险高。

输出:

- `verification_report`
- `claim_verification_report`

claim 状态:

- `supported`: 支持较强。
- `partially_supported`: 部分支持。
- `weakly_supported`: 支持弱。
- `needs_verifier`: 需要更强验证。

用途:

让用户知道最终答案里哪些话比较稳，哪些话要小心。

### 6.26 主动搜索验证

作用:

对弱 claim 主动搜索外部证据。

开启:

SDK/API 中设置:

```python
enable_claim_search_verification=True
```

输出:

- `active_search`
- 搜索 query。
- 搜索结果数量。
- 支持分数。

注意:

会增加成本和延迟。

### 6.27 Safety Gate 安全门

作用:

给最终答案一个总体可信状态。

状态:

- `pass`: 当前验证信号可以接受。
- `warn`: 有明显不确定，需要提示。
- `fail`: 支持不足，不建议当最终结论。

输出:

- `safety_gate.status`
- `safety_gate.reason`
- `support_rate`
- `blocking_claims`

注意:

`pass` 不等于绝对正确，只代表当前证据和验证信号较好。

### 6.28 Answer Graph 答案图

作用:

把最终答案、候选答案、claims、验证节点组织成可视化图结构。

输出:

- `answer_graph.nodes`
- `answer_graph.edges`
- `answer_graph.summary`

适合:

未来前端展示“答案量子节点”和验证链路。

### 6.29 Lineage Graph 血统图

作用:

记录答案从哪里来。

包括:

- 初始 Thinker。
- 父代答案。
- 交叉关系。
- 变异关系。
- 最终入围答案。

输出:

- `lineage_graph`

用途:

复盘最终答案是怎么进化出来的。

### 6.30 Trajectory Log / Replay

作用:

记录整次运行每一步发生了什么。

包括:

- baseline。
- role planning。
- initialization。
- evaluation。
- Elo。
- crossover。
- mutation。
- red team。
- verification。
- safety gate。

输出:

- `trajectory_log`
- `trajectory_summary`
- `trajectory_replay`

用途:

- 前端播放进化过程。
- 调试后端。
- 审计流程。

### 6.31 成本追踪

作用:

记录每次模型调用的 token 和成本。

输出:

- `cost_breakdown`
- `resource_report`
- `estimated_cost`
- `total_api_calls`

按维度统计:

- provider。
- phase。
- input tokens。
- output tokens。

### 6.32 Token Budget Control

作用:

控制 token 消耗，避免一次问题烧太多。

模式:

- `off`: 不控制。
- `auto`: 自动控制。
- `relaxed`: 轻度省 token。
- `strict`: 严格省 token。

SDK 示例:

```python
config = EvolutionConfig(
    problem="你的问题",
    token_budget_control="strict",
    enable_token_budget_control=True,
)
```

输出:

- `token_budget_plan`
- `token_budget_report`
- `token_budget_events`

预算紧张时会:

- 裁剪输出 tokens。
- 跳过昂贵阶段。
- 提前停止。

### 6.33 Budget Limit 成本上限

作用:

按美元成本设置硬预算。

CLI:

```bash
evohive evolve "你的问题" --budget 1.0
```

SDK:

```python
result = await run_evolution(config, budget_limit=1.0)
```

超限:

会抛出预算异常，停止运行。

### 6.34 Checkpoint 保存和恢复

作用:

长任务中途保存状态，失败后可以恢复。

输出:

- checkpoint 文件。
- generation 状态。
- population 状态。
- 进化记忆。

API:

- `/api/checkpoints`
- `/api/checkpoints/{run_id}`

适合:

deep 模式、长任务、大种群。

### 6.35 Benchmark 准确率评测

作用:

用固定数据集比较 EvoHive 和单模型 baseline。

数据格式:

```json
{
  "id": "fact_001",
  "category": "fact",
  "question": "法国的首都是哪里？",
  "gold_answer": "巴黎",
  "scoring": "contains"
}
```

支持评分:

- `contains`
- `exact_match`
- `numeric`
- `llm_judge`
- `none`

命令:

```bash
evohive benchmark run datasets/mixed.jsonl
```

输出:

- `evohive_accuracy`
- `baseline_accuracy`
- `evohive_win_rate`
- `baseline_win_rate`
- `avg_claim_support_rate`
- `avg_evohive_cost`
- `avg_baseline_cost`
- `avg_evohive_latency_sec`
- `avg_baseline_latency_sec`
- `safety_gate_counts`

报告位置:

```text
evohive_benchmarks/
```

### 6.35.1 阶段性自我审计

作用:

每完成一个阶段，就跑一次项目卫生检查，防止 mock、占位工具、空包、过期 README 和本地产物混进最终版本。

命令:

```bash
evohive audit run --stage "role-planning-finished"
```

常用参数:

- `--stage`: 这次审计对应的阶段名称。
- `--output`: 保存 `.md` 或 `.json` 报告。
- `--fail-on`: 指定达到 `info`、`warn`、`error` 哪个级别时命令失败。
- `--no-git`: 不检查 git 工作区状态。

它检查什么:

- 占位能力是否混在真实链路里。
- 没有 API key 时是否自动跑 mock 结果。
- 是否有只有空 `__init__.py` 的无用包目录。
- README 里的测试数量是否过期。
- 是否存在本地运行产物目录。
- 当前工作区是否有未提交改动。

注意:

自审不是 benchmark，也不是单元测试。它只回答一个问题：这个阶段结束时，项目里有没有容易误导用户或未来开发者的脏东西。

### 6.36 任务路由

作用:

判断一个问题是否值得跑完整 EvoHive。

可能路由:

- `single_model`
- `single_model_with_verifier`
- `evolution`

当前状态:

后端已有轻量规则路由能力，主要用于 benchmark 和后续产品策略。

意义:

避免简单问题也启动昂贵流程。

### 6.37 Executable Fitness

作用:

对代码类答案进行可执行验证。

开启:

```python
EvolutionConfig(
    enable_executable_fitness=True,
    test_cases=[{"input": "...", "expected": "..."}],
)
```

输出:

- `execution_score`
- `execution_passed`
- `execution_total`
- `execution_results`

适合:

代码生成、算法题、可测试函数。

### 6.38 Adaptive 参数控制

作用:

根据种群表现自动调整进化参数。

会观察:

- fitness 是否停滞。
- 种群是否过于相似。
- 分数是否持续提升。

可能调整:

- mutation_rate。
- survival_rate。

输出:

- `adaptive_history`

### 6.39 事件流

作用:

运行过程中发出结构化事件。

事件包括:

- run started / complete。
- swarm started / complete。
- generation started / complete。
- evaluation started / complete。
- elo tournament started / complete。
- red team / debate / pressure test。
- refinement。

用途:

- CLI 进度展示。
- WebSocket 推送。
- 前端实时可视化。

### 6.40 结果持久化

作用:

运行结束后保存 JSON 和 Markdown 报告。

默认目录:

```text
evohive_results/
```

包含:

- 完整 JSON。
- 人类可读 Markdown。
- 历史运行索引。

关闭保存:

```bash
evohive evolve "你的问题" --no-save
```

### 6.41 Python SDK

作用:

在 Python 项目里直接调用 EvoHive。

示例:

```python
from evohive import evolve

result = await evolve(
    "帮我设计一个 AI 代码审查工具的商业化策略",
    mode="fast",
    population_size=8,
    enable_role_planning=True,
    token_budget_control="strict",
)

print(result.best_solution)
print(result.safety_gate)
print(result.cost)
```

常用属性:

- `best_solution`
- `fitness`
- `top_solutions`
- `cost`
- `cost_breakdown`
- `resource_report`
- `token_budget_report`
- `trajectory_replay`
- `lineage_graph`
- `answer_graph`
- `verification_report`
- `claim_verification_report`
- `safety_gate`
- `claims`

### 6.42 HTTP API

作用:

让外部产品或前端调用 EvoHive 后端。

主要接口:

- `GET /api/status`: 服务状态。
- `GET /api/runs`: 历史运行。
- `GET /api/runs/{run_id}`: 单次运行详情。
- `GET /api/runs/{run_id}/replay`: 回放数据。
- `GET /api/runs/{run_id}/answer-graph`: 答案图。
- `GET /api/runs/{run_id}/trajectory-replay`: 轨迹回放。
- `GET /api/runs/{run_id}/claim-verification`: claim 验证报告。
- `POST /api/runs/estimate`: 成本预估。
- `POST /api/providers/preflight`: provider 预检查。
- `POST /api/provider-models/discover`: 模型发现。

用途:

前端、企业系统、自动化平台集成。

### 6.43 WebSocket 实时流

作用:

把运行进度实时推给前端。

接口:

```text
WS /ws
```

适合:

- 展示进化过程。
- 展示每代进度。
- 展示最终结果。
- 未来做 Evolution Observatory。

### 6.44 Provider Discovery / Preflight

作用:

检查用户配置了哪些模型，以及模型是否能正常调用。

用途:

- 运行前发现 API Key 是否可用。
- 避免跑到一半才发现模型不可用。
- 自动 fallback 到可用模型。

### 6.45 成本预估

作用:

运行前估算大概会花多少钱。

接口:

```text
POST /api/runs/estimate
```

输出:

- 低 / 中 / 高成本估算。
- token budget 建议。

适合:

前端在用户点击运行前展示成本预估。

## 7. 推荐使用方式

### 快速体验

```bash
evohive evolve "帮我做一个 AI SaaS 的冷启动策略" \
  -m fast \
  --role-planning \
  --budget 0.5
```

### 深度分析

```bash
evohive evolve "分析某个 DeFi 项目的长期风险和机会" \
  -m deep \
  --role-planning \
  --judge-models "deepseek/deepseek-chat,gemini/gemini-2.0-flash" \
  --budget 3.0
```

### 低成本评测

```bash
evohive benchmark run datasets/mixed.jsonl \
  --mode fast \
  --population 6 \
  --generations 1 \
  --token-budget-control strict
```

### 代码任务

用 SDK 开启 executable fitness:

```python
config = EvolutionConfig(
    problem="实现一个安全的 JSON parser",
    enable_executable_fitness=True,
    test_cases=[
        {"input": "{\"a\": 1}", "expected": {"a": 1}},
    ],
)
```

## 8. 输出结果怎么看

优先看:

1. `refined_top_solution` 或 `final_top_solutions[0]`
2. `safety_gate.status`
3. `claim_verification_report.summary`
4. `quality_comparison`
5. `cost_breakdown.total_cost`
6. `resource_report.duration_sec`
7. `trajectory_replay`
8. `answer_graph`

不要只看最终答案。EvoHive 的价值在于它能告诉你:

```text
答案怎么来的
谁赢了
为什么赢
有没有争议
哪些 claim 需要谨慎
花了多少钱
耗了多久
```

## 9. 常见误区

### 误区 1: agent 越多越好

不一定。agent 多会增加成本，也可能增加噪声。大规模 agent 必须靠聚类、抽样、路由和预算控制。

### 误区 2: 多数票一定对

不一定。所以系统加入了少数派挑战和复投。

### 误区 3: safety gate pass 就是绝对正确

不是。它只是说明当前验证信号较好。

### 误区 4: EvoHive 所有问题都比单模型强

不是。简单问题直接单模型更快更便宜。EvoHive 适合复杂、多约束、需要验证和复盘的问题。

### 误区 5: 自适应角色编队等于 AI 随便编角色

不是。角色必须来自角色库，并受安全规则校验。

## 10. 当前还没有的内容

- 正式前端。
- 完整公开 benchmark 数据集。
- 模型训练功能。
- 图片生成能力。
- 医疗/法律/投资的最终专业判断能力。
- 大规模 swarm 的前端观测台。

## 11. 下一阶段建议

建议先做:

1. Evolution Observatory 前端原型。
2. 30-50 题真实 benchmark 数据集。
3. 角色记忆报告。
4. 大规模 swarm 聚合 API。
5. claim 级投票和答案片段融合。

前端不应该是传统聊天框，也不应该是纯节点白板。更适合的形式是:

```text
多尺度进化观测台
```

少量 agent 看个体，大量 agent 看簇、流向、热力图、异常样本和代表样本。
