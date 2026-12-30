# FinAtlas-Bench Causal Chain Extraction Task

FinAtlas-Bench 为金融文本提供宏观背景、风险暴露、因果关系、实体关系和措辞差异五个维度的标注。因果标注同时记录原因、传导机制与结果，支持评价模型对金融事件之间因果联系的理解。

本仓库提供**金融因果链抽取任务**的说明、评测流程与提示词。被测模型通过 API 生成因果链，经格式校验与必要修复后，交由本地 Qwen3.5-4B 判断语义对应关系。配套的[宏观事件锚点抽取任务](https://github.com/PeterQLz/FinAtlas-Bench-Evaluation-Macro)考察金融背景识别能力。

当前提供任务文档、提示词与 API 推理脚本 inference.py。本地裁判脚本及正式评测结果尚未发布，Qwen3.5-4B 在本任务上的匹配可靠性需要通过人工对照验证。

## 这个任务测试什么

因果链抽取考察模型能否从金融文本中识别什么导致了什么、影响通过何种机制发生，以及多个影响如何逐步传导。任务允许抽取原文语义充分支持的隐含因果关系，并要求区分因果、相关及时间先后。

模型需要保留事件主体、变化方向，以及预期、可能或已经发生的性质。独立因果关系分别输出，连续因果步骤按顺序组织在同一条链中。

## 使用哪些字段

任务使用 [FinAtlas](https://github.com/PeterQLz/FinAtlas) 仓库中的 FinAtlas_Bench.parquet。

<table align="center">
  <thead><tr><th align="center">字段</th><th align="center">用途</th></tr></thead>
  <tbody>
    <tr><td align="center">Text</td><td align="center">提供给被测模型的金融文本</td></tr>
    <tr><td align="center">Timestamp</td><td align="center">提供给被测模型的时间背景</td></tr>
    <tr><td align="center">Causal_Paths</td><td align="center">作为评分参考，包含 Chain_ID、Cause、Mechanism 和 Effect</td></tr>
    <tr><td align="center">Causal_Chain_Complexity</td><td align="center">用于按 NONE、SINGLE、MULTIPLE 分组分析</td></tr>
  </tbody>
</table>

参考字段只用于评分。Chain_ID 用于在同篇文本内归组，其编号本身不影响得分。任务不要求预测复杂度标签，不使用置信度加权。

## 如何评测

```mermaid
flowchart TD
    A["FinAtlas-Bench"] --> B["金融文本 Text 与时间 Timestamp"]
    B --> C["被测模型 API 抽取因果链"]
    C --> D["保留原始答案并校验格式"]
    D --> E["修复明确的格式错误，保留修复记录"]
    E --> F["结构化预测因果链"]
    A --> G["参考因果链 Causal_Paths"]
    F --> H["本地 Qwen3.5-4B 分批判断语义对应"]
    G --> H
    H --> I["程序完成一对一匹配与链结构检查"]
    I --> J["汇总 Precision、Recall、F1 及链级指标"]
```

1. **模型作答。** 输入文本、时间戳及统一任务说明，输出按链归组的 Cause、Mechanism、Effect。
2. **格式整理。** 保留原始回答，仅修复能够明确恢复的括号、逗号等格式错误。不得改写字段内容、补全缺失信息或重新安排因果步骤。
3. **语义匹配。** 本地 Qwen3.5-4B 分别比较原因、机制与结果，允许同义表达。参考机制仅为约定的因果连接表达时，免评机制，仍判断原因与结果。
4. **统计结果。** 程序对匹配候选执行最大数量的一对一匹配，统计正确项、额外预测及遗漏项，并检查多步链的步骤和顺序。
5. **计算指标。** 主要报告三元组级 Micro Precision、Recall 和 F1，辅助报告因果关系与多步链的表现。

不要求模型输出证据引用、置信度或解释过程。裁判采用小批次比较，覆盖同篇文本内全部参考与预测组合。

## 测试例子

以下为说明评分规则而简化的例子。每条三元组以 cause、mechanism、effect 三个字段表示。

**正例，同义表达可以匹配。**

```json
{
  "reference": {
    "cause": "Increased borrowing",
    "mechanism": "Interest accrual on debt",
    "effect": "Higher interest expense"
  },
  "prediction": {
    "cause": "The company takes on more debt",
    "mechanism": "Interest is charged on the additional debt",
    "effect": "Interest costs increase"
  }
}
```

原因、传导机制和结果均对应，完整三元组匹配，TP=1。

**反例，原因与结果相同，机制仍可能错误。**

```json
{
  "reference": {
    "cause": "Increased borrowing",
    "mechanism": "Interest accrual on debt",
    "effect": "Higher interest expense"
  },
  "prediction": {
    "cause": "Increased borrowing",
    "mechanism": "Rising market interest rates",
    "effect": "Higher interest expense"
  }
}
```

原因与结果对应，机制不对应。只有这一对答案时，因果关系级为 TP=1，完整三元组级为 TP=0、FP=1、FN=1。多步链的步骤与顺序还需进一步检查。

## 如何理解成绩

<table align="center">
  <thead><tr><th align="center">指标</th><th align="center">回答的问题</th></tr></thead>
  <tbody>
    <tr><td align="center">CME Precision、Recall、F1</td><td align="center">模型能否完整识别原因、传导机制与结果？作为主要指标</td></tr>
    <tr><td align="center">CE-F1</td><td align="center">模型能否识别什么导致了什么？只要求原因与结果对应</td></tr>
    <tr><td align="center">Chain-F1</td><td align="center">模型能否按正确顺序还原完整多步因果链？</td></tr>
  </tbody>
</table>

CME 表示 Cause–Mechanism–Effect，CE 表示 Cause–Effect。参考机制为固定清单中的完整连接表达时，CME 匹配由原因和结果决定。无因果参考的文本仍参与评价，其额外预测计为误报。

评分衡量与现有参考标注的语义一致性。参考遗漏、复合描述和因果步骤划分可能影响结果，分数应结合这些边界解释。正式比较应使用同一数据版本、提示词、格式修复规则及裁判设置。

## 脚本与使用

- **inference.py** 通过兼容 OpenAI 的 API 输入金融文本和时间戳，生成因果链，逐篇保存原始答案与格式检查结果。
- **requirement.txt** 安装当前 API 推理依赖，无需本地 GPU。Qwen 裁判的运行依赖随评测脚本另行提供。

### 安装

使用 Python 3.10 或更新版本，在仓库目录运行。

```bash
python -m pip install -r requirement.txt
```

### 生成模型答案

以 MiniMax-M3.1-Flash 为例，先设置 Key，再用10条进行试跑。

```bash
export MINIMAX_API_KEY="YOUR_API_KEY"

python inference.py \
  --base-url https://api.minimax.io/v1 \
  --model MiniMax-M3.1-Flash \
  --reasoning-effort low \
  --limit 10 \
  --output-dir outputs/minimax
```

更换模型时调整 --base-url 和 --model。Key 也可通过 --api-key-file 指定文件，或通过 --api-key-env 指定环境变量名称。Key 不写入输出文件。

默认总输出预算为12,288 tokens，包括服务计入预算的思考内容，可通过 --max-completion-tokens 调整。temperature 和 top_p 默认不传入，使用服务默认值，也可在服务支持时显式指定。其他服务若使用 max_tokens 参数，可设置 --token-limit-field max_tokens。

默认读取固定版本的 FinAtlas_Bench.parquet 并校验文件，可通过 --data 指定本地 Parquet。--limit 10 选前10篇，--rows 0,2,4,10 则按从0起的行号选样，省略这两个选项使用全部文本。--prepare-only 只检查数据和提示词，不调用 API，也不需要 Key。

### 保存与续跑

每个输出目录包含 run.json、predictions.jsonl 和完成后的 summary.json。predictions.jsonl 的 answer 保留模型原始最终回答，causal_chains 保存可解析结构，format_error 标记需要后续检查的答案。

中断后，在相同命令中添加 --resume 即可继续。已保存的回答均会复用，包括需要格式修复的回答，不会自动付费重跑。改变模型、数据或提示词时使用新的输出目录。

脚本负责抽取与保存。格式修复按公开规则另行完成，本地 Qwen 判决和指标计算由后续评测阶段处理。

## 进一步阅读

- [任务说明](docs/causality-task.md)
- [评测流程与指标](docs/evaluation.md)
- [语义匹配规则及判例](docs/matching-rules.md)
- [格式修复规则](docs/format-repair.md)
- [被测模型任务提示词](prompts/causality-extraction.md)
- [Qwen3.5-4B 裁判提示词](prompts/causality-judge.md)
- [评测可靠性验证](docs/judge-validation.md)
