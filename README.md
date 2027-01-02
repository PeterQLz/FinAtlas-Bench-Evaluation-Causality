# FinAtlas-Bench Causal Chain Extraction Task

本任务基于 FinAtlas 的因果关系标注，使用 FinAtlas-Bench 的 **2,000 条样本**，考察大语言模型从金融文本中抽取因果链的能力。**模型能否准确识别原因、传导机制和结果？是否会遗漏因果链中的某一步？是否会把相关性或时间先后误判为因果关系？**

<table align="center" width="680">
  <thead>
    <tr><th align="left">金融文本 · Text</th></tr>
  </thead>
  <tbody>
    <tr><td>The company borrowed more this year. Interest on the additional debt pushed up its total interest expense.</td></tr>
  </tbody>
</table>

<p align="center"><strong>↓</strong> &nbsp; 被测 LLM 抽取</p>

<table align="center" width="680">
  <thead>
    <tr><th align="left" colspan="2">抽取出的因果链</th></tr>
  </thead>
  <tbody>
    <tr><td>原因 · Cause</td><td>The company borrowed more this year.</td></tr>
    <tr><td>传导机制 · Mechanism</td><td>Interest accrued on the additional debt.</td></tr>
    <tr><td>结果 · Effect</td><td>The company’s interest expense rose.</td></tr>
  </tbody>
</table>

## 使用哪些字段

任务使用 [FinAtlas](https://github.com/PeterQLz/FinAtlas) 仓库中的 FinAtlas_Bench.parquet。

<table align="center">
  <thead><tr><th align="center">字段</th><th align="center">用途</th></tr></thead>
  <tbody>
    <tr><td align="center">Text</td><td align="center">提供给被测模型的金融文本</td></tr>
    <tr><td align="center">Causal_Paths</td><td align="center">作为评分参考，包含 Chain_ID、Cause、Mechanism 和 Effect</td></tr>
  </tbody>
</table>


## 如何评测

```mermaid
flowchart TD
    A["FinAtlas-Bench 的 2,000 条金融文本"] --> B["被测 LLM 通过 API 抽取因果链"]
    B --> C["预测因果链三元组"]
    C --> E["Qwen3.5-4B 语义匹配"]
    D["FinAtlas-Bench 因果链三元组参考答案"] --> E
    E --> F["篇内一对一三元组配对"]
    F --> G["匹配成功 TP"]
    F --> H["额外抽取 FP"]
    F --> I["遗漏 FN"]
    G --> J["汇总并统计"]
    H --> J
    I --> J
    J --> K["测试结果"]
```

1. **模型作答。** 被测模型根据金融文本、时间戳和统一任务说明抽取因果链。每一步都用一个三元组表示，包含原因（Cause）、传导机制（Mechanism）和结果（Effect）。模型看不到参考答案。
2. **语义匹配。** 程序先[校验答案格式](docs/format-repair.md)，再对同篇文本的预测三元组和参考三元组（来自 `Causal_Paths`）分别去重。本地 Qwen3.5-4B 用于逐项比较两组答案，原因是预测答案和参考答案**措辞可以不同，但原因、传导机制和结果的含义必须分别对应，因果方向也必须一致。**
3. **统计结果。** 每条因果链按步骤分别计分。程序在同一篇文本内进行一对一配对，使匹配数量最多。成功匹配的步骤计为正确抽取（TP），未匹配的预测计为额外抽取（FP），未匹配的参考步骤计为遗漏（FN）。
4. **计算指标。** 汇总全部样本的 TP、FP 和 FN，计算三元组级别的 Micro Precision、Recall 和 F1。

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

模型把债务增加产生的利息费用归因于市场利率上升。原因与结果虽对应，传导机制却不同。只有这一对答案时，TP = 0，FP = 1，FN = 1。

## 评价指标

CME 表示 Cause–Mechanism–Effect（原因、传导机制、结果）。评测以单个因果三元组为单位。链编号、分组和步骤顺序均不参与计分。

对每个被测模型，先在每篇文本内进行一对一匹配，再跨文本汇总以下计数，计算不加权的 Micro Precision、Recall 和 F1。

- **TP** 为成功匹配的三元组对数。
- **FP** 为未匹配的预测三元组数。
- **FN** 为未匹配的参考三元组数。

### CME Precision（精确率）

模型预测的三元组中，有多少与参考标注匹配？

$$
\mathrm{Precision}_{\mathrm{CME}} = \frac{TP}{TP + FP}
$$

### CME Recall（召回率）

参考标注中的三元组，有多少被模型正确抽取？

$$
\mathrm{Recall}_{\mathrm{CME}} = \frac{TP}{TP + FN}
$$

### CME F1

精确率与召回率的调和平均值，反映模型在减少误报和避免遗漏之间的平衡。

$$
\mathrm{F1}_{\mathrm{CME}} = \frac{2TP}{2TP + FP + FN}
$$

某项指标的分母为零时，该项在结果文件中记为 `null`，表示未定义。

没有参考三元组的文本仍参与评测，其中的所有预测均计入 FP。若双方都为空，该文本不增加任何计数。详细判定规则和算例见[评测说明](docs/evaluation.md)。

评分衡量与现有参考标注的语义一致性。参考遗漏、复合描述和因果步骤划分可能影响结果，分数应结合这些边界解释。正式比较应使用同一数据版本、提示词、格式修复规则及裁判设置。

## 脚本与使用

[inference.py](inference.py) 通过 API 生成因果抽取答案。安装 `requirement.txt` 后，以 MiniMax 为例运行。

```bash
export MINIMAX_API_KEY="YOUR_API_KEY"
python inference.py \
  --base-url https://api.minimax.io/v1 \
  --model MiniMax-M3.1-Flash \
  --output-dir outputs/minimax
```

更换服务或模型时调整 `--base-url` 和 `--model`，Key 也可用 `--api-key-file` 从本地文件读取。

[evaluation.py](evaluation.py) 使用本地 Qwen3.5-4B 匹配答案，计算 CME Precision、Recall 和 F1。依赖统一列在 `requirement.txt` 中，运行时指定预测文件与裁判模型目录。

```bash
python evaluation.py \
  --predictions outputs/minimax/predictions.jsonl \
  --judge-model /path/to/Qwen3.5-4B \
  --offline \
  --output-dir outputs/eval-minimax
```

完整参数可运行 `python inference.py --help` 或 `python evaluation.py --help` 查看。格式整理与计分规则见下方文档。

## 进一步阅读

- [任务说明](docs/causality-task.md)
- [评测流程与指标](docs/evaluation.md)
- [语义匹配规则及判例](docs/matching-rules.md)
- [格式修复规则](docs/format-repair.md)
- [被测模型任务提示词](prompts/causality-extraction.md)
- [Qwen3.5-4B 裁判提示词](prompts/causality-judge.md)
- [评测可靠性验证](docs/judge-validation.md)
