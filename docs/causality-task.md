# 金融因果链抽取

本任务评价开放文本因果信息的识别与组织。输入为金融文本Text及Timestamp，输出为按链归组的原因、传导机制、结果。不向被测模型提供参考因果路径、复杂度标签或其他维度标注。

原文明确表述以及语义充分支持的隐含因果均可抽取。事实之间先后发生、数值同时变化或主题相似，本身不能建立因果。不得利用外部常识补充缺失步骤。可能或预期发生的影响必须保留限定。

独立关系A→B与A→C各自成链。连续传导A→B→C组织为同一链的两步。联合原因或结果需要保留其完整内容。同一条链需要原文支持每个环节，不能通过措辞相近强行接续。

## 输出

```json
{
  "causal_chains": [
    [
      {"cause": "Event A", "mechanism": "Transmission process", "effect": "Event B"},
      {"cause": "Event B", "mechanism": "Another transmission process", "effect": "Event C"}
    ]
  ]
}
```

字段使用英文，每个非空链包含一个或多个步骤。无因果关系时输出 `{"causal_chains":[]}`。原文支持直接因果但无法概括传导机制时，允许使用Direct impact。不要把可以由原文概括的机制全部替换为占位表达。

不要求证据引用、置信度、复杂度标签或思考过程。链编号由程序整理，不要求与参考Chain_ID相同。Causal_Chain_Complexity用于分组分析，SINGLE可以包含多条独立关系，不能直接按输出条数重新解释其标签。
