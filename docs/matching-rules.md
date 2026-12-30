# 语义匹配规则

## 原因与结果

允许同义表达、简称及非关键细节省略。核心主体、事件、变化方向、相关时期和预期或事实性质需要一致。共同主题、关键词相同或一般经济关联不能替代具体事件对应。

Cause只与Cause比较，Effect只与Effect比较。把原因和结果互换不能匹配。一个联合原因包含多个重要因素时，只覆盖其中一个因素不能视为完整覆盖。

| 参考 | 预测 | 判断 |
|---|---|---|
| Higher borrowing costs | Increased financing costs | 语义可对应 |
| Higher borrowing costs | Lower financing costs | 方向相反 |
| Revenue may decline | Revenue has declined | 可能性被改为事实 |
| Rising costs and declining demand | Rising costs | 联合原因未完整覆盖 |

## 传导机制

实质机制要求双方描述相同的传导过程。同一原因和结果之间，不能用另一种合理但不同的机制替换参考机制。Direct impact不能覆盖具体的参考机制。

例如，债务增加通过利息计提提高利息支出，与市场利率上升提高利息支出属于不同过程。

## 连接表达免评

参考Mechanism转为小写、折叠空白并去掉首尾句号、逗号、分号和冒号后，若整个字段属于以下清单，则免评机制。

```json
["caused","causing","so","sparked","sparking","trigger","attributable to","contributing to","could cause","directly causing","due to","leading to","led to","primarily caused","result in","resulted in","resulting in","accounts for why","as a consequence","as a result","could result in","due to which","may result in","primarily attributable to","primarily due to","would likely cause","as a result of","primarily as a result of","were primarily the result of","directly"]
```

该规则按完整字段匹配，leading to属于清单，leading to selling pressure不属于清单。列表之外的简短表达不能自动免评，后续更改清单需要更新协议版本并统一重评。

机制免评不为预测的额外解释加分，也不代表它已被证实正确。CME仅根据原因和结果的对应判定该步骤是否匹配。

## 匹配与结构

先保留所有语义可匹配组合，再由程序执行一对一分配。比较步骤时不依赖链编号，比较完整链时还需检查步骤数、顺序与同链归属。语义相同但不同的链拆分，可能得到相近的步骤得分和不同的链得分。
