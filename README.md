# 支持张量机（STM）故障诊断（单文件 MATLAB 版）

你可以直接使用 **一个文件** `stm_all_in_one.m` 完成以下要求：
1. 张量降噪预处理；
2. 构建时频张量特征；
3. 设计支持张量机；
4. 算法开发；
5. 实验数据测试与方法验证。

## 运行

```matlab
% 方式1：默认在 当前目录/数据集 目录找 .mat
stm_all_in_one

% 方式2：指定数据集目录
stm_all_in_one('D:\your_dataset_path')
```

## 数据文件命名规则
自动按文件名解析类别：
- `*Normal*` -> Normal
- `B*` -> B（滚动体故障）
- `IR*` -> IR（内圈故障）
- `OR*` -> OR（外圈故障）

## 默认参数（可在文件顶部修改）
- `windowLength = 2048`
- `samplesPerFile = 24`
- `freqBins = 48`
- `timeBins = 48`
- `rankF = 12`
- `rankT = 12`
- `trainRatio = 0.70`

## 输出结果
- Accuracy
- Macro-F1
- Per-class F1
- Confusion Matrix（图）
- 样本时频张量图（图）

