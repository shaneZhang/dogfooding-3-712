# 中文新闻文本分类系统 - 高级功能说明

本文档介绍为中文新闻文本分类系统添加的所有高级功能。

## 一、数据层面增强

### 1. 文件位置
- `utils/data_enhancement.py`

### 2. 功能列表

#### 2.1 数据增强
- **同义词替换** (`SynonymReplacer`): 使用同义词词典替换文本中的词语
- **回译增强** (`BackTranslation`): 模拟回译过程生成文本变体
- **随机删除** (`random_delete`): 随机删除部分词语
- **随机插入** (`random_insert`): 随机插入同义词
- **随机交换** (`random_swap`): 随机交换词语位置

#### 2.2 数据清洗
- **数据清洗器** (`DataCleaner`): 去除URL、邮箱、HTML标签、特殊字符
- **质量检测** (`detect_quality_issues`): 检测文本质量问题（空文本、太短、乱码等）

#### 2.3 多格式数据加载
- **CSV加载** (`load_csv`): 支持CSV格式
- **JSON加载** (`load_json`): 支持JSON格式
- **Excel加载** (`load_excel`): 支持Excel格式
- **JSONL加载** (`load_jsonl`): 支持JSON Lines格式
- **自动识别** (`load`): 根据文件扩展名自动选择加载方式

#### 2.4 扩展类别
新增类别：房产、教育、健康、汽车、旅游、军事、文化、社会、国际、游戏

### 3. 使用示例

```python
from utils.data_enhancement import DataAugmenter

# 创建增强器
augmenter = DataAugmenter()

# 单条文本增强
augmented_texts = augmenter.augment_text(
    "示例文本",
    synonym_replace=True,
    random_delete=True,
    num_augmentations=3
)

# 数据集增强
texts, labels = augmenter.augment_dataset(
    texts, labels,
    augment_factor=2,
    balance=True
)

# 数据清洗
cleaned_texts, cleaned_labels = augmenter.clean_dataset(
    texts, labels,
    min_quality_score=0.5,
    min_length=10
)
```

## 二、模型层面升级

### 1. 文件位置
- `models/advanced_models.py`

### 2. 功能列表

#### 2.1 带注意力机制的TextCNN
- **类**: `TextCNNWithAttention`
- **功能**: 在TextCNN基础上添加Attention机制，增强特征提取能力
- **可视化**: 支持获取注意力权重进行可视化

#### 2.2 多标签分类模型
- **类**: `MultiLabelTextCNN`
- **功能**: 支持一条新闻属于多个类别
- **方法**: 
  - `predict()`: 返回多标签预测（0/1）
  - `predict_proba()`: 返回预测概率

#### 2.3 模型集成
- **类**: `EnsembleModel`
- **功能**: 多个模型集成投票
- **投票方式**: 
  - `soft`: 概率加权平均
  - `hard`: 多数表决

#### 2.4 知识蒸馏
- **类**: `KnowledgeDistillation`
- **功能**: 将大模型知识迁移到小模型
- **组件**: 
  - 教师模型（大模型）
  - 学生模型（轻量级模型）
  - 温度缩放和蒸馏损失

#### 2.5 轻量级模型
- **类**: `LightweightTextCNN`
- **功能**: 更小的模型，适合移动端部署
- **方法**: `get_model_size()`: 获取模型大小信息

### 3. 使用示例

```python
from models.advanced_models import (
    TextCNNWithAttention, MultiLabelTextCNN,
    EnsembleModel, KnowledgeDistillation
)

# 带注意力的模型
model = TextCNNWithAttention(vocab_size=5000, num_classes=5)
attention_weights = model.get_attention_weights(input_tensor)

# 多标签分类
model = MultiLabelTextCNN(vocab_size=5000, num_classes=5)
predictions = model.predict(input_tensor)  # 多标签输出

# 模型集成
models = [model1, model2, model3]
ensemble = EnsembleModel(models, voting='soft')
output = ensemble(input_tensor)

# 知识蒸馏
distillation = KnowledgeDistillation(teacher_model, student_model)
results = distillation.train_step(texts, labels, optimizer)
```

## 三、训练流程优化

### 1. 文件位置
- `utils/advanced_trainer.py`

### 2. 功能列表

#### 2.1 早停策略
- **类**: `EarlyStopping`
- **功能**: 防止过拟合，自动停止训练
- **参数**: patience（容忍轮数）、min_delta（最小改善幅度）

#### 2.2 学习率调度
- **类**: `LearningRateScheduler`
- **支持模式**:
  - `plateau`: 验证指标停滞时衰减
  - `step`: 固定步数衰减
  - `cosine`: 余弦退火
  - `exponential`: 指数衰减
  - `warmup`: 预热阶段

#### 2.3 检查点管理
- **类**: `CheckpointManager`
- **功能**: 
  - 保存最佳模型
  - 保存最新检查点
  - 支持断点续训
  - 自动清理旧检查点

#### 2.4 高级训练器
- **类**: `AdvancedTrainer`
- **功能**:
  - 整合早停、学习率调度、检查点管理
  - TensorBoard可视化集成
  - 训练历史记录

#### 2.5 分布式训练
- **类**: `DistributedTrainer`
- **功能**: 支持多GPU训练（DataParallel）

#### 2.6 超参数调优
- **类**: `HyperparameterTuner`
- **功能**: 网格搜索最优超参数

### 3. 使用示例

```python
from utils.advanced_trainer import AdvancedTrainer, get_default_config

# 配置
config = get_default_config()
config['early_stopping_patience'] = 5
config['lr_scheduler'] = 'plateau'
config['warmup_epochs'] = 2

# 创建训练器
trainer = AdvancedTrainer(
    model=model,
    device=device,
    config=config,
    use_tensorboard=True,
    tensorboard_dir='runs/experiment1'
)

# 训练（支持断点续训）
history = trainer.train(
    train_loader=train_loader,
    val_loader=val_loader,
    num_epochs=20,
    resume_from='checkpoints/latest_checkpoint.pth'  # 可选
)
```

## 四、评估与解释

### 1. 文件位置
- `utils/model_interpretation.py`

### 2. 功能列表

#### 2.1 置信度校准
- **类**: `ConfidenceCalibrator`
- **方法**: Temperature Scaling
- **功能**: 校准模型预测的置信度
- **可视化**: 校准曲线绘制

#### 2.2 特征重要性分析
- **类**: `FeatureImportanceAnalyzer`
- **功能**: 
  - 分析词嵌入对类别的重要性
  - 获取每个类别的Top关键词
  - 可视化词重要性

#### 2.3 Grad-CAM可视化
- **类**: `GradCAMVisualizer`
- **功能**: 可视化模型关注的文本区域
- **输出**: 热力图显示重要词语

#### 2.4 错误分析
- **类**: `ErrorAnalyzer`
- **功能**:
  - 收集错误样本
  - 分析错误类型分布
  - 生成错误分析报告
  - 可视化错误分布

#### 2.5 A/B测试框架
- **类**: `ABTestFramework`
- **功能**: 
  - 比较两个模型性能
  - 自动计算指标差异
  - 生成对比报告

#### 2.6 性能仪表盘
- **类**: `PerformanceDashboard`
- **功能**:
  - 多模型性能对比
  - 生成对比图表
  - 生成汇总表格

### 3. 使用示例

```python
from utils.model_interpretation import (
    ConfidenceCalibrator, FeatureImportanceAnalyzer,
    ErrorAnalyzer, ABTestFramework, PerformanceDashboard
)

# 置信度校准
calibrator = ConfidenceCalibrator(method='temperature')
calibrator.fit(logits, labels)
calibrated_probs = calibrator.calibrate(logits)

# 特征重要性分析
analyzer = FeatureImportanceAnalyzer(word2idx, idx2word)
top_words = analyzer.get_top_words_per_class(model, class_names)

# 错误分析
error_analyzer = ErrorAnalyzer(class_names)
error_analyzer.add_error(text, true_label, pred_label, confidence)
report = error_analyzer.generate_report('error_report.txt')

# A/B测试
ab_test = ABTestFramework()
result = ab_test.run_test('Model A vs B', model_a, model_b, test_loader, device)

# 性能仪表盘
dashboard = PerformanceDashboard()
dashboard.add_model_result('Model1', metrics)
dashboard.plot_comparison('comparison.png')
```

## 五、完整训练脚本

### 1. 文件位置
- `train_advanced.py`: 整合所有高级功能的完整训练流程
- `demo_advanced_features.py`: 功能演示脚本

### 2. 使用方法

```bash
# 运行演示
python demo_advanced_features.py

# 运行高级训练
python train_advanced.py

# 查看TensorBoard
tensorboard --logdir=runs
```

## 六、新增依赖

```
torch>=1.9.0
tensorboard>=2.8.0
openpyxl>=3.0.0
```

## 七、功能对照表

| 需求类别 | 具体功能 | 实现状态 | 文件位置 |
|---------|---------|---------|---------|
| 数据增强 | 同义词替换 | ✅ | utils/data_enhancement.py |
| 数据增强 | 回译增强 | ✅ | utils/data_enhancement.py |
| 数据增强 | 随机删除/插入 | ✅ | utils/data_enhancement.py |
| 数据加载 | JSON/Excel支持 | ✅ | utils/data_enhancement.py |
| 数据清洗 | 脏数据清洗 | ✅ | utils/data_enhancement.py |
| 类别扩展 | 10个新类别 | ✅ | utils/data_enhancement.py |
| 模型升级 | Attention机制 | ✅ | models/advanced_models.py |
| 模型升级 | 多标签分类 | ✅ | models/advanced_models.py |
| 模型升级 | 模型集成 | ✅ | models/advanced_models.py |
| 模型升级 | 知识蒸馏 | ✅ | models/advanced_models.py |
| 训练优化 | 早停策略 | ✅ | utils/advanced_trainer.py |
| 训练优化 | 学习率调度 | ✅ | utils/advanced_trainer.py |
| 训练优化 | 断点续训 | ✅ | utils/advanced_trainer.py |
| 训练优化 | TensorBoard | ✅ | utils/advanced_trainer.py |
| 训练优化 | 分布式训练 | ✅ | utils/advanced_trainer.py |
| 训练优化 | 超参数调优 | ✅ | utils/advanced_trainer.py |
| 评估解释 | 置信度校准 | ✅ | utils/model_interpretation.py |
| 评估解释 | 特征重要性 | ✅ | utils/model_interpretation.py |
| 评估解释 | Grad-CAM | ✅ | utils/model_interpretation.py |
| 评估解释 | 错误分析 | ✅ | utils/model_interpretation.py |
| 评估解释 | A/B测试 | ✅ | utils/model_interpretation.py |
| 评估解释 | 性能仪表盘 | ✅ | utils/model_interpretation.py |

## 八、注意事项

1. **TensorBoard**: 需要安装tensorboard包，使用`tensorboard --logdir=runs`启动
2. **Excel支持**: 需要安装openpyxl包用于读写Excel文件
3. **GPU训练**: 分布式训练需要多GPU环境
4. **内存**: 数据增强会增加内存使用，建议根据硬件配置调整增强倍数
