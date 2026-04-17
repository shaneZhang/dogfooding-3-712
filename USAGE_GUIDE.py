# -*- coding: utf-8 -*-
"""
需求迭代功能使用文档
详细说明所有新增功能的使用方法
"""

"""
================================================================================
一、数据层面增强
================================================================================
"""

# 1. 扩展新闻类别
"""
配置文件中已扩展为10个类别：
CATEGORIES = ['政治', '科技', '体育', '娱乐', '财经', '房产', '教育', '健康', '汽车', '军事']

使用方法：
from config import get_config
config = get_config()
categories = config['categories']
"""

# 2. 多格式数据加载
"""
支持CSV、JSON、Excel、TXT、Parquet、JSONL格式

使用方法：
from utils import MultiFormatDataLoader

loader = MultiFormatDataLoader(text_col='text', label_col='label')

# 自动识别格式加载
texts, labels = loader.load('data.csv')
texts, labels = loader.load('data.json')
texts, labels = loader.load('data.xlsx')

# 加载多个文件
texts, labels = loader.load_multiple(['data1.csv', 'data2.json'])

# 导出数据
from utils import DataExporter
exporter = DataExporter()
exporter.export(texts, labels, 'output.csv')
exporter.export(texts, labels, 'output.json')
"""

# 3. 数据增强
"""
支持同义词替换、随机删除、随机插入、回译增强

使用方法：
from utils import create_augmenter

augmenter = create_augmenter(
    stopwords_path='stopwords/stopwords.txt',
    config={'synonym_replace_prob': 0.3}
)

# 单条文本增强
augmented = augmenter.augment("这是一条新闻文本", methods=['synonym', 'delete'])

# 数据集增强
augmented_texts, augmented_labels = augmenter.augment_dataset(
    texts, labels, num_augmented_per_sample=2
)
"""

# 4. 数据清洗与质量检测
"""
使用方法：
from utils import DataCleaner, DataQualityChecker, DataValidator

# 数据清洗
cleaner = DataCleaner()
cleaned_texts, cleaned_labels = cleaner.clean_dataset(texts, labels)

# 质量检测
checker = DataQualityChecker()
results = checker.check_dataset(texts, labels)
report = checker.generate_quality_report(results)

# 综合验证
validator = DataValidator()
valid_texts, valid_labels, stats = validator.validate_and_clean(texts, labels)

# 数据平衡
from utils import balance_dataset
balanced_texts, balanced_labels = balance_dataset(texts, labels, strategy='oversample')
"""

# 5. 增量训练
"""
使用方法：
from utils import IncrementalTrainer

trainer = IncrementalTrainer(model, text_processor, device='cuda')

# 准备增量训练
label2idx, expanded = trainer.prepare_incremental_training(new_texts, new_labels)

# 保存/加载状态
trainer.save_incremental_state(optimizer, epoch, history, label2idx)
trainer.load_incremental_state(optimizer)

# 知识蒸馏
from utils import KnowledgeDistillation
distiller = KnowledgeDistillation(teacher_model, student_model)
loss = distiller.distill_epoch(train_loader, optimizer)

# 模型集成
from utils import ModelEnsemble
ensemble = ModelEnsemble([model1, model2], voting='soft')
predictions = ensemble.predict(x)
"""

"""
================================================================================
二、模型层面升级
================================================================================
"""

# 1. BERT模型集成
"""
使用方法：
from models import create_bert_model, create_bert_processor

# 创建BERT模型
bert_model = create_bert_model(
    model_name='bert-base-chinese',
    num_classes=10,
    dropout=0.1
)

# 创建BERT处理器
bert_processor = create_bert_processor(
    model_name='bert-base-chinese',
    max_length=128
)

# 处理文本
encoding = bert_processor.encode("这是一条新闻文本")
"""

# 2. 注意力机制增强
"""
使用方法：
from models import create_attention_textcnn

# 创建带多头注意力的TextCNN
model = create_attention_textcnn(
    vocab_size=5000,
    embedding_dim=128,
    num_classes=10,
    attention_type='multi_head',  # 可选: 'multi_head', 'self', 'basic'
    num_heads=8
)

# 其他注意力模型
from models import TextCNNWithChannelAttention, HierarchicalAttention
"""

# 3. 多标签分类
"""
使用方法：
from models import create_multilabel_textcnn, MultiLabelEvaluator

# 创建多标签模型
model = create_multilabel_textcnn(
    vocab_size=5000,
    num_classes=10,
    threshold=0.5
)

# 预测
predictions, probabilities = model.predict(x)

# 评估
evaluator = MultiLabelEvaluator(label_names=categories)
metrics = evaluator.calculate_metrics(y_true, y_pred)

# 寻找最优阈值
optimal_threshold, best_score = evaluator.find_optimal_threshold(y_true, y_prob)
"""

"""
================================================================================
三、训练流程优化
================================================================================
"""

# 1. 高级训练器（包含早停、学习率调度、断点续训、TensorBoard）
"""
使用方法：
from utils import create_advanced_trainer

config = {
    'learning_rate': 0.001,
    'num_epochs': 50,
    'early_stopping_patience': 5,
    'early_stopping_min_delta': 0.001,
    'lr_scheduler': 'cosine',  # 可选: 'cosine', 'one_cycle', 'cosine_warmup', 'reduce_on_plateau'
    'warmup_steps': 100,
    'max_grad_norm': 1.0,
    'tensorboard_enable': True,
    'tensorboard_log_dir': 'runs'
}

trainer = create_advanced_trainer(model, device='cuda', config=config)

# 训练
history = trainer.train(train_loader, val_loader, num_epochs=50, checkpoint_path='checkpoint.pth')

# 断点续训
history = trainer.resume_training(train_loader, val_loader, num_epochs=50, checkpoint_path='checkpoint.pth')

# 查看TensorBoard
# 运行: tensorboard --logdir=runs
"""

# 2. 学习率调度器
"""
支持的学习率调度策略：
- cosine: 余弦退火
- one_cycle: One Cycle策略
- cosine_warmup: 预热+余弦退火
- reduce_on_plateau: 验证性能停滞时降低学习率
"""

# 3. 早停策略
"""
使用方法：
from utils import EarlyStopping

early_stopping = EarlyStopping(patience=5, min_delta=0.001, mode='max')

for epoch in range(num_epochs):
    val_acc = evaluate()
    if early_stopping(val_acc, epoch):
        print("早停触发")
        break
"""

"""
================================================================================
四、评估与解释
================================================================================
"""

# 1. 置信度校准
"""
使用方法：
from utils import ConfidenceCalibrator

calibrator = ConfidenceCalibrator(method='temperature')

# 拟合校准参数
calibrator.fit(logits, labels)

# 校准置信度
calibrated_probs = calibrator.calibrate(logits)

# 评估校准效果
metrics = calibrator.evaluate_calibration(probs, labels)
print(f"ECE: {metrics['ece']:.4f}")
print(f"Brier Score: {metrics['brier_score']:.4f}")

# 绘制校准曲线
calibrator.plot_calibration_curve(probs, labels, save_path='calibration.png')
"""

# 2. 特征重要性分析
"""
使用方法：
from utils import FeatureImportanceAnalyzer

analyzer = FeatureImportanceAnalyzer(model, text_processor, device='cuda')

# 梯度重要性
result = analyzer.analyze_gradient_importance("这是一条新闻文本")

# 遮挡法重要性
result = analyzer.occlusion_importance("这是一条新闻文本")

# 可视化
analyzer.visualize_importance(text, result['word_importance'], save_path='importance.png')
"""

# 3. 错误分析
"""
使用方法：
from utils import ErrorAnalyzer

analyzer = ErrorAnalyzer(label_names=categories)

# 分析错误
analysis = analyzer.analyze_errors(texts, y_true, y_pred, y_prob)

# 生成报告
report = analyzer.generate_error_report(analysis)
print(report)
"""

# 4. 模型性能对比
"""
使用方法：
from utils import ModelComparator

comparator = ModelComparator()

# 添加模型结果
comparator.add_model_result('TextCNN', metrics1)
comparator.add_model_result('BERT', metrics2)

# 对比
comparison = comparator.compare_models()

# 生成对比表格
table = comparator.generate_comparison_table()

# 绘制对比图
comparator.plot_comparison(save_path='comparison.png')
"""

# 5. A/B测试
"""
使用方法：
from utils import ABTestFramework

ab_test = ABTestFramework(model_a, model_b, device='cuda')
results = ab_test.run_test(test_loader)

print(f"模型A准确率: {results['model_a_accuracy']:.4f}")
print(f"模型B准确率: {results['model_b_accuracy']:.4f}")
print(f"提升: {results['improvement']:.2f}%")
print(f"胜者: {results['winner']}")
"""

"""
================================================================================
完整训练示例
================================================================================
"""

EXAMPLE_CODE = '''
# -*- coding: utf-8 -*-
import torch
from config import get_config
from models import create_attention_textcnn
from utils import (
    TextProcessor, load_data, split_data, create_data_loaders,
    create_augmenter, DataValidator,
    create_advanced_trainer, ErrorAnalyzer, ModelComparator
)

def main():
    # 1. 加载配置
    config = get_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 2. 加载数据
    texts, labels = load_data(config['data']['data_path'])
    
    # 3. 数据清洗和验证
    validator = DataValidator()
    texts, labels, stats = validator.validate_and_clean(texts, labels)
    
    # 4. 数据增强（可选）
    augmenter = create_augmenter(config['data']['stopwords_path'], config['augment'])
    texts, labels = augmenter.augment_dataset(texts, labels, num_augmented_per_sample=2)
    
    # 5. 划分数据
    train_data, val_data, test_data = split_data(texts, labels)
    
    # 6. 创建处理器和数据加载器
    processor = TextProcessor(
        stopwords_path=config['data']['stopwords_path'],
        max_vocab_size=config['model']['max_vocab_size'],
        max_seq_length=config['model']['max_seq_length']
    )
    train_loader, val_loader, test_loader, label2idx = create_data_loaders(
        train_data, val_data, test_data, processor, config['train']['batch_size']
    )
    
    # 7. 创建模型
    model = create_attention_textcnn(
        vocab_size=len(processor.word2idx),
        embedding_dim=config['model']['embedding_dim'],
        num_classes=len(label2idx),
        attention_type='multi_head'
    )
    
    # 8. 训练
    trainer = create_advanced_trainer(model, device, {
        **config['train'],
        **config['training'],
        **config['tensorboard']
    })
    history = trainer.train(
        train_loader, val_loader, 
        num_epochs=config['train']['num_epochs'],
        checkpoint_path=config['train']['best_model_path']
    )
    
    # 9. 评估
    from utils import Evaluator
    evaluator = Evaluator(list(label2idx.keys()))
    val_loss, val_acc, y_pred, y_true = trainer.evaluate(test_loader)
    metrics = evaluator.calculate_metrics(y_true, y_pred)
    evaluator.print_metrics(metrics)
    
    # 10. 错误分析
    analyzer = ErrorAnalyzer(list(label2idx.keys()))
    analysis = analyzer.analyze_errors(texts, y_true, y_pred)
    print(analyzer.generate_error_report(analysis))

if __name__ == '__main__':
    main()
'''

if __name__ == '__main__':
    print("需求迭代功能使用文档")
    print("请参考本文件中的详细说明使用各项功能")
