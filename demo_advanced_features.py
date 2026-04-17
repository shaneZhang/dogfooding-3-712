# -*- coding: utf-8 -*-
"""
高级功能演示脚本
展示所有新功能的用法
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from models.textcnn import TextCNN
from models.advanced_models import (
    TextCNNWithAttention, MultiLabelTextCNN, LightweightTextCNN,
    EnsembleModel, KnowledgeDistillation
)
from utils.data_enhancement import (
    DataAugmenter, DataCleaner, MultiFormatDataLoader,
    SynonymReplacer, BackTranslation, RandomAugmenter,
    EXTENDED_CATEGORIES, CATEGORY_TEMPLATES
)
from utils.advanced_trainer import (
    AdvancedTrainer, DistributedTrainer, CheckpointManager,
    EarlyStopping, LearningRateScheduler, get_default_config
)
from utils.model_interpretation import (
    ConfidenceCalibrator, FeatureImportanceAnalyzer,
    ErrorAnalyzer, ABTestFramework, PerformanceDashboard
)


def demo_data_enhancement():
    """演示数据增强功能"""
    print("\n" + "=" * 80)
    print("演示1: 数据增强功能")
    print("=" * 80)
    
    # 示例文本
    sample_text = "中国政府宣布新的经济政策，预计将促进科技行业发展"
    
    print(f"\n原始文本: {sample_text}")
    
    # 同义词替换
    print("\n【同义词替换】")
    replacer = SynonymReplacer()
    for i in range(3):
        replaced = replacer.replace(sample_text, replace_ratio=0.3)
        print(f"  变体{i+1}: {replaced}")
    
    # 回译增强
    print("\n【回译增强】")
    back_trans = BackTranslation()
    variations = back_trans.augment(sample_text, num_variations=3)
    for i, var in enumerate(variations, 1):
        print(f"  变体{i}: {var}")
    
    # 随机增强
    print("\n【随机增强】")
    random_aug = RandomAugmenter()
    print(f"  随机删除: {random_aug.random_delete(sample_text, 0.1)}")
    print(f"  随机插入: {random_aug.random_insert(sample_text, 0.1)}")
    print(f"  随机交换: {random_aug.random_swap(sample_text, 0.1)}")
    
    # 数据清洗
    print("\n【数据清洗】")
    cleaner = DataCleaner()
    dirty_text = "  中国政府http://example.com宣布!!!新的@@@政策...  "
    print(f"  脏数据: {dirty_text}")
    print(f"  清洗后: {cleaner.clean_text(dirty_text)}")
    
    # 质量检测
    print("\n【质量检测】")
    quality = cleaner.detect_quality_issues(sample_text)
    print(f"  质量分数: {quality['score']}")
    print(f"  是否为空: {quality['is_empty']}")
    print(f"  是否太短: {quality['too_short']}")
    print(f"  是否有乱码: {quality['has_garbled']}")


def demo_advanced_models():
    """演示高级模型"""
    print("\n" + "=" * 80)
    print("演示2: 高级模型")
    print("=" * 80)
    
    vocab_size = 5000
    num_classes = 5
    batch_size = 4
    seq_length = 20
    
    # 创建模拟输入
    x = torch.randint(0, vocab_size, (batch_size, seq_length))
    
    print("\n【带注意力机制的TextCNN】")
    model_attention = TextCNNWithAttention(vocab_size, num_classes=num_classes)
    output = model_attention(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {output.shape}")
    
    # 获取注意力权重
    attention_weights = model_attention.get_attention_weights(x)
    print(f"  注意力权重形状: {attention_weights.shape}")
    
    print("\n【多标签分类模型】")
    model_multilabel = MultiLabelTextCNN(vocab_size, num_classes=num_classes)
    output = model_multilabel(x)
    probs = model_multilabel.predict_proba(x)
    predictions = model_multilabel.predict(x)
    print(f"  输出形状: {output.shape}")
    print(f"  预测概率形状: {probs.shape}")
    print(f"  预测标签形状: {predictions.shape}")
    
    print("\n【轻量级模型（用于知识蒸馏）】")
    model_light = LightweightTextCNN(vocab_size, num_classes=num_classes)
    size_info = model_light.get_model_size()
    print(f"  总参数量: {size_info['total_params']:,}")
    print(f"  可训练参数量: {size_info['trainable_params']:,}")
    print(f"  模型大小: {size_info['model_size_mb']:.2f} MB")
    
    print("\n【模型集成】")
    models = [
        TextCNN(vocab_size, num_classes=num_classes),
        TextCNN(vocab_size, num_classes=num_classes),
        TextCNN(vocab_size, num_classes=num_classes)
    ]
    ensemble = EnsembleModel(models, voting='soft')
    output = ensemble(x)
    print(f"  集成模型输出形状: {output.shape}")
    predictions = ensemble.predict(x)
    print(f"  预测结果: {predictions}")


def demo_training_features():
    """演示训练功能"""
    print("\n" + "=" * 80)
    print("演示3: 训练流程优化")
    print("=" * 80)
    
    print("\n【早停策略】")
    early_stopping = EarlyStopping(patience=3, min_delta=0.001)
    
    # 模拟验证准确率
    val_accs = [70.0, 72.0, 73.0, 72.5, 72.8, 72.6, 72.7]
    for epoch, acc in enumerate(val_accs, 1):
        should_stop = early_stopping(acc)
        print(f"  Epoch {epoch}: Val Acc = {acc:.2f}%, 早停 = {should_stop}")
        if should_stop:
            break
    
    print("\n【学习率调度器】")
    # 创建模拟优化器
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    scheduler = LearningRateScheduler(
        optimizer, mode='plateau', patience=2, factor=0.5
    )
    
    for epoch in range(5):
        # 模拟验证准确率
        val_acc = 70.0 + epoch * 2
        scheduler.step(val_acc)
        lr = scheduler.get_lr()
        print(f"  Epoch {epoch+1}: Val Acc = {val_acc:.2f}%, LR = {lr:.6f}")
    
    print("\n【检查点管理】")
    checkpoint_manager = CheckpointManager('demo_checkpoints', keep_last_n=2)
    print(f"  检查点目录: {checkpoint_manager.checkpoint_dir}")
    print(f"  最佳模型路径: {checkpoint_manager.best_model_path}")
    print(f"  最新检查点路径: {checkpoint_manager.latest_checkpoint_path}")


def demo_interpretation():
    """演示模型解释功能"""
    print("\n" + "=" * 80)
    print("演示4: 模型解释与评估")
    print("=" * 80)
    
    print("\n【置信度校准】")
    # 模拟数据
    num_samples = 100
    num_classes = 5
    logits = torch.randn(num_samples, num_classes)
    labels = torch.randint(0, num_classes, (num_samples,))
    
    calibrator = ConfidenceCalibrator(method='temperature')
    calibrator.fit(logits, labels)
    print(f"  最优温度参数: {calibrator.temperature:.4f}")
    
    calibrated_probs = calibrator.calibrate(logits)
    print(f"  校准前概率范围: {torch.softmax(logits, dim=1).max(dim=1)[0].mean():.4f}")
    print(f"  校准后概率范围: {calibrated_probs.max(dim=1)[0].mean():.4f}")
    
    print("\n【错误分析】")
    class_names = ['政治', '科技', '体育', '娱乐', '财经']
    error_analyzer = ErrorAnalyzer(class_names)
    
    # 添加模拟错误
    sample_texts = [
        "这是一个政治新闻示例文本",
        "科技行业迎来新突破",
        "体育比赛结果公布",
        "娱乐明星最新消息",
        "财经市场动态更新"
    ]
    
    for i, text in enumerate(sample_texts):
        true_label = i
        pred_label = (i + 1) % 5  # 模拟错误预测
        confidence = 0.6 + np.random.random() * 0.3
        error_analyzer.add_error(text, true_label, pred_label, confidence)
    
    analysis = error_analyzer.analyze_errors()
    print(f"  总错误数: {analysis['total_errors']}")
    print(f"  高置信度错误数: {analysis['high_confidence_errors']}")
    print(f"  最常见错误类型: {analysis.get('most_common_errors', [])[:3]}")
    
    print("\n【A/B测试框架】")
    ab_framework = ABTestFramework()
    print("  A/B测试框架已初始化")
    print("  可用于比较两个模型的性能")
    
    print("\n【性能仪表盘】")
    dashboard = PerformanceDashboard()
    
    # 添加模拟结果
    dashboard.add_model_result('TextCNN', {
        'accuracy': 0.85,
        'precision': 0.84,
        'recall': 0.83,
        'f1': 0.835
    })
    dashboard.add_model_result('TextCNN+Attention', {
        'accuracy': 0.88,
        'precision': 0.87,
        'recall': 0.86,
        'f1': 0.865
    })
    
    print("  已添加模型结果到仪表盘")
    summary = dashboard.generate_summary_table()
    print("\n  模型对比表:")
    print(summary.to_string(index=False))


def demo_data_loader():
    """演示多格式数据加载"""
    print("\n" + "=" * 80)
    print("演示5: 多格式数据加载")
    print("=" * 80)
    
    loader = MultiFormatDataLoader()
    
    print("\n支持的数据格式:")
    print("  - CSV (.csv)")
    print("  - JSON (.json)")
    print("  - Excel (.xlsx, .xls)")
    print("  - JSON Lines (.jsonl)")
    
    print("\n使用示例:")
    print("  texts, labels = loader.load('data.csv')")
    print("  texts, labels = loader.load_csv('data.csv', text_column='content', label_column='category')")
    print("  texts, labels = loader.load_json('data.json', text_key='text', label_key='label')")
    print("  texts, labels = loader.load_excel('data.xlsx')")


def demo_extended_categories():
    """演示扩展类别"""
    print("\n" + "=" * 80)
    print("演示6: 扩展的新闻类别")
    print("=" * 80)
    
    print("\n原有类别:")
    original = ['政治', '科技', '体育', '娱乐', '财经']
    print(f"  {original}")
    
    print("\n扩展后的类别:")
    print(f"  {EXTENDED_CATEGORIES}")
    
    print("\n新增类别:")
    new_categories = [c for c in EXTENDED_CATEGORIES if c not in original]
    for cat in new_categories:
        templates = CATEGORY_TEMPLATES.get(cat, [])
        print(f"  - {cat}: {len(templates)} 个样本模板")


def run_all_demos():
    """运行所有演示"""
    print("\n" + "=" * 80)
    print("中文新闻文本分类系统 - 高级功能演示")
    print("=" * 80)
    
    demo_data_enhancement()
    demo_advanced_models()
    demo_training_features()
    demo_interpretation()
    demo_data_loader()
    demo_extended_categories()
    
    print("\n" + "=" * 80)
    print("演示完成！")
    print("=" * 80)
    print("\n要运行完整训练流程，请执行:")
    print("  python train_advanced.py")


if __name__ == '__main__':
    run_all_demos()
