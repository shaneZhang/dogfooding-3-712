# -*- coding: utf-8 -*-
"""
综合示例脚本
展示所有新增功能的使用方法
"""

import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from models import TextCNN, create_attention_textcnn, create_multilabel_textcnn
from utils import (
    TextProcessor, load_data, split_data, create_data_loaders,
    DataAugmenter, create_augmenter,
    DataCleaner, DataQualityChecker, DataValidator, balance_dataset,
    MultiFormatDataLoader, DataExporter,
    AdvancedTrainer, create_advanced_trainer,
    ErrorAnalyzer, ModelComparator, ConfidenceCalibrator
)


def demo_data_augmentation():
    """演示数据增强功能"""
    print("\n" + "=" * 60)
    print("数据增强功能演示")
    print("=" * 60)
    
    config = get_config()
    augmenter = create_augmenter(
        stopwords_path=config['data']['stopwords_path'],
        config=config['augment']
    )
    
    sample_text = "中国经济快速发展，科技创新成果显著"
    
    print(f"\n原始文本: {sample_text}")
    print("\n增强结果:")
    
    augmented = augmenter.augment(sample_text, methods=['synonym', 'delete', 'insert'])
    for i, aug_text in enumerate(augmented[:5], 1):
        print(f"  {i}. {aug_text}")


def demo_data_cleaning():
    """演示数据清洗功能"""
    print("\n" + "=" * 60)
    print("数据清洗功能演示")
    print("=" * 60)
    
    cleaner = DataCleaner()
    
    dirty_text = "<p>这是一条测试新闻！@#$% http://example.com 联系方式：13800138000</p>"
    
    clean_text = cleaner.clean_text(dirty_text)
    
    print(f"\n原始文本: {dirty_text}")
    print(f"清洗后: {clean_text}")


def demo_data_quality_check():
    """演示数据质量检测"""
    print("\n" + "=" * 60)
    print("数据质量检测演示")
    print("=" * 60)
    
    checker = DataQualityChecker()
    
    texts = [
        "这是一条正常的新闻文本，内容丰富且有意义",
        "短文本",
        "",
        "这是一条重复重复重复重复的文本",
        "normal english text without chinese"
    ]
    labels = ['科技', '体育', '财经', '娱乐', '政治']
    
    results = checker.check_dataset(texts, labels)
    report = checker.generate_quality_report(results)
    print(report)


def demo_multi_format_loading():
    """演示多格式数据加载"""
    print("\n" + "=" * 60)
    print("多格式数据加载演示")
    print("=" * 60)
    
    loader = MultiFormatDataLoader()
    
    print("\n支持的格式:", loader.supported_formats)
    
    print("\n使用示例:")
    print("  texts, labels = loader.load('data.csv')")
    print("  texts, labels = loader.load('data.json')")
    print("  texts, labels = loader.load('data.xlsx')")


def demo_attention_model():
    """演示注意力模型"""
    print("\n" + "=" * 60)
    print("注意力模型演示")
    print("=" * 60)
    
    vocab_size = 5000
    model = create_attention_textcnn(
        vocab_size=vocab_size,
        embedding_dim=128,
        num_classes=10,
        attention_type='multi_head',
        num_heads=8
    )
    
    print(f"\n模型类型: {type(model).__name__}")
    print(f"注意力类型: multi_head")
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")


def demo_multilabel_model():
    """演示多标签模型"""
    print("\n" + "=" * 60)
    print("多标签模型演示")
    print("=" * 60)
    
    vocab_size = 5000
    model = create_multilabel_textcnn(
        vocab_size=vocab_size,
        num_classes=10,
        threshold=0.5
    )
    
    print(f"\n模型类型: {type(model).__name__}")
    print(f"分类阈值: {model.threshold}")
    
    print("\n多标签分类示例:")
    print("  一条新闻可以同时属于: 科技 + 财经")


def demo_advanced_training():
    """演示高级训练功能"""
    print("\n" + "=" * 60)
    print("高级训练功能演示")
    print("=" * 60)
    
    print("\n支持的功能:")
    print("  1. 早停策略 (Early Stopping)")
    print("  2. 学习率调度:")
    print("     - Cosine Annealing")
    print("     - One Cycle Policy")
    print("     - Warmup + Cosine")
    print("     - Reduce on Plateau")
    print("  3. 断点续训")
    print("  4. TensorBoard可视化")
    print("  5. 梯度裁剪")
    print("  6. 梯度累积")


def demo_model_interpretability():
    """演示模型可解释性"""
    print("\n" + "=" * 60)
    print("模型可解释性演示")
    print("=" * 60)
    
    print("\n支持的功能:")
    print("  1. 置信度校准 (Temperature Scaling)")
    print("  2. 特征重要性分析:")
    print("     - 梯度重要性")
    print("     - 遮挡法重要性")
    print("  3. 错误分析报告")
    print("  4. 模型性能对比")
    print("  5. A/B测试框架")


def demo_incremental_training():
    """演示增量训练"""
    print("\n" + "=" * 60)
    print("增量训练演示")
    print("=" * 60)
    
    print("\n功能说明:")
    print("  1. 检测新标签并自动扩展模型")
    print("  2. 更新词表支持新词汇")
    print("  3. 保存/加载训练状态")
    print("  4. 知识蒸馏压缩模型")
    print("  5. 模型集成投票")


def demo_error_analysis():
    """演示错误分析"""
    print("\n" + "=" * 60)
    print("错误分析演示")
    print("=" * 60)
    
    label_names = ['政治', '科技', '体育', '娱乐', '财经', '房产', '教育', '健康', '汽车', '军事']
    
    analyzer = ErrorAnalyzer(label_names=label_names)
    
    texts = [
        "科技公司发布新产品",
        "股市今日大涨",
        "足球比赛精彩纷呈"
    ]
    y_true = [1, 4, 2]
    y_pred = [1, 1, 2]
    
    analysis = analyzer.analyze_errors(texts, y_true, y_pred)
    
    print(f"\n错误数: {analysis['total_errors']}")
    print(f"错误率: {analysis['error_rate']:.2%}")


def demo_model_comparison():
    """演示模型对比"""
    print("\n" + "=" * 60)
    print("模型性能对比演示")
    print("=" * 60)
    
    comparator = ModelComparator()
    
    comparator.add_model_result('TextCNN', {
        'accuracy': 0.85,
        'f1_macro': 0.83,
        'precision_macro': 0.84,
        'recall_macro': 0.82
    })
    
    comparator.add_model_result('TextCNN+Attention', {
        'accuracy': 0.88,
        'f1_macro': 0.86,
        'precision_macro': 0.87,
        'recall_macro': 0.85
    })
    
    comparator.add_model_result('BERT', {
        'accuracy': 0.92,
        'f1_macro': 0.90,
        'precision_macro': 0.91,
        'recall_macro': 0.89
    })
    
    print("\n模型对比表格:")
    print(comparator.generate_comparison_table())


def main():
    """主函数"""
    print("=" * 60)
    print("中文新闻文本分类系统 - 新功能演示")
    print("=" * 60)
    
    demo_data_augmentation()
    demo_data_cleaning()
    demo_data_quality_check()
    demo_multi_format_loading()
    demo_attention_model()
    demo_multilabel_model()
    demo_advanced_training()
    demo_model_interpretability()
    demo_incremental_training()
    demo_error_analysis()
    demo_model_comparison()
    
    print("\n" + "=" * 60)
    print("演示完成！")
    print("=" * 60)
    
    print("\n使用说明:")
    print("1. 数据增强: from utils import DataAugmenter")
    print("2. 数据清洗: from utils import DataCleaner")
    print("3. 注意力模型: from models import create_attention_textcnn")
    print("4. 多标签模型: from models import create_multilabel_textcnn")
    print("5. 高级训练: from utils import AdvancedTrainer")
    print("6. 错误分析: from utils import ErrorAnalyzer")
    print("7. 模型对比: from utils import ModelComparator")


if __name__ == '__main__':
    main()
