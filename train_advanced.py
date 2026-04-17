# -*- coding: utf-8 -*-
"""
高级训练脚本
整合所有新功能的完整训练流程
"""

import os
import sys
import torch
import pickle
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from models.textcnn import TextCNN
from models.advanced_models import (
    TextCNNWithAttention, MultiLabelTextCNN, LightweightTextCNN,
    KnowledgeDistillation, create_model_with_attention, create_lightweight_model
)
from utils.data_processor import TextProcessor, load_data, split_data, create_data_loaders
from utils.data_enhancement import DataAugmenter, EXTENDED_CATEGORIES
from utils.advanced_trainer import AdvancedTrainer, DistributedTrainer, get_default_config
from utils.model_interpretation import (
    ConfidenceCalibrator, FeatureImportanceAnalyzer, GradCAMVisualizer,
    ErrorAnalyzer, ABTestFramework, PerformanceDashboard
)


def setup_directories(config):
    """创建必要的目录"""
    dirs = [
        os.path.dirname(config['data']['data_path']),
        os.path.dirname(config['data']['vocab_path']),
        config['train']['checkpoint_dir'],
        os.path.dirname(config['eval']['save_confusion_matrix']),
        'results/advanced',
        'runs',  # TensorBoard日志
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)


def plot_training_history(history, save_path=None):
    """绘制训练历史曲线"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 损失曲线
    axes[0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # 准确率曲线
    axes[1].plot(history['train_acc'], label='Train Acc', marker='o')
    axes[1].plot(history['val_acc'], label='Val Acc', marker='s')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    # 学习率曲线
    if 'learning_rates' in history:
        axes[2].plot(history['learning_rates'], label='Learning Rate', marker='o', color='green')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Learning Rate')
        axes[2].set_title('Learning Rate Schedule')
        axes[2].legend()
        axes[2].grid(True)
        axes[2].set_yscale('log')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练历史图已保存至: {save_path}")
    
    plt.close()


def main():
    """主函数"""
    print("=" * 80)
    print("中文文本分类 - 高级功能训练")
    print("=" * 80)
    
    # 加载配置
    config = get_config()
    setup_directories(config)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() and config['device']['use_cuda'] else 'cpu')
    print(f"\n使用设备: {device}")
    
    # 步骤1: 数据加载和增强
    print("\n" + "-" * 80)
    print("步骤1: 数据加载和增强")
    print("-" * 80)
    
    # 加载数据
    texts, labels = load_data(config['data']['data_path'])
    print(f"原始数据量: {len(texts)} 条")
    
    # 数据清洗和增强
    augmenter = DataAugmenter()
    
    # 清洗数据
    print("\n清洗数据...")
    texts, labels = augmenter.clean_dataset(texts, labels)
    print(f"清洗后数据量: {len(texts)} 条")
    
    # 数据增强（可选）
    use_augmentation = input("\n是否进行数据增强? (y/n): ").lower() == 'y'
    if use_augmentation:
        print("\n进行数据增强...")
        texts, labels = augmenter.augment_dataset(
            texts, labels, 
            augment_factor=2,
            synonym_replace=True,
            random_swap=True
        )
        print(f"增强后数据量: {len(texts)} 条")
    
    # 步骤2: 数据划分
    print("\n" + "-" * 80)
    print("步骤2: 划分数据集")
    print("-" * 80)
    
    train_data, val_data, test_data = split_data(
        texts, labels,
        train_ratio=config['train']['train_ratio'],
        val_ratio=config['train']['val_ratio'],
        test_ratio=config['train']['test_ratio'],
        random_seed=config['train']['random_seed']
    )
    
    train_texts, train_labels = train_data
    val_texts, val_labels = val_data
    test_texts, test_labels = test_data
    
    print(f"训练集: {len(train_texts)} 条")
    print(f"验证集: {len(val_texts)} 条")
    print(f"测试集: {len(test_texts)} 条")
    
    # 步骤3: 构建词表
    print("\n" + "-" * 80)
    print("步骤3: 构建词表")
    print("-" * 80)
    
    text_processor = TextProcessor(
        stopwords_path=config['data']['stopwords_path'],
        max_vocab_size=config['model']['max_vocab_size'],
        max_seq_length=config['model']['max_seq_length']
    )
    
    if os.path.exists(config['data']['vocab_path']):
        print("加载已有词表...")
        text_processor.load_vocab(config['data']['vocab_path'])
    else:
        print("构建新词表...")
        text_processor.build_vocab(train_texts)
        text_processor.save_vocab(config['data']['vocab_path'])
    
    # 步骤4: 创建数据加载器
    print("\n" + "-" * 80)
    print("步骤4: 创建数据加载器")
    print("-" * 80)
    
    train_loader, val_loader, test_loader = create_data_loaders(
        train_data, val_data, test_data,
        text_processor,
        batch_size=config['train']['batch_size']
    )
    
    # 步骤5: 选择模型类型
    print("\n" + "-" * 80)
    print("步骤5: 选择模型")
    print("-" * 80)
    
    print("\n可用模型:")
    print("1. TextCNN (基础模型)")
    print("2. TextCNN + Attention (带注意力机制)")
    print("3. Lightweight TextCNN (轻量级模型，用于蒸馏)")
    
    model_choice = input("\n选择模型 (1/2/3): ").strip() or "2"
    
    vocab_size = len(text_processor.word2idx)
    num_classes = len(config['categories'])
    
    if model_choice == "2":
        print("\n使用 TextCNN + Attention 模型")
        model = create_model_with_attention(
            vocab_size=vocab_size,
            embedding_dim=config['model']['embedding_dim'],
            num_classes=num_classes,
            num_filters=config['model']['num_filters'],
            filter_sizes=config['model']['filter_sizes'],
            dropout=config['model']['dropout']
        )
    elif model_choice == "3":
        print("\n使用 Lightweight TextCNN 模型")
        model = create_lightweight_model(
            vocab_size=vocab_size,
            num_classes=num_classes
        )
    else:
        print("\n使用基础 TextCNN 模型")
        model = TextCNN(
            vocab_size=vocab_size,
            embedding_dim=config['model']['embedding_dim'],
            num_classes=num_classes,
            num_filters=config['model']['num_filters'],
            filter_sizes=config['model']['filter_sizes'],
            dropout=config['model']['dropout']
        )
    
    # 步骤6: 配置高级训练参数
    print("\n" + "-" * 80)
    print("步骤6: 配置训练参数")
    print("-" * 80)
    
    train_config = get_default_config()
    train_config.update({
        'learning_rate': config['train']['learning_rate'],
        'weight_decay': config['train']['weight_decay'],
        'checkpoint_dir': config['train']['checkpoint_dir'],
        'lr_scheduler': 'plateau',
        'lr_patience': 3,
        'lr_factor': 0.5,
        'early_stopping_patience': 5,
        'warmup_epochs': 2,
    })
    
    # 步骤7: 训练模型
    print("\n" + "-" * 80)
    print("步骤7: 开始训练")
    print("-" * 80)
    
    trainer = AdvancedTrainer(
        model=model,
        device=device,
        config=train_config,
        use_tensorboard=True,
        tensorboard_dir='runs/textcnn_advanced'
    )
    
    # 检查是否从检查点恢复
    resume = input("\n是否从检查点恢复训练? (y/n): ").lower() == 'y'
    resume_path = None
    if resume:
        resume_path = input("检查点路径 (直接回车使用最新): ").strip() or None
    
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config['train']['num_epochs'],
        resume_from=resume_path
    )
    
    # 保存训练历史
    plot_training_history(history, save_path='results/advanced/training_history.png')
    
    # 步骤8: 模型评估
    print("\n" + "-" * 80)
    print("步骤8: 模型评估")
    print("-" * 80)
    
    # 加载最佳模型
    best_model_path = os.path.join(config['train']['checkpoint_dir'], 'best_model.pth')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"已加载最佳模型")
    
    model.eval()
    
    # 收集预测结果
    all_preds = []
    all_labels = []
    all_logits = []
    all_texts = []
    
    with torch.no_grad():
        for batch in test_loader:
            texts = batch['text'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(texts)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_logits.append(outputs.cpu())
    
    all_logits = torch.cat(all_logits, dim=0)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 计算指标
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    
    print(f"\n测试结果:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    # 步骤9: 置信度校准
    print("\n" + "-" * 80)
    print("步骤9: 置信度校准")
    print("-" * 80)
    
    calibrator = ConfidenceCalibrator(method='temperature')
    calibrator.fit(all_logits, torch.tensor(all_labels))
    print(f"最优温度参数: {calibrator.temperature:.4f}")
    
    calibrator.plot_calibration_curve(
        all_logits, 
        torch.tensor(all_labels),
        save_path='results/advanced/calibration_curve.png'
    )
    
    # 步骤10: 特征重要性分析
    print("\n" + "-" * 80)
    print("步骤10: 特征重要性分析")
    print("-" * 80)
    
    analyzer = FeatureImportanceAnalyzer(
        text_processor.word2idx,
        text_processor.idx2word
    )
    
    top_words = analyzer.get_top_words_per_class(
        model, config['categories'], top_k=10
    )
    
    print("\n各类别Top关键词:")
    for class_name, words in top_words.items():
        print(f"\n{class_name}:")
        for word, score in words[:5]:
            print(f"  {word}: {score:.4f}")
    
    # 绘制第一个类别的词重要性
    analyzer.plot_word_importance(
        model, config['categories'][0], 0, top_k=20,
        save_path='results/advanced/word_importance.png'
    )
    
    # 步骤11: 错误分析
    print("\n" + "-" * 80)
    print("步骤11: 错误分析")
    print("-" * 80)
    
    error_analyzer = ErrorAnalyzer(config['categories'])
    
    # 收集错误样本
    for i, (pred, label) in enumerate(zip(all_preds, all_labels)):
        if pred != label:
            text = test_texts[i] if i < len(test_texts) else ""
            probs = torch.softmax(all_logits[i], dim=0)
            confidence = probs[pred].item()
            error_analyzer.add_error(text, label, pred, confidence)
    
    # 生成错误分析报告
    report = error_analyzer.generate_report(
        save_path='results/advanced/error_report.txt'
    )
    print(report)
    
    error_analyzer.plot_error_distribution(
        save_path='results/advanced/error_distribution.png'
    )
    
    # 步骤12: 保存最终模型
    print("\n" + "-" * 80)
    print("步骤12: 保存模型")
    print("-" * 80)
    
    final_model_path = 'models/advanced_model.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'vocab_size': vocab_size,
        'num_classes': num_classes,
        'categories': config['categories'],
    }, final_model_path)
    print(f"模型已保存到: {final_model_path}")
    
    print("\n" + "=" * 80)
    print("训练完成！")
    print("=" * 80)
    print("\n生成的文件:")
    print("  - results/advanced/training_history.png (训练历史)")
    print("  - results/advanced/calibration_curve.png (校准曲线)")
    print("  - results/advanced/word_importance.png (词重要性)")
    print("  - results/advanced/error_report.txt (错误分析报告)")
    print("  - results/advanced/error_distribution.png (错误分布)")
    print("  - models/advanced_model.pth (最终模型)")
    print("\n查看TensorBoard:")
    print("  tensorboard --logdir=runs")


if __name__ == '__main__':
    main()
