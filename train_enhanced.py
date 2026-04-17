# -*- coding: utf-8 -*-
"""
增强版训练脚本
集成所有需求迭代功能
"""

import os
import sys
import torch
import pickle
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from models.models_enhanced import create_model
from utils.data_processor_enhanced import (
    TextProcessor,
    MultiFormatDataLoader,
    DataCleaner,
    DataAugmentor,
    IncrementalDataManager,
    split_data,
    create_data_loaders
)
from utils.trainer_enhanced import EnhancedTrainer
from utils.evaluator_enhanced import EnhancedEvaluator, PerformanceDashboard
from utils.generate_data import generate_dataset
from transformers import BertTokenizer


def setup_directories(config):
    os.makedirs(os.path.dirname(config['data']['data_path']), exist_ok=True)
    os.makedirs(os.path.dirname(config['data']['vocab_path']), exist_ok=True)
    os.makedirs(config['train']['checkpoint_dir'], exist_ok=True)
    os.makedirs(os.path.dirname(config['eval']['save_confusion_matrix']), exist_ok=True)
    os.makedirs(config['train']['tensorboard_dir'], exist_ok=True)
    os.makedirs(config['data']['incremental']['history_data_path'], exist_ok=True)


def plot_training_history(history, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    axes[0, 0].plot(history['train_loss'], label='Train Loss', marker='o')
    axes[0, 0].plot(history['val_loss'], label='Val Loss', marker='s')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(history['train_acc'], label='Train Acc', marker='o')
    axes[0, 1].plot(history['val_acc'], label='Val Acc', marker='s')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(history['learning_rate'], label='Learning Rate', color='red', marker='o')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"训练历史图已保存至: {save_path}")
    
    plt.show()


def main():
    print("=" * 70)
    print("中文新闻文本分类系统 - 增强版")
    print("集成: 多格式数据 | BERT/ERNIE | 注意力机制 | 数据增强 | 早停 | 可解释性")
    print("=" * 70)
    
    config = get_config()
    setup_directories(config)
    
    device = torch.device('cuda' if torch.cuda.is_available() and config['device']['use_cuda'] else 'cpu')
    print(f"\n使用设备: {device}")
    
    model_type = config['model']['type']
    is_bert = model_type in ['bert', 'ernie', 'ensemble']
    is_multilabel = config['model']['multilabel']['enabled']
    print(f"模型类型: {model_type}")
    print(f"是否多标签: {is_multilabel}")
    
    print("\n" + "-" * 70)
    print("步骤1: 加载/生成数据集")
    print("-" * 70)
    data_path = config['data']['data_path']
    if not os.path.exists(data_path):
        print("生成数据集...")
        generate_dataset(
            data_path,
            samples_per_category=config['data']['samples_per_category'],
            categories=config['categories']
        )
    else:
        print(f"数据集已存在: {data_path}")
    
    print("\n" + "-" * 70)
    print("步骤2: 多格式数据加载 & 数据清洗")
    print("-" * 70)
    texts, labels = MultiFormatDataLoader.load_data(data_path)
    print(f"原始数据: {len(texts)}条")
    
    cleaner = DataCleaner(config['data']['cleaning'])
    texts, labels = cleaner.clean(texts, labels)
    cleaner.quality_report(texts, labels)
    
    if config['data']['incremental']['enabled']:
        print("\n增量数据模式已启用，合并历史数据...")
        incremental_manager = IncrementalDataManager(
            config['data']['incremental']['history_data_path']
        )
        texts, labels = incremental_manager.add_new_data(texts, labels)
        print(f"合并后总数据: {len(texts)}条")
    
    print("\n" + "-" * 70)
    print("步骤3: 数据增强")
    print("-" * 70)
    if config['data']['augmentation']['augmentation_ratio'] > 0:
        augmentor = DataAugmentor(config=config['data']['augmentation'])
        texts, labels = augmentor.augment_dataset(
            texts, labels, 
            ratio=config['data']['augmentation']['augmentation_ratio']
        )
        print(f"增强后数据: {len(texts)}条")
    
    print("\n" + "-" * 70)
    print("步骤4: 划分数据集")
    print("-" * 70)
    train_data, val_data, test_data = split_data(
        texts, labels,
        train_ratio=config['train']['train_ratio'],
        val_ratio=config['train']['val_ratio'],
        test_ratio=config['train']['test_ratio'],
        random_seed=config['train']['random_seed']
    )
    print(f"训练集: {len(train_data[0])}条")
    print(f"验证集: {len(val_data[0])}条")
    print(f"测试集: {len(test_data[0])}条")
    
    print("\n" + "-" * 70)
    print("步骤5: 创建数据加载器")
    print("-" * 70)
    
    tokenizer = None
    text_processor = None
    
    if is_bert:
        pretrained_model = config['model'][model_type if model_type != 'ensemble' else 'bert']['pretrained_model']
        tokenizer = BertTokenizer.from_pretrained(pretrained_model)
        print(f"BERT分词器已加载: {pretrained_model}")
    else:
        text_processor = TextProcessor(
            stopwords_path=config['data']['stopwords_path'],
            max_vocab_size=config['model']['textcnn']['max_vocab_size'],
            max_seq_length=config['model']['textcnn']['max_seq_length']
        )
        text_processor.build_vocab(train_data[0])
        text_processor.save_vocab(config['data']['vocab_path'])
        print(f"词表已保存至: {config['data']['vocab_path']}")
    
    train_loader, val_loader, test_loader, label2idx = create_data_loaders(
        train_data, val_data, test_data,
        processor=text_processor,
        batch_size=config['train']['batch_size'],
        use_bert=is_bert,
        tokenizer=tokenizer,
        max_seq_length=config['model'][model_type if model_type != 'ensemble' else 'bert']['max_seq_length'],
        is_multilabel=is_multilabel
    )
    print(f"类别数量: {len(label2idx)}")
    print(f"类别映射: {label2idx}")
    
    print("\n" + "-" * 70)
    print("步骤6: 创建模型")
    print("-" * 70)
    
    vocab_size = len(text_processor.word2idx) if text_processor else None
    model = create_model(
        model_type=model_type,
        num_classes=len(label2idx),
        config=config['model'],
        vocab_size=vocab_size,
        is_multilabel=is_multilabel
    )
    print(f"模型结构:\n{model}")
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    print("\n" + "-" * 70)
    print("步骤7: 训练模型 (早停 + TensorBoard)")
    print("-" * 70)
    
    trainer = EnhancedTrainer(
        model, device, config['train'],
        is_bert=is_bert,
        is_multilabel=is_multilabel
    )
    
    if config['train']['resume']['enabled'] and config['train']['resume']['checkpoint_path']:
        if os.path.exists(config['train']['resume']['checkpoint_path']):
            print(f"加载检查点，断点续训...")
            trainer.load_checkpoint(config['train']['resume']['checkpoint_path'])
    
    history = trainer.train(
        train_loader, val_loader,
        num_epochs=config['train']['num_epochs']
    )
    
    final_model_path = config['train']['best_model_path']
    torch.save({
        'model_state_dict': model.state_dict(),
        'label2idx': label2idx,
        'config': config,
        'is_bert': is_bert,
        'model_type': model_type
    }, final_model_path)
    print(f"\n最终模型已保存至: {final_model_path}")
    
    history_path = os.path.join(os.path.dirname(config['eval']['save_confusion_matrix']), 'training_history.png')
    plot_training_history(history, save_path=history_path)
    
    print("\n" + "-" * 70)
    print("步骤8: 模型评估 (错误分析 + 性能仪表盘)")
    print("-" * 70)
    
    label_names = [label for label, _ in sorted(label2idx.items(), key=lambda x: x[1])]
    evaluator = EnhancedEvaluator(label_names)
    metrics, _, _, _ = evaluator.full_evaluation(
        model, test_loader, device,
        texts=test_data[0],
        is_bert=is_bert,
        config=config['eval']
    )
    
    if config['eval']['dashboard']['enabled']:
        dashboard = PerformanceDashboard({
            model_type.upper(): metrics
        })
        dashboard.generate_html(config['eval']['dashboard']['save_path'])
    
    print("\n" + "=" * 70)
    print("训练完成!")
    print("=" * 70)
    print(f"最佳验证准确率: {trainer.best_val_acc:.2f}%")
    print(f"测试集准确率: {metrics['accuracy']*100:.2f}%")
    print(f"测试集F1值: {metrics['f1_macro']*100:.2f}%")
    print(f"模型保存路径: {final_model_path}")
    print("\n已启用功能:")
    print("  ✓ 15个新闻类别扩展")
    print("  ✓ CSV/JSON/Excel多格式数据支持")
    print("  ✓ 数据增强(同义词/随机删除/插入)")
    print("  ✓ 脏数据清洗与质量检测")
    print("  ✓ 增量数据训练")
    print("  ✓ BERT/ERNIE预训练模型")
    print("  ✓ 注意力机制增强特征提取")
    print("  ✓ 早停策略")
    print("  ✓ 多种学习率调度")
    print("  ✓ 断点续训")
    print("  ✓ TensorBoard可视化")
    print("  ✓ 错误分析报告")
    print("  ✓ 性能对比仪表盘")
    print("=" * 70)


if __name__ == "__main__":
    main()
