# -*- coding: utf-8 -*-
"""
项目配置文件 - 增强版
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==================== 数据配置 ====================
DATA_CONFIG = {
    'data_path': os.path.join(BASE_DIR, 'data', 'news_data.csv'),
    'stopwords_path': os.path.join(BASE_DIR, 'stopwords', 'stopwords.txt'),
    'vocab_path': os.path.join(BASE_DIR, 'models', 'vocab.pkl'),
    'samples_per_category': 200,
    'data_formats': ['csv', 'json', 'xlsx'],
    'augmentation': {
        'synonym_replacement': True,
        'random_deletion': True,
        'random_insertion': True,
        'augmentation_ratio': 0.2,
    },
    'cleaning': {
        'remove_duplicates': True,
        'remove_empty': True,
        'min_length': 10,
        'max_length': 500,
    },
    'incremental': {
        'enabled': True,
        'history_data_path': os.path.join(BASE_DIR, 'data', 'history_data'),
    }
}

# ==================== 模型配置 ====================
MODEL_CONFIG = {
    'type': 'textcnn',
    'textcnn': {
        'embedding_dim': 128,
        'num_filters': 100,
        'filter_sizes': [3, 4, 5],
        'dropout': 0.5,
        'max_vocab_size': 50000,
        'max_seq_length': 128,
        'use_attention': True,
    },
    'bert': {
        'pretrained_model': 'bert-base-chinese',
        'max_seq_length': 128,
        'dropout': 0.3,
        'hidden_size': 768,
        'freeze_bert': False,
        'freeze_layers': 6,
    },
    'ernie': {
        'pretrained_model': 'nghuyong/ernie-3.0-base-zh',
        'max_seq_length': 128,
        'dropout': 0.3,
        'hidden_size': 768,
    },
    'ensemble': {
        'use_voting': True,
        'weights': [0.3, 0.7],
    },
    'multilabel': {
        'enabled': False,
        'threshold': 0.5,
    },
    'distillation': {
        'enabled': False,
        'temperature': 4.0,
        'alpha': 0.7,
    }
}

# ==================== 训练配置 ====================
TRAIN_CONFIG = {
    'batch_size': 16,
    'num_epochs': 30,
    'learning_rate': 2e-5,
    'weight_decay': 1e-5,
    'train_ratio': 0.7,
    'val_ratio': 0.15,
    'test_ratio': 0.15,
    'random_seed': 42,
    'checkpoint_dir': os.path.join(BASE_DIR, 'models', 'checkpoints'),
    'best_model_path': os.path.join(BASE_DIR, 'models', 'best_model.pth'),
    'tensorboard_dir': os.path.join(BASE_DIR, 'runs'),
    'early_stopping': {
        'enabled': True,
        'patience': 5,
        'min_delta': 1e-4,
        'monitor': 'val_acc',
    },
    'scheduler': {
        'type': 'linear',
        'warmup_ratio': 0.1,
        'factor': 0.5,
        'patience': 2,
    },
    'resume': {
        'enabled': False,
        'checkpoint_path': None,
    },
    'distributed': {
        'enabled': False,
        'local_rank': -1,
    },
    'automl': {
        'enabled': False,
        'n_trials': 50,
        'timeout': 3600,
    }
}

# ==================== 评估配置 ====================
EVAL_CONFIG = {
    'plot_confusion_matrix': True,
    'save_confusion_matrix': os.path.join(BASE_DIR, 'results', 'confusion_matrix.png'),
    'calibration': {
        'enabled': True,
        'method': 'platt',
    },
    'interpretability': {
        'enabled': True,
        'method': 'gradcam',
        'num_samples': 10,
    },
    'error_analysis': {
        'enabled': True,
        'save_report': os.path.join(BASE_DIR, 'results', 'error_analysis.md'),
        'top_errors': 20,
    },
    'ab_test': {
        'enabled': False,
        'model_a_path': None,
        'model_b_path': None,
    },
    'dashboard': {
        'enabled': True,
        'save_path': os.path.join(BASE_DIR, 'results', 'dashboard.html'),
    }
}

# ==================== 类别配置 ====================
CATEGORIES = [
    '政治', '科技', '体育', '娱乐', '财经',
    '房产', '教育', '健康', '汽车', '军事',
    '旅游', '时尚', '游戏', '美食', '文化'
]

# ==================== 设备配置 ====================
DEVICE_CONFIG = {
    'use_cuda': True,
    'device_ids': [0],
}


def get_config():
    """获取完整配置"""
    config = {
        'data': DATA_CONFIG,
        'model': MODEL_CONFIG,
        'train': TRAIN_CONFIG,
        'eval': EVAL_CONFIG,
        'categories': CATEGORIES,
        'device': DEVICE_CONFIG,
    }
    return config
