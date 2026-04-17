# -*- coding: utf-8 -*-
"""
多标签分类模块
支持一条新闻属于多个类别
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


class MultiLabelTextCNN(nn.Module):
    """多标签TextCNN模型"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 num_classes: int = 5, num_filters: int = 100,
                 filter_sizes: List[int] = [3, 4, 5], dropout: float = 0.5,
                 threshold: float = 0.5, pretrained_embedding=None):
        super(MultiLabelTextCNN, self).__init__()
        
        self.threshold = threshold
        self.num_classes = num_classes
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))
            self.embedding.weight.requires_grad = True
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim)) 
            for k in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
    
    def forward(self, x):
        """前向传播"""
        x = self.embedding(x)
        x = x.unsqueeze(1)
        
        x = [F.relu(conv(x)).squeeze(3) for conv in self.convs]
        x = [F.max_pool1d(i, i.size(2)).squeeze(2) for i in x]
        
        x = torch.cat(x, dim=1)
        x = self.dropout(x)
        
        logits = self.fc(x)
        
        return logits
    
    def predict(self, x, threshold: float = None):
        """预测多标签"""
        if threshold is None:
            threshold = self.threshold
        
        logits = self.forward(x)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).float()
        
        return predictions, probabilities
    
    def predict_topk(self, x, k: int = 3):
        """预测Top-K标签"""
        logits = self.forward(x)
        probabilities = torch.sigmoid(logits)
        
        topk_probs, topk_indices = torch.topk(probabilities, k, dim=1)
        
        return topk_indices, topk_probs


class MultiLabelBert(nn.Module):
    """多标签BERT模型"""
    
    def __init__(self, model_name: str = 'bert-base-chinese',
                 num_classes: int = 5, dropout: float = 0.1,
                 threshold: float = 0.5):
        super(MultiLabelBert, self).__init__()
        
        try:
            from transformers import BertModel
            self.bert = BertModel.from_pretrained(model_name)
        except ImportError:
            raise ImportError("transformers库未安装")
        
        self.threshold = threshold
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        """前向传播"""
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits
    
    def predict(self, input_ids, attention_mask=None, token_type_ids=None, 
                threshold: float = None):
        """预测多标签"""
        if threshold is None:
            threshold = self.threshold
        
        logits = self.forward(input_ids, attention_mask, token_type_ids)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).float()
        
        return predictions, probabilities


class MultiLabelLoss(nn.Module):
    """多标签损失函数"""
    
    def __init__(self, loss_type: str = 'bce', pos_weight: torch.Tensor = None):
        super(MultiLabelLoss, self).__init__()
        self.loss_type = loss_type
        self.pos_weight = pos_weight
        
        if loss_type == 'bce':
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        elif loss_type == 'focal':
            self.criterion = FocalLoss()
        elif loss_type == 'asl':
            self.criterion = AsymmetricLoss()
    
    def forward(self, logits, targets):
        """计算损失"""
        return self.criterion(logits, targets)


class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, logits, targets):
        """计算Focal Loss"""
        probs = torch.sigmoid(logits)
        
        pt = torch.where(targets == 1, probs, 1 - probs)
        focal_weight = (1 - pt) ** self.gamma
        
        bce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        focal_loss = self.alpha * focal_weight * bce_loss
        
        return focal_loss.mean()


class AsymmetricLoss(nn.Module):
    """非对称损失函数"""
    
    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 1.0,
                 clip: float = 0.05, eps: float = 1e-8):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
    
    def forward(self, logits, targets):
        """计算非对称损失"""
        probs = torch.sigmoid(logits)
        
        probs_pos = probs
        probs_neg = 1 - probs
        
        probs_neg = torch.clamp(probs_neg, self.eps, 1.0 - self.eps)
        probs_neg = torch.clamp(probs_neg, max=1 - self.clip)
        
        loss_pos = targets * torch.log(probs_pos) * (1 - probs_pos) ** self.gamma_pos
        loss_neg = (1 - targets) * torch.log(probs_neg) * probs_neg ** self.gamma_neg
        
        loss = -loss_pos - loss_neg
        
        return loss.mean()


class MultiLabelEvaluator:
    """多标签评估器"""
    
    def __init__(self, label_names: List[str] = None, threshold: float = 0.5):
        self.label_names = label_names or []
        self.threshold = threshold
    
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                         y_prob: np.ndarray = None) -> Dict:
        """计算多标签评估指标"""
        metrics = {}
        
        metrics['micro_f1'] = f1_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['macro_f1'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['weighted_f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        metrics['micro_precision'] = precision_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['macro_precision'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        
        metrics['micro_recall'] = recall_score(y_true, y_pred, average='micro', zero_division=0)
        metrics['macro_recall'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        
        metrics['per_class_f1'] = f1_score(y_true, y_pred, average=None, zero_division=0)
        metrics['per_class_precision'] = precision_score(y_true, y_pred, average=None, zero_division=0)
        metrics['per_class_recall'] = recall_score(y_true, y_pred, average=None, zero_division=0)
        
        if y_prob is not None:
            metrics['hamming_loss'] = self._hamming_loss(y_true, y_pred)
        
        return metrics
    
    def _hamming_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算汉明损失"""
        return np.mean(y_true != y_pred)
    
    def print_metrics(self, metrics: Dict):
        """打印评估指标"""
        print("\n" + "=" * 60)
        print("多标签分类评估结果")
        print("=" * 60)
        
        print(f"\n【整体指标】")
        print(f"  Micro F1:    {metrics['micro_f1']:.4f}")
        print(f"  Macro F1:    {metrics['macro_f1']:.4f}")
        print(f"  Weighted F1: {metrics['weighted_f1']:.4f}")
        
        print(f"\n【精确率】")
        print(f"  Micro Precision:    {metrics['micro_precision']:.4f}")
        print(f"  Macro Precision:    {metrics['macro_precision']:.4f}")
        
        print(f"\n【召回率】")
        print(f"  Micro Recall:    {metrics['micro_recall']:.4f}")
        print(f"  Macro Recall:    {metrics['macro_recall']:.4f}")
        
        if 'hamming_loss' in metrics:
            print(f"\n【汉明损失】: {metrics['hamming_loss']:.4f}")
        
        if self.label_names and 'per_class_f1' in metrics:
            print(f"\n【各类别详细指标】")
            print("-" * 60)
            print(f"{'类别':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
            print("-" * 60)
            
            for i, label in enumerate(self.label_names):
                if i < len(metrics['per_class_f1']):
                    precision = metrics['per_class_precision'][i]
                    recall = metrics['per_class_recall'][i]
                    f1 = metrics['per_class_f1'][i]
                    print(f"{label:<12} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f}")
        
        print("=" * 60)
    
    def find_optimal_threshold(self, y_true: np.ndarray, y_prob: np.ndarray,
                               metric: str = 'f1') -> Tuple[float, float]:
        """寻找最优阈值"""
        best_threshold = 0.5
        best_score = 0.0
        
        for threshold in np.arange(0.1, 0.9, 0.05):
            y_pred = (y_prob > threshold).astype(int)
            metrics = self.calculate_metrics(y_true, y_pred)
            
            if metric == 'f1':
                score = metrics['micro_f1']
            elif metric == 'precision':
                score = metrics['micro_precision']
            elif metric == 'recall':
                score = metrics['micro_recall']
            else:
                score = metrics['micro_f1']
            
            if score > best_score:
                best_score = score
                best_threshold = threshold
        
        return best_threshold, best_score


class LabelCorrelationAnalyzer:
    """标签相关性分析器"""
    
    def __init__(self, label_names: List[str] = None):
        self.label_names = label_names or []
    
    def analyze_correlation(self, y: np.ndarray) -> np.ndarray:
        """分析标签相关性"""
        correlation_matrix = np.corrcoef(y.T)
        return correlation_matrix
    
    def find_frequent_patterns(self, y: np.ndarray, 
                               min_support: float = 0.1) -> List[Tuple]:
        """发现频繁标签组合"""
        from itertools import combinations
        
        n_samples = y.shape[0]
        n_labels = y.shape[1]
        frequent_patterns = []
        
        for r in range(2, n_labels + 1):
            for combo in combinations(range(n_labels), r):
                support = np.mean(np.all(y[:, list(combo)] == 1, axis=1))
                if support >= min_support:
                    frequent_patterns.append((combo, support))
        
        return sorted(frequent_patterns, key=lambda x: x[1], reverse=True)
    
    def print_correlation_matrix(self, correlation_matrix: np.ndarray):
        """打印相关性矩阵"""
        print("\n标签相关性矩阵:")
        print("-" * 60)
        
        if self.label_names:
            header = " " * 12 + " ".join([f"{name:>10}" for name in self.label_names])
            print(header)
        
        for i, row in enumerate(correlation_matrix):
            if self.label_names and i < len(self.label_names):
                row_str = f"{self.label_names[i]:<12}"
            else:
                row_str = f"Label {i:<6}"
            
            for val in row:
                row_str += f"{val:>10.3f}"
            print(row_str)


def create_multilabel_textcnn(vocab_size: int, embedding_dim: int = 128,
                              num_classes: int = 5, num_filters: int = 100,
                              filter_sizes: List[int] = [3, 4, 5],
                              dropout: float = 0.5, threshold: float = 0.5,
                              pretrained_embedding=None) -> MultiLabelTextCNN:
    """创建多标签TextCNN模型"""
    return MultiLabelTextCNN(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_classes=num_classes,
        num_filters=num_filters,
        filter_sizes=filter_sizes,
        dropout=dropout,
        threshold=threshold,
        pretrained_embedding=pretrained_embedding
    )
