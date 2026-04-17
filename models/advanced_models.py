# -*- coding: utf-8 -*-
"""
高级模型实现
包括：Attention机制、多标签分类、模型集成、知识蒸馏
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Dict, Tuple


class AttentionLayer(nn.Module):
    """注意力机制层"""
    
    def __init__(self, hidden_dim: int):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            hidden_states: (batch_size, seq_len, hidden_dim)
        返回:
            context: (batch_size, hidden_dim)
            attention_weights: (batch_size, seq_len)
        """
        # 计算注意力分数
        attn_scores = self.attention(hidden_states).squeeze(-1)  # (batch_size, seq_len)
        attn_weights = F.softmax(attn_scores, dim=1)  # (batch_size, seq_len)
        
        # 加权求和
        context = torch.bmm(attn_weights.unsqueeze(1), hidden_states).squeeze(1)  # (batch_size, hidden_dim)
        
        return context, attn_weights


class TextCNNWithAttention(nn.Module):
    """带注意力机制的TextCNN"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128, num_classes: int = 5,
                 num_filters: int = 100, filter_sizes: List[int] = [3, 4, 5], 
                 dropout: float = 0.5, pretrained_embedding: Optional[np.ndarray] = None):
        super(TextCNNWithAttention, self).__init__()
        
        self.embedding_dim = embedding_dim
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))
            self.embedding.weight.requires_grad = True
        
        # 卷积层
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim))
            for k in filter_sizes
        ])
        
        # 注意力层
        self.attention = AttentionLayer(num_filters * len(filter_sizes))
        
        # Dropout和全连接层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: (batch_size, seq_length)
        返回:
            output: (batch_size, num_classes)
        """
        # 词嵌入
        x = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
        
        # 添加通道维度
        x = x.unsqueeze(1)  # (batch_size, 1, seq_length, embedding_dim)
        
        # 卷积和池化
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x)).squeeze(3)  # (batch_size, num_filters, seq_length - filter_size + 1)
            conv_outputs.append(conv_out)
        
        # 对卷积输出进行padding使其长度一致
        max_len = max(c.size(2) for c in conv_outputs)
        padded_outputs = []
        for c in conv_outputs:
            if c.size(2) < max_len:
                padding = torch.zeros(c.size(0), c.size(1), max_len - c.size(2), device=c.device)
                c = torch.cat([c, padding], dim=2)
            padded_outputs.append(c)
        
        # 拼接卷积输出
        x = torch.cat(padded_outputs, dim=1)  # (batch_size, num_filters * len(filter_sizes), max_len)
        x = x.transpose(1, 2)  # (batch_size, max_len, num_filters * len(filter_sizes))
        
        # 应用注意力机制
        context, attention_weights = self.attention(x)  # (batch_size, num_filters * len(filter_sizes))
        
        # Dropout和分类
        x = self.dropout(context)
        x = self.fc(x)
        
        return x
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """获取注意力权重用于可视化"""
        x = self.embedding(x)
        x = x.unsqueeze(1)
        
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(x)).squeeze(3)
            conv_outputs.append(conv_out)
        
        max_len = max(c.size(2) for c in conv_outputs)
        padded_outputs = []
        for c in conv_outputs:
            if c.size(2) < max_len:
                padding = torch.zeros(c.size(0), c.size(1), max_len - c.size(2), device=c.device)
                c = torch.cat([c, padding], dim=2)
            padded_outputs.append(c)
        
        x = torch.cat(padded_outputs, dim=1)
        x = x.transpose(1, 2)
        
        _, attention_weights = self.attention(x)
        return attention_weights


class MultiLabelTextCNN(nn.Module):
    """多标签TextCNN"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128, num_classes: int = 5,
                 num_filters: int = 100, filter_sizes: List[int] = [3, 4, 5], 
                 dropout: float = 0.5, pretrained_embedding: Optional[np.ndarray] = None,
                 threshold: float = 0.5):
        super(MultiLabelTextCNN, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.threshold = threshold
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))
            self.embedding.weight.requires_grad = True
        
        # 卷积层
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim))
            for k in filter_sizes
        ])
        
        # Dropout和全连接层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: (batch_size, seq_length)
        返回:
            logits: (batch_size, num_classes)
        """
        x = self.embedding(x)
        x = x.unsqueeze(1)
        
        x = [F.relu(conv(x)).squeeze(3) for conv in self.convs]
        x = [F.max_pool1d(i, i.size(2)).squeeze(2) for i in x]
        x = torch.cat(x, dim=1)
        
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        多标签预测
        返回:
            predictions: (batch_size, num_classes) 的 0/1 张量
        """
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return (probs > self.threshold).float()
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """返回预测概率"""
        logits = self.forward(x)
        return torch.sigmoid(logits)


class EnsembleModel(nn.Module):
    """模型集成（投票/平均）"""
    
    def __init__(self, models: List[nn.Module], weights: Optional[List[float]] = None,
                 voting: str = 'soft'):
        """
        参数:
            models: 模型列表
            weights: 模型权重（用于加权平均）
            voting: 'soft' 为概率平均，'hard' 为投票
        """
        super(EnsembleModel, self).__init__()
        self.models = nn.ModuleList(models)
        self.num_models = len(models)
        self.voting = voting
        
        if weights is None:
            self.weights = torch.ones(self.num_models) / self.num_models
        else:
            self.weights = torch.tensor(weights)
            self.weights = self.weights / self.weights.sum()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: (batch_size, seq_length)
        返回:
            集成后的输出
        """
        outputs = []
        
        for model in self.models:
            model.eval()
            with torch.no_grad():
                output = model(x)
                outputs.append(output)
        
        outputs = torch.stack(outputs)  # (num_models, batch_size, num_classes)
        
        if self.voting == 'soft':
            # 软投票：概率加权平均
            weights = self.weights.view(-1, 1, 1).to(outputs.device)
            weighted_outputs = outputs * weights
            ensemble_output = weighted_outputs.sum(dim=0)
        else:
            # 硬投票：多数表决
            predictions = torch.argmax(outputs, dim=2)  # (num_models, batch_size)
            ensemble_output = []
            for i in range(predictions.size(1)):
                votes = predictions[:, i]
                vote_count = torch.bincount(votes, minlength=outputs.size(2))
                ensemble_output.append(vote_count.float())
            ensemble_output = torch.stack(ensemble_output).to(outputs.device)
        
        return ensemble_output
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """预测类别"""
        output = self.forward(x)
        return torch.argmax(output, dim=1)


class KnowledgeDistillation:
    """知识蒸馏"""
    
    def __init__(self, teacher_model: nn.Module, student_model: nn.Module,
                 temperature: float = 4.0, alpha: float = 0.7):
        """
        参数:
            teacher_model: 教师模型（大模型）
            student_model: 学生模型（小模型）
            temperature: 温度参数
            alpha: 蒸馏损失权重
        """
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.temperature = temperature
        self.alpha = alpha
        
        self.teacher_model.eval()
    
    def distillation_loss(self, student_logits: torch.Tensor, 
                          teacher_logits: torch.Tensor,
                          labels: torch.Tensor) -> torch.Tensor:
        """
        计算蒸馏损失
        
        参数:
            student_logits: 学生模型输出
            teacher_logits: 教师模型输出
            labels: 真实标签
        
        返回:
            总损失
        """
        # 软目标损失（KL散度）
        soft_targets = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_prob = F.log_softmax(student_logits / self.temperature, dim=1)
        
        distillation_loss = F.kl_div(
            soft_prob, soft_targets, reduction='batchmean'
        ) * (self.temperature ** 2)
        
        # 硬目标损失（交叉熵）
        hard_loss = F.cross_entropy(student_logits, labels)
        
        # 总损失
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * hard_loss
        
        return total_loss
    
    def train_step(self, texts: torch.Tensor, labels: torch.Tensor,
                   optimizer: torch.optim.Optimizer) -> Dict[str, float]:
        """单步训练"""
        self.student_model.train()
        
        # 教师模型前向传播（不计算梯度）
        with torch.no_grad():
            teacher_logits = self.teacher_model(texts)
        
        # 学生模型前向传播
        student_logits = self.student_model(texts)
        
        # 计算损失
        loss = self.distillation_loss(student_logits, teacher_logits, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # 计算准确率
        _, predicted = torch.max(student_logits, 1)
        accuracy = (predicted == labels).float().mean().item()
        
        return {
            'loss': loss.item(),
            'accuracy': accuracy
        }


class LightweightTextCNN(nn.Module):
    """轻量级TextCNN（用于知识蒸馏的学生模型）"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 64, num_classes: int = 5,
                 num_filters: int = 50, filter_sizes: List[int] = [3, 5], 
                 dropout: float = 0.3):
        super(LightweightTextCNN, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim))
            for k in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = x.unsqueeze(1)
        
        x = [F.relu(conv(x)).squeeze(3) for conv in self.convs]
        x = [F.max_pool1d(i, i.size(2)).squeeze(2) for i in x]
        x = torch.cat(x, dim=1)
        
        x = self.dropout(x)
        x = self.fc(x)
        
        return x
    
    def get_model_size(self) -> Dict[str, any]:
        """获取模型大小信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # 估算模型大小（MB）
        model_size_mb = total_params * 4 / (1024 ** 2)  # 假设float32
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': model_size_mb
        }


def create_model_with_attention(vocab_size: int, **kwargs) -> TextCNNWithAttention:
    """创建带注意力的TextCNN模型"""
    return TextCNNWithAttention(vocab_size, **kwargs)


def create_multilabel_model(vocab_size: int, **kwargs) -> MultiLabelTextCNN:
    """创建多标签分类模型"""
    return MultiLabelTextCNN(vocab_size, **kwargs)


def create_lightweight_model(vocab_size: int, **kwargs) -> LightweightTextCNN:
    """创建轻量级模型（用于蒸馏）"""
    return LightweightTextCNN(vocab_size, **kwargs)


def create_ensemble_model(models: List[nn.Module], **kwargs) -> EnsembleModel:
    """创建集成模型"""
    return EnsembleModel(models, **kwargs)
