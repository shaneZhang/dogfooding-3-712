# -*- coding: utf-8 -*-
"""
注意力机制增强的TextCNN模型
支持多种注意力机制
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import numpy as np


class AttentionLayer(nn.Module):
    """基础注意力层"""
    
    def __init__(self, hidden_size: int):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1)
        )
    
    def forward(self, x, mask=None):
        """
        参数:
            x: (batch_size, seq_len, hidden_size)
            mask: (batch_size, seq_len)
        
        返回:
            context: (batch_size, hidden_size)
            attention_weights: (batch_size, seq_len)
        """
        attention_scores = self.attention(x).squeeze(-1)
        
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(attention_scores, dim=1)
        context = torch.bmm(attention_weights.unsqueeze(1), x).squeeze(1)
        
        return context, attention_weights


class MultiHeadAttention(nn.Module):
    """多头注意力"""
    
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
        super(MultiHeadAttention, self).__init__()
        
        assert hidden_size % num_heads == 0, "hidden_size必须能被num_heads整除"
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, hidden_size)
    
    def forward(self, x, mask=None):
        """
        参数:
            x: (batch_size, seq_len, hidden_size)
            mask: (batch_size, seq_len)
        
        返回:
            output: (batch_size, seq_len, hidden_size)
            attention_weights: (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size = x.size(0)
        
        Q = self.query(x).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(2)
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.hidden_size)
        
        output = self.output(context)
        
        return output, attention_weights


class SelfAttention(nn.Module):
    """自注意力"""
    
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super(SelfAttention, self).__init__()
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        参数:
            x: (batch_size, seq_len, hidden_size)
        
        返回:
            output: (batch_size, seq_len, hidden_size)
        """
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)
        
        attention_scores = torch.bmm(Q, K.transpose(1, 2)) / (x.size(-1) ** 0.5)
        
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask.unsqueeze(1) == 0, -1e9)
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.bmm(attention_weights, V)
        
        return output


class TextCNNWithAttention(nn.Module):
    """带注意力机制的TextCNN"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128, 
                 num_classes: int = 5, num_filters: int = 100,
                 filter_sizes: List[int] = [3, 4, 5], dropout: float = 0.5,
                 attention_type: str = 'multi_head', num_heads: int = 8,
                 pretrained_embedding=None):
        super(TextCNNWithAttention, self).__init__()
        
        self.embedding_dim = embedding_dim
        self.attention_type = attention_type
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))
            self.embedding.weight.requires_grad = True
        
        if attention_type == 'multi_head':
            self.attention = MultiHeadAttention(embedding_dim, num_heads)
        elif attention_type == 'self':
            self.attention = SelfAttention(embedding_dim)
        elif attention_type == 'basic':
            self.attention = AttentionLayer(embedding_dim)
        else:
            self.attention = None
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim)) 
            for k in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        
        if attention_type in ['multi_head', 'self']:
            self.fc = nn.Linear(len(filter_sizes) * num_filters + embedding_dim, num_classes)
        else:
            self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
    
    def forward(self, x, mask=None):
        """前向传播"""
        x = self.embedding(x)
        
        attention_output = None
        if self.attention is not None:
            if self.attention_type in ['multi_head', 'self']:
                attention_output, _ = self.attention(x, mask)
                if self.attention_type == 'multi_head':
                    attention_output = torch.mean(attention_output, dim=1)
                else:
                    attention_output = torch.mean(attention_output, dim=1)
            elif self.attention_type == 'basic':
                attention_output, _ = self.attention(x, mask)
        
        x = x.unsqueeze(1)
        
        conv_outputs = [F.relu(conv(x)).squeeze(3) for conv in self.convs]
        pooled_outputs = [F.max_pool1d(i, i.size(2)).squeeze(2) for i in conv_outputs]
        
        cnn_features = torch.cat(pooled_outputs, dim=1)
        
        if attention_output is not None:
            combined_features = torch.cat([cnn_features, attention_output], dim=1)
        else:
            combined_features = cnn_features
        
        combined_features = self.dropout(combined_features)
        logits = self.fc(combined_features)
        
        return logits
    
    def predict(self, x, mask=None):
        """预测"""
        logits = self.forward(x, mask)
        return torch.argmax(logits, dim=1)


class ChannelAttention(nn.Module):
    """通道注意力"""
    
    def __init__(self, num_channels: int, reduction_ratio: int = 16):
        super(ChannelAttention, self).__init__()
        
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(num_channels, num_channels // reduction_ratio, bias=False),
            nn.ReLU(),
            nn.Linear(num_channels // reduction_ratio, num_channels, bias=False)
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        参数:
            x: (batch_size, num_channels, seq_len)
        
        返回:
            attention: (batch_size, num_channels, 1)
        """
        avg_out = self.fc(self.avg_pool(x).squeeze(-1))
        max_out = self.fc(self.max_pool(x).squeeze(-1))
        
        attention = self.sigmoid(avg_out + max_out).unsqueeze(-1)
        
        return x * attention


class TextCNNWithChannelAttention(nn.Module):
    """带通道注意力的TextCNN"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 num_classes: int = 5, num_filters: int = 100,
                 filter_sizes: List[int] = [3, 4, 5], dropout: float = 0.5,
                 pretrained_embedding=None):
        super(TextCNNWithChannelAttention, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))
            self.embedding.weight.requires_grad = True
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim)) 
            for k in filter_sizes
        ])
        
        self.channel_attentions = nn.ModuleList([
            ChannelAttention(num_filters) for _ in filter_sizes
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
    
    def forward(self, x):
        """前向传播"""
        x = self.embedding(x)
        x = x.unsqueeze(1)
        
        conv_outputs = []
        for conv, ca in zip(self.convs, self.channel_attentions):
            conv_out = F.relu(conv(x)).squeeze(3)
            attended_out = ca(conv_out)
            pooled_out = F.max_pool1d(attended_out, attended_out.size(2)).squeeze(2)
            conv_outputs.append(pooled_out)
        
        x = torch.cat(conv_outputs, dim=1)
        x = self.dropout(x)
        logits = self.fc(x)
        
        return logits


class HierarchicalAttention(nn.Module):
    """层次注意力网络"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_size: int = 128, num_classes: int = 5,
                 dropout: float = 0.5, pretrained_embedding=None):
        super(HierarchicalAttention, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))
            self.embedding.weight.requires_grad = True
        
        self.word_encoder = nn.GRU(embedding_dim, hidden_size, bidirectional=True, batch_first=True)
        self.word_attention = AttentionLayer(hidden_size * 2)
        
        self.sentence_encoder = nn.GRU(hidden_size * 2, hidden_size, bidirectional=True, batch_first=True)
        self.sentence_attention = AttentionLayer(hidden_size * 2)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)
    
    def forward(self, x, sentence_lengths=None):
        """前向传播"""
        x = self.embedding(x)
        
        word_outputs, _ = self.word_encoder(x)
        word_context, _ = self.word_attention(word_outputs)
        
        if sentence_lengths is not None:
            sentence_input = word_context.unsqueeze(1)
        else:
            sentence_input = word_context.unsqueeze(1)
        
        sentence_outputs, _ = self.sentence_encoder(sentence_input)
        sentence_context, _ = self.sentence_attention(sentence_outputs)
        
        sentence_context = self.dropout(sentence_context)
        logits = self.fc(sentence_context)
        
        return logits


def create_attention_textcnn(vocab_size: int, embedding_dim: int = 128,
                             num_classes: int = 5, num_filters: int = 100,
                             filter_sizes: List[int] = [3, 4, 5],
                             dropout: float = 0.5, attention_type: str = 'multi_head',
                             num_heads: int = 8, pretrained_embedding=None) -> nn.Module:
    """创建带注意力的TextCNN模型"""
    return TextCNNWithAttention(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_classes=num_classes,
        num_filters=num_filters,
        filter_sizes=filter_sizes,
        dropout=dropout,
        attention_type=attention_type,
        num_heads=num_heads,
        pretrained_embedding=pretrained_embedding
    )
