# -*- coding: utf-8 -*-
"""
增强版模型集合
包含: TextCNN+Attention、BERT、ERNIE、集成模型、知识蒸馏
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# 检查transformers兼容性
TRANSFORMERS_AVAILABLE = False
try:
    from transformers import (
        BertModel, BertConfig,
        AutoModel, AutoConfig
    )
    # 额外检查torch版本兼容性
    import transformers
    if hasattr(torch, '__version__'):
        torch_ver = [int(x) for x in torch.__version__.split('.')[:2]]
        if torch_ver[0] >= 2 and torch_ver[1] >= 0:
            TRANSFORMERS_AVAILABLE = True
except (ImportError, Exception) as e:
    print(f"⚠️  Transformers库不可用: {str(e)[:50]}...")
    print("⚠️  将只使用TextCNN模型 (不需要transformers)")


# ==================== TextCNN + Attention ====================
class AttentionLayer(nn.Module):
    """注意力层"""
    
    def __init__(self, hidden_size):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )
    
    def forward(self, x):
        """
        x: (batch_size, seq_len, hidden_size)
        """
        weights = self.attention(x)
        weights = F.softmax(weights, dim=1)
        weighted = torch.sum(weights * x, dim=1)
        return weighted, weights


class TextCNNWithAttention(nn.Module):
    """带注意力机制的TextCNN"""
    
    def __init__(self, vocab_size, embedding_dim=128, num_classes=15, 
                 num_filters=128, filter_sizes=[2, 3, 4, 5], dropout=0.5,
                 pretrained_embedding=None, use_attention=True, is_multilabel=False):
        super(TextCNNWithAttention, self).__init__()
        
        self.use_attention = use_attention
        self.is_multilabel = is_multilabel
        self.embedding_dim = embedding_dim
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        if pretrained_embedding is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embedding))
        
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (k, embedding_dim)) 
            for k in filter_sizes
        ])
        
        self.filter_sizes = filter_sizes
        self.num_filters = num_filters
        
        if use_attention:
            self.attention = AttentionLayer(num_filters)
        
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
    
    def forward(self, x):
        batch_size = x.size(0)
        x = self.embedding(x)
        x = x.unsqueeze(1)
        
        conv_outputs = []
        for i, conv in enumerate(self.convs):
            conv_out = F.relu(conv(x)).squeeze(3)
            
            if self.use_attention:
                seq_len = conv_out.size(2)
                reshaped = conv_out.transpose(1, 2)
                att_out, _ = self.attention(reshaped)
                conv_outputs.append(att_out)
            else:
                pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
                conv_outputs.append(pooled)
        
        x = torch.cat(conv_outputs, dim=1)
        x = self.dropout(x)
        logits = self.fc(x)
        
        return logits


# ==================== BERT 分类模型 ====================
if TRANSFORMERS_AVAILABLE:
    class BERTClassifier(nn.Module):
        """BERT中文分类模型"""
        
        def __init__(self, num_classes=15, pretrained_model='bert-base-chinese', 
                     dropout=0.3, freeze_bert=False, freeze_layers=6, is_multilabel=False):
            super(BERTClassifier, self).__init__()
            
            self.is_multilabel = is_multilabel
            self.config = BertConfig.from_pretrained(pretrained_model)
            self.bert = BertModel.from_pretrained(pretrained_model)
            
            if freeze_bert:
                for param in list(self.bert.parameters())[:freeze_layers * 16]:
                    param.requires_grad = False
            
            hidden_size = self.config.hidden_size
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_size, num_classes)
        
        def forward(self, input_ids, attention_mask=None):
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            pooled_output = outputs[1]
            pooled_output = self.dropout(pooled_output)
            logits = self.fc(pooled_output)
            
            return logits
        
        def get_embeddings(self, input_ids, attention_mask=None):
            """获取BERT嵌入，用于可解释性分析"""
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            return outputs.hidden_states


    # ==================== ERNIE 分类模型 ====================
    class ERNIEClassifier(nn.Module):
        """ERNIE中文分类模型"""
        
        def __init__(self, num_classes=15, pretrained_model='nghuyong/ernie-3.0-base-zh', 
                     dropout=0.3, is_multilabel=False):
            super(ERNIEClassifier, self).__init__()
            
            self.is_multilabel = is_multilabel
            self.config = AutoConfig.from_pretrained(pretrained_model)
            self.ernie = AutoModel.from_pretrained(pretrained_model)
            
            hidden_size = self.config.hidden_size
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Linear(hidden_size, num_classes)
        
        def forward(self, input_ids, attention_mask=None):
            outputs = self.ernie(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
            pooled_output = outputs[1]
            pooled_output = self.dropout(pooled_output)
            logits = self.fc(pooled_output)
            
            return logits
else:
    class BERTClassifier:
        def __init__(self, *args, **kwargs):
            raise ImportError("BERTClassifier需要transformers库，请安装兼容版本")
    
    class ERNIEClassifier:
        def __init__(self, *args, **kwargs):
            raise ImportError("ERNIEClassifier需要transformers库，请安装兼容版本")


# ==================== 集成投票模型 ====================
class EnsembleModel(nn.Module):
    """多模型集成投票"""
    
    def __init__(self, models, weights=None, is_multilabel=False):
        super(EnsembleModel, self).__init__()
        
        self.models = nn.ModuleList(models)
        self.weights = weights if weights is not None else [1.0 / len(models)] * len(models)
        self.is_multilabel = is_multilabel
        
        assert len(self.models) == len(self.weights), "模型数量必须与权重数量匹配"
    
    def forward(self, **kwargs):
        """
        支持两种输入方式:
        1. 对于TextCNN: x=text_tensor
        2. 对于BERT/ERNIE: input_ids=..., attention_mask=...
        """
        all_logits = []
        
        for model in self.models:
            if isinstance(model, TextCNNWithAttention):
                if 'x' in kwargs:
                    logits = model(kwargs['x'])
                elif 'text' in kwargs:
                    logits = model(kwargs['text'])
                else:
                    logits = model(kwargs['input_ids'][:, :128])
            else:
                logits = model(kwargs['input_ids'], kwargs.get('attention_mask', None))
            all_logits.append(logits)
        
        weighted_logits = sum(w * l for w, l in zip(self.weights, all_logits))
        return weighted_logits
    
    def predict_proba(self, **kwargs):
        """预测概率"""
        logits = self.forward(**kwargs)
        if self.is_multilabel:
            return torch.sigmoid(logits)
        return F.softmax(logits, dim=1)


# ==================== 知识蒸馏 ====================
class DistillationTrainer:
    """知识蒸馏训练器"""
    
    def __init__(self, teacher_model, student_model, temperature=4.0, alpha=0.7):
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.temperature = temperature
        self.alpha = alpha
    
    def distillation_loss(self, student_logits, teacher_logits, labels, criterion):
        """蒸馏损失函数"""
        hard_loss = criterion(student_logits, labels)
        
        soft_labels = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_log_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_loss = F.kl_div(soft_log_probs, soft_labels, reduction='batchmean') * (self.temperature ** 2)
        
        return self.alpha * soft_loss + (1 - self.alpha) * hard_loss
    
    def get_small_student(self, num_classes, vocab_size):
        """创建小型学生模型"""
        return TextCNNWithAttention(
            vocab_size=vocab_size,
            embedding_dim=64,
            num_classes=num_classes,
            num_filters=50,
            filter_sizes=[2, 3, 4],
            dropout=0.3,
            use_attention=False
        )


# ==================== 模型创建工厂 ====================
def create_model(model_type, num_classes, config, vocab_size=None, is_multilabel=False):
    """
    模型创建工厂函数
    
    参数:
        model_type: textcnn | bert | ernie | ensemble
        num_classes: 类别数量
        config: 配置字典
        vocab_size: 词表大小(仅TextCNN需要)
        is_multilabel: 是否多标签分类
    """
    global TRANSFORMERS_AVAILABLE
    
    if model_type == 'textcnn' or not TRANSFORMERS_AVAILABLE:
        if model_type != 'textcnn' and not TRANSFORMERS_AVAILABLE:
            print(f"⚠️  模型类型 '{model_type}' 需要transformers库，自动降级到TextCNN")
        textcnn_config = config.get('textcnn', {})
        return TextCNNWithAttention(
            vocab_size=vocab_size,
            embedding_dim=textcnn_config.get('embedding_dim', 128),
            num_classes=num_classes,
            num_filters=textcnn_config.get('num_filters', 128),
            filter_sizes=textcnn_config.get('filter_sizes', [2, 3, 4, 5]),
            dropout=textcnn_config.get('dropout', 0.5),
            use_attention=textcnn_config.get('use_attention', True),
            is_multilabel=is_multilabel
        )
    
    elif model_type == 'bert':
        bert_config = config.get('bert', {})
        return BERTClassifier(
            num_classes=num_classes,
            pretrained_model=bert_config.get('pretrained_model', 'bert-base-chinese'),
            dropout=bert_config.get('dropout', 0.3),
            freeze_bert=bert_config.get('freeze_bert', False),
            freeze_layers=bert_config.get('freeze_layers', 6),
            is_multilabel=is_multilabel
        )
    
    elif model_type == 'ernie':
        ernie_config = config.get('ernie', {})
        return ERNIEClassifier(
            num_classes=num_classes,
            pretrained_model=ernie_config.get('pretrained_model', 'nghuyong/ernie-3.0-base-zh'),
            dropout=ernie_config.get('dropout', 0.3),
            is_multilabel=is_multilabel
        )
    
    elif model_type == 'ensemble':
        textcnn_model = create_model('textcnn', num_classes, config, vocab_size, is_multilabel)
        if TRANSFORMERS_AVAILABLE:
            bert_model = create_model('bert', num_classes, config, is_multilabel=is_multilabel)
            ensemble_config = config.get('ensemble', {})
            return EnsembleModel(
                models=[textcnn_model, bert_model],
                weights=ensemble_config.get('weights', [0.5, 0.5]),
                is_multilabel=is_multilabel
            )
        else:
            print("⚠️  Ensemble模型需要transformers库，仅使用TextCNN")
            return textcnn_model
    
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
