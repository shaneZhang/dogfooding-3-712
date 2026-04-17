# -*- coding: utf-8 -*-
"""
BERT模型集成模块
支持BERT中文文本分类
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List
import numpy as np

try:
    from transformers import BertModel, BertTokenizer, BertConfig
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("警告: transformers库未安装，BERT功能不可用。请运行: pip install transformers")


class BertForTextClassification(nn.Module):
    """BERT文本分类模型"""
    
    def __init__(self, model_name: str = 'bert-base-chinese', 
                 num_classes: int = 5, dropout: float = 0.1,
                 freeze_bert: bool = False):
        super(BertForTextClassification, self).__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers库未安装")
        
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
        
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
    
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
    
    def predict(self, input_ids, attention_mask=None, token_type_ids=None):
        """预测"""
        logits = self.forward(input_ids, attention_mask, token_type_ids)
        return torch.argmax(logits, dim=1)


class BertProcessor:
    """BERT数据处理器"""
    
    def __init__(self, model_name: str = 'bert-base-chinese', 
                 max_length: int = 128):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers库未安装")
        
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.max_length = max_length
    
    def tokenize(self, text: str) -> Dict:
        """分词"""
        return self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
    
    def tokenize_batch(self, texts: List[str]) -> Dict:
        """批量分词"""
        return self.tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
    
    def encode(self, text: str) -> Dict:
        """编码文本"""
        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'token_type_ids': encoding.get('token_type_ids', torch.zeros(self.max_length, dtype=torch.long))
        }


class TextCNNBertEnsemble(nn.Module):
    """TextCNN + BERT 集成模型"""
    
    def __init__(self, textcnn_model, bert_model, 
                 fusion_method: str = 'concat', num_classes: int = 5):
        super(TextCNNBertEnsemble, self).__init__()
        
        self.textcnn = textcnn_model
        self.bert = bert_model
        self.fusion_method = fusion_method
        
        textcnn_output_dim = textcnn_model.fc.in_features
        bert_output_dim = bert_model.bert.config.hidden_size
        
        if fusion_method == 'concat':
            self.fusion = nn.Linear(textcnn_output_dim + bert_output_dim, num_classes)
        elif fusion_method == 'attention':
            self.attention = nn.MultiheadAttention(
                embed_dim=256,
                num_heads=4,
                batch_first=True
            )
            self.textcnn_proj = nn.Linear(textcnn_output_dim, 256)
            self.bert_proj = nn.Linear(bert_output_dim, 256)
            self.fusion = nn.Linear(256, num_classes)
        elif fusion_method == 'weighted':
            self.textcnn_weight = nn.Parameter(torch.tensor(0.5))
            self.bert_weight = nn.Parameter(torch.tensor(0.5))
            self.fusion = nn.Linear(textcnn_output_dim, num_classes)
    
    def forward(self, textcnn_input, bert_input_ids, bert_attention_mask=None):
        """前向传播"""
        textcnn_output = self.textcnn.embedding(textcnn_input)
        textcnn_output = textcnn_output.unsqueeze(1)
        textcnn_output = [torch.nn.functional.relu(conv(textcnn_output)).squeeze(3) 
                         for conv in self.textcnn.convs]
        textcnn_output = [torch.nn.functional.max_pool1d(i, i.size(2)).squeeze(2) 
                         for i in textcnn_output]
        textcnn_features = torch.cat(textcnn_output, dim=1)
        
        bert_output = self.bert.bert(
            input_ids=bert_input_ids,
            attention_mask=bert_attention_mask
        ).pooler_output
        
        if self.fusion_method == 'concat':
            combined = torch.cat([textcnn_features, bert_output], dim=1)
            logits = self.fusion(combined)
        
        elif self.fusion_method == 'attention':
            textcnn_proj = self.textcnn_proj(textcnn_features).unsqueeze(1)
            bert_proj = self.bert_proj(bert_output).unsqueeze(1)
            
            combined, _ = self.attention(textcnn_proj, bert_proj, bert_proj)
            logits = self.fusion(combined.squeeze(1))
        
        elif self.fusion_method == 'weighted':
            textcnn_logits = self.textcnn.fc(textcnn_features)
            bert_logits = self.bert.classifier(bert_output)
            
            w1 = torch.sigmoid(self.textcnn_weight)
            w2 = torch.sigmoid(self.bert_weight)
            logits = w1 * textcnn_logits + w2 * bert_logits
        
        return logits


class ErnieForTextClassification(nn.Module):
    """ERNIE文本分类模型"""
    
    def __init__(self, model_name: str = 'nghuyong/ernie-1.0-base-zh',
                 num_classes: int = 5, dropout: float = 0.1):
        super(ErnieForTextClassification, self).__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers库未安装")
        
        try:
            from transformers import BertModel
            self.ernie = BertModel.from_pretrained(model_name)
        except Exception:
            self.ernie = BertModel.from_pretrained('bert-base-chinese')
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.ernie.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        """前向传播"""
        outputs = self.ernie(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits


class RoBertaForTextClassification(nn.Module):
    """RoBERTa文本分类模型"""
    
    def __init__(self, model_name: str = 'hfl/chinese-roberta-wwm-ext',
                 num_classes: int = 5, dropout: float = 0.1):
        super(RoBertaForTextClassification, self).__init__()
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers库未安装")
        
        try:
            from transformers import RobertaModel
            self.roberta = RobertaModel.from_pretrained(model_name)
        except Exception:
            self.roberta = BertModel.from_pretrained('bert-base-chinese')
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.roberta.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask=None):
        """前向传播"""
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        pooled_output = outputs.pooler_output
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits


def create_bert_model(model_name: str = 'bert-base-chinese',
                      num_classes: int = 5, 
                      dropout: float = 0.1,
                      freeze_bert: bool = False) -> BertForTextClassification:
    """创建BERT模型"""
    return BertForTextClassification(
        model_name=model_name,
        num_classes=num_classes,
        dropout=dropout,
        freeze_bert=freeze_bert
    )


def create_bert_processor(model_name: str = 'bert-base-chinese',
                          max_length: int = 128) -> BertProcessor:
    """创建BERT处理器"""
    return BertProcessor(model_name=model_name, max_length=max_length)
