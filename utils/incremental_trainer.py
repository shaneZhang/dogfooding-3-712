# -*- coding: utf-8 -*-
"""
增量训练模块
支持在已有模型基础上继续训练新数据
"""

import os
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import Counter


class IncrementalTrainer:
    """增量训练器"""
    
    def __init__(self, model, text_processor, device='cpu', config: dict = None):
        self.model = model
        self.text_processor = text_processor
        self.device = device
        self.config = config or {}
        
        self.checkpoint_path = self.config.get('checkpoint_path', 'incremental_checkpoint.pth')
        self.new_label_handling = self.config.get('new_label_handling', 'expand')
        
        self.original_label2idx = None
        self.new_labels = []
    
    def detect_new_labels(self, new_labels: List[str]) -> List[str]:
        """检测新标签"""
        if self.original_label2idx is None:
            return []
        
        original_labels = set(self.original_label2idx.keys())
        current_labels = set(new_labels)
        new_labels_found = list(current_labels - original_labels)
        
        return new_labels_found
    
    def expand_model_for_new_labels(self, new_labels: List[str]) -> bool:
        """扩展模型以支持新标签"""
        if not new_labels:
            return False
        
        if self.new_label_handling == 'expand':
            old_num_classes = self.model.fc.out_features
            new_num_classes = old_num_classes + len(new_labels)
            
            old_fc = self.model.fc
            new_fc = nn.Linear(old_fc.in_features, new_num_classes)
            
            with torch.no_grad():
                new_fc.weight[:old_num_classes] = old_fc.weight
                new_fc.bias[:old_num_classes] = old_fc.bias
            
            self.model.fc = new_fc
            self.model = self.model.to(self.device)
            
            for i, label in enumerate(new_labels):
                self.original_label2idx[label] = old_num_classes + i
            
            print(f"模型已扩展: {old_num_classes} -> {new_num_classes} 类别")
            print(f"新增类别: {new_labels}")
            return True
        
        return False
    
    def update_label_mapping(self, label2idx: Dict[str, int]):
        """更新标签映射"""
        self.original_label2idx = label2idx.copy()
    
    def save_incremental_state(self, optimizer, epoch: int, 
                               history: Dict, label2idx: Dict):
        """保存增量训练状态"""
        state = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'history': history,
            'label2idx': label2idx,
            'vocab': {
                'word2idx': self.text_processor.word2idx,
                'idx2word': self.text_processor.idx2word
            }
        }
        torch.save(state, self.checkpoint_path)
        print(f"增量训练状态已保存至: {self.checkpoint_path}")
    
    def load_incremental_state(self, optimizer=None) -> Dict:
        """加载增量训练状态"""
        if not os.path.exists(self.checkpoint_path):
            print("未找到增量训练检查点")
            return None
        
        state = torch.load(self.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state['model_state_dict'])
        
        if optimizer and 'optimizer_state_dict' in state:
            optimizer.load_state_dict(state['optimizer_state_dict'])
        
        if 'vocab' in state:
            self.text_processor.word2idx = state['vocab']['word2idx']
            self.text_processor.idx2word = state['vocab']['idx2word']
        
        if 'label2idx' in state:
            self.original_label2idx = state['label2idx']
        
        print(f"增量训练状态已加载: epoch {state.get('epoch', 0)}")
        return state
    
    def update_vocab(self, new_texts: List[str]):
        """更新词表"""
        from collections import Counter
        
        new_words = []
        for text in new_texts:
            words = self.text_processor.tokenize(text)
            new_words.extend(words)
        
        word_counter = Counter(new_words)
        current_vocab_size = len(self.text_processor.word2idx)
        max_vocab_size = self.text_processor.max_vocab_size
        
        if current_vocab_size < max_vocab_size:
            slots_available = max_vocab_size - current_vocab_size
            new_words_to_add = [w for w, _ in word_counter.most_common(slots_available)
                               if w not in self.text_processor.word2idx]
            
            for word in new_words_to_add:
                idx = len(self.text_processor.word2idx)
                self.text_processor.word2idx[word] = idx
                self.text_processor.idx2word[idx] = word
            
            if new_words_to_add:
                print(f"词表已更新，新增 {len(new_words_to_add)} 个词")
    
    def prepare_incremental_training(self, new_texts: List[str], 
                                     new_labels: List[str]) -> Tuple[Dict, bool]:
        """准备增量训练"""
        new_label_list = self.detect_new_labels(new_labels)
        model_expanded = False
        
        if new_label_list:
            print(f"检测到新标签: {new_label_list}")
            model_expanded = self.expand_model_for_new_labels(new_label_list)
            self.new_labels = new_label_list
        
        self.update_vocab(new_texts)
        
        return self.original_label2idx, model_expanded


class KnowledgeDistillation:
    """知识蒸馏模块"""
    
    def __init__(self, teacher_model, student_model, temperature: float = 5.0,
                 alpha: float = 0.7, device: str = 'cpu'):
        self.teacher_model = teacher_model.to(device)
        self.student_model = student_model.to(device)
        self.temperature = temperature
        self.alpha = alpha
        self.device = device
        
        self.teacher_model.eval()
    
    def distillation_loss(self, student_outputs, teacher_outputs, labels):
        """计算蒸馏损失"""
        soft_targets = nn.functional.softmax(teacher_outputs / self.temperature, dim=1)
        soft_student = nn.functional.log_softmax(student_outputs / self.temperature, dim=1)
        
        soft_loss = nn.KLDivLoss(reduction='batchmean')(soft_student, soft_targets) * (self.temperature ** 2)
        hard_loss = nn.CrossEntropyLoss()(student_outputs, labels)
        
        total_loss = self.alpha * soft_loss + (1 - self.alpha) * hard_loss
        return total_loss
    
    def distill_epoch(self, train_loader, optimizer):
        """蒸馏训练一个epoch"""
        self.student_model.train()
        total_loss = 0.0
        
        for batch in train_loader:
            texts = batch['text'].to(self.device)
            labels = batch['label'].to(self.device)
            
            with torch.no_grad():
                teacher_outputs = self.teacher_model(texts)
            
            student_outputs = self.student_model(texts)
            
            loss = self.distillation_loss(student_outputs, teacher_outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)


class ModelEnsemble:
    """模型集成"""
    
    def __init__(self, models: List, weights: List[float] = None, 
                 voting: str = 'soft', device: str = 'cpu'):
        self.models = [m.to(device) for m in models]
        self.weights = weights or [1.0 / len(models)] * len(models)
        self.voting = voting
        self.device = device
        
        for model in self.models:
            model.eval()
    
    def predict(self, x):
        """集成预测"""
        with torch.no_grad():
            if self.voting == 'soft':
                probs = []
                for model in self.models:
                    output = model(x)
                    prob = nn.functional.softmax(output, dim=1)
                    probs.append(prob)
                
                weighted_prob = sum(w * p for w, p in zip(self.weights, probs))
                predictions = torch.argmax(weighted_prob, dim=1)
            
            else:
                predictions_list = []
                for model in self.models:
                    output = model(x)
                    pred = torch.argmax(output, dim=1)
                    predictions_list.append(pred)
                
                predictions = torch.mode(torch.stack(predictions_list), dim=0)[0]
            
            return predictions
    
    def predict_proba(self, x):
        """预测概率"""
        with torch.no_grad():
            probs = []
            for model in self.models:
                output = model(x)
                prob = nn.functional.softmax(output, dim=1)
                probs.append(prob)
            
            weighted_prob = sum(w * p for w, p in zip(self.weights, probs))
            return weighted_prob


def create_incremental_trainer(model, text_processor, device='cpu', 
                               config: dict = None) -> IncrementalTrainer:
    """创建增量训练器"""
    return IncrementalTrainer(model, text_processor, device, config)
