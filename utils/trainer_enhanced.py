# -*- coding: utf-8 -*-
"""
增强版训练模块
包含: 早停策略、丰富的学习率调度、断点续训、TensorBoard可视化、AutoML
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup
from tqdm import tqdm
import numpy as np
import optuna


class EarlyStopping:
    """早停策略"""
    
    def __init__(self, patience=5, min_delta=1e-4, monitor='val_loss', mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'min':
            self.score_op = lambda x: -x
        else:
            self.score_op = lambda x: x
    
    def __call__(self, current_score):
        score = self.score_op(current_score)
        
        if self.best_score is None:
            self.best_score = score
            return False
        
        if score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                print(f"早停触发: {self.monitor}已{self.patience}个epoch没有提升")
                return True
        else:
            self.best_score = score
            self.counter = 0
        
        return False


class EnhancedTrainer:
    """增强版训练器"""
    
    def __init__(self, model, device, config, is_bert=False, is_multilabel=False):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.is_bert = is_bert
        self.is_multilabel = is_multilabel
        
        if is_multilabel:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            self.criterion = nn.CrossEntropyLoss()
        
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 2e-5),
            weight_decay=config.get('weight_decay', 1e-5)
        )
        
        self.scheduler = None
        self.writer = None
        
        if config.get('tensorboard_dir'):
            self.writer = SummaryWriter(config['tensorboard_dir'])
            print(f"TensorBoard日志已启用: {config['tensorboard_dir']}")
        
        early_stop_config = config.get('early_stopping', {})
        if early_stop_config.get('enabled', True):
            self.early_stopping = EarlyStopping(
                patience=early_stop_config.get('patience', 5),
                min_delta=early_stop_config.get('min_delta', 1e-4),
                monitor=early_stop_config.get('monitor', 'val_acc'),
                mode='max' if 'acc' in early_stop_config.get('monitor', 'val_acc') else 'min'
            )
        else:
            self.early_stopping = None
        
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'learning_rate': []
        }
        
        self.best_val_acc = 0.0
        self.best_model_state = None
        self.start_epoch = 0
    
    def setup_scheduler(self, num_training_steps, scheduler_type='linear'):
        """设置学习率调度器"""
        scheduler_config = self.config.get('scheduler', {})
        warmup_ratio = scheduler_config.get('warmup_ratio', 0.1)
        num_warmup_steps = int(num_training_steps * warmup_ratio)
        
        if scheduler_type == 'linear':
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        elif scheduler_type == 'cosine':
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=num_training_steps
            )
        elif scheduler_type == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=2, verbose=True
            )
        
        print(f"学习率调度器: {scheduler_type}")
    
    def train_epoch(self, train_loader, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch} Training')
        for batch in pbar:
            if self.is_bert:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                outputs = self.model(input_ids, attention_mask)
            else:
                texts = batch['text'].to(self.device)
                labels = batch['label'].to(self.device)
                outputs = self.model(texts)
            
            self.optimizer.zero_grad()
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            if self.scheduler and not isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step()
            
            total_loss += loss.item()
            
            if self.is_multilabel:
                preds = (torch.sigmoid(outputs) > 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.numel()
            else:
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.0 * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy
    
    def evaluate(self, data_loader, desc='Evaluating'):
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc=desc):
                if self.is_bert:
                    input_ids = batch['input_ids'].to(self.device)
                    attention_mask = batch['attention_mask'].to(self.device)
                    labels = batch['label'].to(self.device)
                    outputs = self.model(input_ids, attention_mask)
                else:
                    texts = batch['text'].to(self.device)
                    labels = batch['label'].to(self.device)
                    outputs = self.model(texts)
                
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
                if self.is_multilabel:
                    probs = torch.sigmoid(outputs)
                    preds = (probs > 0.5).float()
                    correct += (preds == labels).sum().item()
                    total += labels.numel()
                    all_preds.extend(preds.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                else:
                    probs = torch.softmax(outputs, dim=1)
                    _, predicted = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
                    all_preds.extend(predicted.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
        
        avg_loss = total_loss / len(data_loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy, all_preds, all_labels, all_probs
    
    def train(self, train_loader, val_loader, num_epochs):
        """训练模型"""
        print(f"\n开始训练，共{num_epochs}个epoch...")
        print(f"设备: {self.device}")
        
        if self.scheduler is None:
            num_training_steps = len(train_loader) * num_epochs
            scheduler_type = self.config.get('scheduler', {}).get('type', 'linear')
            self.setup_scheduler(num_training_steps, scheduler_type)
        
        for epoch in range(self.start_epoch, num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 60)
            
            train_loss, train_acc = self.train_epoch(train_loader, epoch + 1)
            val_loss, val_acc, _, _, _ = self.evaluate(val_loader, 'Validation')
            
            if self.scheduler and isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/train', train_acc, epoch)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch)
                self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.2e}")
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = {
                    k: v.cpu() for k, v in self.model.state_dict().items()
                }
                print(f"*** 新最佳模型，验证准确率: {val_acc:.2f}% ***")
            
            if self.early_stopping and self.early_stopping(val_acc):
                print(f"早停，终止训练")
                break
        
        if self.best_model_state:
            self.model.load_state_dict({k: v.to(self.device) for k, v in self.best_model_state.items()})
        
        if self.writer:
            self.writer.close()
        
        print(f"\n训练完成！最佳验证准确率: {self.best_val_acc:.2f}%")
        return self.history
    
    def save_checkpoint(self, path, epoch, label2idx=None):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'label2idx': label2idx
        }
        torch.save(checkpoint, path)
        print(f"检查点已保存: {path}")
    
    def load_checkpoint(self, path):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint.get('scheduler_state_dict') and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.history = checkpoint.get('history', self.history)
        self.start_epoch = checkpoint.get('epoch', 0) + 1
        print(f"检查点已加载，从epoch {self.start_epoch} 继续训练")
        return checkpoint.get('label2idx', None)


class HyperparameterOptimizer:
    """超参数自动调优"""
    
    def __init__(self, model_creator, data_loaders, device, n_trials=50, timeout=3600):
        self.model_creator = model_creator
        self.train_loader, self.val_loader = data_loaders
        self.device = device
        self.n_trials = n_trials
        self.timeout = timeout
        self.best_params = None
        
    def objective(self, trial):
        lr = trial.suggest_float('lr', 1e-5, 1e-3, log=True)
        batch_size = trial.suggest_categorical('batch_size', [8, 16, 32])
        dropout = trial.suggest_float('dropout', 0.1, 0.6)
        
        model = self.model_creator(trial)
        model = model.to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(model.parameters(), lr=lr)
        
        trainer = EnhancedTrainer(model, self.device, {'learning_rate': lr})
        
        for epoch in range(5):
            trainer.train_epoch(self.train_loader, epoch)
            val_loss, val_acc, _, _, _ = trainer.evaluate(self.val_loader)
        
        return val_acc
    
    def optimize(self):
        study = optuna.create_study(direction='maximize')
        study.optimize(self.objective, n_trials=self.n_trials, timeout=self.timeout)
        
        print("\n最佳超参数:")
        for key, value in study.best_params.items():
            print(f"  {key}: {value}")
        
        self.best_params = study.best_params
        return self.best_params
