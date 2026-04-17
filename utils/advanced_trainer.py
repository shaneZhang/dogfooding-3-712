# -*- coding: utf-8 -*-
"""
高级训练器模块
支持早停策略、学习率调度、断点续训、TensorBoard可视化
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Optional, Tuple, List
from tqdm import tqdm
import numpy as np
import math

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class EarlyStopping:
    """早停策略"""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.001,
                 mode: str = 'max', verbose: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
        if mode == 'max':
            self.compare = lambda current, best: current > best + min_delta
        else:
            self.compare = lambda current, best: current < best - min_delta
    
    def __call__(self, score: float, epoch: int) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        if self.compare(score, self.best_score):
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            
            if self.verbose:
                print(f"早停计数器: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"早停触发！最佳epoch: {self.best_epoch}, 最佳分数: {self.best_score:.4f}")
                return True
        
        return False
    
    def reset(self):
        """重置早停状态"""
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0


class WarmupScheduler:
    """预热学习率调度器"""
    
    def __init__(self, optimizer, warmup_steps: int, 
                 base_scheduler: optim.lr_scheduler._LRScheduler = None):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.base_scheduler = base_scheduler
        self.current_step = 0
        
        self.base_lr = [group['lr'] for group in optimizer.param_groups]
    
    def step(self):
        """更新学习率"""
        self.current_step += 1
        
        if self.current_step <= self.warmup_steps:
            warmup_factor = self.current_step / self.warmup_steps
            for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lr):
                param_group['lr'] = base_lr * warmup_factor
        elif self.base_scheduler is not None:
            self.base_scheduler.step()
    
    def get_lr(self) -> List[float]:
        """获取当前学习率"""
        return [group['lr'] for group in self.optimizer.param_groups]


class CosineAnnealingWarmRestarts:
    """余弦退火重启学习率调度"""
    
    def __init__(self, optimizer, T_0: int, T_mult: int = 2,
                 eta_min: float = 1e-6):
        self.optimizer = optimizer
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        
        self.base_lr = [group['lr'] for group in optimizer.param_groups]
        self.current_epoch = 0
        self.T_cur = 0
        self.T_i = T_0
    
    def step(self):
        """更新学习率"""
        self.current_epoch += 1
        
        for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lr):
            param_group['lr'] = self.eta_min + (base_lr - self.eta_min) * \
                               (1 + math.cos(math.pi * self.T_cur / self.T_i)) / 2
        
        self.T_cur += 1
        
        if self.T_cur >= self.T_i:
            self.T_cur = 0
            self.T_i *= self.T_mult
    
    def get_lr(self) -> List[float]:
        """获取当前学习率"""
        return [group['lr'] for group in self.optimizer.param_groups]


class OneCycleLR:
    """One Cycle学习率策略"""
    
    def __init__(self, optimizer, max_lr: float, total_steps: int,
                 pct_start: float = 0.3, anneal_strategy: str = 'cos'):
        self.optimizer = optimizer
        self.max_lr = max_lr
        self.total_steps = total_steps
        self.pct_start = pct_start
        self.anneal_strategy = anneal_strategy
        
        self.current_step = 0
        self.step_up = int(total_steps * pct_start)
        
        self.base_lr = [group['lr'] for group in optimizer.param_groups]
        self.init_lr = [lr / 10 for lr in self.base_lr]
    
    def step(self):
        """更新学习率"""
        self.current_step += 1
        
        if self.current_step <= self.step_up:
            pct = self.current_step / self.step_up
            for param_group, init_lr in zip(self.optimizer.param_groups, self.init_lr):
                param_group['lr'] = init_lr + (self.max_lr - init_lr) * pct
        else:
            pct = (self.current_step - self.step_up) / (self.total_steps - self.step_up)
            for param_group, init_lr in zip(self.optimizer.param_groups, self.init_lr):
                param_group['lr'] = self.max_lr - (self.max_lr - init_lr) * pct
    
    def get_lr(self) -> List[float]:
        """获取当前学习率"""
        return [group['lr'] for group in self.optimizer.param_groups]


class AdvancedTrainer:
    """高级训练器"""
    
    def __init__(self, model, device, config: dict = None):
        self.model = model.to(device)
        self.device = device
        self.config = config or {}
        
        self.criterion = nn.CrossEntropyLoss()
        
        lr = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 1e-5)
        self.optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        
        self._setup_scheduler()
        
        patience = self.config.get('early_stopping_patience', 5)
        min_delta = self.config.get('early_stopping_min_delta', 0.001)
        self.early_stopping = EarlyStopping(patience=patience, min_delta=min_delta)
        
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': [],
            'lr': []
        }
        
        self.best_val_acc = 0.0
        self.best_model_path = None
        self.start_epoch = 0
        
        self._setup_tensorboard()
    
    def _setup_scheduler(self):
        """设置学习率调度器"""
        scheduler_type = self.config.get('lr_scheduler', 'reduce_on_plateau')
        warmup_steps = self.config.get('warmup_steps', 0)
        
        if scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.get('num_epochs', 20)
            )
        elif scheduler_type == 'cosine_warmup':
            base_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.get('num_epochs', 20)
            )
            self.scheduler = WarmupScheduler(self.optimizer, warmup_steps, base_scheduler)
        elif scheduler_type == 'one_cycle':
            total_steps = self.config.get('num_epochs', 20) * 100
            self.scheduler = OneCycleLR(
                self.optimizer, 
                max_lr=self.config.get('learning_rate', 0.001) * 10,
                total_steps=total_steps
            )
        elif scheduler_type == 'cosine_restart':
            self.scheduler = CosineAnnealingWarmRestarts(
                self.optimizer, T_0=10, T_mult=2
            )
        else:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='max', factor=0.5, patience=2
            )
        
        self.scheduler_type = scheduler_type
    
    def _setup_tensorboard(self):
        """设置TensorBoard"""
        self.writer = None
        if self.config.get('tensorboard_enable', True) and TENSORBOARD_AVAILABLE:
            log_dir = self.config.get('tensorboard_log_dir', 'runs')
            if not os.path.isabs(log_dir):
                log_dir = os.path.join(os.getcwd(), log_dir)
            os.makedirs(log_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir)
            print(f"TensorBoard日志目录: {log_dir}")
    
    def train_epoch(self, train_loader) -> Tuple[float, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc='Training')
        for batch in pbar:
            texts = batch['text'].to(self.device)
            labels = batch['label'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(texts)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            
            max_grad_norm = self.config.get('max_grad_norm', 1.0)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_grad_norm)
            
            self.optimizer.step()
            
            if self.scheduler_type in ['one_cycle', 'cosine_warmup']:
                self.scheduler.step()
            
            total_loss += loss.item()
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
    
    def evaluate(self, data_loader) -> Tuple[float, float, List, List]:
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Evaluating'):
                texts = batch['text'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(texts)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(data_loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy, all_preds, all_labels
    
    def train(self, train_loader, val_loader, num_epochs: int,
              checkpoint_path: str = None) -> Dict:
        """训练模型"""
        print(f"\n开始训练，共{num_epochs}个epoch...")
        print(f"设备: {self.device}")
        
        for epoch in range(self.start_epoch, num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc, _, _ = self.evaluate(val_loader)
            
            if self.scheduler_type == 'reduce_on_plateau':
                self.scheduler.step(val_acc)
            elif self.scheduler_type not in ['one_cycle', 'cosine_warmup']:
                self.scheduler.step()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/train', train_acc, epoch)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch)
                self.writer.add_scalar('Learning_rate', current_lr, epoch)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")
            
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                if checkpoint_path:
                    self.save_checkpoint(checkpoint_path, epoch)
                print(f"保存最佳模型，验证准确率: {val_acc:.2f}%")
            
            if self.early_stopping(val_acc, epoch):
                print(f"早停触发，停止训练")
                break
        
        if self.writer:
            self.writer.close()
        
        print(f"\n训练完成！最佳验证准确率: {self.best_val_acc:.2f}%")
        return self.history
    
    def save_checkpoint(self, path: str, epoch: int):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if hasattr(self.scheduler, 'state_dict') else None,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'early_stopping_counter': self.early_stopping.counter
        }
        
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(checkpoint, path)
        self.best_model_path = path
    
    def load_checkpoint(self, path: str) -> Dict:
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint.get('scheduler_state_dict') and hasattr(self.scheduler, 'load_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.history = checkpoint.get('history', self.history)
        
        if 'early_stopping_counter' in checkpoint:
            self.early_stopping.counter = checkpoint['early_stopping_counter']
        
        print(f"加载检查点: epoch {checkpoint['epoch']}, 最佳准确率: {self.best_val_acc:.2f}%")
        return checkpoint
    
    def resume_training(self, train_loader, val_loader, num_epochs: int,
                       checkpoint_path: str) -> Dict:
        """断点续训"""
        if os.path.exists(checkpoint_path):
            self.load_checkpoint(checkpoint_path)
            print(f"从epoch {self.start_epoch}继续训练")
        
        return self.train(train_loader, val_loader, num_epochs, checkpoint_path)


class GradientAccumulator:
    """梯度累积器"""
    
    def __init__(self, model, optimizer, accumulation_steps: int = 4):
        self.model = model
        self.optimizer = optimizer
        self.accumulation_steps = accumulation_steps
        self.step_count = 0
    
    def step(self, loss):
        """累积梯度并更新"""
        loss = loss / self.accumulation_steps
        loss.backward()
        
        self.step_count += 1
        
        if self.step_count % self.accumulation_steps == 0:
            self.optimizer.step()
            self.optimizer.zero_grad()
            return True
        
        return False
    
    def reset(self):
        """重置"""
        self.step_count = 0
        self.optimizer.zero_grad()


def create_advanced_trainer(model, device, config: dict = None) -> AdvancedTrainer:
    """创建高级训练器"""
    return AdvancedTrainer(model, device, config)
