# -*- coding: utf-8 -*-
"""
高级训练模块
包括：分布式训练、超参数调优、早停策略、断点续训、TensorBoard可视化
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
from typing import Dict, List, Optional, Callable, Any
import warnings


class EarlyStopping:
    """早停策略"""
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0, 
                 mode: str = 'max', verbose: bool = True):
        """
        参数:
            patience: 容忍轮数
            min_delta: 最小改善幅度
            mode: 'max' 或 'min'，表示监控指标是越大越好还是越小越好
            verbose: 是否打印信息
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'max':
            self.is_better = lambda score, best: score > best + min_delta
        else:
            self.is_better = lambda score, best: score < best - min_delta
    
    def __call__(self, score: float) -> bool:
        """
        检查是否应该早停
        
        参数:
            score: 当前指标值
        
        返回:
            是否应该早停
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            if self.verbose:
                print(f"验证指标改善到 {score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"早停计数: {self.counter}/{self.patience}")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"早停触发！最佳指标: {self.best_score:.4f}")
        
        return self.early_stop


class LearningRateScheduler:
    """学习率调度器"""
    
    def __init__(self, optimizer: optim.Optimizer, mode: str = 'plateau',
                 patience: int = 3, factor: float = 0.5, min_lr: float = 1e-6,
                 warmup_epochs: int = 0, base_lr: float = 0.001):
        """
        参数:
            optimizer: 优化器
            mode: 调度模式 ('plateau', 'step', 'cosine', 'exponential', 'warmup')
            patience: 容忍轮数（用于plateau模式）
            factor: 学习率衰减因子
            min_lr: 最小学习率
            warmup_epochs: 预热轮数
            base_lr: 基础学习率
        """
        self.optimizer = optimizer
        self.mode = mode
        self.patience = patience
        self.factor = factor
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs
        self.base_lr = base_lr
        self.num_bad_epochs = 0
        self.best_score = None
        self.current_epoch = 0
        
        if mode == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='max', factor=factor, patience=patience, 
                verbose=True, min_lr=min_lr
            )
        elif mode == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=patience, gamma=factor
            )
        elif mode == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=patience * 2, eta_min=min_lr
            )
        elif mode == 'exponential':
            self.scheduler = optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=factor
            )
        else:
            self.scheduler = None
    
    def step(self, metric: Optional[float] = None):
        """更新学习率"""
        self.current_epoch += 1
        
        # Warmup阶段
        if self.current_epoch <= self.warmup_epochs:
            lr = self.base_lr * (self.current_epoch / self.warmup_epochs)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return
        
        # 正常调度
        if self.mode == 'plateau' and metric is not None:
            self.scheduler.step(metric)
        elif self.scheduler is not None:
            self.scheduler.step()
    
    def get_lr(self) -> float:
        """获取当前学习率"""
        return self.optimizer.param_groups[0]['lr']


class CheckpointManager:
    """检查点管理器（支持断点续训）"""
    
    def __init__(self, checkpoint_dir: str, keep_last_n: int = 3):
        """
        参数:
            checkpoint_dir: 检查点保存目录
            keep_last_n: 保留最近的n个检查点
        """
        self.checkpoint_dir = checkpoint_dir
        self.keep_last_n = keep_last_n
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.best_model_path = os.path.join(checkpoint_dir, 'best_model.pth')
        self.latest_checkpoint_path = os.path.join(checkpoint_dir, 'latest_checkpoint.pth')
    
    def save_checkpoint(self, epoch: int, model: nn.Module, optimizer: optim.Optimizer,
                        scheduler: Optional[Any], history: Dict, best_metric: float,
                        is_best: bool = False):
        """
        保存检查点
        
        参数:
            epoch: 当前轮数
            model: 模型
            optimizer: 优化器
            scheduler: 学习率调度器
            history: 训练历史
            best_metric: 最佳指标
            is_best: 是否为最佳模型
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'history': history,
            'best_metric': best_metric,
        }
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict() if hasattr(scheduler, 'state_dict') else None
        
        # 保存最新检查点
        torch.save(checkpoint, self.latest_checkpoint_path)
        
        # 保存最佳模型
        if is_best:
            torch.save(checkpoint, self.best_model_path)
            print(f"最佳模型已保存到: {self.best_model_path}")
        
        # 保存定期检查点
        periodic_path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, periodic_path)
        
        # 清理旧检查点
        self._cleanup_old_checkpoints()
    
    def load_checkpoint(self, model: nn.Module, optimizer: Optional[optim.Optimizer] = None,
                        scheduler: Optional[Any] = None, checkpoint_path: Optional[str] = None) -> Dict:
        """
        加载检查点
        
        参数:
            model: 模型
            optimizer: 优化器（可选）
            scheduler: 学习率调度器（可选）
            checkpoint_path: 检查点路径（默认加载最新）
        
        返回:
            检查点信息
        """
        if checkpoint_path is None:
            checkpoint_path = self.latest_checkpoint_path
        
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"检查点不存在: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler is not None and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict'] is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"检查点已加载: {checkpoint_path}")
        print(f"从第 {checkpoint['epoch']} 轮继续训练")
        
        return checkpoint
    
    def _cleanup_old_checkpoints(self):
        """清理旧检查点"""
        checkpoints = [f for f in os.listdir(self.checkpoint_dir) 
                      if f.startswith('checkpoint_epoch_') and f.endswith('.pth')]
        checkpoints.sort(key=lambda x: int(x.split('_')[-1].split('.')[0]))
        
        # 删除旧的检查点
        while len(checkpoints) > self.keep_last_n:
            old_checkpoint = os.path.join(self.checkpoint_dir, checkpoints.pop(0))
            os.remove(old_checkpoint)


class AdvancedTrainer:
    """高级训练器"""
    
    def __init__(self, model: nn.Module, device: torch.device, config: Dict,
                 use_tensorboard: bool = True, tensorboard_dir: str = 'runs'):
        """
        参数:
            model: 模型
            device: 设备
            config: 配置字典
            use_tensorboard: 是否使用TensorBoard
            tensorboard_dir: TensorBoard日志目录
        """
        self.model = model.to(device)
        self.device = device
        self.config = config
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 优化器
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.get('learning_rate', 0.001),
            weight_decay=config.get('weight_decay', 1e-5)
        )
        
        # 学习率调度器
        self.lr_scheduler = LearningRateScheduler(
            self.optimizer,
            mode=config.get('lr_scheduler', 'plateau'),
            patience=config.get('lr_patience', 3),
            factor=config.get('lr_factor', 0.5),
            min_lr=config.get('min_lr', 1e-6),
            warmup_epochs=config.get('warmup_epochs', 0),
            base_lr=config.get('learning_rate', 0.001)
        )
        
        # 早停
        self.early_stopping = EarlyStopping(
            patience=config.get('early_stopping_patience', 7),
            min_delta=config.get('early_stopping_delta', 0.0),
            mode='max',
            verbose=True
        )
        
        # 检查点管理器
        self.checkpoint_manager = CheckpointManager(
            config.get('checkpoint_dir', 'checkpoints'),
            keep_last_n=config.get('keep_last_n', 3)
        )
        
        # TensorBoard
        self.use_tensorboard = use_tensorboard
        if use_tensorboard:
            self.writer = SummaryWriter(tensorboard_dir)
        else:
            self.writer = None
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        self.best_val_acc = 0.0
        self.start_epoch = 0
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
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
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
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
    
    def evaluate(self, data_loader: DataLoader) -> Tuple[float, float]:
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in data_loader:
                texts = batch['text'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self.model(texts)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(data_loader)
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
              num_epochs: int, resume_from: Optional[str] = None) -> Dict:
        """
        训练模型
        
        参数:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 训练轮数
            resume_from: 从检查点恢复训练的路径
        
        返回:
            训练历史
        """
        # 从检查点恢复
        if resume_from is not None:
            checkpoint = self.checkpoint_manager.load_checkpoint(
                self.model, self.optimizer, self.lr_scheduler, resume_from
            )
            self.start_epoch = checkpoint['epoch'] + 1
            self.history = checkpoint['history']
            self.best_val_acc = checkpoint['best_metric']
        
        print(f"开始训练，共 {num_epochs} 轮")
        print(f"使用设备: {self.device}")
        
        for epoch in range(self.start_epoch, num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 60)
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # 验证
            val_loss, val_acc = self.evaluate(val_loader)
            
            # 更新学习率
            self.lr_scheduler.step(val_acc)
            current_lr = self.lr_scheduler.get_lr()
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rates'].append(current_lr)
            
            # 打印结果
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # TensorBoard记录
            if self.writer is not None:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/train', train_acc, epoch)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch)
                self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            
            # 保存检查点
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
            
            self.checkpoint_manager.save_checkpoint(
                epoch, self.model, self.optimizer, self.lr_scheduler,
                self.history, self.best_val_acc, is_best
            )
            
            # 早停检查
            if self.early_stopping(val_acc):
                print(f"\n早停触发，训练在第 {epoch + 1} 轮结束")
                break
        
        if self.writer is not None:
            self.writer.close()
        
        print(f"\n训练完成！最佳验证准确率: {self.best_val_acc:.2f}%")
        return self.history


class DistributedTrainer:
    """分布式训练器（简化版，使用DataParallel）"""
    
    def __init__(self, model: nn.Module, device_ids: Optional[List[int]] = None):
        """
        参数:
            model: 模型
            device_ids: GPU设备ID列表（None表示使用所有可用GPU）
        """
        self.device_ids = device_ids
        
        if device_ids is None:
            self.device_ids = list(range(torch.cuda.device_count()))
        
        if len(self.device_ids) > 1:
            print(f"使用 {len(self.device_ids)} 个GPU进行训练: {self.device_ids}")
            self.model = nn.DataParallel(model, device_ids=self.device_ids)
            self.device = torch.device(f'cuda:{self.device_ids[0]}')
        else:
            self.model = model
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = self.model.to(self.device)
    
    def get_model(self) -> nn.Module:
        """获取模型"""
        return self.model
    
    def get_device(self) -> torch.device:
        """获取设备"""
        return self.device


class HyperparameterTuner:
    """超参数调优器（简化版网格搜索）"""
    
    def __init__(self, model_class: type, config_space: Dict[str, List],
                 train_fn: Callable, eval_fn: Callable):
        """
        参数:
            model_class: 模型类
            config_space: 超参数搜索空间
            train_fn: 训练函数
            eval_fn: 评估函数
        """
        self.model_class = model_class
        self.config_space = config_space
        self.train_fn = train_fn
        self.eval_fn = eval_fn
        self.results = []
    
    def grid_search(self, train_loader: DataLoader, val_loader: DataLoader,
                    num_epochs: int = 5) -> Dict:
        """
        网格搜索
        
        参数:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            num_epochs: 每轮配置的训练轮数
        
        返回:
            最佳配置
        """
        from itertools import product
        
        # 生成所有配置组合
        keys = list(self.config_space.keys())
        values = list(self.config_space.values())
        combinations = list(product(*values))
        
        print(f"开始网格搜索，共 {len(combinations)} 种配置")
        
        best_score = 0.0
        best_config = None
        
        for i, combo in enumerate(combinations):
            config = dict(zip(keys, combo))
            print(f"\n配置 {i + 1}/{len(combinations)}: {config}")
            
            try:
                # 训练模型
                model = self.model_class(**config)
                self.train_fn(model, train_loader, val_loader, num_epochs)
                
                # 评估模型
                score = self.eval_fn(model, val_loader)
                
                result = {
                    'config': config,
                    'score': score
                }
                self.results.append(result)
                
                print(f"验证分数: {score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_config = config
                    print(f"发现新的最佳配置！")
                
            except Exception as e:
                print(f"配置失败: {e}")
                continue
        
        print(f"\n网格搜索完成！")
        print(f"最佳配置: {best_config}")
        print(f"最佳分数: {best_score:.4f}")
        
        return {
            'best_config': best_config,
            'best_score': best_score,
            'all_results': self.results
        }


def get_default_config() -> Dict:
    """获取默认配置"""
    return {
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'lr_scheduler': 'plateau',
        'lr_patience': 3,
        'lr_factor': 0.5,
        'min_lr': 1e-6,
        'warmup_epochs': 0,
        'early_stopping_patience': 7,
        'early_stopping_delta': 0.0,
        'checkpoint_dir': 'checkpoints',
        'keep_last_n': 3,
    }
