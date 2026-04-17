# -*- coding: utf-8 -*-
"""
模型解释与评估模块
包括：置信度校准、特征重要性、Grad-CAM可视化、错误分析、A/B测试
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from collections import defaultdict
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.calibration import calibration_curve
import jieba


class ConfidenceCalibrator:
    """置信度校准器"""
    
    def __init__(self, method: str = 'temperature'):
        """
        参数:
            method: 校准方法 ('temperature', 'isotonic', 'platt')
        """
        self.method = method
        self.temperature = 1.0
        self.is_fitted = False
    
    def fit(self, logits: torch.Tensor, labels: torch.Tensor):
        """
        拟合校准参数
        
        参数:
            logits: 模型输出 (N, C)
            labels: 真实标签 (N,)
        """
        if self.method == 'temperature':
            self._fit_temperature(logits, labels)
        self.is_fitted = True
    
    def _fit_temperature(self, logits: torch.Tensor, labels: torch.Tensor):
        """拟合温度缩放参数"""
        # 使用验证集优化温度参数
        temperature = nn.Parameter(torch.ones(1) * 1.5)
        optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
        
        def eval_loss():
            optimizer.zero_grad()
            scaled_logits = logits / temperature
            loss = F.cross_entropy(scaled_logits, labels)
            loss.backward()
            return loss
        
        optimizer.step(eval_loss)
        self.temperature = temperature.item()
    
    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """
        校准置信度
        
        参数:
            logits: 模型输出
        
        返回:
            校准后的概率
        """
        if self.method == 'temperature':
            scaled_logits = logits / self.temperature
            return F.softmax(scaled_logits, dim=1)
        return F.softmax(logits, dim=1)
    
    def plot_calibration_curve(self, logits: torch.Tensor, labels: torch.Tensor,
                               save_path: Optional[str] = None):
        """
        绘制校准曲线
        
        参数:
            logits: 模型输出
            labels: 真实标签
            save_path: 保存路径
        """
        # 原始概率
        probs_before = F.softmax(logits, dim=1)
        confidences_before, accuracies_before = self._compute_calibration(
            probs_before, labels
        )
        
        # 校准后概率
        probs_after = self.calibrate(logits)
        confidences_after, accuracies_after = self._compute_calibration(
            probs_after, labels
        )
        
        # 绘制
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # 校准前
        axes[0].plot(confidences_before, accuracies_before, 's-', label='Model')
        axes[0].plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
        axes[0].set_xlabel('Confidence')
        axes[0].set_ylabel('Accuracy')
        axes[0].set_title('Before Calibration')
        axes[0].legend()
        axes[0].grid(True)
        
        # 校准后
        axes[1].plot(confidences_after, accuracies_after, 's-', label='Model', color='green')
        axes[1].plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated')
        axes[1].set_xlabel('Confidence')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('After Calibration')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"校准曲线已保存到: {save_path}")
        
        plt.show()
    
    def _compute_calibration(self, probs: torch.Tensor, labels: torch.Tensor,
                             n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """计算校准曲线数据"""
        confidences, predictions = torch.max(probs, dim=1)
        accuracies = (predictions == labels).float()
        
        confidences = confidences.cpu().numpy()
        accuracies = accuracies.cpu().numpy()
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        bin_confidences = []
        bin_accuracies = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = accuracies[in_bin].mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                bin_confidences.append(avg_confidence_in_bin)
                bin_accuracies.append(accuracy_in_bin)
            else:
                bin_confidences.append((bin_lower + bin_upper) / 2)
                bin_accuracies.append(0)
        
        return np.array(bin_confidences), np.array(bin_accuracies)


class FeatureImportanceAnalyzer:
    """特征重要性分析器"""
    
    def __init__(self, word2idx: Dict[str, int], idx2word: Dict[int, str]):
        """
        参数:
            word2idx: 词到索引的映射
            idx2word: 索引到词的映射
        """
        self.word2idx = word2idx
        self.idx2word = idx2word
    
    def analyze_embedding_importance(self, model: nn.Module, 
                                     class_idx: int) -> List[Tuple[str, float]]:
        """
        分析词嵌入对特定类别的重要性
        
        参数:
            model: 模型
            class_idx: 类别索引
        
        返回:
            (词, 重要性) 列表
        """
        # 获取输出层的权重
        if hasattr(model, 'fc'):
            weights = model.fc.weight.data[class_idx].cpu().numpy()
        else:
            return []
        
        # 获取嵌入层
        if hasattr(model, 'embedding'):
            embeddings = model.embedding.weight.data.cpu().numpy()
        else:
            return []
        
        # 计算每个词的重要性（权重与嵌入的点积）
        importances = []
        for idx in range(2, len(self.idx2word)):  # 跳过PAD和UNK
            word = self.idx2word.get(idx, '<UNK>')
            embedding = embeddings[idx]
            importance = np.abs(np.dot(weights, embedding))
            importances.append((word, importance))
        
        # 排序
        importances.sort(key=lambda x: x[1], reverse=True)
        return importances[:100]  # 返回前100个
    
    def get_top_words_per_class(self, model: nn.Module, 
                                class_names: List[str],
                                top_k: int = 10) -> Dict[str, List[Tuple[str, float]]]:
        """
        获取每个类别的Top关键词
        
        参数:
            model: 模型
            class_names: 类别名称列表
            top_k: 每个类别的关键词数量
        
        返回:
            类别到关键词的映射
        """
        results = {}
        for i, class_name in enumerate(class_names):
            important_words = self.analyze_embedding_importance(model, i)
            results[class_name] = important_words[:top_k]
        return results
    
    def plot_word_importance(self, model: nn.Module, class_name: str, 
                            class_idx: int, top_k: int = 20,
                            save_path: Optional[str] = None):
        """
        绘制词重要性图
        
        参数:
            model: 模型
            class_name: 类别名称
            class_idx: 类别索引
            top_k: 显示的词数量
            save_path: 保存路径
        """
        important_words = self.analyze_embedding_importance(model, class_idx)[:top_k]
        
        words = [w[0] for w in important_words]
        scores = [w[1] for w in important_words]
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(words)), scores, align='center')
        plt.yticks(range(len(words)), words)
        plt.xlabel('Importance Score')
        plt.title(f'Top {top_k} Important Words for Class: {class_name}')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"词重要性图已保存到: {save_path}")
        
        plt.show()


class GradCAMVisualizer:
    """Grad-CAM可视化器"""
    
    def __init__(self, model: nn.Module, target_layer: str = 'convs'):
        """
        参数:
            model: 模型
            target_layer: 目标层名称
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # 注册钩子
        self._register_hooks()
    
    def _register_hooks(self):
        """注册前向和后向钩子"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        # 找到目标层
        if hasattr(self.model, self.target_layer):
            layer = getattr(self.model, self.target_layer)
            if isinstance(layer, nn.ModuleList):
                # 如果是ModuleList，使用第一个模块
                layer[0].register_forward_hook(forward_hook)
                layer[0].register_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor: torch.Tensor, 
                     target_class: Optional[int] = None) -> np.ndarray:
        """
        生成Grad-CAM热力图
        
        参数:
            input_tensor: 输入张量 (1, seq_len)
            target_class: 目标类别（None表示使用预测类别）
        
        返回:
            热力图
        """
        self.model.eval()
        
        # 前向传播
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # 反向传播
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # 计算Grad-CAM
        if self.gradients is None or self.activations is None:
            return np.zeros(input_tensor.size(1))
        
        # 池化梯度
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2])
        
        # 加权激活
        for i in range(self.activations.size(1)):
            self.activations[:, i, :] *= pooled_gradients[i]
        
        heatmap = torch.mean(self.activations, dim=1).squeeze()
        heatmap = F.relu(heatmap)
        heatmap = heatmap / (heatmap.max() + 1e-8)
        
        return heatmap.cpu().numpy()
    
    def visualize(self, text: str, input_tensor: torch.Tensor, 
                  word2idx: Dict[str, int],
                  target_class: Optional[int] = None,
                  save_path: Optional[str] = None):
        """
        可视化Grad-CAM
        
        参数:
            text: 原始文本
            input_tensor: 输入张量
            word2idx: 词表
            target_class: 目标类别
            save_path: 保存路径
        """
        heatmap = self.generate_cam(input_tensor, target_class)
        
        # 分词
        words = list(jieba.cut(text))
        
        # 调整heatmap长度以匹配词数
        if len(heatmap) > len(words):
            heatmap = heatmap[:len(words)]
        else:
            heatmap = np.pad(heatmap, (0, len(words) - len(heatmap)), 'constant')
        
        # 绘制
        fig, ax = plt.subplots(figsize=(max(12, len(words) * 0.5), 3))
        
        colors = plt.cm.RdYlGn(heatmap)
        
        for i, (word, color) in enumerate(zip(words, colors)):
            ax.text(i * 0.1, 0.5, word, 
                   bbox=dict(boxstyle='round', facecolor=color, alpha=0.7),
                   ha='center', va='center', fontsize=12)
        
        ax.set_xlim(-0.1, len(words) * 0.1 + 0.1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title(f'Grad-CAM Visualization (Class: {target_class})')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Grad-CAM可视化已保存到: {save_path}")
        
        plt.show()


class ErrorAnalyzer:
    """错误分析器"""
    
    def __init__(self, class_names: List[str]):
        """
        参数:
            class_names: 类别名称列表
        """
        self.class_names = class_names
        self.errors = []
    
    def add_error(self, text: str, true_label: int, pred_label: int, 
                  confidence: float):
        """添加错误样本"""
        self.errors.append({
            'text': text,
            'true_label': true_label,
            'pred_label': pred_label,
            'confidence': confidence,
            'true_class': self.class_names[true_label],
            'pred_class': self.class_names[pred_label]
        })
    
    def analyze_errors(self) -> Dict[str, Any]:
        """
        分析错误
        
        返回:
            错误分析报告
        """
        if not self.errors:
            return {'error_count': 0}
        
        # 混淆矩阵
        y_true = [e['true_label'] for e in self.errors]
        y_pred = [e['pred_label'] for e in self.errors]
        cm = confusion_matrix(y_true, y_pred, labels=range(len(self.class_names)))
        
        # 最常见的错误类型
        error_types = defaultdict(int)
        for e in self.errors:
            error_type = f"{e['true_class']} -> {e['pred_class']}"
            error_types[error_type] += 1
        
        # 高置信度错误
        high_conf_errors = [e for e in self.errors if e['confidence'] > 0.8]
        
        # 按类别统计
        errors_by_class = defaultdict(list)
        for e in self.errors:
            errors_by_class[e['true_class']].append(e)
        
        return {
            'total_errors': len(self.errors),
            'error_rate': len(self.errors) / max(1, len(self.errors)),
            'confusion_matrix': cm,
            'most_common_errors': sorted(error_types.items(), key=lambda x: x[1], reverse=True)[:10],
            'high_confidence_errors': len(high_conf_errors),
            'errors_by_class': {k: len(v) for k, v in errors_by_class.items()},
            'sample_errors': self.errors[:20]  # 前20个错误样本
        }
    
    def generate_report(self, save_path: Optional[str] = None) -> str:
        """
        生成错误分析报告
        
        参数:
            save_path: 保存路径
        
        返回:
            报告文本
        """
        analysis = self.analyze_errors()
        
        report = []
        report.append("=" * 80)
        report.append("错误分析报告")
        report.append("=" * 80)
        report.append(f"\n总错误数: {analysis['total_errors']}")
        report.append(f"高置信度错误数 (>0.8): {analysis.get('high_confidence_errors', 0)}")
        
        report.append("\n【最常见的错误类型】")
        for error_type, count in analysis.get('most_common_errors', []):
            report.append(f"  {error_type}: {count} 次")
        
        report.append("\n【各类别错误数】")
        for class_name, count in analysis.get('errors_by_class', {}).items():
            report.append(f"  {class_name}: {count}")
        
        report.append("\n【示例错误】")
        for i, error in enumerate(analysis.get('sample_errors', [])[:10], 1):
            report.append(f"\n  错误 {i}:")
            report.append(f"    文本: {error['text'][:100]}...")
            report.append(f"    真实: {error['true_class']}")
            report.append(f"    预测: {error['pred_class']}")
            report.append(f"    置信度: {error['confidence']:.4f}")
        
        report.append("\n" + "=" * 80)
        
        report_text = '\n'.join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"错误分析报告已保存到: {save_path}")
        
        return report_text
    
    def plot_error_distribution(self, save_path: Optional[str] = None):
        """绘制错误分布图"""
        analysis = self.analyze_errors()
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 错误类型分布
        error_types = analysis.get('most_common_errors', [])[:10]
        if error_types:
            types, counts = zip(*error_types)
            axes[0].barh(range(len(types)), counts)
            axes[0].set_yticks(range(len(types)))
            axes[0].set_yticklabels(types, fontsize=8)
            axes[0].set_xlabel('Count')
            axes[0].set_title('Top Error Types')
            axes[0].invert_yaxis()
        
        # 各类别错误数
        errors_by_class = analysis.get('errors_by_class', {})
        if errors_by_class:
            classes = list(errors_by_class.keys())
            counts = list(errors_by_class.values())
            axes[1].bar(range(len(classes)), counts)
            axes[1].set_xticks(range(len(classes)))
            axes[1].set_xticklabels(classes, rotation=45, ha='right')
            axes[1].set_ylabel('Error Count')
            axes[1].set_title('Errors by True Class')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"错误分布图已保存到: {save_path}")
        
        plt.show()


class ABTestFramework:
    """A/B测试框架"""
    
    def __init__(self):
        self.results = {}
    
    def run_test(self, test_name: str, 
                 model_a: nn.Module, model_b: nn.Module,
                 test_loader: torch.utils.data.DataLoader,
                 device: torch.device,
                 metrics: List[str] = ['accuracy', 'f1']) -> Dict:
        """
        运行A/B测试
        
        参数:
            test_name: 测试名称
            model_a: 模型A
            model_b: 模型B
            test_loader: 测试数据
            device: 设备
            metrics: 评估指标
        
        返回:
            测试结果
        """
        print(f"\n运行A/B测试: {test_name}")
        print("-" * 60)
        
        # 评估模型A
        print("评估模型A...")
        results_a = self._evaluate_model(model_a, test_loader, device, metrics)
        
        # 评估模型B
        print("评估模型B...")
        results_b = self._evaluate_model(model_b, test_loader, device, metrics)
        
        # 比较结果
        comparison = {}
        for metric in metrics:
            diff = results_b[metric] - results_a[metric]
            improvement = (diff / results_a[metric] * 100) if results_a[metric] != 0 else 0
            comparison[metric] = {
                'model_a': results_a[metric],
                'model_b': results_b[metric],
                'difference': diff,
                'improvement_pct': improvement,
                'winner': 'B' if diff > 0 else 'A' if diff < 0 else 'Tie'
            }
        
        test_result = {
            'test_name': test_name,
            'model_a_results': results_a,
            'model_b_results': results_b,
            'comparison': comparison
        }
        
        self.results[test_name] = test_result
        
        # 打印结果
        self._print_test_results(test_result)
        
        return test_result
    
    def _evaluate_model(self, model: nn.Module, 
                        data_loader: torch.utils.data.DataLoader,
                        device: torch.device,
                        metrics: List[str]) -> Dict[str, float]:
        """评估单个模型"""
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in data_loader:
                texts = batch['text'].to(device)
                labels = batch['label'].to(device)
                
                outputs = model(texts)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        
        results = {}
        for metric in metrics:
            if metric == 'accuracy':
                results[metric] = accuracy_score(all_labels, all_preds)
            elif metric == 'f1':
                results[metric] = f1_score(all_labels, all_preds, average='macro', zero_division=0)
            elif metric == 'precision':
                results[metric] = precision_score(all_labels, all_preds, average='macro', zero_division=0)
            elif metric == 'recall':
                results[metric] = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        
        return results
    
    def _print_test_results(self, result: Dict):
        """打印测试结果"""
        print("\n测试结果:")
        print("-" * 60)
        
        for metric, comp in result['comparison'].items():
            print(f"\n{metric.upper()}:")
            print(f"  模型A: {comp['model_a']:.4f}")
            print(f"  模型B: {comp['model_b']:.4f}")
            print(f"  差异: {comp['difference']:.4f} ({comp['improvement_pct']:+.2f}%)")
            print(f"  优胜者: 模型{comp['winner']}")
        
        print("-" * 60)
    
    def generate_comparison_report(self, save_path: Optional[str] = None) -> str:
        """
        生成对比报告
        
        参数:
            save_path: 保存路径
        
        返回:
            报告文本
        """
        report = []
        report.append("=" * 80)
        report.append("A/B测试对比报告")
        report.append("=" * 80)
        
        for test_name, result in self.results.items():
            report.append(f"\n【{test_name}】")
            report.append("-" * 60)
            
            for metric, comp in result['comparison'].items():
                report.append(f"\n  {metric.upper()}:")
                report.append(f"    模型A: {comp['model_a']:.4f}")
                report.append(f"    模型B: {comp['model_b']:.4f}")
                report.append(f"    改进: {comp['improvement_pct']:+.2f}%")
                report.append(f"    优胜者: 模型{comp['winner']}")
        
        report.append("\n" + "=" * 80)
        
        report_text = '\n'.join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"对比报告已保存到: {save_path}")
        
        return report_text


class PerformanceDashboard:
    """性能对比仪表盘"""
    
    def __init__(self):
        self.model_results = {}
    
    def add_model_result(self, model_name: str, metrics: Dict[str, float]):
        """添加模型结果"""
        self.model_results[model_name] = metrics
    
    def plot_comparison(self, save_path: Optional[str] = None):
        """
        绘制模型对比图
        
        参数:
            save_path: 保存路径
        """
        if not self.model_results:
            print("没有模型结果可供比较")
            return
        
        # 准备数据
        models = list(self.model_results.keys())
        metric_names = list(self.model_results[models[0]].keys())
        
        n_metrics = len(metric_names)
        n_models = len(models)
        
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
        if n_metrics == 1:
            axes = [axes]
        
        for i, metric in enumerate(metric_names):
            values = [self.model_results[m][metric] for m in models]
            
            bars = axes[i].bar(range(n_models), values, color=plt.cm.Set3(np.linspace(0, 1, n_models)))
            axes[i].set_xticks(range(n_models))
            axes[i].set_xticklabels(models, rotation=45, ha='right')
            axes[i].set_ylabel(metric)
            axes[i].set_title(f'{metric} Comparison')
            axes[i].set_ylim(0, 1)
            
            # 添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height,
                           f'{value:.3f}',
                           ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"对比图已保存到: {save_path}")
        
        plt.show()
    
    def generate_summary_table(self) -> pd.DataFrame:
        """生成汇总表格"""
        import pandas as pd
        
        data = []
        for model_name, metrics in self.model_results.items():
            row = {'Model': model_name}
            row.update(metrics)
            data.append(row)
        
        df = pd.DataFrame(data)
        return df
