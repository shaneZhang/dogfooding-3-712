# -*- coding: utf-8 -*-
"""
模型可解释性与评估模块
支持置信度校准、特征重要性、错误分析
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from collections import Counter, defaultdict
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


class ConfidenceCalibrator:
    """置信度校准器"""
    
    def __init__(self, method: str = 'temperature'):
        self.method = method
        self.temperature = 1.0
        self.calibrated = False
    
    def _temperature_scale(self, logits: torch.Tensor) -> torch.Tensor:
        """温度缩放"""
        return logits / self.temperature
    
    def fit(self, logits: torch.Tensor, labels: torch.Tensor):
        """拟合校准参数"""
        if self.method == 'temperature':
            self._fit_temperature(logits, labels)
        self.calibrated = True
    
    def _fit_temperature(self, logits: torch.Tensor, labels: torch.Tensor):
        """拟合温度参数"""
        temperature = nn.Parameter(torch.ones(1))
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
        
        def eval_loss():
            optimizer.zero_grad()
            scaled_logits = logits / temperature
            loss = criterion(scaled_logits, labels)
            loss.backward()
            return loss
        
        optimizer.step(eval_loss)
        self.temperature = temperature.item()
        print(f"校准温度: {self.temperature:.4f}")
    
    def calibrate(self, logits: torch.Tensor) -> torch.Tensor:
        """校准置信度"""
        if not self.calibrated:
            return torch.softmax(logits, dim=1)
        
        if self.method == 'temperature':
            scaled_logits = self._temperature_scale(logits)
            return torch.softmax(scaled_logits, dim=1)
        
        return torch.softmax(logits, dim=1)
    
    def evaluate_calibration(self, probs: np.ndarray, labels: np.ndarray,
                            n_bins: int = 10) -> Dict:
        """评估校准效果"""
        metrics = {}
        
        metrics['brier_score'] = brier_score_loss(labels, probs)
        
        prob_true, prob_pred = calibration_curve(labels, probs, n_bins=n_bins)
        metrics['calibration_curve'] = (prob_true, prob_pred)
        
        ece = self._expected_calibration_error(probs, labels, n_bins)
        metrics['ece'] = ece
        
        mce = self._maximum_calibration_error(probs, labels, n_bins)
        metrics['mce'] = mce
        
        return metrics
    
    def _expected_calibration_error(self, probs: np.ndarray, labels: np.ndarray,
                                    n_bins: int = 10) -> float:
        """计算期望校准误差"""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        
        for i in range(n_bins):
            in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i + 1])
            prop_in_bin = np.mean(in_bin)
            
            if prop_in_bin > 0:
                avg_confidence = np.mean(probs[in_bin])
                avg_accuracy = np.mean(labels[in_bin])
                ece += np.abs(avg_accuracy - avg_confidence) * prop_in_bin
        
        return ece
    
    def _maximum_calibration_error(self, probs: np.ndarray, labels: np.ndarray,
                                   n_bins: int = 10) -> float:
        """计算最大校准误差"""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        mce = 0.0
        
        for i in range(n_bins):
            in_bin = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i + 1])
            
            if np.sum(in_bin) > 0:
                avg_confidence = np.mean(probs[in_bin])
                avg_accuracy = np.mean(labels[in_bin])
                mce = max(mce, np.abs(avg_accuracy - avg_confidence))
        
        return mce
    
    def plot_calibration_curve(self, probs: np.ndarray, labels: np.ndarray,
                               save_path: str = None):
        """绘制校准曲线"""
        prob_true, prob_pred = calibration_curve(labels, probs, n_bins=10)
        
        plt.figure(figsize=(8, 6))
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly calibrated')
        plt.plot(prob_pred, prob_true, marker='o', label='Model')
        
        plt.xlabel('Mean predicted probability')
        plt.ylabel('Fraction of positives')
        plt.title('Calibration Curve')
        plt.legend()
        plt.grid(True)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class FeatureImportanceAnalyzer:
    """特征重要性分析器"""
    
    def __init__(self, model, text_processor, device: str = 'cpu'):
        self.model = model.to(device)
        self.model.eval()
        self.text_processor = text_processor
        self.device = device
    
    def analyze_gradient_importance(self, text: str) -> Dict:
        """基于梯度的特征重要性分析"""
        self.model.zero_grad()
        
        sequence = self.text_processor.text_to_sequence(text)
        input_tensor = torch.tensor([sequence], dtype=torch.long, device=self.device)
        input_tensor.requires_grad = True
        
        output = self.model(input_tensor)
        predicted_class = output.argmax(dim=1).item()
        
        output[0, predicted_class].backward()
        
        gradients = input_tensor.grad[0].abs().cpu().numpy()
        
        words = self.text_processor.tokenize(text)
        
        word_importance = {}
        for i, word in enumerate(words):
            if i < len(gradients):
                word_importance[word] = float(gradients[i])
        
        return {
            'text': text,
            'predicted_class': predicted_class,
            'word_importance': word_importance,
            'gradients': gradients.tolist()
        }
    
    def analyze_attention_weights(self, text: str, attention_layer=None) -> Dict:
        """分析注意力权重"""
        sequence = self.text_processor.text_to_sequence(text)
        input_tensor = torch.tensor([sequence], dtype=torch.long, device=self.device)
        
        attention_weights = None
        
        def hook_fn(module, input, output):
            nonlocal attention_weights
            if isinstance(output, tuple):
                attention_weights = output[1].cpu().numpy()
            else:
                attention_weights = output.cpu().numpy()
        
        if attention_layer is not None:
            hook = attention_layer.register_forward_hook(hook_fn)
        
        with torch.no_grad():
            output = self.model(input_tensor)
        
        if attention_layer is not None:
            hook.remove()
        
        words = self.text_processor.tokenize(text)
        
        return {
            'text': text,
            'attention_weights': attention_weights,
            'words': words
        }
    
    def occlusion_importance(self, text: str, window_size: int = 1) -> Dict:
        """遮挡法特征重要性"""
        words = self.text_processor.tokenize(text)
        sequence = self.text_processor.text_to_sequence(text)
        
        input_tensor = torch.tensor([sequence], dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            original_output = self.model(input_tensor)
            original_prob = torch.softmax(original_output, dim=1)
            original_class = original_prob.argmax().item()
            original_score = original_prob[0, original_class].item()
        
        importance_scores = []
        
        for i in range(len(words)):
            occluded_sequence = sequence.copy()
            
            for j in range(i, min(i + window_size, len(sequence))):
                occluded_sequence[j] = 0
            
            occluded_tensor = torch.tensor([occluded_sequence], dtype=torch.long, device=self.device)
            
            with torch.no_grad():
                occluded_output = self.model(occluded_tensor)
                occluded_prob = torch.softmax(occluded_output, dim=1)
                occluded_score = occluded_prob[0, original_class].item()
            
            importance = original_score - occluded_score
            importance_scores.append(importance)
        
        word_importance = {word: score for word, score in zip(words, importance_scores)}
        
        return {
            'text': text,
            'word_importance': word_importance,
            'importance_scores': importance_scores
        }
    
    def visualize_importance(self, text: str, importance_scores: Dict,
                            save_path: str = None):
        """可视化特征重要性"""
        words = list(importance_scores.keys())
        scores = list(importance_scores.values())
        
        plt.figure(figsize=(12, 6))
        colors = ['green' if s > 0 else 'red' for s in scores]
        plt.bar(range(len(words)), scores, color=colors)
        plt.xticks(range(len(words)), words, rotation=45, ha='right')
        plt.xlabel('Words')
        plt.ylabel('Importance Score')
        plt.title('Feature Importance')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


class ErrorAnalyzer:
    """错误分析器"""
    
    def __init__(self, label_names: List[str] = None):
        self.label_names = label_names or []
    
    def analyze_errors(self, texts: List[str], y_true: List[int], 
                      y_pred: List[int], y_prob: np.ndarray = None) -> Dict:
        """分析错误样本"""
        errors = []
        
        for i, (text, true_label, pred_label) in enumerate(zip(texts, y_true, y_pred)):
            if true_label != pred_label:
                error_info = {
                    'index': i,
                    'text': text,
                    'true_label': self.label_names[true_label] if self.label_names else true_label,
                    'pred_label': self.label_names[pred_label] if self.label_names else pred_label,
                    'true_label_id': true_label,
                    'pred_label_id': pred_label
                }
                
                if y_prob is not None:
                    error_info['pred_confidence'] = float(y_prob[i, pred_label])
                    error_info['true_confidence'] = float(y_prob[i, true_label])
                
                errors.append(error_info)
        
        error_patterns = self._analyze_error_patterns(errors)
        
        confusion_pairs = self._analyze_confusion_pairs(y_true, y_pred)
        
        return {
            'total_errors': len(errors),
            'error_rate': len(errors) / len(texts),
            'errors': errors,
            'error_patterns': error_patterns,
            'confusion_pairs': confusion_pairs
        }
    
    def _analyze_error_patterns(self, errors: List[Dict]) -> Dict:
        """分析错误模式"""
        true_label_counts = Counter(e['true_label'] for e in errors)
        pred_label_counts = Counter(e['pred_label'] for e in errors)
        
        true_to_pred = defaultdict(Counter)
        for e in errors:
            true_to_pred[e['true_label']][e['pred_label']] += 1
        
        return {
            'most_confused_true_labels': true_label_counts.most_common(5),
            'most_wrong_predictions': pred_label_counts.most_common(5),
            'confusion_matrix_by_label': {k: dict(v) for k, v in true_to_pred.items()}
        }
    
    def _analyze_confusion_pairs(self, y_true: List[int], y_pred: List[int]) -> List[Tuple]:
        """分析混淆对"""
        confusion_pairs = Counter()
        
        for true_label, pred_label in zip(y_true, y_pred):
            if true_label != pred_label:
                pair = tuple(sorted([true_label, pred_label]))
                confusion_pairs[pair] += 1
        
        return confusion_pairs.most_common(10)
    
    def generate_error_report(self, analysis: Dict, top_n: int = 20) -> str:
        """生成错误分析报告"""
        report = []
        report.append("=" * 60)
        report.append("错误分析报告")
        report.append("=" * 60)
        
        report.append(f"\n总错误数: {analysis['total_errors']}")
        report.append(f"错误率: {analysis['error_rate']:.2%}")
        
        report.append("\n【最常被错误分类的真实标签】")
        for label, count in analysis['error_patterns']['most_confused_true_labels']:
            report.append(f"  {label}: {count}次")
        
        report.append("\n【最常被错误预测的标签】")
        for label, count in analysis['error_patterns']['most_wrong_predictions']:
            report.append(f"  {label}: {count}次")
        
        report.append("\n【最常见的混淆对】")
        for (label1, label2), count in analysis['confusion_pairs']:
            name1 = self.label_names[label1] if self.label_names else label1
            name2 = self.label_names[label2] if self.label_names else label2
            report.append(f"  {name1} <-> {name2}: {count}次")
        
        report.append(f"\n【错误样本示例 (前{top_n}条)】")
        report.append("-" * 60)
        for error in analysis['errors'][:top_n]:
            report.append(f"文本: {error['text'][:100]}...")
            report.append(f"真实标签: {error['true_label']}, 预测标签: {error['pred_label']}")
            if 'pred_confidence' in error:
                report.append(f"预测置信度: {error['pred_confidence']:.4f}")
            report.append("-" * 60)
        
        return "\n".join(report)


class ModelComparator:
    """模型性能对比器"""
    
    def __init__(self):
        self.models_results = {}
    
    def add_model_result(self, model_name: str, metrics: Dict):
        """添加模型结果"""
        self.models_results[model_name] = metrics
    
    def compare_models(self) -> Dict:
        """对比模型性能"""
        comparison = {
            'accuracy': {},
            'f1_score': {},
            'precision': {},
            'recall': {},
            'inference_time': {}
        }
        
        for model_name, metrics in self.models_results.items():
            comparison['accuracy'][model_name] = metrics.get('accuracy', 0)
            comparison['f1_score'][model_name] = metrics.get('f1_macro', 0)
            comparison['precision'][model_name] = metrics.get('precision_macro', 0)
            comparison['recall'][model_name] = metrics.get('recall_macro', 0)
            comparison['inference_time'][model_name] = metrics.get('inference_time', 0)
        
        return comparison
    
    def plot_comparison(self, save_path: str = None):
        """绘制对比图"""
        if not self.models_results:
            print("没有模型结果可供对比")
            return
        
        metrics_names = ['accuracy', 'f1_score', 'precision', 'recall']
        model_names = list(self.models_results.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(metrics_names):
            ax = axes[idx]
            values = [self.models_results[m].get(metric.replace('_score', '_macro') if metric == 'f1_score' else metric, 0) 
                     for m in model_names]
            
            ax.bar(model_names, values)
            ax.set_title(metric.replace('_', ' ').title())
            ax.set_ylim(0, 1)
            ax.set_ylabel('Score')
            
            for i, v in enumerate(values):
                ax.text(i, v + 0.01, f'{v:.4f}', ha='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def generate_comparison_table(self) -> str:
        """生成对比表格"""
        lines = []
        lines.append("| Model | Accuracy | F1-Score | Precision | Recall |")
        lines.append("|-------|----------|----------|-----------|--------|")
        
        for model_name, metrics in self.models_results.items():
            acc = metrics.get('accuracy', 0)
            f1 = metrics.get('f1_macro', 0)
            prec = metrics.get('precision_macro', 0)
            rec = metrics.get('recall_macro', 0)
            
            lines.append(f"| {model_name} | {acc:.4f} | {f1:.4f} | {prec:.4f} | {rec:.4f} |")
        
        return "\n".join(lines)


class ABTestFramework:
    """A/B测试框架"""
    
    def __init__(self, model_a, model_b, device: str = 'cpu'):
        self.model_a = model_a.to(device)
        self.model_b = model_b.to(device)
        self.device = device
        
        self.results_a = []
        self.results_b = []
    
    def run_test(self, test_loader, metric: str = 'accuracy') -> Dict:
        """运行A/B测试"""
        self.model_a.eval()
        self.model_b.eval()
        
        correct_a = 0
        correct_b = 0
        total = 0
        
        with torch.no_grad():
            for batch in test_loader:
                texts = batch['text'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs_a = self.model_a(texts)
                outputs_b = self.model_b(texts)
                
                _, pred_a = torch.max(outputs_a, 1)
                _, pred_b = torch.max(outputs_b, 1)
                
                correct_a += (pred_a == labels).sum().item()
                correct_b += (pred_b == labels).sum().item()
                total += labels.size(0)
        
        acc_a = correct_a / total
        acc_b = correct_b / total
        
        improvement = (acc_b - acc_a) / acc_a * 100 if acc_a > 0 else 0
        
        return {
            'model_a_accuracy': acc_a,
            'model_b_accuracy': acc_b,
            'improvement': improvement,
            'winner': 'B' if acc_b > acc_a else 'A' if acc_a > acc_b else 'Tie'
        }
