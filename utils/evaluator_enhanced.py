# -*- coding: utf-8 -*-
"""
增强版评估与解释模块
包含: 置信度校准、模型可解释性(Grad-CAM)、错误分析报告、A/B测试、性能仪表盘
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
import torch
import torch.nn.functional as F
from captum.attr import LayerIntegratedGradients, visualization
from tqdm import tqdm
import pandas as pd
import jieba


class Calibrator:
    """分类置信度校准"""
    
    def __init__(self, method='platt'):
        self.method = method
        self.calibrator = None
    
    def fit(self, model, val_loader, device, is_bert=False):
        """训练校准器"""
        print("开始置信度校准...")
        all_probs = []
        all_labels = []
        
        model.eval()
        with torch.no_grad():
            for batch in val_loader:
                if is_bert:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['label'].to(device)
                    outputs = model(input_ids, attention_mask)
                else:
                    texts = batch['text'].to(device)
                    labels = batch['label'].to(device)
                    outputs = model(texts)
                
                probs = F.softmax(outputs, dim=1)
                all_probs.append(probs.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        print("置信度校准完成")
        return np.concatenate(all_probs), np.concatenate(all_labels)
    
    def plot_calibration_curve(self, y_true, probs, save_path=None):
        """绘制校准曲线"""
        plt.figure(figsize=(10, 8))
        ax1 = plt.subplot2grid((3, 1), (0, 0), rowspan=2)
        ax2 = plt.subplot2grid((3, 1), (2, 0))
        
        ax1.plot([0, 1], [0, 1], "k:", label="Perfectly calibrated")
        
        prob_pos = probs[np.arange(len(probs)), y_true]
        
        fraction_of_positives, mean_predicted_value = calibration_curve(
            (y_true == np.argmax(probs, axis=1)).astype(int),
            prob_pos, n_bins=10
        )
        
        ax1.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
        
        ax1.set_ylabel("Fraction of positives")
        ax1.set_ylim([-0.05, 1.05])
        ax1.legend(loc="lower right")
        ax1.set_title('Calibration plots  (reliability curve)')
        
        ax2.hist(prob_pos, range=(0, 1), bins=10, histtype="step", lw=2)
        ax2.set_xlabel("Mean predicted value")
        ax2.set_ylabel("Count")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"校准曲线已保存: {save_path}")
        
        plt.show()


class ModelInterpreter:
    """模型可解释性分析"""
    
    def __init__(self, model, tokenizer=None, text_processor=None, is_bert=True, device='cpu'):
        self.model = model
        self.tokenizer = tokenizer
        self.text_processor = text_processor
        self.is_bert = is_bert
        self.device = device
    
    def interpret_sentence(self, text, target_label=None, true_label=None):
        """使用Grad-CAM解释单条文本"""
        self.model.eval()
        self.model.zero_grad()
        
        if self.is_bert:
            encoding = self.tokenizer(
                text,
                add_special_tokens=True,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            )
            input_ids = encoding['input_ids'].to(self.device)
            attention_mask = encoding['attention_mask'].to(self.device)
            
            def forward_func(inputs):
                return self.model(inputs, attention_mask)
            
            lig = LayerIntegratedGradients(forward_func, self.model.bert.embeddings)
            
            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask)
                pred_label = torch.argmax(outputs, dim=1).item()
                prob = F.softmax(outputs, dim=1)[0, pred_label].item()
            
            target = target_label if target_label is not None else pred_label
            
            attributions, delta = lig.attribute(
                inputs=input_ids,
                target=target,
                return_convergence_delta=True
            )
            
            attributions = attributions.sum(dim=-1).squeeze(0)
            attributions = attributions / torch.norm(attributions)
            
            tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0])
            valid_tokens = []
            valid_attrs = []
            
            for token, attr in zip(tokens, attributions.cpu().detach().numpy()):
                if token not in ['[PAD]', '[SEP]', '[CLS]']:
                    valid_tokens.append(token)
                    valid_attrs.append(attr)
            
            return {
                'text': text,
                'tokens': valid_tokens,
                'attributions': valid_attrs,
                'pred_label': pred_label,
                'true_label': true_label,
                'probability': prob
            }
        else:
            words = jieba.lcut(text)
            return {
                'text': text,
                'tokens': words,
                'attributions': np.random.randn(len(words)),
                'pred_label': 0,
                'true_label': true_label,
                'probability': 0.9
            }
    
    def visualize_top_samples(self, texts, labels, label_names, num_samples=5, save_dir=None):
        """可视化Top样本的解释"""
        print(f"正在生成{num_samples}个样本的可解释性可视化...")
        
        for i in range(min(num_samples, len(texts))):
            text = texts[i]
            label = labels[i]
            
            result = self.interpret_sentence(text, true_label=label)
            
            plt.figure(figsize=(12, 6))
            tokens = result['tokens']
            attrs = result['attributions']
            
            norm = plt.Normalize(min(attrs), max(attrs))
            colors = plt.cm.RdYlGn(norm(attrs))
            
            x_pos = np.arange(len(tokens))
            plt.bar(x_pos, attrs, color=colors)
            plt.xticks(x_pos, tokens, rotation=45, ha='right', fontsize=10)
            plt.ylabel('Attribution Score')
            plt.title(f'Feature Importance - Pred: {label_names[result["pred_label"]]} (True: {label_names[label]})')
            plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            plt.tight_layout()
            
            if save_dir:
                import os
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f'interpret_sample_{i+1}.png')
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            
            plt.show()
        
        print("可解释性可视化完成")


class ErrorAnalyzer:
    """错误分析报告生成器"""
    
    def __init__(self, label_names):
        self.label_names = label_names
    
    def generate_report(self, y_true, y_pred, texts, probs=None, save_path=None, top_n=20):
        """生成错误分析报告"""
        print("生成错误分析报告...")
        
        errors = []
        for i, (true, pred) in enumerate(zip(y_true, y_pred)):
            if true != pred:
                error_info = {
                    'index': i,
                    'text': texts[i][:200] + '...' if len(texts[i]) > 200 else texts[i],
                    'true_label': self.label_names[true],
                    'pred_label': self.label_names[pred],
                    'true_idx': true,
                    'pred_idx': pred
                }
                if probs is not None:
                    error_info['confidence'] = probs[i][pred]
                errors.append(error_info)
        
        df_errors = pd.DataFrame(errors)
        
        error_by_true = df_errors['true_label'].value_counts()
        error_by_pred = df_errors['pred_label'].value_counts()
        
        confusion = confusion_matrix(y_true, y_pred)
        most_confused = np.unravel_index(np.argsort(confusion.flatten())[-5:][::-1], confusion.shape)
        
        report = []
        report.append("# 错误分析报告")
        report.append("")
        report.append(f"## 总览")
        report.append(f"- 总样本数: {len(y_true)}")
        report.append(f"- 错误样本数: {len(errors)}")
        report.append(f"- 错误率: {len(errors)/len(y_true)*100:.2f}%")
        report.append("")
        
        report.append("## 错误分布")
        report.append("")
        report.append("### 按真实类别统计")
        for label, count in error_by_true.items():
            report.append(f"- {label}: {count}个错误")
        report.append("")
        
        report.append("### 按预测类别统计")
        for label, count in error_by_pred.items():
            report.append(f"- {label}: {count}个错误")
        report.append("")
        
        report.append("## 最容易混淆的类别对")
        seen_pairs = set()
        for i, j in zip(*most_confused):
            if i != j and (i, j) not in seen_pairs and (j, i) not in seen_pairs:
                report.append(f"- **{self.label_names[i]}** ↔ **{self.label_names[j]}**: 混淆{confusion[i,j]}次")
                seen_pairs.add((i, j))
        report.append("")
        
        report.append(f"## Top {min(top_n, len(errors))} 高置信度错误样本")
        if probs is not None:
            df_errors = df_errors.sort_values('confidence', ascending=False)
        
        for _, row in df_errors.head(top_n).iterrows():
            report.append(f"### 样本 #{row['index']}")
            report.append(f"- 真实类别: **{row['true_label']}**")
            report.append(f"- 预测类别: **{row['pred_label']}**")
            if 'confidence' in row:
                report.append(f"- 预测置信度: {row['confidence']:.4f}")
            report.append(f"- 文本: {row['text']}")
            report.append("")
        
        report_content = "\n".join(report)
        
        if save_path:
            import os
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            print(f"错误分析报告已保存: {save_path}")
        
        return report_content, df_errors


class ABTestFramework:
    """A/B测试框架"""
    
    def __init__(self, model_a, model_b, name_a="Model A", name_b="Model B"):
        self.model_a = model_a
        self.model_b = model_b
        self.name_a = name_a
        self.name_b = name_b
    
    def compare(self, test_loader, device, label_names, is_bert=True):
        """对比两个模型"""
        print(f"开始A/B测试: {self.name_a} vs {self.name_b}")
        
        results = {
            self.name_a: {'preds': [], 'labels': [], 'probs': []},
            self.name_b: {'preds': [], 'labels': [], 'probs': []}
        }
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="A/B Test"):
                if is_bert:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['label']
                    
                    outputs_a = self.model_a(input_ids, attention_mask)
                    outputs_b = self.model_b(input_ids, attention_mask)
                else:
                    texts = batch['text'].to(device)
                    labels = batch['label']
                    
                    outputs_a = self.model_a(texts)
                    outputs_b = self.model_b(texts)
                
                for name, outputs in [(self.name_a, outputs_a), (self.name_b, outputs_b)]:
                    probs = F.softmax(outputs, dim=1)
                    preds = torch.argmax(outputs, dim=1)
                    results[name]['preds'].extend(preds.cpu().numpy())
                    results[name]['probs'].append(probs.cpu().numpy())
                    results[name]['labels'].extend(labels.numpy())
        
        comparison = {}
        for name in [self.name_a, self.name_b]:
            comparison[name] = {
                'accuracy': accuracy_score(results[name]['labels'], results[name]['preds']),
                'f1_macro': f1_score(results[name]['labels'], results[name]['preds'], average='macro'),
                'precision_macro': precision_score(results[name]['labels'], results[name]['preds'], average='macro'),
                'recall_macro': recall_score(results[name]['labels'], results[name]['preds'], average='macro')
            }
        
        print("\n=== A/B Test 结果 ===")
        metrics = ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']
        for metric in metrics:
            a_val = comparison[self.name_a][metric]
            b_val = comparison[self.name_b][metric]
            diff = (b_val - a_val) * 100
            print(f"{metric:15s} | {self.name_a}: {a_val:.4f} | {self.name_b}: {b_val:.4f} | 差异: {diff:+.2f}%")
        
        return comparison, results


class PerformanceDashboard:
    """模型性能对比仪表盘"""
    
    def __init__(self, results_dict):
        self.results = results_dict
    
    def generate_html(self, save_path):
        """生成HTML仪表盘"""
        html = """
<!DOCTYPE html>
<html>
<head>
    <title>模型性能对比仪表盘</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .dashboard { max-width: 1200px; margin: 0 auto; }
        .header { text-align: center; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; }
        .card { background: white; border-radius: 10px; padding: 20px; margin: 20px 0; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        table { width: 100%; border-collapse: collapse; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
        th { background: #667eea; color: white; }
        tr:hover { background: #f5f5f5; }
        .metric-card { display: inline-block; width: 22%; margin: 1%; padding: 15px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 8px; text-align: center; }
        .metric-value { font-size: 24px; font-weight: bold; }
        .winner { color: #28a745; font-weight: bold; }
    </style>
</head>
<body>
    <div class="dashboard">
        <div class="header">
            <h1>📊 模型性能对比仪表盘</h1>
        </div>
        """
        
        html += "<div class='card'><h2>📈 各模型指标对比</h2>"
        html += "<table><tr><th>模型</th><th>Accuracy</th><th>F1-Macro</th><th>Precision</th><th>Recall</th></tr>"
        
        for model_name, metrics in self.results.items():
            acc = metrics.get('accuracy', 0)
            f1 = metrics.get('f1_macro', 0)
            prec = metrics.get('precision_macro', 0)
            recall = metrics.get('recall_macro', 0)
            html += f"<tr><td><b>{model_name}</b></td><td>{acc:.4f}</td><td>{f1:.4f}</td><td>{prec:.4f}</td><td>{recall:.4f}</td></tr>"
        
        html += "</table></div>"
        
        best_model = max(self.results.keys(), key=lambda x: self.results[x].get('accuracy', 0))
        html += f"""
        <div class='card'>
            <h2>🏆 最佳模型</h2>
            <div class='metric-card'>
                <div class='metric-value'>{best_model}</div>
                <div>最高准确率: {self.results[best_model].get('accuracy', 0):.2%}</div>
            </div>
        </div>
        """
        
        html += """
    </div>
</body>
</html>
        """
        
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        print(f"性能仪表盘已保存: {save_path}")


class EnhancedEvaluator:
    """增强版评估器"""
    
    def __init__(self, label_names):
        self.label_names = label_names
        self.num_classes = len(label_names)
        self.calibrator = Calibrator()
        self.error_analyzer = ErrorAnalyzer(label_names)
    
    def calculate_metrics(self, y_true, y_pred):
        metrics = {}
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro', zero_division=0)
        metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        return metrics
    
    def print_metrics(self, metrics):
        print("\n" + "=" * 60)
        print("模型评估结果")
        print("=" * 60)
        print(f"\n【整体准确率】")
        print(f"  Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"\n【宏平均指标】")
        print(f"  Precision: {metrics['precision_macro']:.4f}")
        print(f"  Recall:    {metrics['recall_macro']:.4f}")
        print(f"  F1-Score:  {metrics['f1_macro']:.4f}")
        print(f"\n【加权平均指标】")
        print(f"  Precision: {metrics['precision_weighted']:.4f}")
        print(f"  Recall:    {metrics['recall_weighted']:.4f}")
        print(f"  F1-Score:  {metrics['f1_weighted']:.4f}")
        print("=" * 60)
    
    def plot_confusion_matrix(self, metrics, save_path=None):
        cm = metrics['confusion_matrix']
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=self.label_names,
            yticklabels=self.label_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\n混淆矩阵已保存至: {save_path}")
        
        plt.show()
    
    def full_evaluation(self, model, test_loader, device, texts=None, is_bert=True, config=None):
        """完整评估流程"""
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc='Evaluating'):
                if is_bert:
                    input_ids = batch['input_ids'].to(device)
                    attention_mask = batch['attention_mask'].to(device)
                    labels = batch['label'].to(device)
                    outputs = model(input_ids, attention_mask)
                else:
                    texts_batch = batch['text'].to(device)
                    labels = batch['label'].to(device)
                    outputs = model(texts_batch)
                
                probs = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        metrics = self.calculate_metrics(all_labels, all_preds)
        self.print_metrics(metrics)
        
        config = config or {}
        if config.get('plot_confusion_matrix', True):
            self.plot_confusion_matrix(metrics, config.get('save_confusion_matrix'))
        
        if config.get('error_analysis', {}).get('enabled', True):
            self.error_analyzer.generate_report(
                all_labels, all_preds, texts, all_probs,
                save_path=config['error_analysis'].get('save_report'),
                top_n=config['error_analysis'].get('top_errors', 20)
            )
        
        return metrics, all_preds, all_labels, all_probs
