# -*- coding: utf-8 -*-
"""
数据清洗与质量检测模块
支持脏数据清洗、数据质量评估、异常检测
"""

import re
import jieba
from typing import List, Dict, Tuple, Optional
import pandas as pd
import numpy as np
from collections import Counter


class DataCleaner:
    """数据清洗器"""
    
    def __init__(self, min_text_length: int = 5, max_text_length: int = 1000,
                 min_word_count: int = 2):
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.min_word_count = min_word_count
        self.cleaning_stats = {}
    
    def remove_html_tags(self, text: str) -> str:
        """移除HTML标签"""
        clean = re.compile('<.*?>')
        return re.sub(clean, '', text)
    
    def remove_urls(self, text: str) -> str:
        """移除URL"""
        url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|'
            r'[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        return url_pattern.sub('', text)
    
    def remove_emails(self, text: str) -> str:
        """移除邮箱地址"""
        email_pattern = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+')
        return email_pattern.sub('', text)
    
    def remove_phone_numbers(self, text: str) -> str:
        """移除电话号码"""
        phone_pattern = re.compile(r'1[3-9]\d{9}')
        return phone_pattern.sub('', text)
    
    def remove_special_chars(self, text: str, keep_punct: bool = True) -> str:
        """移除特殊字符"""
        if keep_punct:
            pattern = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）\s]')
        else:
            pattern = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]')
        return pattern.sub('', text)
    
    def normalize_whitespace(self, text: str) -> str:
        """规范化空白字符"""
        return re.sub(r'\s+', ' ', text).strip()
    
    def remove_duplicates(self, text: str) -> str:
        """移除连续重复字符"""
        return re.sub(r'(.)\1{2,}', r'\1\1', text)
    
    def clean_text(self, text: str) -> str:
        """完整清洗流程"""
        if not isinstance(text, str):
            return ""
        
        text = self.remove_html_tags(text)
        text = self.remove_urls(text)
        text = self.remove_emails(text)
        text = self.remove_phone_numbers(text)
        text = self.remove_special_chars(text)
        text = self.remove_duplicates(text)
        text = self.normalize_whitespace(text)
        
        return text
    
    def clean_dataset(self, texts: List[str], labels: List[str]) -> Tuple[List[str], List[str]]:
        """清洗整个数据集"""
        cleaned_texts = []
        cleaned_labels = []
        
        for text, label in zip(texts, labels):
            cleaned = self.clean_text(text)
            if cleaned:
                cleaned_texts.append(cleaned)
                cleaned_labels.append(label)
        
        self.cleaning_stats['original_count'] = len(texts)
        self.cleaning_stats['cleaned_count'] = len(cleaned_texts)
        self.cleaning_stats['removed_count'] = len(texts) - len(cleaned_texts)
        
        return cleaned_texts, cleaned_labels


class DataQualityChecker:
    """数据质量检测器"""
    
    def __init__(self, min_text_length: int = 5, max_text_length: int = 1000,
                 min_word_count: int = 2):
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        self.min_word_count = min_word_count
    
    def check_text_length(self, text: str) -> Dict:
        """检查文本长度"""
        length = len(text)
        return {
            'length': length,
            'is_valid': self.min_text_length <= length <= self.max_text_length,
            'is_too_short': length < self.min_text_length,
            'is_too_long': length > self.max_text_length
        }
    
    def check_word_count(self, text: str) -> Dict:
        """检查词数"""
        words = jieba.lcut(text)
        word_count = len([w for w in words if w.strip()])
        return {
            'word_count': word_count,
            'is_valid': word_count >= self.min_word_count,
            'is_too_few': word_count < self.min_word_count
        }
    
    def check_chinese_ratio(self, text: str) -> Dict:
        """检查中文比例"""
        if not text:
            return {'chinese_ratio': 0, 'is_valid': False}
        
        chinese_chars = len(re.findall(r'[\u4e00-\u9fa5]', text))
        total_chars = len(re.sub(r'\s', '', text))
        ratio = chinese_chars / total_chars if total_chars > 0 else 0
        
        return {
            'chinese_ratio': ratio,
            'is_valid': ratio >= 0.3,
            'chinese_chars': chinese_chars,
            'total_chars': total_chars
        }
    
    def check_repetition(self, text: str, threshold: float = 0.5) -> Dict:
        """检查重复内容"""
        words = jieba.lcut(text)
        if not words:
            return {'repetition_ratio': 0, 'is_valid': True}
        
        word_counts = Counter(words)
        max_count = max(word_counts.values())
        repetition_ratio = max_count / len(words)
        
        return {
            'repetition_ratio': repetition_ratio,
            'is_valid': repetition_ratio < threshold,
            'most_common_word': word_counts.most_common(1)[0] if word_counts else None
        }
    
    def check_label_validity(self, label: str, valid_labels: List[str]) -> Dict:
        """检查标签有效性"""
        return {
            'label': label,
            'is_valid': label in valid_labels,
            'valid_labels': valid_labels
        }
    
    def check_sample(self, text: str, label: str, 
                     valid_labels: List[str] = None) -> Dict:
        """检查单个样本"""
        results = {
            'text': text,
            'label': label,
            'length_check': self.check_text_length(text),
            'word_check': self.check_word_count(text),
            'chinese_check': self.check_chinese_ratio(text),
            'repetition_check': self.check_repetition(text)
        }
        
        if valid_labels:
            results['label_check'] = self.check_label_validity(label, valid_labels)
        
        results['is_valid'] = all(
            check.get('is_valid', True) 
            for key, check in results.items() 
            if isinstance(check, dict) and 'is_valid' in check
        )
        
        return results
    
    def check_dataset(self, texts: List[str], labels: List[str]) -> Dict:
        """检查整个数据集"""
        valid_labels = list(set(labels))
        results = {
            'total_samples': len(texts),
            'valid_samples': 0,
            'invalid_samples': 0,
            'issues': [],
            'sample_results': []
        }
        
        for idx, (text, label) in enumerate(zip(texts, labels)):
            sample_result = self.check_sample(text, label, valid_labels)
            sample_result['index'] = idx
            results['sample_results'].append(sample_result)
            
            if sample_result['is_valid']:
                results['valid_samples'] += 1
            else:
                results['invalid_samples'] += 1
                issues = []
                for key, check in sample_result.items():
                    if isinstance(check, dict) and not check.get('is_valid', True):
                        issues.append(key)
                results['issues'].append({
                    'index': idx,
                    'text': text[:50] + '...' if len(text) > 50 else text,
                    'label': label,
                    'issues': issues
                })
        
        return results
    
    def generate_quality_report(self, check_results: Dict) -> str:
        """生成质量报告"""
        report = []
        report.append("=" * 60)
        report.append("数据质量检测报告")
        report.append("=" * 60)
        
        report.append(f"\n总样本数: {check_results['total_samples']}")
        report.append(f"有效样本数: {check_results['valid_samples']}")
        report.append(f"无效样本数: {check_results['invalid_samples']}")
        report.append(f"有效率: {check_results['valid_samples'] / check_results['total_samples'] * 100:.2f}%")
        
        if check_results['issues']:
            report.append(f"\n问题样本详情 (前10条):")
            report.append("-" * 60)
            for issue in check_results['issues'][:10]:
                report.append(f"索引: {issue['index']}")
                report.append(f"文本: {issue['text']}")
                report.append(f"标签: {issue['label']}")
                report.append(f"问题: {', '.join(issue['issues'])}")
                report.append("-" * 60)
        
        return "\n".join(report)


class DataValidator:
    """数据验证器"""
    
    def __init__(self):
        self.cleaner = DataCleaner()
        self.quality_checker = DataQualityChecker()
    
    def validate_and_clean(self, texts: List[str], labels: List[str],
                           auto_clean: bool = True) -> Tuple[List[str], List[str], Dict]:
        """验证并清洗数据"""
        original_count = len(texts)
        
        if auto_clean:
            texts, labels = self.cleaner.clean_dataset(texts, labels)
        
        quality_results = self.quality_checker.check_dataset(texts, labels)
        
        valid_texts = []
        valid_labels = []
        
        for sample_result in quality_results['sample_results']:
            if sample_result['is_valid']:
                valid_texts.append(sample_result['text'])
                valid_labels.append(sample_result['label'])
        
        stats = {
            'original_count': original_count,
            'cleaned_count': len(texts),
            'valid_count': len(valid_texts),
            'removed_count': original_count - len(valid_texts),
            'quality_results': quality_results
        }
        
        return valid_texts, valid_labels, stats
    
    def validate_file(self, file_path: str, text_col: str = 'text', 
                      label_col: str = 'label') -> Tuple[List[str], List[str], Dict]:
        """验证文件数据"""
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.json'):
            df = pd.read_json(file_path)
        elif file_path.endswith('.xlsx') or file_path.endswith('.xls'):
            df = pd.read_excel(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {file_path}")
        
        texts = df[text_col].tolist()
        labels = df[label_col].tolist()
        
        return self.validate_and_clean(texts, labels)


def detect_outliers(texts: List[str], labels: List[str], 
                    method: str = 'length') -> List[int]:
    """检测异常样本"""
    outlier_indices = []
    
    if method == 'length':
        lengths = [len(text) for text in texts]
        mean_len = np.mean(lengths)
        std_len = np.std(lengths)
        
        for idx, length in enumerate(lengths):
            if abs(length - mean_len) > 3 * std_len:
                outlier_indices.append(idx)
    
    return outlier_indices


def balance_dataset(texts: List[str], labels: List[str], 
                    strategy: str = 'oversample') -> Tuple[List[str], List[str]]:
    """平衡数据集"""
    label_counts = Counter(labels)
    
    if strategy == 'oversample':
        max_count = max(label_counts.values())
        balanced_texts = []
        balanced_labels = []
        
        for label in label_counts:
            label_texts = [t for t, l in zip(texts, labels) if l == label]
            label_texts_sampled = label_texts * (max_count // len(label_texts))
            label_texts_sampled += label_texts[:max_count - len(label_texts_sampled)]
            
            balanced_texts.extend(label_texts_sampled)
            balanced_labels.extend([label] * len(label_texts_sampled))
        
        return balanced_texts, balanced_labels
    
    elif strategy == 'undersample':
        min_count = min(label_counts.values())
        balanced_texts = []
        balanced_labels = []
        
        for label in label_counts:
            label_texts = [t for t, l in zip(texts, labels) if l == label]
            label_texts_sampled = label_texts[:min_count]
            
            balanced_texts.extend(label_texts_sampled)
            balanced_labels.extend([label] * len(label_texts_sampled))
        
        return balanced_texts, balanced_labels
    
    return texts, labels
