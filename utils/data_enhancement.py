# -*- coding: utf-8 -*-
"""
数据增强模块
包括：同义词替换、回译增强、随机删除/插入、数据清洗、多格式数据导入
"""

import os
import re
import json
import random
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import jieba
from jieba import posseg


class SynonymReplacer:
    """同义词替换器"""
    
    def __init__(self, synonym_dict_path: Optional[str] = None):
        self.synonym_dict = {}
        self.default_synonyms = {
            '好': ['优秀', '良好', '出色', '棒', '不错'],
            '坏': ['糟糕', '差', '恶劣', '不好'],
            '大': ['巨大', '庞大', '很大', '相当大'],
            '小': ['微小', '细小', '很小', '迷你'],
            '快': ['迅速', '快速', '飞快', '急速'],
            '慢': ['缓慢', '迟缓', '慢吞吞'],
            '高兴': ['开心', '快乐', '愉快', '喜悦'],
            '难过': ['伤心', '悲伤', '痛苦', '忧伤'],
            '重要': ['关键', '重大', '主要', '首要'],
            '很多': ['大量', '许多', '众多', '丰富'],
        }
        
        if synonym_dict_path and os.path.exists(synonym_dict_path):
            self.load_synonym_dict(synonym_dict_path)
        else:
            self.synonym_dict = self.default_synonyms
    
    def load_synonym_dict(self, path: str):
        """加载同义词词典"""
        with open(path, 'r', encoding='utf-8') as f:
            self.synonym_dict = json.load(f)
    
    def replace(self, text: str, replace_ratio: float = 0.3) -> str:
        """
        同义词替换
        
        参数:
            text: 输入文本
            replace_ratio: 替换比例
        
        返回:
            替换后的文本
        """
        words = list(jieba.cut(text))
        n = max(1, int(len(words) * replace_ratio))
        
        # 找到可以替换的词
        replaceable_indices = []
        for i, word in enumerate(words):
            if word in self.synonym_dict and len(word) > 1:
                replaceable_indices.append(i)
        
        if not replaceable_indices:
            return text
        
        # 随机选择要替换的词
        indices_to_replace = random.sample(
            replaceable_indices, 
            min(n, len(replaceable_indices))
        )
        
        # 执行替换
        for idx in indices_to_replace:
            word = words[idx]
            synonyms = self.synonym_dict[word]
            words[idx] = random.choice(synonyms)
        
        return ''.join(words)


class BackTranslation:
    """回译增强（模拟实现）"""
    
    def __init__(self):
        # 简化的翻译映射表（实际应用需要调用翻译API）
        self.translation_patterns = {
            '的': ['之', '的'],
            '了': ['已', '了', '过'],
            '是': ['为', '乃', '系'],
            '在': ['于', '在'],
            '和': ['与', '及', '以及', '和'],
            '对': ['对于', '关于', '对'],
            '进行': ['开展', '实施', '加以', '进行'],
            '表示': ['称', '指出', '认为', '表示'],
            '认为': ['以为', '觉得', '相信', '认为'],
            '发展': ['进展', '进步', '成长', '发展'],
        }
    
    def augment(self, text: str, num_variations: int = 1) -> List[str]:
        """
        生成回译变体
        
        参数:
            text: 输入文本
            num_variations: 生成变体数量
        
        返回:
            变体文本列表
        """
        variations = []
        words = list(jieba.cut(text))
        
        for _ in range(num_variations):
            new_words = words.copy()
            # 随机替换部分虚词和常用词
            for i, word in enumerate(new_words):
                if word in self.translation_patterns and random.random() < 0.3:
                    new_words[i] = random.choice(self.translation_patterns[word])
            
            # 随机调整部分短语的顺序
            if len(new_words) > 5 and random.random() < 0.3:
                start = random.randint(0, len(new_words) - 3)
                end = min(start + 3, len(new_words))
                new_words[start:end] = reversed(new_words[start:end])
            
            variations.append(''.join(new_words))
        
        return variations


class RandomAugmenter:
    """随机数据增强"""
    
    def __init__(self):
        self.stopwords = set(['的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'])
    
    def random_delete(self, text: str, delete_ratio: float = 0.1) -> str:
        """随机删除词语"""
        words = list(jieba.cut(text))
        if len(words) <= 3:
            return text
        
        # 保留非停用词的概率更高
        new_words = []
        for word in words:
            if word in self.stopwords and random.random() < delete_ratio:
                continue
            elif random.random() < delete_ratio * 0.3:
                continue
            new_words.append(word)
        
        return ''.join(new_words) if new_words else text
    
    def random_insert(self, text: str, insert_ratio: float = 0.1) -> str:
        """随机插入同义词"""
        words = list(jieba.cut(text))
        n = max(1, int(len(words) * insert_ratio))
        
        # 简单的同义词插入
        synonyms = ['非常', '特别', '十分', '相当', '很']
        
        for _ in range(n):
            idx = random.randint(0, len(words))
            word_to_insert = random.choice(synonyms)
            words.insert(idx, word_to_insert)
        
        return ''.join(words)
    
    def random_swap(self, text: str, swap_ratio: float = 0.1) -> str:
        """随机交换词语位置"""
        words = list(jieba.cut(text))
        n = max(1, int(len(words) * swap_ratio))
        
        for _ in range(n):
            if len(words) < 2:
                break
            idx1, idx2 = random.sample(range(len(words)), 2)
            words[idx1], words[idx2] = words[idx2], words[idx1]
        
        return ''.join(words)


class DataCleaner:
    """数据清洗器"""
    
    def __init__(self):
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        self.html_pattern = re.compile(r'<[^>]+>')
        self.special_chars_pattern = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？、；：""''（）【】《》]+')
    
    def clean_text(self, text: str) -> str:
        """清洗文本"""
        if not isinstance(text, str):
            return ''
        
        # 去除URL
        text = self.url_pattern.sub('', text)
        # 去除邮箱
        text = self.email_pattern.sub('', text)
        # 去除HTML标签
        text = self.html_pattern.sub('', text)
        # 去除特殊字符，保留中文标点
        text = self.special_chars_pattern.sub(' ', text)
        # 去除多余空格
        text = ' '.join(text.split())
        # 去除重复标点
        text = re.sub(r'([，。！？、；：])\1+', r'\1', text)
        
        return text.strip()
    
    def detect_quality_issues(self, text: str) -> Dict[str, any]:
        """检测文本质量问题"""
        issues = {
            'is_empty': False,
            'too_short': False,
            'too_long': False,
            'has_garbled': False,
            'is_duplicated': False,
            'score': 1.0
        }
        
        if not text or len(text.strip()) == 0:
            issues['is_empty'] = True
            issues['score'] = 0.0
            return issues
        
        # 检查长度
        text_len = len(text)
        if text_len < 10:
            issues['too_short'] = True
            issues['score'] -= 0.3
        elif text_len > 2000:
            issues['too_long'] = True
            issues['score'] -= 0.1
        
        # 检查乱码（简化检查）
        garbled_chars = len(re.findall(r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？、；：""''（）【】《》]', text))
        if garbled_chars / text_len > 0.1:
            issues['has_garbled'] = True
            issues['score'] -= 0.3
        
        # 检查重复字符
        repeated_chars = len(re.findall(r'(.)\1{4,}', text))
        if repeated_chars > 0:
            issues['is_duplicated'] = True
            issues['score'] -= 0.2
        
        issues['score'] = max(0.0, issues['score'])
        return issues


class MultiFormatDataLoader:
    """多格式数据加载器"""
    
    @staticmethod
    def load_csv(path: str, text_column: str = 'text', label_column: str = 'label', **kwargs) -> Tuple[List[str], List]:
        """加载CSV文件"""
        df = pd.read_csv(path, **kwargs)
        texts = df[text_column].astype(str).tolist()
        labels = df[label_column].tolist()
        return texts, labels
    
    @staticmethod
    def load_json(path: str, text_key: str = 'text', label_key: str = 'label') -> Tuple[List[str], List]:
        """加载JSON文件"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        texts = []
        labels = []
        
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    texts.append(str(item.get(text_key, '')))
                    labels.append(item.get(label_key))
                elif isinstance(item, str):
                    texts.append(item)
        elif isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, list):
                    for text in value:
                        texts.append(str(text))
                        labels.append(key)
        
        return texts, labels
    
    @staticmethod
    def load_excel(path: str, text_column: str = 'text', label_column: str = 'label', **kwargs) -> Tuple[List[str], List]:
        """加载Excel文件"""
        df = pd.read_excel(path, **kwargs)
        texts = df[text_column].astype(str).tolist()
        labels = df[label_column].tolist()
        return texts, labels
    
    @staticmethod
    def load_jsonl(path: str, text_key: str = 'text', label_key: str = 'label') -> Tuple[List[str], List]:
        """加载JSONL文件"""
        texts = []
        labels = []
        
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                texts.append(str(item.get(text_key, '')))
                labels.append(item.get(label_key))
        
        return texts, labels
    
    @classmethod
    def load(cls, path: str, **kwargs) -> Tuple[List[str], List]:
        """自动识别格式并加载"""
        ext = os.path.splitext(path)[1].lower()
        
        if ext == '.csv':
            return cls.load_csv(path, **kwargs)
        elif ext == '.json':
            return cls.load_json(path, **kwargs)
        elif ext in ['.xlsx', '.xls']:
            return cls.load_excel(path, **kwargs)
        elif ext == '.jsonl':
            return cls.load_jsonl(path, **kwargs)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")


class DataAugmenter:
    """数据增强主类"""
    
    def __init__(self, synonym_dict_path: Optional[str] = None):
        self.synonym_replacer = SynonymReplacer(synonym_dict_path)
        self.back_translation = BackTranslation()
        self.random_augmenter = RandomAugmenter()
        self.data_cleaner = DataCleaner()
        self.data_loader = MultiFormatDataLoader()
    
    def augment_text(self, text: str, 
                     synonym_replace: bool = True,
                     back_translate: bool = False,
                     random_delete: bool = False,
                     random_insert: bool = False,
                     random_swap: bool = False,
                     num_augmentations: int = 1) -> List[str]:
        """
        对单条文本进行增强
        
        参数:
            text: 输入文本
            synonym_replace: 是否使用同义词替换
            back_translate: 是否使用回译
            random_delete: 是否随机删除
            random_insert: 是否随机插入
            random_swap: 是否随机交换
            num_augmentations: 增强数量
        
        返回:
            增强后的文本列表
        """
        augmented = []
        
        for _ in range(num_augmentations):
            new_text = text
            
            if synonym_replace:
                new_text = self.synonym_replacer.replace(new_text)
            
            if back_translate:
                variations = self.back_translation.augment(new_text, num_variations=1)
                new_text = variations[0] if variations else new_text
            
            if random_delete:
                new_text = self.random_augmenter.random_delete(new_text)
            
            if random_insert:
                new_text = self.random_augmenter.random_insert(new_text)
            
            if random_swap:
                new_text = self.random_augmenter.random_swap(new_text)
            
            if new_text != text:
                augmented.append(new_text)
        
        return augmented
    
    def augment_dataset(self, texts: List[str], labels: List,
                        augment_factor: int = 2,
                        balance: bool = False,
                        **kwargs) -> Tuple[List[str], List]:
        """
        对整个数据集进行增强
        
        参数:
            texts: 文本列表
            labels: 标签列表
            augment_factor: 增强倍数
            balance: 是否平衡类别
        
        返回:
            增强后的文本和标签列表
        """
        augmented_texts = list(texts)
        augmented_labels = list(labels)
        
        if balance:
            # 统计每个类别的数量
            label_counts = defaultdict(int)
            for label in labels:
                label_counts[label] += 1
            
            max_count = max(label_counts.values())
            
            # 对每个类别进行增强以平衡数据
            for label in label_counts:
                label_texts = [t for t, l in zip(texts, labels) if l == label]
                needed = max_count - len(label_texts)
                
                while needed > 0:
                    for text in label_texts:
                        if needed <= 0:
                            break
                        aug_texts = self.augment_text(text, num_augmentations=1, **kwargs)
                        if aug_texts:
                            augmented_texts.extend(aug_texts)
                            augmented_labels.extend([label] * len(aug_texts))
                            needed -= len(aug_texts)
        else:
            # 统一增强
            for text, label in zip(texts, labels):
                aug_texts = self.augment_text(text, num_augmentations=augment_factor-1, **kwargs)
                augmented_texts.extend(aug_texts)
                augmented_labels.extend([label] * len(aug_texts))
        
        return augmented_texts, augmented_labels
    
    def clean_dataset(self, texts: List[str], labels: List,
                      min_quality_score: float = 0.5,
                      min_length: int = 10,
                      max_length: int = 1000) -> Tuple[List[str], List]:
        """
        清洗数据集
        
        参数:
            texts: 文本列表
            labels: 标签列表
            min_quality_score: 最低质量分数
            min_length: 最小长度
            max_length: 最大长度
        
        返回:
            清洗后的文本和标签列表
        """
        cleaned_texts = []
        cleaned_labels = []
        
        for text, label in zip(texts, labels):
            # 清洗文本
            cleaned_text = self.data_cleaner.clean_text(text)
            
            # 质量检测
            quality = self.data_cleaner.detect_quality_issues(cleaned_text)
            
            # 过滤条件
            if quality['score'] < min_quality_score:
                continue
            if quality['is_empty'] or quality['too_short']:
                continue
            if len(cleaned_text) < min_length or len(cleaned_text) > max_length:
                continue
            
            cleaned_texts.append(cleaned_text)
            cleaned_labels.append(label)
        
        return cleaned_texts, cleaned_labels


# 扩展的类别配置
EXTENDED_CATEGORIES = [
    '政治', '科技', '体育', '娱乐', '财经',  # 原有类别
    '房产', '教育', '健康', '汽车', '旅游',  # 新增类别
    '军事', '文化', '社会', '国际', '游戏',
]


# 类别样本模板（用于生成更多类别的数据）
CATEGORY_TEMPLATES = {
    '房产': [
        "{city}房价{verb}，{area}地区均价达到{price}元/平米",
        "{company}推出新楼盘，位于{district}核心地段",
        "{policy}政策出台，对房地产市场产生{impact}",
        "{city}租房市场{verb}，月租金平均{price}元",
        "{area}二手房交易量{verb}，业主{attitude}",
    ],
    '教育': [
        "{school}宣布{policy}，引发家长{reaction}",
        "{exam}成绩公布，{city}考生{result}",
        "教育部发布{policy}，{impact}教育行业",
        "{school}开展{activity}，培养学生{ability}",
        "{city}新增{number}所{level}学校，缓解入学压力",
    ],
    '健康': [
        "{disease}发病率{verb}，专家提醒{advice}",
        "{food}被证实具有{effect}，{group}人群适合食用",
        "{hospital}成功完成{operation}，患者{result}",
        "{season}养生要注意{point}，{advice}",
        "{research}研究发现{result}，对{disease}治疗有突破",
    ],
    '汽车': [
        "{brand}发布新款{model}，售价{price}万元起",
        "{city}新能源汽车销量{verb}，市场占有率达{percent}%",
        "{company}宣布{plan}，未来{time}将{action}",
        "{type}汽车{feature}，受到{group}消费者青睐",
        "{policy}政策实施，{impact}汽车市场",
    ],
    '旅游': [
        "{city}成为{season}热门旅游目的地，接待游客{number}万人次",
        "{attraction}推出{activity}，游客{reaction}",
        "{holiday}假期旅游市场{verb}，收入达{amount}亿元",
        "{country}对中国游客{policy}，{impact}出境游",
        "{type}旅游受到{group}欢迎，{feature}是主要原因",
    ],
}
