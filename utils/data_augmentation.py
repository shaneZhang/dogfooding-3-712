# -*- coding: utf-8 -*-
"""
数据增强模块
支持同义词替换、随机删除、随机插入、回译增强
"""

import random
import re
import jieba
from typing import List, Tuple
import numpy as np

try:
    from translate import Translator
    TRANSLATE_AVAILABLE = True
except ImportError:
    TRANSLATE_AVAILABLE = False


class SynonymReplacer:
    """同义词替换器"""
    
    def __init__(self):
        self.synonym_dict = {
            '好': ['优秀', '出色', '棒', '佳', '良好'],
            '坏': ['差', '糟糕', '恶劣', '不良'],
            '大': ['巨大', '庞大', '宏大', '大型'],
            '小': ['微小', '细小', '小型', '袖珍'],
            '快': ['迅速', '快速', '飞快', '敏捷'],
            '慢': ['缓慢', '迟缓', '慢吞吞'],
            '高': ['高大', '崇高', '高级', '高端'],
            '低': ['低下', '低级', '矮小'],
            '多': ['众多', '许多', '大量', '丰富'],
            '少': ['稀少', '少量', '匮乏'],
            '新': ['新颖', '最新', '崭新', '全新'],
            '旧': ['陈旧', '老旧', '过时'],
            '重要': ['关键', '核心', '要紧', '紧要'],
            '美丽': ['漂亮', '好看', '美观', '秀丽'],
            '聪明': ['智慧', '机智', '聪慧', '精明'],
            '努力': ['勤奋', '刻苦', '用功', '发奋'],
            '成功': ['胜利', '成就', '成果', '达成'],
            '失败': ['失利', '挫折', '败北'],
            '发展': ['进步', '进展', '提升', '增长'],
            '问题': ['难题', '疑问', '困惑', '议题'],
            '研究': ['探究', '钻研', '分析', '调查'],
            '经济': ['财经', '商业', '金融'],
            '科技': ['技术', '科学', '高新技术'],
            '体育': ['运动', '竞技', '体育活动'],
            '娱乐': ['休闲', '文娱', '娱乐活动'],
            '政治': ['政务', '政事', '政治事务'],
            '教育': ['教学', '培育', '培养'],
            '健康': ['养生', '保健', '身体'],
            '汽车': ['轿车', '车辆', '机动车'],
            '房产': ['房地产', '住房', '住宅'],
            '军事': ['国防', '军队', '武装'],
        }
    
    def get_synonyms(self, word: str) -> List[str]:
        """获取同义词"""
        return self.synonym_dict.get(word, [])
    
    def replace(self, words: List[str], n: int = 1) -> List[str]:
        """替换n个词为同义词"""
        new_words = words.copy()
        random_word_list = list(set([w for w in words if self.get_synonyms(w)]))
        random.shuffle(random_word_list)
        
        num_replaced = 0
        for random_word in random_word_list:
            synonyms = self.get_synonyms(random_word)
            if synonyms:
                synonym = random.choice(synonyms)
                new_words = [synonym if w == random_word else w for w in new_words]
                num_replaced += 1
            
            if num_replaced >= n:
                break
        
        return new_words


class DataAugmenter:
    """数据增强器"""
    
    def __init__(self, stopwords: set = None, config: dict = None):
        self.stopwords = stopwords or set()
        self.config = config or {}
        self.synonym_replacer = SynonymReplacer()
        
        self.synonym_replace_prob = self.config.get('synonym_replace_prob', 0.3)
        self.random_delete_prob = self.config.get('random_delete_prob', 0.1)
        self.random_insert_prob = self.config.get('random_insert_prob', 0.1)
    
    def tokenize(self, text: str) -> List[str]:
        """分词"""
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
        words = jieba.lcut(text)
        return [w.strip() for w in words if w.strip()]
    
    def synonym_replace(self, text: str, n: int = None) -> str:
        """同义词替换增强"""
        words = self.tokenize(text)
        if len(words) == 0:
            return text
        
        if n is None:
            n = max(1, int(len(words) * self.synonym_replace_prob))
        
        new_words = self.synonym_replacer.replace(words, n)
        return ' '.join(new_words)
    
    def random_delete(self, text: str, prob: float = None) -> str:
        """随机删除增强"""
        if prob is None:
            prob = self.random_delete_prob
        
        words = self.tokenize(text)
        if len(words) == 0:
            return text
        
        if len(words) == 1:
            return text
        
        new_words = []
        for word in words:
            if random.random() > prob:
                new_words.append(word)
        
        if len(new_words) == 0:
            return random.choice(words)
        
        return ' '.join(new_words)
    
    def random_insert(self, text: str, n: int = None) -> str:
        """随机插入增强"""
        words = self.tokenize(text)
        if len(words) == 0:
            return text
        
        if n is None:
            n = max(1, int(len(words) * self.random_insert_prob))
        
        new_words = words.copy()
        for _ in range(n):
            add_word = self._get_random_insert_word(words)
            if add_word:
                insert_idx = random.randint(0, len(new_words))
                new_words.insert(insert_idx, add_word)
        
        return ' '.join(new_words)
    
    def _get_random_insert_word(self, words: List[str]) -> str:
        """获取随机插入词"""
        candidates = []
        for word in words:
            synonyms = self.synonym_replacer.get_synonyms(word)
            candidates.extend(synonyms)
        
        if candidates:
            return random.choice(candidates)
        return None
    
    def back_translate(self, text: str, src_lang: str = 'zh', 
                       mid_lang: str = 'en') -> str:
        """回译增强"""
        if not TRANSLATE_AVAILABLE:
            return text
        
        try:
            translator_to_mid = Translator(from_lang=src_lang, to_lang=mid_lang)
            translator_to_src = Translator(from_lang=mid_lang, to_lang=src_lang)
            
            mid_text = translator_to_mid.translate(text)
            back_text = translator_to_src.translate(mid_text)
            return back_text
        except Exception:
            return text
    
    def augment(self, text: str, methods: List[str] = None, 
                num_augmented: int = 1) -> List[str]:
        """
        综合数据增强
        
        参数:
            text: 原始文本
            methods: 增强方法列表 ['synonym', 'delete', 'insert', 'back_translate']
            num_augmented: 每种方法生成的增强样本数
        
        返回:
            增强后的文本列表
        """
        if methods is None:
            methods = ['synonym', 'delete', 'insert']
        
        augmented_texts = []
        
        for method in methods:
            for _ in range(num_augmented):
                if method == 'synonym':
                    aug_text = self.synonym_replace(text)
                elif method == 'delete':
                    aug_text = self.random_delete(text)
                elif method == 'insert':
                    aug_text = self.random_insert(text)
                elif method == 'back_translate':
                    aug_text = self.back_translate(text)
                else:
                    continue
                
                if aug_text and aug_text != text:
                    augmented_texts.append(aug_text)
        
        return augmented_texts
    
    def augment_dataset(self, texts: List[str], labels: List[str], 
                        num_augmented_per_sample: int = 2) -> Tuple[List[str], List[str]]:
        """
        增强整个数据集
        
        参数:
            texts: 文本列表
            labels: 标签列表
            num_augmented_per_sample: 每个样本生成的增强样本数
        
        返回:
            增强后的文本列表和标签列表
        """
        augmented_texts = list(texts)
        augmented_labels = list(labels)
        
        for text, label in zip(texts, labels):
            aug_texts = self.augment(text, num_augmented=num_augmented_per_sample)
            augmented_texts.extend(aug_texts)
            augmented_labels.extend([label] * len(aug_texts))
        
        print(f"原始样本数: {len(texts)}")
        print(f"增强后样本数: {len(augmented_texts)}")
        
        return augmented_texts, augmented_labels


def create_augmenter(stopwords_path: str = None, config: dict = None) -> DataAugmenter:
    """创建数据增强器"""
    stopwords = set()
    if stopwords_path:
        import os
        if os.path.exists(stopwords_path):
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                stopwords = set(line.strip() for line in f if line.strip())
    
    return DataAugmenter(stopwords=stopwords, config=config)
