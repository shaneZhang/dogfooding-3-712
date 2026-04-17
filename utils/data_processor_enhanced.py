# -*- coding: utf-8 -*-
"""
增强版数据处理模块
支持: JSON/Excel/CSV多格式导入、数据增强、脏数据清洗、增量训练
"""

import os
import re
import json
import pickle
import jieba
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random

# 内置同义词词典，避免外部依赖
BUILTIN_SYNONYMS = {
    "政府": ["当局", "官方", "政府部门"],
    "会议": ["大会", "研讨会", "座谈会"],
    "政策": ["方针", "策略", "举措"],
    "发展": ["进步", "成长", "推进"],
    "改革": ["变革", "革新", "改良"],
    "建设": ["建造", "修建", "构筑"],
    "人民": ["群众", "民众", "公众"],
    "社会": ["社群", "公众", "全社会"],
    "制度": ["体制", "机制", "体系"],
    "治理": ["管理", "管控", "整治"],
    "技术": ["科技", "技艺", "技能"],
    "创新": ["革新", "创造", "突破"],
    "研发": ["开发", "研制", "研究"],
    "智能": ["智慧", "聪颖", "人工智能"],
    "数字": ["数据", "数字化", "信息化"],
    "网络": ["互联网", "网路", "线上"],
    "系统": ["体系", "平台", "架构"],
    "应用": ["运用", "使用", "利用"],
    "比赛": ["竞赛", "对决", "赛事"],
    "冠军": ["第一名", "金牌", "榜首"],
    "训练": ["练习", "操练", "备战"],
    "电影": ["影片", "影视作品", "院线电影"],
    "明星": ["艺人", "演员", "名人"],
    "音乐": ["乐曲", "歌曲", "声乐"],
    "作品": ["创作", "著作", "成品"],
    "股市": ["股票市场", "证券市场", "大盘"],
    "经济": ["经济体", "财经", "商贸"],
    "投资": ["出资", "注资", "投入"],
    "市场": ["商场", "市集", "市面"],
    "企业": ["公司", "商家", "机构"],
    "增长": ["增加", "提升", "上升"],
    "金融": ["财经", "金控", "银行业"],
    "房价": ["楼价", "房产价格", "房屋价格"],
    "楼盘": ["楼盘项目", "房产项目", "小区"],
    "学校": ["校园", "学府", "院校"],
    "学生": ["学子", "学员", "在校生"],
    "学习": ["进修", "研读", "修读"],
    "考试": ["测验", "考核", "测评"],
    "医院": ["医疗机构", "诊所", "卫生院"],
    "医生": ["医师", "大夫", "医护人员"],
    "健康": ["康健", "健壮", "身心"],
    "医疗": ["诊疗", "医治", "就医"],
    "治疗": ["诊治", "诊疗", "医治"],
    "汽车": ["车辆", "轿车", "机动车"],
    "新能源": ["清洁能源", "绿色能源", "可再生能源"],
    "电动车": ["电动汽车", "电瓶车", "新能源车"],
    "军队": ["部队", "军方", "武装力量"],
    "演习": ["演练", "操练", "军演"],
    "武器": ["兵器", "军备", "军械"],
    "旅游": ["旅行", "出游", "游览"],
    "景点": ["景区", "风景点", "名胜"],
    "游客": ["旅客", "游人", "观光客"],
    "酒店": ["宾馆", "旅馆", "饭店"],
    "时尚": ["潮流", "时髦", "风行"],
    "服装": ["服饰", "衣饰", "穿戴"],
    "品牌": ["牌子", "名牌", "品牌名"],
    "游戏": ["电玩", "手游", "网游"],
    "玩家": ["玩家们", "游戏用户", "游戏者"],
    "美食": ["佳肴", "美味", "好菜"],
    "餐厅": ["餐馆", "饭馆", "食府"],
    "烹饪": ["烹调", "烹制", "做菜"],
    "文化": ["文明", "人文", "文艺"],
    "艺术": ["美术", "技艺", "艺术作品"],
    "博物馆": ["博物院", "展览馆", "展馆"],
}


class DataCleaner:
    """脏数据清洗与质量检测模块"""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.stats = {}
        
    def clean(self, texts, labels):
        """清洗数据"""
        print("开始数据清洗...")
        df = pd.DataFrame({'text': texts, 'label': labels})
        
        original_count = len(df)
        self.stats['original_count'] = original_count
        
        if self.config.get('remove_duplicates', True):
            df = df.drop_duplicates(subset=['text'])
            self.stats['duplicates_removed'] = original_count - len(df)
        
        if self.config.get('remove_empty', True):
            df = df[df['text'].str.strip().str.len() > 0]
            self.stats['empty_removed'] = original_count - len(df) - self.stats.get('duplicates_removed', 0)
        
        min_len = self.config.get('min_length', 10)
        max_len = self.config.get('max_length', 500)
        df['text_len'] = df['text'].str.len()
        df = df[(df['text_len'] >= min_len) & (df['text_len'] <= max_len)]
        self.stats['length_filtered'] = original_count - len(df)
        
        df = df.drop(columns=['text_len'])
        
        print(f"清洗完成: 原始{original_count}条 -> 清洗后{len(df)}条")
        print(f"  - 重复数据: {self.stats.get('duplicates_removed', 0)}条")
        print(f"  - 过短/过长: {self.stats.get('length_filtered', 0)}条")
        
        return df['text'].tolist(), df['label'].tolist()
    
    def quality_report(self, texts, labels):
        """生成数据质量报告"""
        report = {}
        report['total_samples'] = len(texts)
        report['avg_length'] = np.mean([len(t) for t in texts])
        report['std_length'] = np.std([len(t) for t in texts])
        
        label_dist = pd.Series(labels).value_counts()
        report['label_distribution'] = label_dist.to_dict()
        report['imbalance_ratio'] = label_dist.max() / label_dist.min()
        
        char_counts = [len(set(t)) for t in texts]
        report['vocab_richness'] = np.mean(char_counts) / report['avg_length']
        
        print("\n=== 数据质量报告 ===")
        for k, v in report.items():
            if isinstance(v, dict):
                print(f"{k}:")
                for sub_k, sub_v in v.items():
                    print(f"  {sub_k}: {sub_v}")
            else:
                print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
        
        return report


class DataAugmentor:
    """数据增强模块"""
    
    def __init__(self, stopwords=None, config=None):
        self.stopwords = stopwords or set()
        self.config = config or {}
        random.seed(42)
        
    def synonym_replacement(self, text, n=2):
        """同义词替换 - 使用内置同义词词典"""
        words = jieba.lcut(text)
        new_words = words.copy()
        random_word_list = list(set([w for w in words if w not in self.stopwords]))
        random.shuffle(random_word_list)
        
        replaced = 0
        for random_word in random_word_list:
            synonyms_list = BUILTIN_SYNONYMS.get(random_word, [])
            if len(synonyms_list) >= 1:
                synonym = random.choice(synonyms_list)
                new_words = [synonym if w == random_word else w for w in new_words]
                replaced += 1
            if replaced >= n:
                break
        
        return ''.join(new_words)
    
    def random_deletion(self, text, p=0.1):
        """随机删除"""
        words = jieba.lcut(text)
        if len(words) == 1:
            return text
        
        new_words = []
        for word in words:
            if random.uniform(0, 1) > p:
                new_words.append(word)
        
        if len(new_words) == 0:
            return words[random.randint(0, len(words) - 1)]
        
        return ''.join(new_words)
    
    def random_insertion(self, text, n=2):
        """随机插入"""
        words = jieba.lcut(text)
        for _ in range(n):
            idx = random.randint(0, len(words) - 1)
            target_word = words[idx]
            synonyms_list = BUILTIN_SYNONYMS.get(target_word, [])
            if len(synonyms_list) > 0:
                add_word = random.choice(synonyms_list)
                words.insert(random.randint(0, len(words)), add_word)
        return ''.join(words)
    
    def augment(self, text, methods=None):
        """应用数据增强"""
        if methods is None:
            methods = ['synonym', 'deletion', 'insertion']
        
        aug_text = text
        if 'synonym' in methods and random.random() < 0.5:
            aug_text = self.synonym_replacement(aug_text, n=max(1, len(jieba.lcut(aug_text)) // 10))
        if 'deletion' in methods and random.random() < 0.3:
            aug_text = self.random_deletion(aug_text)
        if 'insertion' in methods and random.random() < 0.3:
            aug_text = self.random_insertion(aug_text)
        
        return aug_text
    
    def augment_dataset(self, texts, labels, ratio=0.2):
        """增强整个数据集"""
        print(f"开始数据增强，增强比例: {ratio}")
        aug_texts = []
        aug_labels = []
        
        n_aug = int(len(texts) * ratio)
        indices = random.sample(range(len(texts)), n_aug)
        
        for idx in indices:
            aug_text = self.augment(texts[idx])
            aug_texts.append(aug_text)
            aug_labels.append(labels[idx])
        
        print(f"数据增强完成: 新增{len(aug_texts)}条样本")
        return texts + aug_texts, labels + aug_labels


class IncrementalDataManager:
    """增量数据管理器"""
    
    def __init__(self, history_path):
        self.history_path = history_path
        os.makedirs(history_path, exist_ok=True)
        self.history_file = os.path.join(history_path, 'history.pkl')
        self.history = self._load_history()
        
    def _load_history(self):
        if os.path.exists(self.history_file):
            with open(self.history_file, 'rb') as f:
                return pickle.load(f)
        return {'texts': [], 'labels': [], 'versions': []}
    
    def _save_history(self):
        with open(self.history_file, 'wb') as f:
            pickle.dump(self.history, f)
    
    def add_new_data(self, new_texts, new_labels, version_name=None):
        """添加新数据"""
        version = version_name or f"v{len(self.history['versions']) + 1}"
        
        self.history['texts'].extend(new_texts)
        self.history['labels'].extend(new_labels)
        self.history['versions'].append({
            'version': version,
            'count': len(new_texts),
            'start_idx': len(self.history['texts']) - len(new_texts)
        })
        
        self._save_history()
        print(f"增量数据已添加: {version}, {len(new_texts)}条")
        return self.get_all_data()
    
    def get_all_data(self):
        """获取所有累积数据"""
        return self.history['texts'], self.history['labels']
    
    def get_version_data(self, version_name):
        """获取指定版本数据"""
        for v in self.history['versions']:
            if v['version'] == version_name:
                start = v['start_idx']
                end = start + v['count']
                return (self.history['texts'][start:end], 
                        self.history['labels'][start:end])
        return [], []


class MultiFormatDataLoader:
    """多格式数据加载器"""
    
    @staticmethod
    def load_csv(file_path):
        df = pd.read_csv(file_path)
        return df['text'].tolist(), df['label'].tolist()
    
    @staticmethod
    def load_json(file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            texts = [item.get('text', '') or item.get('content', '') for item in data]
            labels = [item.get('label', '') or item.get('category', '') for item in data]
        else:
            texts = list(data.keys())
            labels = list(data.values())
        
        return texts, labels
    
    @staticmethod
    def load_excel(file_path):
        df = pd.read_excel(file_path)
        text_col = 'text' if 'text' in df.columns else df.columns[0]
        label_col = 'label' if 'label' in df.columns else df.columns[1]
        return df[text_col].tolist(), df[label_col].tolist()
    
    @classmethod
    def load_data(cls, file_path):
        """自动识别格式加载数据"""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.csv':
            return cls.load_csv(file_path)
        elif ext == '.json':
            return cls.load_json(file_path)
        elif ext in ['.xlsx', '.xls']:
            return cls.load_excel(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")


class TextProcessor:
    """文本处理器：分词、去停用词、序列化"""
    
    def __init__(self, stopwords_path=None, max_vocab_size=50000, max_seq_length=128):
        self.max_vocab_size = max_vocab_size
        self.max_seq_length = max_seq_length
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.stopwords = set()
        
        if stopwords_path and os.path.exists(stopwords_path):
            with open(stopwords_path, 'r', encoding='utf-8') as f:
                self.stopwords = set(line.strip() for line in f if line.strip())
        
        self.cleaner = DataCleaner()
        self.augmentor = DataAugmentor(self.stopwords)
    
    def tokenize(self, text):
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
        words = jieba.lcut(text)
        words = [w.strip() for w in words if w.strip() and w.strip() not in self.stopwords and len(w.strip()) > 1]
        return words
    
    def build_vocab(self, texts):
        word_counter = Counter()
        for text in texts:
            words = self.tokenize(text)
            word_counter.update(words)
        
        most_common = word_counter.most_common(self.max_vocab_size - 2)
        for idx, (word, _) in enumerate(most_common, start=2):
            self.word2idx[word] = idx
            self.idx2word[idx] = word
        
        print(f"词表大小: {len(self.word2idx)}")
        return self.word2idx
    
    def text_to_sequence(self, text):
        words = self.tokenize(text)
        sequence = [self.word2idx.get(word, 1) for word in words]
        
        if len(sequence) < self.max_seq_length:
            sequence = sequence + [0] * (self.max_seq_length - len(sequence))
        else:
            sequence = sequence[:self.max_seq_length]
        
        return sequence
    
    def save_vocab(self, path):
        vocab_data = {
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'max_seq_length': self.max_seq_length
        }
        with open(path, 'wb') as f:
            pickle.dump(vocab_data, f)
    
    def load_vocab(self, path):
        with open(path, 'rb') as f:
            vocab_data = pickle.load(f)
        self.word2idx = vocab_data['word2idx']
        self.idx2word = vocab_data['idx2word']
        self.max_seq_length = vocab_data['max_seq_length']


class TextDataset(Dataset):
    """文本数据集"""
    
    def __init__(self, texts, labels, text_processor, label2idx=None, is_multilabel=False):
        self.texts = texts
        self.labels = labels
        self.text_processor = text_processor
        self.is_multilabel = is_multilabel
        
        if label2idx is None:
            if is_multilabel:
                all_labels = set()
                for label_list in labels:
                    all_labels.update(label_list)
                unique_labels = sorted(list(all_labels))
            else:
                unique_labels = sorted(list(set(labels)))
            self.label2idx = {label: idx for idx, label in enumerate(unique_labels)}
        else:
            self.label2idx = label2idx
        
        self.idx2label = {idx: label for label, idx in self.label2idx.items()}
        self.sequences = [self.text_processor.text_to_sequence(text) for text in texts]
        
        if is_multilabel:
            self.label_indices = []
            for label_list in labels:
                label_vec = [0] * len(self.label2idx)
                for label in label_list:
                    if label in self.label2idx:
                        label_vec[self.label2idx[label]] = 1
                self.label_indices.append(label_vec)
        else:
            self.label_indices = [self.label2idx[label] for label in labels]
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        label_type = torch.float if self.is_multilabel else torch.long
        return {
            'text': torch.tensor(self.sequences[idx], dtype=torch.long),
            'label': torch.tensor(self.label_indices[idx], dtype=label_type)
        }


class BERTDataset(Dataset):
    """BERT专用数据集"""
    
    def __init__(self, texts, labels, tokenizer, max_seq_length=128, label2idx=None, is_multilabel=False):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.is_multilabel = is_multilabel
        
        if label2idx is None:
            if is_multilabel:
                all_labels = set()
                for label_list in labels:
                    all_labels.update(label_list)
                unique_labels = sorted(list(all_labels))
            else:
                unique_labels = sorted(list(set(labels)))
            self.label2idx = {label: idx for idx, label in enumerate(unique_labels)}
        else:
            self.label2idx = label2idx
        
        self.idx2label = {idx: label for label, idx in self.label2idx.items()}
        
        if is_multilabel:
            self.label_indices = []
            for label_list in labels:
                label_vec = [0] * len(self.label2idx)
                for label in label_list:
                    if label in self.label2idx:
                        label_vec[self.label2idx[label]] = 1
                self.label_indices.append(label_vec)
        else:
            self.label_indices = [self.label2idx[label] for label in labels]
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_seq_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        label_type = torch.float if self.is_multilabel else torch.long
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(self.label_indices[idx], dtype=label_type)
        }


def split_data(texts, labels, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42):
    """划分训练集、验证集、测试集"""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须等于1"
    
    np.random.seed(random_seed)
    indices = np.random.permutation(len(texts))
    
    train_size = int(len(texts) * train_ratio)
    val_size = int(len(texts) * val_ratio)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    train_texts = [texts[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]
    
    val_texts = [texts[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]
    
    test_texts = [texts[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]
    
    return (train_texts, train_labels), (val_texts, val_labels), (test_texts, test_labels)


def create_data_loaders(train_data, val_data, test_data, processor, batch_size=32, use_bert=False, tokenizer=None, max_seq_length=128, is_multilabel=False):
    """创建数据加载器"""
    train_texts, train_labels = train_data
    val_texts, val_labels = val_data
    test_texts, test_labels = test_data
    
    if use_bert:
        train_dataset = BERTDataset(train_texts, train_labels, tokenizer, max_seq_length, is_multilabel=is_multilabel)
        val_dataset = BERTDataset(val_texts, val_labels, tokenizer, max_seq_length, label2idx=train_dataset.label2idx, is_multilabel=is_multilabel)
        test_dataset = BERTDataset(test_texts, test_labels, tokenizer, max_seq_length, label2idx=train_dataset.label2idx, is_multilabel=is_multilabel)
    else:
        train_dataset = TextDataset(train_texts, train_labels, processor, is_multilabel=is_multilabel)
        val_dataset = TextDataset(val_texts, val_labels, processor, label2idx=train_dataset.label2idx, is_multilabel=is_multilabel)
        test_dataset = TextDataset(test_texts, test_labels, processor, label2idx=train_dataset.label2idx, is_multilabel=is_multilabel)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, train_dataset.label2idx
