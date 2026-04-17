# -*- coding: utf-8 -*-
"""
多格式数据加载器
支持CSV、JSON、Excel等多种数据格式导入
"""

import os
import json
import pandas as pd
from typing import List, Dict, Tuple, Optional
import numpy as np


class MultiFormatDataLoader:
    """多格式数据加载器"""
    
    def __init__(self, text_col: str = 'text', label_col: str = 'label',
                 encoding: str = 'utf-8'):
        self.text_col = text_col
        self.label_col = label_col
        self.encoding = encoding
        self.supported_formats = ['.csv', '.json', '.xlsx', '.xls', '.txt', '.parquet']
    
    def load_csv(self, file_path: str, **kwargs) -> Tuple[List[str], List[str]]:
        """加载CSV文件"""
        df = pd.read_csv(file_path, encoding=self.encoding, **kwargs)
        return self._extract_data(df)
    
    def load_json(self, file_path: str, lines: bool = False, **kwargs) -> Tuple[List[str], List[str]]:
        """加载JSON文件"""
        if lines:
            df = pd.read_json(file_path, lines=True, **kwargs)
        else:
            df = pd.read_json(file_path, **kwargs)
        return self._extract_data(df)
    
    def load_excel(self, file_path: str, sheet_name: str = 0, **kwargs) -> Tuple[List[str], List[str]]:
        """加载Excel文件"""
        df = pd.read_excel(file_path, sheet_name=sheet_name, **kwargs)
        return self._extract_data(df)
    
    def load_txt(self, file_path: str, sep: str = '\t', 
                 has_header: bool = True) -> Tuple[List[str], List[str]]:
        """加载TXT文件"""
        texts = []
        labels = []
        
        with open(file_path, 'r', encoding=self.encoding) as f:
            lines = f.readlines()
            
            if has_header:
                lines = lines[1:]
            
            for line in lines:
                parts = line.strip().split(sep)
                if len(parts) >= 2:
                    labels.append(parts[0])
                    texts.append(sep.join(parts[1:]))
        
        return texts, labels
    
    def load_parquet(self, file_path: str, **kwargs) -> Tuple[List[str], List[str]]:
        """加载Parquet文件"""
        df = pd.read_parquet(file_path, **kwargs)
        return self._extract_data(df)
    
    def load_jsonl(self, file_path: str, **kwargs) -> Tuple[List[str], List[str]]:
        """加载JSONL文件"""
        texts = []
        labels = []
        
        with open(file_path, 'r', encoding=self.encoding) as f:
            for line in f:
                data = json.loads(line.strip())
                if self.text_col in data and self.label_col in data:
                    texts.append(data[self.text_col])
                    labels.append(data[self.label_col])
        
        return texts, labels
    
    def _extract_data(self, df: pd.DataFrame) -> Tuple[List[str], List[str]]:
        """从DataFrame提取数据"""
        if self.text_col not in df.columns:
            raise ValueError(f"文本列 '{self.text_col}' 不存在")
        if self.label_col not in df.columns:
            raise ValueError(f"标签列 '{self.label_col}' 不存在")
        
        texts = df[self.text_col].tolist()
        labels = df[self.label_col].tolist()
        
        return texts, labels
    
    def load(self, file_path: str, **kwargs) -> Tuple[List[str], List[str]]:
        """自动识别格式并加载"""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.csv':
            return self.load_csv(file_path, **kwargs)
        elif ext == '.json':
            return self.load_json(file_path, **kwargs)
        elif ext in ['.xlsx', '.xls']:
            return self.load_excel(file_path, **kwargs)
        elif ext == '.txt':
            return self.load_txt(file_path, **kwargs)
        elif ext == '.parquet':
            return self.load_parquet(file_path, **kwargs)
        elif ext == '.jsonl':
            return self.load_jsonl(file_path, **kwargs)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
    
    def load_multiple(self, file_paths: List[str], **kwargs) -> Tuple[List[str], List[str]]:
        """加载多个文件"""
        all_texts = []
        all_labels = []
        
        for file_path in file_paths:
            texts, labels = self.load(file_path, **kwargs)
            all_texts.extend(texts)
            all_labels.extend(labels)
        
        return all_texts, all_labels


class DataExporter:
    """数据导出器"""
    
    def __init__(self, text_col: str = 'text', label_col: str = 'label'):
        self.text_col = text_col
        self.label_col = label_col
    
    def export_csv(self, texts: List[str], labels: List[str], 
                   file_path: str, encoding: str = 'utf-8'):
        """导出为CSV"""
        df = pd.DataFrame({
            self.text_col: texts,
            self.label_col: labels
        })
        df.to_csv(file_path, index=False, encoding=encoding)
        print(f"数据已导出至: {file_path}")
    
    def export_json(self, texts: List[str], labels: List[str], 
                    file_path: str, orient: str = 'records'):
        """导出为JSON"""
        df = pd.DataFrame({
            self.text_col: texts,
            self.label_col: labels
        })
        df.to_json(file_path, orient=orient, force_ascii=False, indent=2)
        print(f"数据已导出至: {file_path}")
    
    def export_excel(self, texts: List[str], labels: List[str], 
                     file_path: str, sheet_name: str = 'Sheet1'):
        """导出为Excel"""
        df = pd.DataFrame({
            self.text_col: texts,
            self.label_col: labels
        })
        df.to_excel(file_path, index=False, sheet_name=sheet_name)
        print(f"数据已导出至: {file_path}")
    
    def export_jsonl(self, texts: List[str], labels: List[str], 
                     file_path: str):
        """导出为JSONL"""
        with open(file_path, 'w', encoding='utf-8') as f:
            for text, label in zip(texts, labels):
                data = {self.text_col: text, self.label_col: label}
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        print(f"数据已导出至: {file_path}")
    
    def export(self, texts: List[str], labels: List[str], 
               file_path: str, **kwargs):
        """自动识别格式并导出"""
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.csv':
            self.export_csv(texts, labels, file_path, **kwargs)
        elif ext == '.json':
            self.export_json(texts, labels, file_path, **kwargs)
        elif ext in ['.xlsx', '.xls']:
            self.export_excel(texts, labels, file_path, **kwargs)
        elif ext == '.jsonl':
            self.export_jsonl(texts, labels, file_path, **kwargs)
        else:
            raise ValueError(f"不支持的导出格式: {ext}")


class StreamingDataLoader:
    """流式数据加载器（用于大数据集）"""
    
    def __init__(self, file_path: str, text_col: str = 'text', 
                 label_col: str = 'label', batch_size: int = 1000):
        self.file_path = file_path
        self.text_col = text_col
        self.label_col = label_col
        self.batch_size = batch_size
    
    def __iter__(self):
        """迭代器"""
        ext = os.path.splitext(self.file_path)[1].lower()
        
        if ext == '.csv':
            for chunk in pd.read_csv(self.file_path, chunksize=self.batch_size):
                texts = chunk[self.text_col].tolist()
                labels = chunk[self.label_col].tolist()
                yield texts, labels
        
        elif ext == '.jsonl':
            batch_texts = []
            batch_labels = []
            
            with open(self.file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line.strip())
                    batch_texts.append(data[self.text_col])
                    batch_labels.append(data[self.label_col])
                    
                    if len(batch_texts) >= self.batch_size:
                        yield batch_texts, batch_labels
                        batch_texts = []
                        batch_labels = []
                
                if batch_texts:
                    yield batch_texts, batch_labels


def load_data_from_source(source: str, text_col: str = 'text', 
                          label_col: str = 'label', **kwargs) -> Tuple[List[str], List[str]]:
    """从数据源加载数据"""
    loader = MultiFormatDataLoader(text_col=text_col, label_col=label_col)
    return loader.load(source, **kwargs)


def save_data_to_file(texts: List[str], labels: List[str], 
                      file_path: str, **kwargs):
    """保存数据到文件"""
    exporter = DataExporter()
    exporter.export(texts, labels, file_path, **kwargs)
