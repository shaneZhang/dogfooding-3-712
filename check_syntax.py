# -*- coding: utf-8 -*-
"""
代码语法检查脚本
验证所有新增模块的语法正确性
"""

import ast
import os

def check_syntax(file_path):
    """检查Python文件语法"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            code = f.read()
        ast.parse(code)
        return True, "语法正确"
    except SyntaxError as e:
        return False, f"语法错误: {e}"
    except Exception as e:
        return False, f"错误: {e}"

def main():
    """检查所有新增文件"""
    files_to_check = [
        'config.py',
        'utils/data_augmentation.py',
        'utils/data_cleaner.py',
        'utils/data_loader.py',
        'utils/incremental_trainer.py',
        'utils/advanced_trainer.py',
        'utils/model_interpretability.py',
        'models/attention_models.py',
        'models/multilabel_models.py',
        'models/bert_models.py',
        'models/__init__.py',
        'utils/__init__.py',
        'demo_features.py'
    ]
    
    print("=" * 60)
    print("代码语法检查")
    print("=" * 60)
    
    all_passed = True
    for file_path in files_to_check:
        full_path = os.path.join(os.path.dirname(__file__), file_path)
        if os.path.exists(full_path):
            passed, message = check_syntax(full_path)
            status = "✓" if passed else "✗"
            print(f"{status} {file_path}: {message}")
            if not passed:
                all_passed = False
        else:
            print(f"✗ {file_path}: 文件不存在")
            all_passed = False
    
    print("=" * 60)
    if all_passed:
        print("所有文件语法检查通过！")
    else:
        print("部分文件存在问题，请检查。")
    
    return all_passed

if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)
