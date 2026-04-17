# -*- coding: utf-8 -*-
from .textcnn import TextCNN, create_model
from .attention_models import (
    TextCNNWithAttention,
    TextCNNWithChannelAttention,
    HierarchicalAttention,
    create_attention_textcnn
)
from .multilabel_models import (
    MultiLabelTextCNN,
    MultiLabelBert,
    create_multilabel_textcnn
)

try:
    from .bert_models import (
        BertForTextClassification,
        BertProcessor,
        TextCNNBertEnsemble,
        create_bert_model,
        create_bert_processor
    )
    BERT_AVAILABLE = True
except ImportError:
    BERT_AVAILABLE = False
