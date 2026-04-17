# -*- coding: utf-8 -*-
"""
生成模拟中文文本分类数据集
扩展到15个新闻类别
"""

import random
import csv
import os

CATEGORIES_DATA = {
    "政治": {
        "keywords": ["政府", "会议", "政策", "领导", "国家", "发展", "改革", "建设", "人民", "社会",
                     "制度", "治理", "法治", "民主", "外交", "安全", "稳定", "和谐", "进步", "成就"],
        "templates": [
            "{keyword1}召开重要会议，讨论{keyword2}相关议题，强调{keyword3}的重要性。",
            "{keyword1}发布新政策，旨在促进{keyword2}发展，推动{keyword3}建设。",
            "{keyword1}表示，{keyword2}是{keyword3}的重要保障，必须高度重视。",
            "{keyword1}与{keyword2}举行会谈，就{keyword3}问题深入交换意见。",
            "{keyword1}强调，要坚持{keyword2}，推进{keyword3}不断取得新进展。",
        ]
    },
    "科技": {
        "keywords": ["人工智能", "互联网", "大数据", "云计算", "芯片", "算法", "创新", "研发",
                     "技术", "科技", "智能", "数字", "网络", "软件", "硬件", "系统", "平台", "应用",
                     "突破", "专利"],
        "templates": [
            "{keyword1}技术取得重大突破，{keyword2}领域迎来新发展，{keyword3}应用前景广阔。",
            "某公司发布新一代{keyword1}，采用先进{keyword2}，提升{keyword3}性能。",
            "{keyword1}与{keyword2}深度融合，推动{keyword3}行业数字化转型。",
            "研究团队开发出新型{keyword1}，在{keyword2}方面表现优异，{keyword3}效率大幅提升。",
            "{keyword1}成为热点，{keyword2}企业加大投入，{keyword3}市场竞争激烈。",
        ]
    },
    "体育": {
        "keywords": ["比赛", "冠军", "球队", "运动员", "联赛", "决赛", "进球", "得分", "训练",
                     "教练", "体育", "运动", "竞技", "金牌", "世界杯", "奥运会", "赛事",
                     "纪录", "胜利", "奖牌"],
        "templates": [
            "{keyword1}在{keyword2}中表现出色，获得{keyword3}，创造历史最好成绩。",
            "{keyword1}队与{keyword2}队展开激烈对决，最终{keyword3}赢得比赛。",
            "{keyword1}宣布退役，结束辉煌的{keyword2}生涯，{keyword3}界失去传奇。",
            "{keyword1}开始新赛季{keyword2}，目标直指{keyword3}，备战工作有序进行。",
            "{keyword1}在{keyword2}中打破{keyword3}，成为新的纪录保持者。",
        ]
    },
    "娱乐": {
        "keywords": ["电影", "电视剧", "明星", "歌手", "演唱会", "综艺", "票房", "上映", "导演",
                     "演员", "娱乐", "影视", "音乐", "作品", "角色", "剧情", "观众", "粉丝",
                     "获奖", "口碑"],
        "templates": [
            "{keyword1}主演的{keyword2}即将上映，{keyword3}备受期待，预售票房火爆。",
            "{keyword1}在{keyword2}中的精彩表现获得好评，{keyword3}演技获认可。",
            "{keyword1}举办{keyword2}，现场{keyword3}气氛热烈，粉丝热情高涨。",
            "{keyword1}凭借{keyword2}获得{keyword3}，成为当晚最大赢家。",
            "{keyword1}与{keyword2}合作新作品，{keyword3}题材引发关注，制作精良。",
        ]
    },
    "财经": {
        "keywords": ["股市", "经济", "投资", "市场", "企业", "利润", "增长", "股价", "金融",
                     "银行", "财经", "贸易", "消费", "产业", "公司", "上市", "财报", "营收",
                     "风险", "收益"],
        "templates": [
            "{keyword1}今日表现强劲，{keyword2}板块领涨，{keyword3}创新高。",
            "{keyword1}发布季度财报，{keyword2}同比增长，{keyword3}超出预期。",
            "{keyword1}宣布进军{keyword2}市场，{keyword3}战略布局引发关注。",
            "{keyword1}分析指出，{keyword2}将持续增长，{keyword3}前景看好。",
            "{keyword1}与{keyword2}达成合作协议，{keyword3}领域迎来新机遇。",
        ]
    },
    "房产": {
        "keywords": ["房价", "楼市", "楼盘", "限购", "房贷", "开发商", "业主", "物业", "装修",
                     "交房", "地产", "中介", "租金", "公寓", "别墅", "房贷", "首付", "公积金",
                     "二手房", "商品房"],
        "templates": [
            "{keyword1}市场持续升温，{keyword2}成为热点，{keyword3}受到关注。",
            "某{keyword1}推出优惠活动，{keyword2}价格诱人，{keyword3}咨询量激增。",
            "{keyword1}政策调整，{keyword2}市场迎来变化，{keyword3}更加规范。",
            "{keyword1}品质提升，{keyword2}配套完善，{keyword3}满意度提高。",
            "{keyword1}投资价值凸显，{keyword2}区域发展迅速，{keyword3}前景光明。",
        ]
    },
    "教育": {
        "keywords": ["学校", "学生", "老师", "高考", "考研", "课程", "教材", "学费", "招生",
                     "毕业", "教育", "学习", "培训", "辅导", "作业", "考试", "成绩", "奖学金",
                     "留学", "学位"],
        "templates": [
            "{keyword1}改革深入推进，{keyword2}质量提升，{keyword3}培养成效显著。",
            "{keyword1}开展{keyword2}活动，丰富{keyword3}生活，促进全面发展。",
            "{keyword1}加强{keyword2}建设，{keyword3}水平不断提高，获得好评。",
            "{keyword1}推出{keyword2}新模式，{keyword3}方式创新，效果明显。",
            "{keyword1}重视{keyword2}发展，{keyword3}支持加大，环境优化。",
        ]
    },
    "健康": {
        "keywords": ["医院", "医生", "患者", "药品", "疫苗", "健康", "医疗", "中医", "西医",
                     "体检", "治疗", "康复", "营养", "运动", "饮食", "疾病", "癌症", "糖尿病",
                     "高血压", "防疫"],
        "templates": [
            "{keyword1}知识普及，{keyword2}意识提高，{keyword3}生活成为风尚。",
            "{keyword1}技术突破，{keyword2}效果显著，{keyword3}患者获得新生。",
            "{keyword1}专家提醒，{keyword2}预防重要，{keyword3}习惯要养成。",
            "{keyword1}服务优化，{keyword2}流程简化，{keyword3}就医更加便捷。",
            "{keyword1}科学研究，{keyword2}新疗法问世，{keyword3}领域取得进展。",
        ]
    },
    "汽车": {
        "keywords": ["汽车", "新能源", "电动车", "特斯拉", "比亚迪", "车展", "品牌", "车型",
                     "SUV", "轿车", "油耗", "保养", "维修", "保险", "上牌", "驾照", "自动驾驶",
                     "充电", "电池", "发动机"],
        "templates": [
            "{keyword1}新款发布，{keyword2}升级，{keyword3}性能提升，消费者期待。",
            "{keyword1}市场竞争激烈，{keyword2}价格下探，{keyword3}配置更丰富。",
            "{keyword1}技术发展迅速，{keyword2}逐渐成熟，{keyword3}时代加速到来。",
            "{keyword1}销量增长，{keyword2}市场扩大，{keyword3}成为新宠。",
            "{keyword1}服务完善，{keyword2}网络覆盖，{keyword3}体验提升。",
        ]
    },
    "军事": {
        "keywords": ["军队", "演习", "武器", "装备", "国防", "军人", "舰艇", "战机", "导弹",
                     "雷达", "航母", "坦克", "士兵", "训练", "作战", "安全", "维和", "反恐",
                     "航天", "卫星"],
        "templates": [
            "{keyword1}建设成就显著，{keyword2}现代化推进，{keyword3}能力提升。",
            "{keyword1}开展{keyword2}演练，检验{keyword3}能力，展示决心。",
            "{keyword1}更新换代，{keyword2}性能领先，{keyword3}实力增强。",
            "{keyword1}参与{keyword2}行动，履行{keyword3}责任，展现担当。",
            "{keyword1}合作深化，{keyword2}交流加强，{keyword3}互信增进。",
        ]
    },
    "旅游": {
        "keywords": ["旅游", "景点", "景区", "酒店", "机票", "旅行社", "游客", "度假", "导游",
                     "门票", "住宿", "餐饮", "民宿", "自驾游", "出国游", "小长假", "黄金周",
                     "攻略", "签证", "护照"],
        "templates": [
            "{keyword1}迎来旺季，{keyword2}人气爆棚，{keyword3}收入创新高。",
            "{keyword1}推出新玩法，{keyword2}体验升级，{keyword3}好评如潮。",
            "{keyword1}基础设施完善，{keyword2}服务优化，{keyword3}环境提升。",
            "{keyword1}市场复苏，{keyword2}需求旺盛，{keyword3}信心增强。",
            "{keyword1}融合发展，{keyword2}特色鲜明，{keyword3}品牌打响。",
        ]
    },
    "时尚": {
        "keywords": ["时尚", "服装", "品牌", "设计", "周", "秀场", "模特", "潮流", "搭配",
                     "奢侈品", "化妆品", "护肤", "香水", "包包", "珠宝", "设计师", "街拍",
                     "联名", "限量版", "米兰"],
        "templates": [
            "{keyword1}潮流来袭，{keyword2}元素流行，{keyword3}风格受追捧。",
            "{keyword1}举办大秀，{keyword2}新品发布，{keyword3}成为焦点。",
            "{keyword1}跨界合作，{keyword2}联名设计，{keyword3}产品热销。",
            "{keyword1}环保理念，{keyword2}可持续发展，{keyword3}行业趋势。",
            "{keyword1}消费升级，{keyword2}品质追求，{keyword3}个性化明显。",
        ]
    },
    "游戏": {
        "keywords": ["游戏", "电竞", "玩家", "手游", "网游", "主播", "直播", "皮肤", "充值",
                     "账号", "装备", "等级", "副本", "任务", "战队", "比赛", "冠军", "公测",
                     "内测", "服务器"],
        "templates": [
            "{keyword1}新作上线，{keyword2}玩法创新，{keyword3}玩家好评。",
            "{keyword1}赛事火爆，{keyword2}战队对决，{keyword3}百万观看。",
            "{keyword1}市场增长，{keyword2}产业成熟，{keyword3}人才涌现。",
            "{keyword1}社交属性，{keyword2}朋友互动，{keyword3}快乐源泉。",
            "{keyword1}防沉迷系统，{keyword2}健康游戏，{keyword3}合理安排。",
        ]
    },
    "美食": {
        "keywords": ["美食", "餐厅", "烹饪", "食材", "食谱", "外卖", "火锅", "烧烤", "奶茶",
                     "咖啡", "烘焙", "甜点", "零食", "健康餐", "素食", "探店", "网红店",
                     "米其林", "家常菜", "八大菜系"],
        "templates": [
            "{keyword1}文化传承，{keyword2}技艺精湛，{keyword3}令人垂涎。",
            "{keyword1}探店推荐，{keyword2}特色鲜明，{keyword3}值得打卡。",
            "{keyword1}创意融合，{keyword2}口味独特，{keyword3}体验新奇。",
            "{keyword1}健康理念，{keyword2}营养搭配，{keyword3}绿色餐饮。",
            "{keyword1}产业发展，{keyword2}品牌连锁，{keyword3}走出国门。",
        ]
    },
    "文化": {
        "keywords": ["文化", "艺术", "博物馆", "展览", "书法", "绘画", "非遗", "传统", "文物",
                     "考古", "古籍", "戏曲", "音乐", "舞蹈", "雕塑", "摄影", "文学", "诗歌",
                     "小说", "版权"],
        "templates": [
            "{keyword1}传承创新，{keyword2}魅力绽放，{keyword3}自信增强。",
            "{keyword1}展览举办，{keyword2}精品展出，{keyword3}观众如潮。",
            "{keyword1}保护加强，{keyword2}活化利用，{keyword3}焕发新生。",
            "{keyword1}交流互鉴，{keyword2}走出国门，{keyword3}影响扩大。",
            "{keyword1}产业发展，{keyword2}创意赋能，{keyword3}价值提升。",
        ]
    }
}


def generate_text(category, num_samples=200):
    texts = []
    cat_data = CATEGORIES_DATA[category]
    keywords = cat_data["keywords"]
    templates = cat_data["templates"]
    
    for _ in range(num_samples):
        template = random.choice(templates)
        selected_keywords = random.sample(keywords, 3)
        text = template.format(
            keyword1=selected_keywords[0],
            keyword2=selected_keywords[1],
            keyword3=selected_keywords[2]
        )
        texts.append(text)
    
    return texts


def generate_dataset(output_path, samples_per_category=100, categories=None):
    if categories is None:
        categories = list(CATEGORIES_DATA.keys())
    
    all_data = []
    
    for category in categories:
        if category in CATEGORIES_DATA:
            texts = generate_text(category, samples_per_category)
            for text in texts:
                all_data.append({"text": text, "label": category})
    
    random.shuffle(all_data)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['text', 'label'])
        writer.writeheader()
        writer.writerows(all_data)
    
    print(f"数据集已生成: {output_path}")
    print(f"总样本数: {len(all_data)}")
    for category in categories:
        if category in CATEGORIES_DATA:
            count = sum(1 for d in all_data if d['label'] == category)
            print(f"  {category}: {count}条")


if __name__ == "__main__":
    output_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "news_data.csv")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    generate_dataset(output_file, samples_per_category=100)
