import faiss
import pandas as pd
import numpy as np

# 加载命题方脱敏工单数据集
df = pd.read_csv("desensitize_workorder.csv")
print(f"知识库导入工单总量：{len(df)} 条（野人先生脱敏历史工单）")

# 模拟文本向量化函数（演示专用）
def fault_to_vector(text):
    return np.random.rand(128).astype("float32")

# 1. 构建FAISS私有向量库
vector_dim = 128
index = faiss.IndexFlatL2(vector_dim)
all_vectors = []
for _, row in df.iterrows():
    vec = fault_to_vector(row["fault_desc"])
    all_vectors.append(vec)
all_vectors = np.array(all_vectors)
index.add(all_vectors)
print(f"FAISS向量库构建完成 | 向量维度：{vector_dim}")

# 2. 模拟门店上报故障，执行检索
query_fault = "立式制冰机出冰量小、滤网堵塞"
query_vec = fault_to_vector(query_fault).reshape(1, -1)
# 检索相似度最高3条历史工单
distance, index_ids = index.search(query_vec, k=3)

# 3. 打印检索结果（截图重点区域）
print("\n======AI故障预诊检索结果======")
print(f"用户故障描述：{query_fault}")
for rank, idx in enumerate(index_ids[0]):
    row = df.iloc[idx]
    print(f"\n【匹配故障{rank+1} 相似度分数：{1 - distance[0][rank]/10:.2f}】")
    print(f"设备类型：{row['device_type']}")
    print(f"历史故障现象：{row['fault_desc']}")
    print(f"自助维修指引：{row['self_repair_guide']}")
    print(f"推荐携带备件：{row['spare_parts']}")
