import os
import sys
import random
import torch
import torch.nn as nn
import streamlit as st
import pandas as pd

# ==========================================
# 0. 路径配置与模块动态导入
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))

# 自动识别项目根目录 (兼容 app.py 放在 src 目录下或根目录的情况)
if os.path.basename(current_dir) == "src":
    project_root = os.path.dirname(current_dir)
else:
    project_root = current_dir

sys.path.append(project_root)
sys.path.append(os.path.join(project_root, "src"))

# 导入重命名的 Wide-DIN 架构
try:
    from advanced_din import ActualWideDIN, RealWideDINDataset
except ImportError:
    st.error(
        "导入失败：找不到 `advanced_din.py`。请确保它与 app.py 在同级目录或 src 目录下。"
    )
    st.stop()

# ==========================================
# 1. 页面配置与 UI 样式 (高级企业版)
# ==========================================
st.set_page_config(
    page_title="Taobao AI Engine V2", layout="wide", initial_sidebar_state="expanded"
)

# 注入高级定制 CSS
st.markdown(
    """
    <style>
    /* 全局优化 */
    .block-container {
        padding-top: 2.5rem;
    }

    /* 进度条定制: 科技感蓝底渐变 */
    .stProgress > div > div > div > div {
        background-color: #2563eb;
        background-image: linear-gradient(to right, #60a5fa, #2563eb);
        border-radius: 4px;
    }

    /* 行为时序框样式 */
    .timeline-box {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 16px;
        border-radius: 8px;
        text-align: center;
        font-size: 14px;
        color: #334155;
        transition: all 0.3s ease;
    }
    .timeline-box:hover {
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        border-color: #cbd5e1;
    }

    /* 宏观特征指标卡片 */
    .feature-card {
        background-color: #ffffff;
        border-left: 4px solid #2563eb;
        padding: 16px 20px;
        border-radius: 6px;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.06);
        color: #0f172a;
    }
    .feature-card h2 {
        margin-top: 8px !important;
        margin-bottom: 0 !important;
        color: #1e293b;
        font-size: 1.8rem !important;
        font-weight: 700;
    }
    .feature-card b {
        color: #64748b;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* 分割线弱化 */
    hr {
        border-top-color: #e2e8f0 !important;
        margin-top: 2rem;
        margin-bottom: 2rem;
    }
    </style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 2. 老版本 GRU 架构 (用于对比实验)
# ==========================================
class TaobaoBehaviorGRU(nn.Module):
    def __init__(self, num_categories=10000, num_behaviors=5, hidden_size=64):
        super(TaobaoBehaviorGRU, self).__init__()
        self.cat_embedding = nn.Embedding(
            num_embeddings=num_categories, embedding_dim=32
        )
        self.beh_embedding = nn.Embedding(
            num_embeddings=num_behaviors, embedding_dim=16
        )
        self.gru = nn.GRU(input_size=32 + 16, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 4)

    def forward(self, cat_seq, beh_seq):
        cat_embs = self.cat_embedding(cat_seq)
        beh_embs = self.beh_embedding(beh_seq)
        combined_input = torch.cat([cat_embs, beh_embs], dim=-1)
        _, hidden_state = self.gru(combined_input)
        return self.fc(hidden_state[-1])


# ==========================================
# 3. 数据与双引擎加载 (缓存加速)
# ==========================================
@st.cache_resource
def load_models(num_dense_features):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 加载 V2: Wide-DIN 模型
    din_model = ActualWideDIN(num_dense_features=num_dense_features).to(device)
    din_path = os.path.join(project_root, "models", "taobao_wide_din_actual.pth")
    if os.path.exists(din_path):
        din_model.load_state_dict(
            torch.load(din_path, map_location=device, weights_only=True)
        )
    din_model.eval()

    # 加载 V1: 基准 GRU 模型
    gru_model = TaobaoBehaviorGRU().to(device)
    gru_path = os.path.join(project_root, "models", "taobao_sequence_model.pth")
    if os.path.exists(gru_path):
        gru_model.load_state_dict(
            torch.load(gru_path, map_location=device, weights_only=True)
        )
    gru_model.eval()

    return din_model, gru_model, device


@st.cache_data
def load_dataset():
    pkl_file = os.path.join(project_root, "data", "processed", "user_sequences.pkl")
    csv_file = os.path.join(
        project_root, "data", "processed", "master_training_data.csv"
    )
    dataset = RealWideDINDataset(pkl_file, csv_file)
    return dataset


# ==========================================
# 4. 主控面板 UI
# ==========================================
st.title("Taobao AI Recommendation Platform")
st.markdown(
    "<span style='color:#64748b; font-size: 1.1rem;'>核心架构对比：时序记忆模型 (GRU) vs 全景视野深度注意力模型 (Wide-DIN)</span>",
    unsafe_allow_html=True,
)
st.divider()

try:
    with st.spinner("正在加载模型服务与特征库..."):
        dataset = load_dataset()
        din_model, gru_model, device = load_models(dataset.num_dense_features)
except Exception as e:
    st.error(f"引擎启动失败！请检查模型文件状态。系统错误详情: {e}")
    st.stop()

# 侧边栏: 控制器
st.sidebar.markdown("### 流量干预与模拟")
st.sidebar.caption(f"环境就绪: 共载入 {len(dataset)} 条全域特征快照。")

if st.sidebar.button("抽取随机用户进行测试", use_container_width=True):
    st.session_state["random_idx"] = random.randint(0, len(dataset) - 1)

if "random_idx" not in st.session_state:
    st.session_state["random_idx"] = 0

idx = st.session_state["random_idx"]
cat_seq, beh_seq, target_cat, dense_features, target_beh = dataset[idx]
user_row = dataset.csv_df.iloc[idx]
user_id = user_row["user_id"]

# ==========================================
# 5. 用户全景画像展示
# ==========================================
st.markdown(
    f"### 目标用户解构分析 | <span style='font-weight: 400; font-size: 1.2rem; color: #64748b;'>UID: {user_id}</span>",
    unsafe_allow_html=True,
)

# [Wide 侧] 宏观统计特征
st.markdown(
    "<div style='margin-bottom: 10px; margin-top: 15px; color:#475569;'><b>Wide 端：全局统计画像</b></div>",
    unsafe_allow_html=True,
)
cols = st.columns(4)
with cols[0]:
    st.markdown(
        f"<div class='feature-card'><b>历史总流量 (PV)</b><h2>{int(user_row.get('pv_count_user', 0))}</h2></div>",
        unsafe_allow_html=True,
    )
with cols[1]:
    st.markdown(
        f"<div class='feature-card'><b>历史加购频次</b><h2>{int(user_row.get('cart_count_user', 0))}</h2></div>",
        unsafe_allow_html=True,
    )
with cols[2]:
    st.markdown(
        f"<div class='feature-card'><b>全局活跃度因子</b><h2>{user_row.get('user_active_score', 0):.2f}</h2></div>",
        unsafe_allow_html=True,
    )
with cols[3]:
    st.markdown(
        f"<div class='feature-card'><b>高阶购买力认证</b><h2>{'是 (True)' if user_row.get('buy_count_user', 0) > 3 else '否 (False)'}</h2></div>",
        unsafe_allow_html=True,
    )

st.write("")  # 留白

# [Deep 侧] 微观时序特征
st.markdown(
    "<div style='margin-bottom: 10px; margin-top: 15px; color:#475569;'><b>Deep 端：微观时序决策链 (最新 5 步)</b></div>",
    unsafe_allow_html=True,
)
behavior_map = {
    0: "占位空值",
    1: "浏览 (View)",
    2: "收藏 (Fav)",
    3: "加购 (Cart)",
    4: "购买 (Buy)",
}

seq_len = len(beh_seq)
display_steps = 5
start_idx = max(0, seq_len - display_steps)

cols = st.columns(display_steps)
for i in range(display_steps):
    with cols[i]:
        if start_idx + i < seq_len:
            b_code = beh_seq[start_idx + i].item()
            c_code = cat_seq[start_idx + i].item()
            if b_code > 0:
                st.markdown(
                    f"<div class='timeline-box'><b>T - {display_steps - i}</b><br><br><span style='color: #2563eb; font-weight: 500;'>{behavior_map[b_code]}</span><br>类目 ID: {c_code}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='timeline-box'><b>T - {display_steps - i}</b><br><br><span style='color: #94a3b8;'>暂无动作</span><br>---</div>",
                    unsafe_allow_html=True,
                )

st.divider()

# ==========================================
# 6. AI 引擎在线竞技 (A/B Testing)
# ==========================================
st.markdown("### 模型实时推断结果对比")

# 准备 Tensor
c_seq_t = cat_seq.unsqueeze(0).to(device)
b_seq_t = beh_seq.unsqueeze(0).to(device)
t_cat_t = target_cat.unsqueeze(0).to(device)
d_feat_t = dense_features.unsqueeze(0).to(device)
actual_action = target_beh.item() + 1

# 推理
with torch.no_grad():
    # V2 预测
    out_din = din_model(c_seq_t, b_seq_t, t_cat_t, d_feat_t)
    prob_din = torch.softmax(out_din[0], dim=0) * 100
    pred_din = torch.argmax(out_din[0]).item() + 1

    # V1 预测
    out_gru = gru_model(c_seq_t, b_seq_t)
    prob_gru = torch.softmax(out_gru[0], dim=0) * 100
    pred_gru = torch.argmax(out_gru[0]).item() + 1

# 展示对比
col_v2, col_v1 = st.columns(2)


def draw_prediction_card(title, description, predicted, probabilities, actual):
    st.markdown(f"#### {title}")
    st.caption(description)

    match_status = "命中验证" if predicted == actual else "偏差识别"
    st.metric(
        label="基准事实 (Ground Truth)",
        value=behavior_map[actual],
        delta=match_status,
        delta_color="normal" if predicted == actual else "inverse",
    )
    st.metric(label="模型预判意图", value=behavior_map[predicted])

    st.markdown(
        "<br><b style='color:#475569; font-size:0.9rem;'>动作概率输出分布:</b>",
        unsafe_allow_html=True,
    )

    st.caption("浏览倾向 (View)")
    st.progress(int(probabilities[0].item()), text=f"{probabilities[0]:.2f}%")
    st.caption("收藏倾向 (Fav)")
    st.progress(int(probabilities[1].item()), text=f"{probabilities[1]:.2f}%")
    st.caption("加购倾向 (Cart)")
    st.progress(int(probabilities[2].item()), text=f"{probabilities[2]:.2f}%")
    st.caption("购买倾向 (Buy)")
    st.progress(int(probabilities[3].item()), text=f"{probabilities[3]:.2f}%")


with col_v2:
    draw_prediction_card(
        title="Model V2: Wide-DIN 融合架构",
        description="特征域: 时序动态注意力 + 大盘宏观画像辅助",
        predicted=pred_din,
        probabilities=prob_din,
        actual=actual_action,
    )

with col_v1:
    draw_prediction_card(
        title="Model V1: 基准 GRU 架构",
        description="特征域: 纯 RNN 序列特征，缺乏全局上下文",
        predicted=pred_gru,
        probabilities=prob_gru,
        actual=actual_action,
    )
