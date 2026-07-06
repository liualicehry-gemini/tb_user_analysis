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

# 💡 核心修复：自动识别项目根目录 (兼容 app.py 放在 src 目录下或根目录的情况)
if os.path.basename(current_dir) == "src":
    project_root = os.path.dirname(current_dir)
else:
    project_root = current_dir

sys.path.append(project_root)
sys.path.append(os.path.join(project_root, "src"))

# 导入你重命名的 Wide-DIN 架构
try:
    from advanced_din import ActualWideDIN, RealWideDINDataset
except ImportError:
    st.error(
        "⚠️ 导入失败：找不到 `advanced_din.py`。请确保它与 app.py 在同级目录或 src 目录下。"
    )
    st.stop()

# ==========================================
# 1. 页面配置与 UI 样式 (Dashboard 2.0)
# ==========================================
st.set_page_config(
    page_title="Taobao AI Engine V2",
    page_icon="🚀",
    layout="wide",  # 改为宽屏以支持双模型对比
)

st.markdown(
    """
    <style>
    .stProgress > div > div > div > div {
        background-image: linear-gradient(to right, #ff9900, #ff5500);
    }
    .timeline-box {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 15px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.05);
    }
    .feature-card {
        background-color: #ffffff;
        border-left: 5px solid #ff5500;
        padding: 10px 15px;
        border-radius: 5px;
        box-shadow: 1px 1px 4px rgba(0,0,0,0.1);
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
st.title("🚀 淘宝 AI 双塔推荐引擎 (A/B 测试平台)")
st.markdown(
    "**消融实验展现：** 对比纯序列模型 (GRU) 与 全视野特征融合模型 (Wide-DIN) 的商业洞察差异。"
)
st.divider()

try:
    with st.spinner("正在加载海量特征库与双神经网络引擎..."):
        dataset = load_dataset()
        din_model, gru_model, device = load_models(dataset.num_dense_features)
except Exception as e:
    st.error(f"引擎启动失败！请检查 models 文件夹下是否存在权重文件。错误详情: {e}")
    st.stop()

# 侧边栏
st.sidebar.header("🎯 流量模拟器")
st.sidebar.info(f"当前特征库包含 {len(dataset)} 条真实用户交互记录。")
if st.sidebar.button("🎲 抽取随机活跃用户", type="primary"):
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
st.subheader(f"👤 目标用户特征解构 (User ID: `{user_id}`)")

# [Wide 侧] 宏观统计特征
st.markdown("#### 📊 Wide 侧：大盘统计画像 (来自 6 张特征宽表)")
cols = st.columns(4)
with cols[0]:
    st.markdown(
        f"<div class='feature-card'><b>历史总点击 (PV)</b><h2>{int(user_row.get('pv_count_user', 0))}</h2></div>",
        unsafe_allow_html=True,
    )
with cols[1]:
    st.markdown(
        f"<div class='feature-card'><b>历史加购次数</b><h2>{int(user_row.get('cart_count_user', 0))}</h2></div>",
        unsafe_allow_html=True,
    )
with cols[2]:
    st.markdown(
        f"<div class='feature-card'><b>全局活跃度评分</b><h2>{user_row.get('user_active_score', 0):.2f}</h2></div>",
        unsafe_allow_html=True,
    )
with cols[3]:
    st.markdown(
        f"<div class='feature-card'><b>高频购买力标签</b><h2>{'是' if user_row.get('buy_count_user', 0) > 3 else '否'}</h2></div>",
        unsafe_allow_html=True,
    )

st.write("")  # 留白

# [Deep 侧] 微观时序特征
st.markdown("#### ⏱️ Deep 侧：微观行为序列 (近 5 步)")
behavior_map = {0: "Empty", 1: "👁️ 浏览", 2: "❤️ 收藏", 3: "🛒 加购", 4: "💰 购买"}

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
                    f"<div class='timeline-box'><b>Step -{display_steps - i}</b><br><br>{behavior_map[b_code]}<br>商品类目: {c_code}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='timeline-box'><b>Step -{display_steps - i}</b><br><br>无动作<br>---</div>",
                    unsafe_allow_html=True,
                )

st.divider()

# ==========================================
# 6. AI 引擎在线竞技 (A/B Testing)
# ==========================================
st.subheader("🤖 神经网络实时推理对抗")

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


def draw_prediction_card(title, predicted, probabilities, actual):
    st.markdown(f"### {title}")

    match_status = "✅ 预测精准" if predicted == actual else "❌ 预测失误"
    st.metric(
        label="当前真实操作",
        value=behavior_map[actual],
        delta=match_status,
        delta_color="normal" if predicted == actual else "inverse",
    )
    st.metric(label="AI 预测意图", value=behavior_map[predicted])

    st.markdown("**动作概率雷达:**")
    st.caption("👁️ 浏览")
    st.progress(int(probabilities[0].item()), text=f"{probabilities[0]:.2f}%")
    st.caption("❤️ 收藏")
    st.progress(int(probabilities[1].item()), text=f"{probabilities[1]:.2f}%")
    st.caption("🛒 加购")
    st.progress(int(probabilities[2].item()), text=f"{probabilities[2]:.2f}%")
    st.caption("💰 购买")
    st.progress(int(probabilities[3].item()), text=f"{probabilities[3]:.2f}%")


with col_v2:
    st.info("架构核心：Target Attention + 画像特征宽表")
    draw_prediction_card("👑 V2: Wide-DIN 模型", pred_din, prob_din, actual_action)

with col_v1:
    st.warning("架构核心：仅依赖 RNN 时序记忆，缺乏全局视野")
    draw_prediction_card("⚙️ V1: 基准 GRU 模型", pred_gru, prob_gru, actual_action)
