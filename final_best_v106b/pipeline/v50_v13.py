"""
V13 中药推荐 —— 双端词根 + 三跳图CF + 残差MultiDAE-TTA + 联合嵌套寻优
（WSL Ubuntu + RTX 3050 4GB 适配）
================================================================
相对原版改动（不改变模型数学语义）：

1. max_len 32 -> 16：数据中症状最多 16 个，第 17 位起永远被 mask，逐位等价
2. 每 batch 裁剪到真实最大长度：batch 内最大长度中位数仅 7，显著省算力
3. 4GB 显存保护：每折清理缓存；BATCH_SIZE 可用 HERB_BS 覆盖
4. 路径优先环境变量 HERB_BASE
5. 嵌套寻优搬到 GPU（原版 6000 候选 × 5 折 numpy 循环约需数小时）
================================================================
"""
import os
import ast
import time
import random
import warnings
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

# ======================== 1. 自动路径适配 ========================
if os.environ.get("HERB_BASE"):
    BASE_DIR = os.environ["HERB_BASE"]
else:
    CANDIDATE_DIRS = [
        "/home/lmy/projects/Herb_Recommendation_2026",
        "/content/drive/MyDrive/Herb_Recommendation_2026",
        "D:/Jupyter/Herb_Recommendation_2026",
        "./Herb_Recommendation_2026",
    ]
    BASE_DIR = next((d for d in CANDIDATE_DIRS if os.path.exists(os.path.join(d, "data"))), CANDIDATE_DIRS[0])

DATA_DIR = os.path.join(BASE_DIR, "data")
FEAT_DIR = os.path.join(BASE_DIR, "features")
RESULT_DIR = os.path.join(BASE_DIR, "result")
os.makedirs(RESULT_DIR, exist_ok=True)
print(f"使用数据目录: {BASE_DIR}", flush=True)

SEEDS = [42, 2026, 777]
N_FOLDS = 5
BATCH_SIZE = int(os.environ.get("HERB_BS", 256))
MAX_EPOCHS = 28
PATIENCE = 5
MAX_SEQ_LEN = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"当前运行设备: {DEVICE}", flush=True)
if DEVICE.type == "cuda":
    _p = torch.cuda.get_device_properties(0)
    print(f"  GPU: {_p.name}  显存: {_p.total_memory / 1024**3:.2f} GB  torch: {torch.__version__}", flush=True)
print(f"  BATCH_SIZE: {BATCH_SIZE}  MAX_SEQ_LEN: {MAX_SEQ_LEN}  SEEDS: {SEEDS}", flush=True)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================== 2. 数据、BGE 与双端中文词根加载 ========================
t0 = time.time()


def parse_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("["):
            return ast.literal_eval(val)
        return [int(x) for x in val.split(",") if x.strip()]
    return []


user_feat = pd.read_csv(os.path.join(DATA_DIR, "user_features.csv"))
items_df = pd.read_csv(os.path.join(DATA_DIR, "items.csv"))
symptoms_df = pd.read_csv(os.path.join(DATA_DIR, "symptoms.csv"))
train_inter = pd.read_csv(os.path.join(DATA_DIR, "train_interactions.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

sym_ids = sorted(symptoms_df["symptom_id"].unique())
sym2idx = {sid: idx + 1 for idx, sid in enumerate(sym_ids)}
num_symptoms = len(sym_ids) + 1

item_ids = sorted(items_df["item_id"].unique())
item2idx = {iid: idx for idx, iid in enumerate(item_ids)}
idx2item = {idx: iid for idx, iid in enumerate(item_ids)}
num_items = len(item_ids)


def load_bge_exact(npz_path, vec_key, id_key, target_ids, pad_zero=False):
    data = np.load(npz_path, allow_pickle=True)
    emb = data[vec_key].astype(np.float32)
    raw_ids = data[id_key]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    dim = emb.shape[1]
    offset = 1 if pad_zero else 0
    out = np.zeros((len(target_ids) + offset, dim), dtype=np.float32)
    id2row = {int(rid): i for i, rid in enumerate(raw_ids)}
    for idx, tid in enumerate(target_ids):
        if tid in id2row:
            out[idx + offset] = emb[id2row[tid]]
    return out


sym_bge = load_bge_exact(os.path.join(FEAT_DIR, "symptom_bge.npz"), "vectors", "symptom_ids", sym_ids, pad_zero=True)
herb_bge = load_bge_exact(os.path.join(FEAT_DIR, "herb_bge.npz"), "vectors", "item_ids", item_ids, pad_zero=False)

sym_name_map = symptoms_df.set_index("symptom_id")["symptom_name"].fillna("").to_dict()
ordered_sym_names = [str(sym_name_map.get(sid, "")) for sid in sym_ids]
sym_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
raw_sym_char = sym_char_vec.fit_transform(ordered_sym_names).toarray().astype(np.float32)
raw_sym_char /= (np.linalg.norm(raw_sym_char, axis=1, keepdims=True) + 1e-8)
sym_char = np.vstack([np.zeros((1, raw_sym_char.shape[1]), dtype=np.float32), raw_sym_char])

herb_name_map = items_df.set_index("item_id")["herb_name"].fillna("").to_dict()
ordered_herb_names = [str(herb_name_map.get(iid, "")) for iid in item_ids]
herb_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
herb_char = herb_char_vec.fit_transform(ordered_herb_names).toarray().astype(np.float32)
herb_char /= (np.linalg.norm(herb_char, axis=1, keepdims=True) + 1e-8)
print(f"症状词根维度: {sym_char.shape[1]} | 草药词根维度: {herb_char.shape[1]}", flush=True)

user_herbs = train_inter.groupby("user_id")["item_id"].apply(list).to_dict()
train_df = user_feat[user_feat["user_id"].isin(user_herbs.keys())].copy().reset_index(drop=True)
train_df["symptom_list"] = train_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
train_df["herb_list"] = train_df["user_id"].apply(lambda u: [item2idx[i] for i in user_herbs[u] if i in item2idx])
test_df["symptom_list"] = test_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])

Y_train = np.zeros((len(train_df), num_items), dtype=np.float32)
for i, herbs in enumerate(train_df["herb_list"]):
    Y_train[i, herbs] = 1.0


# ======================== 3. 评测指标与三跳图矩阵构建 ========================
def calc_f1_at_k_fast(y_true_mat, pred_scores, k=5):
    top_k_preds = np.argpartition(-pred_scores, k, axis=1)[:, :k]
    row_idx = np.arange(len(pred_scores))[:, None]
    hits = (y_true_mat[row_idx, top_k_preds] > 0).sum(axis=1).astype(np.float32)
    true_counts = (y_true_mat > 0).sum(axis=1).astype(np.float32)
    valid = true_counts > 0
    hits, true_counts = hits[valid], true_counts[valid]
    prec, rec = hits / k, hits / true_counts
    denom = prec + rec
    return float(np.mean(np.where(denom > 0, 2 * prec * rec / denom, 0.0)))


def row_zscore(mat):
    return (mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-8)


def duplicate_row_weights(y_rows, power=1.0):
    """Downweight exact duplicate prescriptions within the training fold."""
    keys = [row.tobytes() for row in np.packbits(y_rows.astype(bool), axis=1)]
    counts = Counter(keys)
    counts_arr = np.array([counts[k] for k in keys], dtype=np.float32)
    w = (1.0 / counts_arr) ** power
    return (w / w.mean()).astype(np.float32)


def compute_graph_matrices(X_tr_tfidf, Y_tr, sym_bge_mat, herb_bge_mat):
    R = X_tr_tfidf.T @ Y_tr
    deg_s = np.sqrt(R.sum(axis=1, keepdims=True) + 1e-8)
    deg_h = np.sqrt(R.sum(axis=0, keepdims=True) + 1e-8)
    R_norm = R / (deg_s * deg_h)

    s0, h0 = sym_bge_mat, herb_bge_mat
    s1, h1 = R_norm @ h0, R_norm.T @ s0
    s2, h2 = R_norm @ h1, R_norm.T @ s1
    s3, h3 = R_norm @ h2, R_norm.T @ s2
    s_gcn = (s0 + s1 + s2 + s3) * 0.25
    h_gcn = (h0 + h1 + h2 + h3) * 0.25
    s_gcn /= (np.linalg.norm(s_gcn, axis=1, keepdims=True) + 1e-8)
    h_gcn /= (np.linalg.norm(h_gcn, axis=1, keepdims=True) + 1e-8)

    R_3hop = R_norm @ (R_norm.T @ R_norm)
    R_3hop /= (np.linalg.norm(R_3hop, axis=1, keepdims=True) + 1e-8)

    C = Y_tr.T @ Y_tr
    np.fill_diagonal(C, 0.0)
    deg_c = np.sqrt(C.sum(axis=1, keepdims=True) + 1e-8)
    A_hh = C / (deg_c * deg_c.T)
    herb_counts = Y_tr.sum(axis=0, keepdims=True).T + 20.0
    P_hh = C / herb_counts
    G_hh = 0.5 * A_hh + 0.5 * P_hh
    return (s_gcn.astype(np.float32), h_gcn.astype(np.float32),
            A_hh.astype(np.float32), G_hh.astype(np.float32), R_3hop.astype(np.float32))


# ======================== 4. 特征构建与预张量化 ========================
def build_sparse_symptom_matrix(df, num_cols):
    rows, cols = [], []
    for r, syms in enumerate(df["symptom_list"]):
        for s in set(syms):
            rows.append(r)
            cols.append(s)
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(df), num_cols))


tfidf = TfidfTransformer(sublinear_tf=True)
X_train_tfidf = tfidf.fit_transform(build_sparse_symptom_matrix(train_df, num_symptoms)).toarray().astype(np.float32)
X_test_tfidf = tfidf.transform(build_sparse_symptom_matrix(test_df, num_symptoms)).toarray().astype(np.float32)


def build_clean_features(df, tfidf_mat, bge_mat, char_mat):
    weights = tfidf_mat / (tfidf_mat.sum(axis=1, keepdims=True) + 1e-8)
    mean_bge = weights @ bge_mat
    mean_char = weights @ char_mat
    max_bge = np.zeros_like(mean_bge)
    cnt_feat = np.zeros((len(df), 1), dtype=np.float32)
    for i, syms in enumerate(df["symptom_list"]):
        uniq = list(set(syms))
        cnt_feat[i, 0] = np.log1p(len(uniq))
        if len(uniq) > 0:
            max_bge[i] = bge_mat[uniq].max(axis=0)
    return np.hstack([tfidf_mat, mean_bge, 0.5 * max_bge, 0.35 * mean_char, 0.2 * cnt_feat]).astype(np.float32)


def build_graph_enriched_features(clean_mat, tfidf_mat, gcn_mat):
    weights = tfidf_mat / (tfidf_mat.sum(axis=1, keepdims=True) + 1e-8)
    mean_gcn = weights @ gcn_mat
    return np.hstack([clean_mat, 0.5 * mean_gcn]).astype(np.float32)


def compute_max_gcn_sim(df, sym_gcn_mat, herb_gcn_mat):
    sim_table = (sym_gcn_mat @ herb_gcn_mat.T).astype(np.float32)
    out = np.zeros((len(df), num_items), dtype=np.float32)
    for i, syms in enumerate(df["symptom_list"]):
        if len(syms) > 0:
            out[i] = sim_table[syms].max(axis=0)
    return out


X_train_clean = build_clean_features(train_df, X_train_tfidf, sym_bge, sym_char)
X_test_clean = build_clean_features(test_df, X_test_tfidf, sym_bge, sym_char)
X_tr_clean_t = torch.from_numpy(X_train_clean).to(DEVICE)
X_te_clean_t = torch.from_numpy(X_test_clean).to(DEVICE)


def build_seq_tensors(sym_lists, max_len=MAX_SEQ_LEN):
    n = len(sym_lists)
    seq_arr = np.zeros((n, max_len), dtype=np.int64)
    mask_arr = np.ones((n, max_len), dtype=bool)
    for i, syms in enumerate(sym_lists):
        s = list(dict.fromkeys(syms))[:max_len]
        if len(s) == 0:
            mask_arr[i, 0] = False
        else:
            seq_arr[i, :len(s)] = s
            mask_arr[i, :len(s)] = False
    return torch.from_numpy(seq_arr).to(DEVICE), torch.from_numpy(mask_arr).to(DEVICE)


X_tr_seq_t, X_tr_mask_t = build_seq_tensors(train_df["symptom_list"].tolist())
X_te_seq_t, X_te_mask_t = build_seq_tensors(test_df["symptom_list"].tolist())
Y_tr_t = torch.from_numpy(Y_train).to(DEVICE)


def seq_batch(src_seq, src_mask, idx):
    sq = src_seq[idx]
    mk = src_mask[idx]
    tl = max(int((~mk).sum(dim=1).max().item()), 1)
    return sq[:, :tl], mk[:, :tl]


# ======================== 5. 损失函数与草药词根增强模型 ========================
class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=3, gamma_pos=0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, targets, weights=None):
        xs_pos = torch.sigmoid(logits)
        xs_neg = (1.0 - xs_pos + self.clip).clamp(max=1)
        loss = targets * torch.log(xs_pos.clamp(min=self.eps)) + (1 - targets) * torch.log(xs_neg.clamp(min=self.eps))
        pt = xs_pos * targets + xs_neg * (1 - targets)
        loss *= torch.pow(1 - pt, self.gamma_pos * targets + self.gamma_neg * (1 - targets))
        row = -loss.sum(dim=1)
        return (row * weights).mean() if weights is not None else row.mean()


class HybridRecLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, weights=None):
        target_dist = targets / targets.sum(dim=1, keepdim=True).clamp(min=1.0)
        listnet_loss = -(target_dist * F.log_softmax(logits, dim=-1)).sum(dim=1)
        row = listnet_loss + self.bce_weight * self.bce(logits, targets).mean(dim=1)
        return (row * weights).mean() if weights is not None else row.mean()


class SmoothedMultinomialDAELoss(nn.Module):
    """标签平滑多项式似然损失，防止复杂方剂对长尾药味过度自信"""

    def __init__(self, bce_weight=0.5, eps=0.02):
        super().__init__()
        self.bce_weight = bce_weight
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, weights=None):
        num_cls = targets.shape[-1]
        smooth_targets = targets * (1.0 - self.eps) + (self.eps / num_cls)
        mult_loss = -(smooth_targets * F.log_softmax(logits, dim=-1)).sum(dim=1)
        row = mult_loss + self.bce_weight * self.bce(logits, targets).mean(dim=1)
        return (row * weights).mean() if weights is not None else row.mean()


class HerbSemanticHead(nn.Module):
    """融合草药图向量 + 草药中文药性/炮制词根向量的输出空间"""

    def __init__(self, in_dim, herb_gcn, herb_char, proj_dim=256):
        super().__init__()
        self.register_buffer("herb_gcn", torch.tensor(herb_gcn, dtype=torch.float32))
        self.register_buffer("herb_char", torch.tensor(herb_char, dtype=torch.float32))
        self.user_proj = nn.Linear(in_dim, proj_dim)
        self.herb_gcn_proj = nn.Linear(herb_gcn.shape[1], proj_dim)
        self.herb_char_proj = nn.Linear(herb_char.shape[1], proj_dim)
        self.logit_scale = nn.Parameter(torch.tensor(10.0))

    def forward(self, h):
        u = F.normalize(self.user_proj(h), dim=-1)
        v = F.normalize(self.herb_gcn_proj(self.herb_gcn) + 0.5 * self.herb_char_proj(self.herb_char), dim=-1)
        return (u @ v.T) * self.logit_scale


class SetLightGCNTransformerV3(nn.Module):
    def __init__(self, num_symptoms, num_items, sym_bge, sym_gcn, herb_gcn, herb_char, A_hh,
                 d_model=256, nhead=4, num_layers=2, dropout=0.3):
        super().__init__()
        self.sym_id_emb = nn.Embedding(num_symptoms, d_model, padding_idx=0)
        self.register_buffer("sym_bge", torch.tensor(sym_bge, dtype=torch.float32))
        self.register_buffer("sym_gcn", torch.tensor(sym_gcn, dtype=torch.float32))
        self.sym_bge_proj = nn.Linear(sym_bge.shape[1], d_model)
        self.sym_gcn_proj = nn.Linear(sym_gcn.shape[1], d_model)
        self.sym_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attn_pool = nn.Linear(d_model, 1)

        self.direct_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, num_items)
        )
        self.sem_head = HerbSemanticHead(d_model, herb_gcn, herb_char, proj_dim=256)
        self.register_buffer("A_hh", torch.tensor(A_hh, dtype=torch.float32))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.05))

    def forward(self, seq, pad_mask):
        x = self.sym_norm(
            self.sym_id_emb(seq) + self.sym_bge_proj(self.sym_bge[seq]) + self.sym_gcn_proj(self.sym_gcn[seq])
        )
        x = self.transformer(x, src_key_padding_mask=pad_mask)
        attn_w = F.softmax(self.attn_pool(x).squeeze(-1).masked_fill(pad_mask, -1e9), dim=-1).unsqueeze(-1)
        pooled = (x * attn_w).sum(dim=1)
        base_logits = self.direct_head(pooled) + self.sem_head(pooled)
        return base_logits + self.cooc_alpha * (base_logits @ self.A_hh)


class SetLightGCNSwiGLUV3(nn.Module):
    def __init__(self, in_dim, num_items, herb_gcn, herb_char, A_hh, hidden_dim=512, dropout=0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.direct_head = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_items)
        )
        self.sem_head = HerbSemanticHead(hidden_dim, herb_gcn, herb_char, proj_dim=256)
        self.register_buffer("A_hh", torch.tensor(A_hh, dtype=torch.float32))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        h = self.input_proj(self.in_drop(x))
        u, v = self.gate_proj(h).chunk(2, dim=-1)
        h = h + self.down_proj(F.silu(u) * v)
        base_logits = self.direct_head(h) + self.sem_head(h)
        return base_logits + self.cooc_alpha * (base_logits @ self.A_hh)


class DeepSwiGLUV3(nn.Module):
    def __init__(self, in_dim, num_items, herb_gcn, herb_char, G_hh, hidden_dim=512, dropout=0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.gate1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down1 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.gate2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down2 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))

        self.direct_head = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_items)
        )
        self.sem_head = HerbSemanticHead(hidden_dim, herb_gcn, herb_char, proj_dim=256)
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.06))

    def forward(self, x, sim_prior):
        h = self.input_proj(self.in_drop(x))
        u1, v1 = self.gate1(h).chunk(2, dim=-1)
        h = h + self.down1(F.silu(u1) * v1)
        u2, v2 = self.gate2(h).chunk(2, dim=-1)
        h = h + self.down2(F.silu(u2) * v2)
        base_logits = self.direct_head(h) + self.sem_head(h) + self.prior_scale * sim_prior
        return base_logits + self.cooc_alpha * (base_logits @ self.G_hh)


class SetLightGCNDCNv3(nn.Module):
    def __init__(self, in_dim, num_items, herb_gcn, herb_char, G_hh, hidden_dim=512, dropout=0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.cross1 = nn.Linear(hidden_dim, hidden_dim)
        self.cross2 = nn.Linear(hidden_dim, hidden_dim)
        nn.init.normal_(self.cross1.weight, std=0.01)
        nn.init.normal_(self.cross2.weight, std=0.01)
        self.cross_norm = nn.LayerNorm(hidden_dim)

        self.gate = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))

        comb_dim = hidden_dim * 2
        self.direct_head = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(comb_dim, num_items)
        )
        self.sem_head = HerbSemanticHead(comb_dim, herb_gcn, herb_char, proj_dim=256)
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.06))

    def forward(self, x, sim_prior):
        x0 = self.input_proj(self.in_drop(x))
        c1 = x0 * self.cross1(x0) + x0
        c2 = self.cross_norm(x0 * self.cross2(c1) + c1)
        u, v = self.gate(x0).chunk(2, dim=-1)
        hd = x0 + self.down(F.silu(u) * v)
        h = torch.cat([c2, hd], dim=-1)
        base_logits = self.direct_head(h) + self.sem_head(h) + self.prior_scale * sim_prior
        return base_logits + self.cooc_alpha * (base_logits @ self.G_hh)


class ResidualMultiDAE(nn.Module):
    """升级版残差去噪自编码器 + 草药词根投影"""

    def __init__(self, in_dim, num_items, herb_gcn, herb_char, G_hh,
                 enc_dim=640, latent_dim=384, mask_prob=0.40):
        super().__init__()
        self.mask_prob = mask_prob
        self.mask_drop = nn.Dropout(mask_prob)
        self.in_layer = nn.Sequential(
            nn.Linear(in_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.Tanh()
        )
        self.res_block = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(enc_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.Tanh()
        )
        self.to_latent = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(enc_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.Tanh()
        )
        self.decoder = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(latent_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.GELU(),
            nn.Linear(enc_dim, num_items)
        )
        self.sem_head = HerbSemanticHead(latent_dim, herb_gcn, herb_char, proj_dim=256)
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        h = self.in_layer(self.mask_drop(F.normalize(x, dim=-1)))
        h = h + self.res_block(h)
        z = self.to_latent(h)
        logits = self.decoder(z) + self.sem_head(z)
        return logits + self.cooc_alpha * (logits @ self.G_hh)


# ======================== 6. 训练（含 MultiDAE 多视角推理增强） ========================
def predict_batches(model, mode, idx_t=None, X_den_t=None, X_sim_t=None, is_test=False, tta_dae=False):
    model.eval()
    n = len(X_te_seq_t) if is_test else len(idx_t)
    preds = []
    with torch.no_grad():
        for start in range(0, n, 1024):
            sl = slice(start, start + 1024)
            if mode == "seq":
                if is_test:
                    out = model(X_te_seq_t[sl], X_te_mask_t[sl])
                else:
                    sq, mk = seq_batch(X_tr_seq_t, X_tr_mask_t, idx_t[sl])
                    out = model(sq, mk)
            elif mode in ("dense", "dae"):
                xb = X_den_t[sl] if is_test else X_den_t[idx_t[sl]]
                out = model(xb)
                if mode == "dae" and tta_dae:
                    orig_p = model.mask_drop.p
                    try:
                        model.mask_drop.p = 0.15
                        model.mask_drop.train()
                        tta_sum = sum(model(xb) for _ in range(4)) * 0.25
                        out = 0.6 * out + 0.4 * tta_sum
                    finally:
                        model.mask_drop.p = orig_p
                        model.mask_drop.eval()
            else:
                xb = X_den_t[sl] if is_test else X_den_t[idx_t[sl]]
                sb = X_sim_t[sl] if is_test else X_sim_t[idx_t[sl]]
                out = model(xb, sb)
            preds.append(out.cpu().numpy())
    return np.vstack(preds)


def train_multiseed_fold(model_fn, tr_idx_t, val_idx_t, val_y_np, criterion,
                         X_tr_den_t=None, X_te_den_t=None, X_tr_sim_t=None, X_te_sim_t=None,
                         lr=1.1e-3, mode="seq", seeds=SEEDS, train_row_weights=None,
                         ckpt_path=None):
    # V50 resume: if this (fold, model) already has a saved result, reuse it.
    if ckpt_path and os.path.exists(ckpt_path):
        z = np.load(ckpt_path)
        print(f"    [V50 resume] loaded {os.path.basename(ckpt_path)}", flush=True)
        return (calc_f1_at_k_fast(val_y_np, z["val"]), z["val"], z["test"])
    val_scores_sum = np.zeros((len(val_idx_t), num_items), dtype=np.float32)
    te_scores_sum = np.zeros((len(X_te_seq_t), num_items), dtype=np.float32)
    n_tr = len(tr_idx_t)

    for s in seeds:
        seed_everything(s)
        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
        best_f1, best_val, best_state, no_improve = 0.0, None, None, 0

        for epoch in range(MAX_EPOCHS):
            model.train()
            perm = tr_idx_t[torch.randperm(n_tr, device=DEVICE)]
            for start in range(0, n_tr, BATCH_SIZE):
                idx = perm[start:start + BATCH_SIZE]
                opt.zero_grad()
                if mode == "seq":
                    sq, mk = seq_batch(X_tr_seq_t, X_tr_mask_t, idx)
                    out = model(sq, mk)
                elif mode in ("dense", "dae"):
                    out = model(X_tr_den_t[idx])
                else:
                    out = model(X_tr_den_t[idx], X_tr_sim_t[idx])
                if train_row_weights is not None:
                    loss = criterion(out, Y_tr_t[idx], train_row_weights[idx])
                else:
                    loss = criterion(out, Y_tr_t[idx])
                loss.backward()
                opt.step()
            sch.step()

            val_preds = predict_batches(model, mode, val_idx_t, X_tr_den_t, X_tr_sim_t, is_test=False, tta_dae=False)
            f1 = calc_f1_at_k_fast(val_y_np, val_preds)
            if f1 > best_f1:
                best_f1, best_val = f1, val_preds
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= PATIENCE:
                    break

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        if mode == "dae":
            best_val = predict_batches(model, mode, val_idx_t, X_tr_den_t, X_tr_sim_t, is_test=False, tta_dae=True)
        t_preds = predict_batches(model, mode, None, X_te_den_t, X_te_sim_t, is_test=True, tta_dae=(mode == "dae"))

        val_scores_sum += row_zscore(best_val) / len(seeds)
        te_scores_sum += row_zscore(t_preds) / len(seeds)

        del model, opt, sch
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    if ckpt_path:
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        np.savez(ckpt_path, val=val_scores_sum, test=te_scores_sum)
        print(f"    [V50 checkpoint] saved {os.path.basename(ckpt_path)}", flush=True)
    return calc_f1_at_k_fast(val_y_np, val_scores_sum), val_scores_sum, te_scores_sum


# ======================== 7. 标准 5 折交叉验证 ========================
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
oof_list = [np.zeros((len(train_df), num_items), dtype=np.float32) for _ in range(6)]
test_list = [np.zeros((len(test_df), num_items), dtype=np.float32) for _ in range(6)]

for fold, (tr_idx, val_idx) in enumerate(kf.split(train_df)):
    f_start = time.time()
    print(f"\n==================== Fold {fold + 1}/{N_FOLDS} ====================", flush=True)
    val_y_np = Y_train[val_idx]
    tr_idx_t = torch.from_numpy(tr_idx).to(DEVICE)
    val_idx_t = torch.from_numpy(val_idx).to(DEVICE)
    w_full_np = np.zeros(len(Y_train), dtype=np.float32)
    L_tr = Y_train[tr_idx].sum(1).astype(np.float32)
    len_w = L_tr / (5.0 + L_tr)
    len_w = (len_w / len_w.mean()).astype(np.float32)
    w_full_np[tr_idx] = duplicate_row_weights(Y_train[tr_idx], 1.0) * len_w
    w_full_np[tr_idx] /= w_full_np[tr_idx].mean()
    W_tr_t = torch.from_numpy(w_full_np).to(DEVICE)
    print(f"  [V50] dedup+len row-weight ESS={w_full_np[tr_idx].sum()**2/(w_full_np[tr_idx]**2).sum():.0f}"
          f"/{len(tr_idx)}", flush=True)

    sym_gcn, herb_gcn, A_hh, G_hh, R_3hop = compute_graph_matrices(
        X_train_tfidf[tr_idx], Y_train[tr_idx], sym_bge, herb_bge)

    X_train_graph = build_graph_enriched_features(X_train_clean, X_train_tfidf, sym_gcn)
    X_test_graph = build_graph_enriched_features(X_test_clean, X_test_tfidf, sym_gcn)
    X_tr_graph_t = torch.from_numpy(X_train_graph).to(DEVICE)
    X_te_graph_t = torch.from_numpy(X_test_graph).to(DEVICE)

    X_tr_sim_t = torch.from_numpy(compute_max_gcn_sim(train_df, sym_gcn, herb_gcn)).to(DEVICE)
    X_te_sim_t = torch.from_numpy(compute_max_gcn_sim(test_df, sym_gcn, herb_gcn)).to(DEVICE)

    # M1
    X_tr_r, X_val_r = X_train_clean[tr_idx], X_train_clean[val_idx]
    XtX = X_tr_r.T @ X_tr_r
    XtX[np.diag_indices_from(XtX)] += 22.0
    W = np.linalg.solve(XtX, X_tr_r.T @ Y_train[tr_idx])
    v_cf = row_zscore(X_train_tfidf[val_idx] @ R_3hop)
    t_cf = row_zscore(X_test_tfidf @ R_3hop)
    oof_list[0][val_idx] = row_zscore(row_zscore(X_val_r @ W) + 0.25 * v_cf)
    test_list[0] += row_zscore(row_zscore(X_test_clean @ W) + 0.25 * t_cf) / N_FOLDS
    print(f"[M1 - GraphCF-CharBGE-Ridge]   F1@5: {calc_f1_at_k_fast(val_y_np, oof_list[0][val_idx]):.5f}", flush=True)

    # M2
    f1_2, v2, t2 = train_multiseed_fold(
        lambda: SetLightGCNTransformerV3(num_symptoms, num_items, sym_bge, sym_gcn, herb_gcn, herb_char, A_hh),
        tr_idx_t, val_idx_t, val_y_np, AsymmetricLoss(), lr=1e-3, mode="seq", seeds=SEEDS,
        train_row_weights=W_tr_t,
        ckpt_path=os.path.join(RESULT_DIR, "v50", "ckpt", f"v13_f{fold}_M2.npz")
    )
    oof_list[1][val_idx] = v2
    test_list[1] += t2 / N_FOLDS
    print(f"[M2 - SetLightGCN-TransV3-ASL] F1@5: {f1_2:.5f}", flush=True)

    # M3
    f1_3, v3, t3 = train_multiseed_fold(
        lambda: SetLightGCNSwiGLUV3(X_train_clean.shape[1], num_items, herb_gcn, herb_char, A_hh),
        tr_idx_t, val_idx_t, val_y_np, AsymmetricLoss(), X_tr_clean_t, X_te_clean_t, lr=1e-3, mode="dense", seeds=SEEDS,
        train_row_weights=W_tr_t,
        ckpt_path=os.path.join(RESULT_DIR, "v50", "ckpt", f"v13_f{fold}_M3.npz")
    )
    oof_list[2][val_idx] = v3
    test_list[2] += t3 / N_FOLDS
    print(f"[M3 - Clean-SwiGLUV3-ASL]      F1@5: {f1_3:.5f}", flush=True)

    # M4
    f1_4, v4, t4 = train_multiseed_fold(
        lambda: DeepSwiGLUV3(X_train_graph.shape[1], num_items, herb_gcn, herb_char, G_hh),
        tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5), X_tr_graph_t, X_te_graph_t,
        X_tr_sim_t, X_te_sim_t, lr=1.1e-3, mode="graph_sim", seeds=SEEDS,
        train_row_weights=W_tr_t,
        ckpt_path=os.path.join(RESULT_DIR, "v50", "ckpt", f"v13_f{fold}_M4.npz")
    )
    oof_list[3][val_idx] = v4
    test_list[3] += t4 / N_FOLDS
    print(f"[M4 - DeepSwiGLUV3-LN]         F1@5: {f1_4:.5f}", flush=True)

    # M5
    f1_5, v5, t5 = train_multiseed_fold(
        lambda: SetLightGCNDCNv3(X_train_graph.shape[1], num_items, herb_gcn, herb_char, G_hh),
        tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5), X_tr_graph_t, X_te_graph_t,
        X_tr_sim_t, X_te_sim_t, lr=1.1e-3, mode="graph_sim", seeds=SEEDS,
        train_row_weights=W_tr_t,
        ckpt_path=os.path.join(RESULT_DIR, "v50", "ckpt", f"v13_f{fold}_M5.npz")
    )
    oof_list[4][val_idx] = v5
    test_list[4] += t5 / N_FOLDS
    print(f"[M5 - SetLightGCN-DCNv3-LN]    F1@5: {f1_5:.5f}", flush=True)

    # M6
    f1_6, v6, t6 = train_multiseed_fold(
        lambda: ResidualMultiDAE(X_train_clean.shape[1], num_items, herb_gcn, herb_char, G_hh),
        tr_idx_t, val_idx_t, val_y_np, SmoothedMultinomialDAELoss(0.5, eps=0.02),
        X_tr_clean_t, X_te_clean_t, lr=1.2e-3, mode="dae", seeds=SEEDS,
        train_row_weights=W_tr_t,
        ckpt_path=os.path.join(RESULT_DIR, "v50", "ckpt", f"v13_f{fold}_M6.npz")
    )
    oof_list[5][val_idx] = v6
    test_list[5] += t6 / N_FOLDS
    print(f"[M6 - Residual-MultiDAE-TTA]   F1@5: {f1_6:.5f}  (耗时: {time.time() - f_start:.1f}s)", flush=True)

    del X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t, X_train_graph, X_test_graph
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

# ======================== 8. 保存并联合历史矩阵做 GPU 嵌套寻优 ========================
oof_v13 = np.stack(oof_list, axis=0)
test_v13 = np.stack(test_list, axis=0)
V50_DIR = os.path.join(RESULT_DIR, "v50")
os.makedirs(V50_DIR, exist_ok=True)
np.save(os.path.join(V50_DIR, "oof_v13_dedup_len.npy"), oof_v13)
np.save(os.path.join(V50_DIR, "test_v13_dedup_len.npy"), test_v13)
print("\n[V50] saved dedup+len v13 matrices; exiting before legacy blending", flush=True)
raise SystemExit(0)

print("\n==================== V13 单模 5-Fold OOF 总结 ====================", flush=True)
names = [
    "M1 (GraphCF-CharBGE-Ridge)",
    "M2 (SetLightGCN-TransV3-ASL)",
    "M3 (Clean-SwiGLUV3-ASL)",
    "M4 (DeepSwiGLUV3-LN)",
    "M5 (SetLightGCN-DCNv3-LN)",
    "M6 (Residual-MultiDAE-TTA)",
]
for name, oof_m in zip(names, oof_list):
    print(f">>> OOF {name:28s}: {calc_f1_at_k_fast(Y_train, oof_m):.5f}")

oof_pool, test_pool = [oof_v13], [test_v13]
for tag in ["v12b", "v12"]:
    op = os.path.join(RESULT_DIR, f"oof_{tag}.npy")
    tp = os.path.join(RESULT_DIR, f"test_{tag}.npy")
    if os.path.exists(op) and os.path.exists(tp):
        ov, tv = np.load(op), np.load(tp)
        if ov.shape[1:] == oof_v13.shape[1:] and tv.shape[1:] == test_v13.shape[1:]:
            oof_pool.append(ov)
            test_pool.append(tv)
            print(f"已加载历史矩阵 {tag} ({ov.shape[0]} 路模型) 加入联合嵌套寻优", flush=True)
            break

oof_all = np.concatenate(oof_pool, axis=0)
test_all = np.concatenate(test_pool, axis=0)
M_total = oof_all.shape[0]

rng = np.random.default_rng(42)
alpha_dir = np.ones(M_total, dtype=np.float32) * 2.0
alpha_dir[0] = 0.6
if M_total > 6:
    alpha_dir[6] = 0.6
weight_cands = rng.dirichlet(alpha_dir, size=6000).astype(np.float32)

# GPU 预计算
true_counts = Y_train.sum(axis=1)
row_w = np.where(true_counts > 0, 2.0 / (5.0 + true_counts), 0.0).astype(np.float32)
Y_bin_gpu = torch.from_numpy(Y_train > 0).to(DEVICE)
row_w_gpu = torch.from_numpy(row_w).to(DEVICE)

splits = list(kf.split(train_df))
best_power, best_nested_f1, best_avg_w = 1.0, 0.0, None

print(f"\n=== GPU 嵌套寻优（模型池 {M_total} 路，候选 {len(weight_cands)}）===", flush=True)
for p in [0.95, 1.0, 1.05]:
    oof_p = np.sign(oof_all) * (np.abs(oof_all) ** p)
    nested_oof = np.zeros_like(Y_train)
    fold_ws = []
    for fi, (tr_idx, val_idx) in enumerate(splits):
        oof_tr_gpu = torch.from_numpy(np.ascontiguousarray(oof_p[:, tr_idx, :])).to(DEVICE)
        Y_tr_gpu = Y_bin_gpu[tr_idx]
        w_tr_gpu = row_w_gpu[tr_idx]
        n_valid_tr = float((true_counts[tr_idx] > 0).sum())

        best_sc, best_w = -1.0, weight_cands[0]
        for w in weight_cands:
            wv = torch.from_numpy(w).to(DEVICE)
            blend = torch.tensordot(wv, oof_tr_gpu, dims=([0], [0]))
            topk = torch.topk(blend, 5, dim=1).indices
            hits = Y_tr_gpu.gather(1, topk).sum(dim=1).float()
            sc = float((hits * w_tr_gpu).sum().item() / n_valid_tr)
            if sc > best_sc:
                best_sc, best_w = sc, w
        fold_ws.append(best_w)
        nested_oof[val_idx] = np.tensordot(best_w, oof_p[:, val_idx, :], axes=(0, 0))
        del oof_tr_gpu
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    nested_f1 = calc_f1_at_k_fast(Y_train, nested_oof)
    avg_w = np.mean(fold_ws, axis=0)
    print(f"Power={p:.2f} | 严格无偏嵌套 OOF F1@5 ({M_total}模型池): {nested_f1:.5f}", flush=True)
    if nested_f1 > best_nested_f1:
        best_nested_f1 = nested_f1
        best_power = p
        best_avg_w = avg_w

w_str = ", ".join(f"{x:.3f}" for x in best_avg_w)
print(f"\n>>> 最终最优嵌套 OOF F1@5: {best_nested_f1:.5f} (对比 V12b: 0.24178)")
print(f">>> 平均模型权重: [{w_str}]")

test_p = np.sign(test_all) * (np.abs(test_all) ** best_power)
final_test_scores = np.tensordot(best_avg_w, test_p, axes=(0, 0))
top5_indices = np.argsort(-final_test_scores, axis=1)[:, :5]

sub_df = pd.DataFrame({
    "user_id": test_df["user_id"],
    "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in top5_indices]
})

out_path = os.path.join(RESULT_DIR, "submission_v13.csv")
sub_df.to_csv(out_path, index=False)
print(f"\n全部完成！总耗时: {time.time() - t0:.1f}s | 已保存至: {out_path}")
print(sub_df.head())
