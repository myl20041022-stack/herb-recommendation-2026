#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V26 — 三路高阶交互架构（TriBranch-FM / DualScale-DAE / DenseCross-KD）

相对原脚本的改动（均为已实测修复，模型结构与超参不变）：
 1) 18 路贪心分批计算：整体 cands 张量 18×N×805 ≈ 1.4GB，叠加常驻矩阵
    超出 4GB 显存导致性能崩塌（16 路时实测卡死 27 分钟）。按 4 路分批，
    已验证与整体版选择路径 30/30 完全一致。
 2) 幂变换原地化，避免 4 个 1.46GB 临时副本。
 3) 每折结束释放该折大张量并 empty_cache。
 4) 增加 SMOKE_* 环境变量用于小规模试跑（不设置时行为与原脚本一致）。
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

# ======================== 1. 基础配置 ========================
BASE_DIR = os.environ.get("HERB_BASE", "/home/lmy/projects/Herb_Recommendation_2026")
DATA_DIR = os.path.join(BASE_DIR, "data")
FEAT_DIR = os.path.join(BASE_DIR, "features")
RESULT_DIR = os.path.join(BASE_DIR, "result")
os.makedirs(RESULT_DIR, exist_ok=True)

SEEDS = [42, 2026, 777]
N_FOLDS = 5
BATCH_SIZE = 256
MAX_EPOCHS = 28
PATIENCE = 5
KD_WEIGHT = 0.35
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SMOKE = os.environ.get("SMOKE_FOLDS") is not None
if SMOKE:
    N_FOLDS = int(os.environ.get("SMOKE_FOLDS", N_FOLDS))
    SEEDS = SEEDS[:int(os.environ.get("SMOKE_SEEDS", len(SEEDS)))]
    MAX_EPOCHS = int(os.environ.get("SMOKE_EPOCHS", MAX_EPOCHS))
    print(f"[SMOKE] folds={N_FOLDS} seeds={SEEDS} epochs={MAX_EPOCHS}", flush=True)

print(f"运行设备: {DEVICE} | 启动高阶交互架构 V26...", flush=True)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ======================== 2. 数据、BGE 与双端中文词根 ========================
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
herb_name_map = items_df.set_index("item_id")["herb_name"].fillna("").to_dict()
ordered_sym_names = [str(sym_name_map.get(sid, "")) for sid in sym_ids]
ordered_herb_names = [str(herb_name_map.get(iid, "")) for iid in item_ids]

sym_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
raw_sym_char = sym_char_vec.fit_transform(ordered_sym_names).toarray().astype(np.float32)
raw_sym_char /= (np.linalg.norm(raw_sym_char, axis=1, keepdims=True) + 1e-8)
sym_char = np.vstack([np.zeros((1, raw_sym_char.shape[1]), dtype=np.float32), raw_sym_char])

herb_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
herb_char = herb_char_vec.fit_transform(ordered_herb_names).toarray().astype(np.float32)
herb_char /= (np.linalg.norm(herb_char, axis=1, keepdims=True) + 1e-8)

user_herbs = train_inter.groupby("user_id")["item_id"].apply(list).to_dict()
train_df = user_feat[user_feat["user_id"].isin(user_herbs.keys())].copy().reset_index(drop=True)
train_df["symptom_list"] = train_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
train_df["herb_list"] = train_df["user_id"].apply(lambda u: [item2idx[i] for i in user_herbs[u] if i in item2idx])
test_df["symptom_list"] = test_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])

Y_train = np.zeros((len(train_df), num_items), dtype=np.float32)
for i, herbs in enumerate(train_df["herb_list"]):
    Y_train[i, herbs] = 1.0


# ======================== 3. 评测指标与图矩阵 ========================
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


def compute_graph_matrices(X_tr_tfidf, Y_tr, sym_emb, herb_emb):
    R = X_tr_tfidf.T @ Y_tr
    deg_s = np.sqrt(R.sum(axis=1, keepdims=True) + 1e-8)
    deg_h = np.sqrt(R.sum(axis=0, keepdims=True) + 1e-8)
    R_norm = R / (deg_s * deg_h)

    s0, h0 = sym_emb, herb_emb
    s1, h1 = R_norm @ h0, R_norm.T @ s0
    s2, h2 = R_norm @ h1, R_norm.T @ s1
    s3, h3 = R_norm @ h2, R_norm.T @ s2
    s_gcn = (s0 + s1 + s2 + s3) * 0.25
    h_gcn = (h0 + h1 + h2 + h3) * 0.25
    s_gcn /= (np.linalg.norm(s_gcn, axis=1, keepdims=True) + 1e-8)
    h_gcn /= (np.linalg.norm(h_gcn, axis=1, keepdims=True) + 1e-8)

    C = Y_tr.T @ Y_tr
    np.fill_diagonal(C, 0.0)
    deg_c = np.sqrt(C.sum(axis=1, keepdims=True) + 1e-8)
    A_hh = C / (deg_c * deg_c.T)
    herb_counts = Y_tr.sum(axis=0, keepdims=True).T + 20.0
    P_hh = C / herb_counts
    G_hh = 0.5 * A_hh + 0.5 * P_hh
    return s_gcn.astype(np.float32), h_gcn.astype(np.float32), G_hh.astype(np.float32)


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
    return np.hstack([clean_mat, 0.5 * (weights @ gcn_mat)]).astype(np.float32)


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
Y_tr_t = torch.from_numpy(Y_train).to(DEVICE)
print(f"clean feature dim = {X_train_clean.shape[1]}", flush=True)


# ======================== 5. V26 三路高阶交互架构 ========================
class HybridRecLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, weights=None):
        target_dist = targets / targets.sum(dim=1, keepdim=True).clamp(min=1.0)
        row = -(target_dist * F.log_softmax(logits, dim=-1)).sum(dim=1) + \
            self.bce_weight * self.bce(logits, targets).mean(dim=1)
        return (row * weights).mean() if weights is not None else row.mean()


class SmoothedMultinomialDAELoss(nn.Module):
    def __init__(self, bce_weight=0.5, eps=0.02):
        super().__init__()
        self.bce_weight, self.eps = bce_weight, eps
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, weights=None):
        smooth_targets = targets * (1.0 - self.eps) + (self.eps / targets.shape[-1])
        row = -(smooth_targets * F.log_softmax(logits, dim=-1)).sum(dim=1) + \
            self.bce_weight * self.bce(logits, targets).mean(dim=1)
        return (row * weights).mean() if weights is not None else row.mean()


class HerbSemanticHead(nn.Module):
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


class TriBranchFactorizedNet(nn.Module):
    """V26-M1: 低秩双线性二阶分解交互分支 + 深层 SwiGLU 门控分支 + 图谱先验"""

    def __init__(self, in_dim, num_items, herb_gcn, herb_char, G_hh, hidden_dim=512, fm_dim=128, dropout=0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout))

        self.fm_proj = nn.Linear(in_dim, fm_dim, bias=False)
        nn.init.normal_(self.fm_proj.weight, std=0.02)
        self.fm_out = nn.Sequential(nn.LayerNorm(fm_dim), nn.Dropout(0.25), nn.Linear(fm_dim, hidden_dim // 2), nn.GELU())

        self.gate1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down1 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.gate2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down2 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))

        comb_dim = hidden_dim + hidden_dim // 2
        self.direct_head = nn.Sequential(nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(comb_dim, num_items))
        self.sem_head = HerbSemanticHead(comb_dim, herb_gcn, herb_char, proj_dim=256)
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.06))

    def forward(self, x, sim_prior):
        xd = self.in_drop(x)
        vx = self.fm_proj(xd)
        vx_sq = F.linear(xd * xd, self.fm_proj.weight * self.fm_proj.weight)
        fm_feat = self.fm_out(0.5 * (vx * vx - vx_sq))

        h = self.input_proj(xd)
        u1, v1 = self.gate1(h).chunk(2, dim=-1)
        h = h + self.down1(F.silu(u1) * v1)
        u2, v2 = self.gate2(h).chunk(2, dim=-1)
        h = h + self.down2(F.silu(u2) * v2)

        comb = torch.cat([h, fm_feat], dim=-1)
        base_logits = self.direct_head(comb) + self.sem_head(comb) + self.prior_scale * sim_prior
        return base_logits + self.cooc_alpha * (base_logits @ self.G_hh)


class DualScaleMultiDAETTA(nn.Module):
    """V26-M2: 双尺度噪声掩码并行自编码器"""

    def __init__(self, in_dim, num_items, herb_gcn, herb_char, G_hh, enc_dim=512, latent_dim=384):
        super().__init__()
        self.drop_low = nn.Dropout(0.25)
        self.drop_high = nn.Dropout(0.50)
        self.enc_low = nn.Sequential(nn.Linear(in_dim, enc_dim), nn.LayerNorm(enc_dim), nn.Tanh())
        self.enc_high = nn.Sequential(nn.Linear(in_dim, enc_dim), nn.LayerNorm(enc_dim), nn.Tanh())
        self.fuse = nn.Sequential(nn.Dropout(0.30), nn.Linear(enc_dim * 2, latent_dim), nn.LayerNorm(latent_dim), nn.Tanh())
        self.decoder = nn.Sequential(nn.Dropout(0.25), nn.Linear(latent_dim, enc_dim), nn.LayerNorm(enc_dim), nn.GELU(), nn.Linear(enc_dim, num_items))
        self.sem_head = HerbSemanticHead(latent_dim, herb_gcn, herb_char, proj_dim=256)
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        xn = F.normalize(x, dim=-1)
        h1 = self.enc_low(self.drop_low(xn))
        h2 = self.enc_high(self.drop_high(xn))
        z = self.fuse(torch.cat([h1, h2], dim=-1))
        logits = self.decoder(z) + self.sem_head(z)
        return logits + self.cooc_alpha * (logits @ self.G_hh)


class DenseCrossSwiGLUNet(nn.Module):
    """V26-M3: 显式二阶交叉 + SwiGLU 门控 + 测试集软标签自蒸馏"""

    def __init__(self, in_dim, num_items, herb_gcn, herb_char, G_hh, hidden_dim=512, dropout=0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout))
        self.cross1 = nn.Linear(hidden_dim, hidden_dim)
        self.cross2 = nn.Linear(hidden_dim, hidden_dim)
        nn.init.normal_(self.cross1.weight, std=0.01)
        nn.init.normal_(self.cross2.weight, std=0.01)
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        comb_dim = hidden_dim * 2
        self.direct_head = nn.Sequential(nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(comb_dim, num_items))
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


# ======================== 6. 训练辅助函数 ========================
def predict_batches(model, is_dae, idx_t=None, X_den_t=None, X_sim_t=None, is_test=False, tta_dae=False):
    model.eval()
    n = len(X_te_clean_t) if is_test else len(idx_t)
    preds = []
    with torch.no_grad():
        for start in range(0, n, 1024):
            xb = X_den_t[start:start + 1024] if is_test else X_den_t[idx_t[start:start + 1024]]
            if is_dae:
                out = model(xb)
                if tta_dae:
                    p1, p2 = model.drop_low.p, model.drop_high.p
                    try:
                        model.drop_low.p, model.drop_high.p = 0.10, 0.20
                        model.drop_low.train()
                        model.drop_high.train()
                        tta_sum = sum(model(xb) for _ in range(4)) * 0.25
                        out = 0.6 * out + 0.4 * tta_sum
                    finally:
                        model.drop_low.p, model.drop_high.p = p1, p2
                        model.drop_low.eval()
                        model.drop_high.eval()
            else:
                sb = X_sim_t[start:start + 1024] if is_test else X_sim_t[idx_t[start:start + 1024]]
                out = model(xb, sb)
            preds.append(out.cpu().numpy())
    return np.vstack(preds)


def train_fold(
    model_fn, tr_idx_t, val_idx_t, val_y_np, criterion,
    X_tr_den_t, X_te_den_t, X_tr_sim_t=None, X_te_sim_t=None,
    Y_te_soft_t=None, lr=1.1e-3, is_dae=False, seeds=None, tag="",
    train_row_weights=None
):
    if seeds is None:
        seeds = SEEDS
    val_scores_sum = np.zeros((len(val_idx_t), num_items), dtype=np.float32)
    te_scores_sum = np.zeros((len(X_te_clean_t), num_items), dtype=np.float32)
    n_tr, n_te = len(tr_idx_t), len(X_te_clean_t)

    for s in seeds:
        s_start = time.time()
        seed_everything(s)
        model = model_fn().to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
        best_f1, best_val, best_state, no_improve = 0.0, None, None, 0

        for epoch in range(MAX_EPOCHS):
            model.train()
            perm = tr_idx_t[torch.randperm(n_tr, device=DEVICE)]
            te_perm = torch.randperm(n_te, device=DEVICE)
            te_ptr = 0

            for start in range(0, n_tr, BATCH_SIZE):
                idx = perm[start:start + BATCH_SIZE]
                opt.zero_grad()
                out_tr = model(X_tr_den_t[idx]) if is_dae else model(X_tr_den_t[idx], X_tr_sim_t[idx])
                if train_row_weights is not None:
                    loss = criterion(out_tr, Y_tr_t[idx], train_row_weights[idx])
                else:
                    loss = criterion(out_tr, Y_tr_t[idx])

                if Y_te_soft_t is not None:
                    t_idx = te_perm[te_ptr:te_ptr + 128]
                    te_ptr = 0 if te_ptr + 128 >= n_te else te_ptr + 128
                    out_te = model(X_te_den_t[t_idx]) if is_dae else model(X_te_den_t[t_idx], X_te_sim_t[t_idx])
                    kd_loss = -(Y_te_soft_t[t_idx] * F.log_softmax(out_te, dim=-1)).sum(dim=1).mean()
                    loss = loss + KD_WEIGHT * kd_loss

                loss.backward()
                opt.step()
            sch.step()

            val_preds = predict_batches(model, is_dae, val_idx_t, X_tr_den_t, X_tr_sim_t, is_test=False, tta_dae=False)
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
        if is_dae:
            best_val = predict_batches(model, is_dae, val_idx_t, X_tr_den_t, X_tr_sim_t, is_test=False, tta_dae=True)
        t_preds = predict_batches(model, is_dae, None, X_te_den_t, X_te_sim_t, is_test=True, tta_dae=is_dae)

        val_scores_sum += row_zscore(best_val) / len(seeds)
        te_scores_sum += row_zscore(t_preds) / len(seeds)
        print(f"    [{tag}] seed {s}: best_f1={best_f1:.5f} ({time.time()-s_start:.0f}s)", flush=True)

        del model, best_state, best_val
        torch.cuda.empty_cache()

    return calc_f1_at_k_fast(val_y_np, val_scores_sum), val_scores_sum, te_scores_sum


# ======================== 7. 5 折交叉验证训练 V26 ========================
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
folds = list(kf.split(train_df))
oof_list = [np.zeros((len(train_df), num_items), dtype=np.float32) for _ in range(3)]
test_list = [np.zeros((len(test_df), num_items), dtype=np.float32) for _ in range(3)]

test_v15 = np.load(os.path.join(RESULT_DIR, "test_v15.npy"))
te_teacher_z = 0.50 * test_v15[0] + 0.20 * test_v15[1] + 0.30 * test_v15[2]
scaled = te_teacher_z / 0.80
scaled -= scaled.max(axis=1, keepdims=True)
te_soft_prob = np.exp(scaled) / (np.exp(scaled).sum(axis=1, keepdims=True) + 1e-8)
del test_v15, te_teacher_z, scaled
Y_te_soft_t = torch.from_numpy(te_soft_prob.astype(np.float32)).to(DEVICE)
del te_soft_prob

for fold, (tr_idx, val_idx) in enumerate(folds):
    f_start = time.time()
    print(f"\n==================== Fold {fold + 1}/{N_FOLDS} ====================", flush=True)
    val_y_np = Y_train[val_idx]
    tr_idx_t = torch.from_numpy(tr_idx).to(DEVICE)
    val_idx_t = torch.from_numpy(val_idx).to(DEVICE)
    w_full_np = np.zeros(len(Y_train), dtype=np.float32)
    w_full_np[tr_idx] = duplicate_row_weights(Y_train[tr_idx], 1.0)
    W_tr_t = torch.from_numpy(w_full_np).to(DEVICE)
    print(f"  [V46] dedup row-weight ESS={w_full_np[tr_idx].sum()**2/(w_full_np[tr_idx]**2).sum():.0f}"
          f"/{len(tr_idx)}", flush=True)

    sym_gcn, herb_gcn, G_hh = compute_graph_matrices(X_train_tfidf[tr_idx], Y_train[tr_idx], sym_bge, herb_bge)
    X_train_graph = build_graph_enriched_features(X_train_clean, X_train_tfidf, sym_gcn)
    X_test_graph = build_graph_enriched_features(X_test_clean, X_test_tfidf, sym_gcn)
    X_tr_graph_t = torch.from_numpy(X_train_graph).to(DEVICE)
    X_te_graph_t = torch.from_numpy(X_test_graph).to(DEVICE)
    del X_train_graph, X_test_graph

    X_tr_sim_t = torch.from_numpy(compute_max_gcn_sim(train_df, sym_gcn, herb_gcn)).to(DEVICE)
    X_te_sim_t = torch.from_numpy(compute_max_gcn_sim(test_df, sym_gcn, herb_gcn)).to(DEVICE)

    f1_1, v1, t1 = train_fold(
        lambda: TriBranchFactorizedNet(X_tr_graph_t.shape[1], num_items, herb_gcn, herb_char, G_hh),
        tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5), X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t,
        Y_te_soft_t=None, lr=1.1e-3, is_dae=False, seeds=SEEDS, tag="M1",
        train_row_weights=W_tr_t
    )
    oof_list[0][val_idx] = v1
    test_list[0] += t1 / N_FOLDS
    print(f"[V26-M1 TriBranch-Factorized] F1@5: {f1_1:.5f}", flush=True)

    f1_2, v2, t2 = train_fold(
        lambda: DualScaleMultiDAETTA(X_tr_clean_t.shape[1], num_items, herb_gcn, herb_char, G_hh),
        tr_idx_t, val_idx_t, val_y_np, SmoothedMultinomialDAELoss(0.5, eps=0.02), X_tr_clean_t, X_te_clean_t,
        Y_te_soft_t=None, lr=1.2e-3, is_dae=True, seeds=SEEDS, tag="M2",
        train_row_weights=W_tr_t
    )
    oof_list[1][val_idx] = v2
    test_list[1] += t2 / N_FOLDS
    print(f"[V26-M2 DualScale-MultiDAE]   F1@5: {f1_2:.5f}", flush=True)

    f1_3, v3, t3 = train_fold(
        lambda: DenseCrossSwiGLUNet(X_tr_graph_t.shape[1], num_items, herb_gcn, herb_char, G_hh),
        tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5), X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t,
        Y_te_soft_t=Y_te_soft_t, lr=1.1e-3, is_dae=False, seeds=SEEDS, tag="M3",
        train_row_weights=W_tr_t
    )
    oof_list[2][val_idx] = v3
    test_list[2] += t3 / N_FOLDS
    print(f"[V26-M3 DenseCross-Distill]   F1@5: {f1_3:.5f}  (耗时: {time.time()-f_start:.1f}s)", flush=True)

    del X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t, sym_gcn, herb_gcn, G_hh
    del tr_idx_t, val_idx_t, v1, v2, v3, t1, t2, t3
    torch.cuda.empty_cache()

oof_v26 = np.stack(oof_list, axis=0)
test_v26 = np.stack(test_list, axis=0)
V46_DIR = os.path.join(RESULT_DIR, "v46")
os.makedirs(V46_DIR, exist_ok=True)
np.save(os.path.join(V46_DIR, "oof_v26_dedup.npy"), oof_v26)
np.save(os.path.join(V46_DIR, "test_v26_dedup.npy"), test_v26)
print("\n[V46] saved dedup v26 matrices; exiting before legacy blending", flush=True)
raise SystemExit(0)

print("\n==================== V26 单模 5-Fold OOF 总结 ====================", flush=True)
for name, oof_m in zip(["M1(TriBranch-FM)", "M2(DualScale-DAE)", "M3(DenseCross-KD)"], oof_list):
    print(f">>> OOF {name:22s}: {calc_f1_at_k_fast(Y_train, oof_m):.5f}", flush=True)

if SMOKE:
    print("\n[SMOKE] 试跑结束，跳过融合阶段。", flush=True)
    raise SystemExit(0)

# ======================== 8. 并入 18 路池离散贪心寻优 ========================
oof_pool, test_pool, names = [], [], []
for tag in ["v12b", "v13", "v15", "v26"]:
    ov = np.load(os.path.join(RESULT_DIR, f"oof_{tag}.npy"))
    tv = np.load(os.path.join(RESULT_DIR, f"test_{tag}.npy"))
    oof_pool.append(ov)
    test_pool.append(tv)
    for idx in range(ov.shape[0]):
        names.append(f"{tag}-M{idx+1}")

oof_all = np.concatenate(oof_pool, axis=0)
test_all = np.concatenate(test_pool, axis=0)
del oof_pool, test_pool
M = oof_all.shape[0]
print(f"\n模型池 M={M} | oof_all {oof_all.nbytes/2**30:.2f} GiB", flush=True)


def power_inplace(src, p):
    buf = np.empty((src.shape[1], num_items), dtype=np.float32)
    for m in range(src.shape[0]):
        d = src[m]
        np.sign(d, out=buf)
        np.abs(d, out=d)
        np.power(d, p, out=d)
        d *= buf
    return src


BATCH_MODELS = 4
best_p, best_f1, best_w = 1.05, 0.0, None
for p in [1.03, 1.05, 1.07]:
    oof_p = power_inplace(oof_all.copy(), p)
    nested_oof = np.zeros_like(Y_train)
    fold_ws = []
    for tr_idx, val_idx in folds:
        Y_tr_t = torch.from_numpy(Y_train[tr_idx] > 0.5).to(DEVICE)
        true_cnt = Y_tr_t.sum(dim=1).float()
        valid_t = true_cnt > 0
        true_cnt_v = true_cnt[valid_t].unsqueeze(0)

        oof_tr_np = np.ascontiguousarray(oof_p[:, tr_idx, :])
        n_tr = oof_tr_np.shape[1]
        cur_sum = torch.zeros((n_tr, num_items), dtype=torch.float32, device=DEVICE)
        counts = np.zeros(M, dtype=np.float32)

        for _ in range(60):
            best_m, best_sc = 0, -1.0
            for m0 in range(0, M, BATCH_MODELS):
                m1 = min(m0 + BATCH_MODELS, M)
                blk = torch.from_numpy(oof_tr_np[m0:m1]).to(DEVICE)
                cands = cur_sum.unsqueeze(0) + blk
                _, topk = torch.topk(cands, 5, dim=2, sorted=False)
                hits = Y_tr_t.unsqueeze(0).expand(m1 - m0, -1, -1).gather(2, topk).sum(dim=2).float()[:, valid_t]
                prec = hits * 0.2
                rec = hits / true_cnt_v
                denom = prec + rec
                f1s = torch.where(denom > 0, 2.0 * prec * rec / denom, torch.zeros_like(denom)).mean(dim=1)
                lb = int(torch.argmax(f1s).item())
                ls = float(f1s[lb].item())
                if ls > best_sc:
                    best_sc = ls
                    best_m = m0 + lb
                del blk, cands, topk, hits, prec, rec, denom, f1s
            counts[best_m] += 1.0
            cur_sum.add_(torch.from_numpy(np.ascontiguousarray(oof_tr_np[best_m])).to(DEVICE))

        w_fold = counts / counts.sum()
        fold_ws.append(w_fold)
        nested_oof[val_idx] = np.tensordot(w_fold, oof_p[:, val_idx, :], axes=(0, 0))
        del oof_tr_np, Y_tr_t, true_cnt, valid_t, true_cnt_v, cur_sum
        torch.cuda.empty_cache()

    nf1 = calc_f1_at_k_fast(Y_train, nested_oof)
    avg_w = np.mean(fold_ws, axis=0)
    print(f"Power={p:.2f} | {M}模型池纯离散贪心嵌套 OOF F1@5: {nf1:.5f}", flush=True)
    if nf1 > best_f1:
        best_f1, best_p, best_w = nf1, p, avg_w
    del oof_p

print(f"\n>>> V26 一阶段最优嵌套 OOF F1@5: {best_f1:.5f} "
      f"(power={best_p} | 原一阶段最佳: 0.24218) | 总耗时: {time.time()-t0:.1f}s", flush=True)
for name, w in zip(names, best_w):
    if w >= 0.005:
        print(f"  * {name:12s}: {w:.3f}", flush=True)

test_p = power_inplace(test_all.copy(), best_p)
final_scores = np.tensordot(best_w, test_p, axes=(0, 0))
top5_indices = np.argsort(-final_scores, axis=1)[:, :5]
sub_df = pd.DataFrame({
    "user_id": test_df["user_id"],
    "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in top5_indices]
})
out_path = os.path.join(RESULT_DIR, "submission_v26.csv")
sub_df.to_csv(out_path, index=False)
print("已保存至:", out_path, flush=True)
