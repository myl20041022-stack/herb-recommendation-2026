#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V90 — 10 折主力模型升级（不改变模型分布、不改 V28 权重，实打实将每折训练数据量从 80% 提升至 90%，测试集做 10 折 × 3 种子 = 30 模型平均）

覆盖 V79 底座中权重最高的三路 v12b 主力（合计占 V79 底座 42.67% 权重）：
  - v12b-M4 (DeepSwiGLUV2, 16.33%, V50 dedup+len 配方)
  - v12b-M5 (SetLightGCNDCNv2, 9.00%, V50 dedup+len 配方)
  - v12b-M6 (MultiDenoisingAutoEncoder, 17.33%, V46 dedup 配方)

输出对照：
  - V90a: 纯 10 折替换 M4/M5/M6 + V79 同款 3 种子 LGBMRanker
  - V90b: 0.5 * 原 5 折 + 0.5 * 新 10 折（每槽位 45 模型平均，零分布偏移）+ V79 同款 3 种子 LGBMRanker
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
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightgbm as lgb

warnings.filterwarnings("ignore")
t0 = time.time()

BASE_DIR = "/home/lmy/projects/Herb_Recommendation_2026"
WIN_DIR = "/mnt/d/Jupyter/Herb_Recommendation_2026"
DATA_DIR = os.path.join(BASE_DIR, "data")
FEAT_DIR = os.path.join(BASE_DIR, "features")
RESULT_DIR = os.path.join(BASE_DIR, "result")
V90_DIR = os.path.join(RESULT_DIR, "v90")
os.makedirs(V90_DIR, exist_ok=True)

SEEDS = [42, 2026, 777]
N_FOLDS_10 = 10
BATCH_SIZE = 256
MAX_EPOCHS = 28
PATIENCE = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"启动 V90 (10-Fold 主力 M4/M5/M6 升级) | 设备: {DEVICE}", flush=True)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_list(val):
    if isinstance(val, list): return val
    val = str(val).strip()
    return ast.literal_eval(val) if val.startswith("[") else [int(x) for x in val.split(",") if x.strip()]


def row_zscore(mat):
    return (mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-8)


def query_norm(mat_2d):
    return (mat_2d - mat_2d.mean(axis=1, keepdims=True)) / (mat_2d.std(axis=1, keepdims=True) + 1e-6)


def pwr(x, p=1.05):
    return (np.sign(x) * (np.abs(x) ** p)).astype(np.float32)


def calc_f1_at_k_fast(y_true_mat, pred_scores, k=5):
    top_k_preds = np.argpartition(-pred_scores, k, axis=1)[:, :k]
    row_idx = np.arange(len(pred_scores))[:, None]
    hits = (y_true_mat[row_idx, top_k_preds] > 0).sum(axis=1).astype(np.float32)
    true_counts = (y_true_mat > 0).sum(axis=1).astype(np.float32)
    valid = true_counts > 0
    hits, true_counts = hits[valid], true_counts[valid]
    return float(np.mean(2.0 * hits / (k + true_counts)))


def duplicate_row_weights(y_rows, power=1.0):
    keys = [row.tobytes() for row in np.packbits(y_rows.astype(bool), axis=1)]
    counts = Counter(keys)
    counts_arr = np.array([counts[k] for k in keys], dtype=np.float32)
    w = (1.0 / counts_arr) ** power
    return (w / w.mean()).astype(np.float32)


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
valid_item_set = set(item_ids)
num_items = len(item_ids)


def load_bge_exact(npz_path, vec_key, id_key, target_ids, pad_zero=False):
    data = np.load(npz_path, allow_pickle=True)
    emb = data[vec_key].astype(np.float32)
    raw_ids = data[id_key]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    offset = 1 if pad_zero else 0
    out = np.zeros((len(target_ids) + offset, emb.shape[1]), dtype=np.float32)
    id2row = {int(rid): i for i, rid in enumerate(raw_ids)}
    for idx, tid in enumerate(target_ids):
        if tid in id2row: out[idx + offset] = emb[id2row[tid]]
    return out


sym_bge = load_bge_exact(os.path.join(FEAT_DIR, "symptom_bge.npz"), "vectors", "symptom_ids", sym_ids, pad_zero=True)
herb_bge = load_bge_exact(os.path.join(FEAT_DIR, "herb_bge.npz"), "vectors", "item_ids", item_ids, pad_zero=False)

sym_name_map = symptoms_df.set_index("symptom_id")["symptom_name"].fillna("").to_dict()
herb_name_map = items_df.set_index("item_id")["herb_name"].fillna("").to_dict()
ordered_sym_names = [str(sym_name_map.get(sid, "")) for sid in sym_ids]
ordered_herb_names = [str(herb_name_map.get(iid, "")) for iid in item_ids]

char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
raw_char_mat = char_vec.fit_transform(ordered_sym_names).toarray().astype(np.float32)
raw_char_mat /= (np.linalg.norm(raw_char_mat, axis=1, keepdims=True) + 1e-8)
sym_char_v12b = np.vstack([np.zeros((1, raw_char_mat.shape[1]), dtype=np.float32), raw_char_mat])

shared_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
shared_char_vec.fit(ordered_sym_names + ordered_herb_names)
sc_sh = shared_char_vec.transform(ordered_sym_names).toarray().astype(np.float32)
sc_sh /= (np.linalg.norm(sc_sh, axis=1, keepdims=True) + 1e-8)
sym_char_sh = np.vstack([np.zeros((1, sc_sh.shape[1]), dtype=np.float32), sc_sh])
herb_char_sh = shared_char_vec.transform(ordered_herb_names).toarray().astype(np.float32)
herb_char_sh /= (np.linalg.norm(herb_char_sh, axis=1, keepdims=True) + 1e-8)

user_herbs = train_inter.groupby("user_id")["item_id"].apply(list).to_dict()
train_df = user_feat[user_feat["user_id"].isin(user_herbs.keys())].copy().reset_index(drop=True)
train_df["syms"] = train_df["symptom_ids"].apply(lambda x: tuple(sorted(set(parse_list(x)))))
train_df["symptom_list"] = train_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
train_df["herb_list"] = train_df["user_id"].apply(lambda u: [item2idx[i] for i in user_herbs[u] if i in item2idx])
train_df["herbs"] = train_df["user_id"].apply(lambda u: tuple(sorted(user_herbs[u])))
test_df["syms"] = test_df["symptom_ids"].apply(lambda x: tuple(sorted(set(parse_list(x)))))
test_df["symptom_list"] = test_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])

N_tr, N_te = len(train_df), len(test_df)
Y_train = np.zeros((N_tr, num_items), dtype=np.float32)
for i, herbs in enumerate(train_df["herb_list"]):
    Y_train[i, herbs] = 1.0


def build_sparse_symptom_matrix(df, num_cols):
    rows, cols = [], []
    for r, syms in enumerate(df["symptom_list"]):
        for s in set(syms): rows.append(r); cols.append(s)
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
        if len(uniq) > 0: max_bge[i] = bge_mat[uniq].max(axis=0)
    return np.hstack([tfidf_mat, mean_bge, 0.5 * max_bge, 0.35 * mean_char, 0.2 * cnt_feat]).astype(np.float32)


def build_graph_enriched_features(clean_mat, tfidf_mat, gcn_mat):
    weights = tfidf_mat / (tfidf_mat.sum(axis=1, keepdims=True) + 1e-8)
    return np.hstack([clean_mat, 0.5 * (weights @ gcn_mat)]).astype(np.float32)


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
    C = Y_tr.T @ Y_tr
    np.fill_diagonal(C, 0.0)
    deg_c = np.sqrt(C.sum(axis=1, keepdims=True) + 1e-8)
    A_hh = C / (deg_c * deg_c.T)
    P_hh = C / (Y_tr.sum(axis=0, keepdims=True).T + 20.0)
    G_hh = 0.5 * A_hh + 0.5 * P_hh
    return s_gcn.astype(np.float32), h_gcn.astype(np.float32), G_hh.astype(np.float32)


def compute_max_gcn_sim(df, sym_gcn_mat, herb_gcn_mat):
    sim_table = (sym_gcn_mat @ herb_gcn_mat.T).astype(np.float32)
    out = np.zeros((len(df), num_items), dtype=np.float32)
    for i, syms in enumerate(df["symptom_list"]):
        if len(syms) > 0: out[i] = sim_table[syms].max(axis=0)
    return out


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


class MultinomialDAELoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, weights=None):
        mult_loss = -(targets * F.log_softmax(logits, dim=-1)).sum(dim=1)
        row = mult_loss + self.bce_weight * self.bce(logits, targets).mean(dim=1)
        return (row * weights).mean() if weights is not None else row.mean()


class DeepSwiGLUV2(nn.Module):
    def __init__(self, in_dim, num_items, herb_gcn, G_hh, hidden_dim=512, dropout=0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout))
        self.gate1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down1 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.gate2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down2 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.direct_head = nn.Sequential(nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(hidden_dim, num_items))
        self.register_buffer("herb_gcn", torch.tensor(herb_gcn, dtype=torch.float32))
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.user_sem_proj = nn.Linear(hidden_dim, herb_gcn.shape[1])
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.06))

    def forward(self, x, sim_prior):
        h = self.input_proj(self.in_drop(x))
        u1, v1 = self.gate1(h).chunk(2, dim=-1)
        h = h + self.down1(F.silu(u1) * v1)
        u2, v2 = self.gate2(h).chunk(2, dim=-1)
        h = h + self.down2(F.silu(u2) * v2)
        base_logits = (
            self.direct_head(h)
            + (F.normalize(self.user_sem_proj(h), dim=-1) @ self.herb_gcn.T) * self.logit_scale
            + self.prior_scale * sim_prior
        )
        return base_logits + self.cooc_alpha * (base_logits @ self.G_hh)


class SetLightGCNDCNv2(nn.Module):
    def __init__(self, in_dim, num_items, herb_gcn, G_hh, hidden_dim=512, dropout=0.35):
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
        self.register_buffer("herb_gcn", torch.tensor(herb_gcn, dtype=torch.float32))
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.user_sem_proj = nn.Linear(comb_dim, herb_gcn.shape[1])
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.prior_scale = nn.Parameter(torch.tensor(1.0))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.06))

    def forward(self, x, sim_prior):
        x0 = self.input_proj(self.in_drop(x))
        c1 = x0 * self.cross1(x0) + x0
        c2 = self.cross_norm(x0 * self.cross2(c1) + c1)
        u, v = self.gate(x0).chunk(2, dim=-1)
        hd = x0 + self.down(F.silu(u) * v)
        h = torch.cat([c2, hd], dim=-1)
        base_logits = (
            self.direct_head(h)
            + (F.normalize(self.user_sem_proj(h), dim=-1) @ self.herb_gcn.T) * self.logit_scale
            + self.prior_scale * sim_prior
        )
        return base_logits + self.cooc_alpha * (base_logits @ self.G_hh)


class MultiDenoisingAutoEncoder(nn.Module):
    def __init__(self, in_dim, num_items, G_hh, enc_dim=640, latent_dim=384, mask_prob=0.40):
        super().__init__()
        self.mask_drop = nn.Dropout(mask_prob)
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, enc_dim), nn.LayerNorm(enc_dim), nn.Tanh(), nn.Dropout(0.30),
            nn.Linear(enc_dim, latent_dim), nn.LayerNorm(latent_dim), nn.Tanh()
        )
        self.decoder = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(latent_dim, enc_dim), nn.LayerNorm(enc_dim), nn.GELU(),
            nn.Linear(enc_dim, num_items)
        )
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.cooc_alpha = nn.Parameter(torch.tensor(0.05))

    def forward(self, x):
        z = self.encoder(self.mask_drop(F.normalize(x, dim=-1)))
        logits = self.decoder(z)
        return logits + self.cooc_alpha * (logits @ self.G_hh)


X_train_clean = build_clean_features(train_df, X_train_tfidf, sym_bge, sym_char_v12b)
X_test_clean = build_clean_features(test_df, X_test_tfidf, sym_bge, sym_char_v12b)
X_tr_clean_t = torch.from_numpy(X_train_clean).to(DEVICE)
X_te_clean_t = torch.from_numpy(X_test_clean).to(DEVICE)
Y_tr_t = torch.from_numpy(Y_train).to(DEVICE)


def train_multiseed_fold(model_fn, tr_idx_t, val_idx_t, val_y_np, criterion,
                         X_tr_den_t, X_te_den_t, X_tr_sim_t=None, X_te_sim_t=None,
                         lr=1.1e-3, mode="graph_sim", train_row_weights=None):
    val_scores_sum = np.zeros((len(val_idx_t), num_items), dtype=np.float32)
    te_scores_sum = np.zeros((N_te, num_items), dtype=np.float32)
    n_tr, n_val = len(tr_idx_t), len(val_idx_t)

    for s in SEEDS:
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
                out = model(X_tr_den_t[idx]) if mode == "dense" else model(X_tr_den_t[idx], X_tr_sim_t[idx])
                loss = criterion(out, Y_tr_t[idx], train_row_weights[idx])
                loss.backward()
                opt.step()
            sch.step()

            model.eval()
            val_preds = []
            with torch.no_grad():
                for start in range(0, n_val, 1024):
                    idx = val_idx_t[start:start + 1024]
                    out = model(X_tr_den_t[idx]) if mode == "dense" else model(X_tr_den_t[idx], X_tr_sim_t[idx])
                    val_preds.append(out.cpu().numpy())
            val_preds = np.vstack(val_preds)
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
        model.eval()
        t_preds = []
        with torch.no_grad():
            for start in range(0, N_te, 1024):
                out = model(X_te_den_t[start:start + 1024]) if mode == "dense" else model(X_te_den_t[start:start + 1024], X_te_sim_t[start:start + 1024])
                t_preds.append(out.cpu().numpy())
        val_scores_sum += row_zscore(best_val) / len(SEEDS)
        te_scores_sum += row_zscore(np.vstack(t_preds)) / len(SEEDS)
        del model, opt, sch, best_state
        torch.cuda.empty_cache()

    return calc_f1_at_k_fast(val_y_np, val_scores_sum), val_scores_sum, te_scores_sum


# 10-Fold 训练 M4, M5, M6
cache_path = os.path.join(V90_DIR, "v90_10fold_m456.npz")
if os.path.exists(cache_path):
    c = np.load(cache_path)
    oof_m4_10, test_m4_10 = c["oof_m4"], c["test_m4"]
    oof_m5_10, test_m5_10 = c["oof_m5"], c["test_m5"]
    oof_m6_10, test_m6_10 = c["oof_m6"], c["test_m6"]
else:
    kf10 = KFold(n_splits=N_FOLDS_10, shuffle=True, random_state=42)
    oof_m4_10 = np.zeros((N_tr, num_items), dtype=np.float32)
    test_m4_10 = np.zeros((N_te, num_items), dtype=np.float32)
    oof_m5_10 = np.zeros((N_tr, num_items), dtype=np.float32)
    test_m5_10 = np.zeros((N_te, num_items), dtype=np.float32)
    oof_m6_10 = np.zeros((N_tr, num_items), dtype=np.float32)
    test_m6_10 = np.zeros((N_te, num_items), dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(kf10.split(train_df)):
        f_t = time.time()
        val_y_np = Y_train[val_idx]
        tr_idx_t = torch.from_numpy(tr_idx).to(DEVICE)
        val_idx_t = torch.from_numpy(val_idx).to(DEVICE)

        w_ded_np = np.zeros(N_tr, dtype=np.float32)
        w_ded_np[tr_idx] = duplicate_row_weights(Y_train[tr_idx], 1.0)
        W_ded_t = torch.from_numpy(w_ded_np).to(DEVICE)

        w_len_np = np.zeros(N_tr, dtype=np.float32)
        L_tr = Y_train[tr_idx].sum(1).astype(np.float32)
        len_w = L_tr / (5.0 + L_tr)
        len_w /= len_w.mean()
        w_len_np[tr_idx] = w_ded_np[tr_idx] * len_w
        w_len_np[tr_idx] /= w_len_np[tr_idx].mean()
        W_len_t = torch.from_numpy(w_len_np).to(DEVICE)

        sym_gcn, herb_gcn, G_hh = compute_graph_matrices(X_train_tfidf[tr_idx], Y_train[tr_idx], sym_bge, herb_bge)
        X_tr_graph_t = torch.from_numpy(build_graph_enriched_features(X_train_clean, X_train_tfidf, sym_gcn)).to(DEVICE)
        X_te_graph_t = torch.from_numpy(build_graph_enriched_features(X_test_clean, X_test_tfidf, sym_gcn)).to(DEVICE)
        X_tr_sim_t = torch.from_numpy(compute_max_gcn_sim(train_df, sym_gcn, herb_gcn)).to(DEVICE)
        X_te_sim_t = torch.from_numpy(compute_max_gcn_sim(test_df, sym_gcn, herb_gcn)).to(DEVICE)

        f4, v4, t4 = train_multiseed_fold(
            lambda: DeepSwiGLUV2(X_tr_graph_t.shape[1], num_items, herb_gcn, G_hh),
            tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5),
            X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t, lr=1.1e-3, mode="graph_sim", train_row_weights=W_len_t
        )
        oof_m4_10[val_idx] = v4; test_m4_10 += t4 / N_FOLDS_10

        f5, v5, t5 = train_multiseed_fold(
            lambda: SetLightGCNDCNv2(X_tr_graph_t.shape[1], num_items, herb_gcn, G_hh),
            tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5),
            X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t, lr=1.1e-3, mode="graph_sim", train_row_weights=W_len_t
        )
        oof_m5_10[val_idx] = v5; test_m5_10 += t5 / N_FOLDS_10

        f6, v6, t6 = train_multiseed_fold(
            lambda: MultiDenoisingAutoEncoder(X_train_clean.shape[1], num_items, G_hh),
            tr_idx_t, val_idx_t, val_y_np, MultinomialDAELoss(0.5),
            X_tr_clean_t, X_te_clean_t, lr=1.2e-3, mode="dense", train_row_weights=W_ded_t
        )
        oof_m6_10[val_idx] = v6; test_m6_10 += t6 / N_FOLDS_10

        print(f"10-Fold {fold+1:2d}/10 | M4={f4:.5f} M5={f5:.5f} M6={f6:.5f} ({time.time()-f_t:.1f}s)", flush=True)
        del X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t
        torch.cuda.empty_cache()

    np.savez(cache_path, oof_m4=oof_m4_10, test_m4=test_m4_10, oof_m5=oof_m5_10, test_m5=test_m5_10, oof_m6=oof_m6_10, test_m6=test_m6_10)
    print(f"10-Fold M4/M5/M6 训练完成并缓存 ({time.time()-t0:.1f}s)", flush=True)

del X_tr_clean_t, X_te_clean_t, Y_tr_t
torch.cuda.empty_cache()

# 完整接入 V79 底座与 3 种子 LGBMRanker
folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train_df))
tc = Y_train.sum(axis=1).astype(np.float32)
hrank = np.argsort(np.argsort(-Y_train.sum(axis=0)))
top10_mask = (hrank < 10)
presc_in_tr = np.zeros(N_tr, dtype=bool)
combo_exp = np.zeros(N_tr, dtype=np.int32)
for tr_idx, val_idx in folds:
    presc_in_tr[val_idx] = train_df.iloc[val_idx]["herbs"].isin(set(train_df.iloc[tr_idx]["herbs"])).values
    cs = Counter(train_df.iloc[tr_idx]["syms"])
    combo_exp[val_idx] = [cs[s] for s in train_df.iloc[val_idx]["syms"]]
w_unsp = (~presc_in_tr).astype(np.float32)
w_unsc = (combo_exp == 0).astype(np.float32)
te_sc, tr_sc = Counter(test_df["syms"]), Counter(train_df["syms"])
w_te_unsp = np.array([te_sc[s] / tr_sc[s] if s in te_sc else 0.0 for s in train_df["syms"]], dtype=np.float32) * w_unsp
len_mid = ((tc >= 5) & (tc <= 8)).astype(np.float32)
len_long = (tc >= 9).astype(np.float32)

X_dom = csr_matrix(np.vstack([build_sparse_symptom_matrix(train_df, num_symptoms).toarray()[:, 1:],
                              build_sparse_symptom_matrix(test_df, num_symptoms).toarray()[:, 1:]]))
lr = LogisticRegression(C=0.1, max_iter=500).fit(X_dom, np.concatenate([np.zeros(N_tr), np.ones(N_te)]))
pt = lr.predict_proba(X_dom[:N_tr])[:, 1]
w_lr01 = (pt / np.clip(1.0 - pt, 1e-4, 1.0)).astype(np.float32)
w_lr01 /= w_lr01.mean()

p28 = np.load(os.path.join(RESULT_DIR, "v42", "v28_scores.npz"))
fw, aw = p28["fold_ws"].astype(np.float32), p28["avg_w"].astype(np.float32)
p79 = np.load(os.path.join(RESULT_DIR, "v79", "v79_scores.npz"))
v79_oof_t5 = np.take_along_axis(p79["oof_cand_idx"], np.argsort(-p79["nested_cand"], axis=1)[:, :5], axis=1)
v79_te_t5 = np.take_along_axis(p79["test_cand_idx"], np.argsort(-p79["test_final_cand"], axis=1)[:, :5], axis=1)

o_ease, t_ease = np.load(f"{RESULT_DIR}/oof_ease.npy"), np.load(f"{RESULT_DIR}/test_ease.npy")
o12d, t12d = np.load(f"{RESULT_DIR}/v46/oof_v12b_dedup.npy"), np.load(f"{RESULT_DIR}/v46/test_v12b_dedup.npy")
o12l, t12l = np.load(f"{RESULT_DIR}/v50/oof_v12b_dedup_len.npy"), np.load(f"{RESULT_DIR}/v50/test_v12b_dedup_len.npy")
o13d, t13d = np.load(f"{RESULT_DIR}/v46/oof_v13_dedup.npy"), np.load(f"{RESULT_DIR}/v46/test_v13_dedup.npy")
o13l, t13l = np.load(f"{RESULT_DIR}/v50/oof_v13_dedup_len.npy"), np.load(f"{RESULT_DIR}/v50/test_v13_dedup_len.npy")
o15o, t15o = np.load(f"{RESULT_DIR}/oof_v15.npy"), np.load(f"{RESULT_DIR}/test_v15.npy")
o15d, t15d = np.load(f"{RESULT_DIR}/v49/oof_v15_dedup.npy"), np.load(f"{RESULT_DIR}/v49/test_v15_dedup.npy")
o26d, t26d = np.load(f"{RESULT_DIR}/v46/oof_v26_dedup.npy")[1:3], np.load(f"{RESULT_DIR}/v46/test_v26_dedup.npy")[1:3]

print(f"单模对比 (5-Fold -> 10-Fold): "
      f"M4 {calc_f1_at_k_fast(Y_train, o12l[3]):.5f} -> {calc_f1_at_k_fast(Y_train, oof_m4_10):.5f} | "
      f"M5 {calc_f1_at_k_fast(Y_train, o12l[4]):.5f} -> {calc_f1_at_k_fast(Y_train, oof_m5_10):.5f} | "
      f"M6 {calc_f1_at_k_fast(Y_train, o12d[5]):.5f} -> {calc_f1_at_k_fast(Y_train, oof_m6_10):.5f}", flush=True)

bge_sim = (sym_bge @ herb_bge.T).astype(np.float32)
char_sim = (sym_char_sh @ herb_char_sh.T).astype(np.float32)


def max_sim(df, sim_tab):
    out = np.zeros((len(df), num_items), dtype=np.float32)
    for i, syms in enumerate(df["symptom_list"]):
        if syms: out[i] = sim_tab[syms].max(axis=0)
    return out


tr_bge, te_bge = max_sim(train_df, bge_sim), max_sim(test_df, bge_sim)
tr_chr, te_chr = max_sim(train_df, char_sim), max_sim(test_df, char_sim)

K_CAND, M = 30, 18
fold_ghh_pop = []
for tr_idx, val_idx in folds:
    Y_tr_f = Y_train[tr_idx]
    C = Y_tr_f.T @ Y_tr_f
    np.fill_diagonal(C, 0.0)
    deg_c = np.sqrt(C.sum(axis=1, keepdims=True) + 1e-8)
    G_hh = (0.5 * (C / (deg_c * deg_c.T)) + 0.5 * (C / (Y_tr_f.sum(axis=0, keepdims=True).T + 20.0))).astype(np.float32)
    pop = np.log1p(Y_tr_f.sum(axis=0)).astype(np.float32)
    fold_ghh_pop.append((G_hh, pop))


def extract_13(stage1_scores, models_p, bge_max, char_max, G_hh, pop):
    N = len(stage1_scores)
    part_idx = np.argpartition(-stage1_scores, K_CAND, axis=1)[:, :K_CAND]
    part_sc = np.take_along_axis(stage1_scores, part_idx, axis=1)
    order = np.argsort(-part_sc, axis=1)
    cand_idx = np.take_along_axis(part_idx, order, axis=1)
    base_q = query_norm(np.take_along_axis(part_sc, order, axis=1))
    rank_feat = np.broadcast_to(np.arange(K_CAND, dtype=np.float32) / K_CAND, (N, K_CAND))
    gap_top5 = base_q - base_q[:, 4:5]
    gap_top6 = base_q - base_q[:, 5:6]
    m_cands_q = np.stack([query_norm(np.take_along_axis(models_p[m], cand_idx, axis=1)) for m in range(M)], axis=0)
    m_std = query_norm(m_cands_q.std(axis=0))
    ease_q = m_cands_q[0]
    dae_q = query_norm((m_cands_q[6] + m_cands_q[12] + m_cands_q[15] + m_cands_q[16]) / 4.0)
    disc_q = query_norm((m_cands_q[4] + m_cands_q[10] + m_cands_q[13] + m_cands_q[17]) / 4.0)
    vote5 = np.zeros((N, K_CAND), dtype=np.float32)
    row_ar = np.arange(N)[:, None]
    for m in range(M):
        t5 = np.argpartition(-models_p[m], 5, axis=1)[:, :5]
        mask5 = np.zeros((N, num_items), dtype=np.float32)
        mask5[row_ar, t5] = 1.0
        vote5 += mask5[row_ar, cand_idx]
    top3_idx = cand_idx[:, :3]
    w3 = np.exp(base_q[:, :3] - base_q[:, 0:1])
    w3 /= (w3.sum(axis=1, keepdims=True) + 1e-8)
    cond_compat = np.zeros((N, K_CAND), dtype=np.float32)
    for r in range(3):
        jun_items = top3_idx[:, r:r + 1]
        cond_compat += w3[:, r:r + 1] * G_hh[jun_items, cand_idx] * (cand_idx != jun_items)
    feats = [
        base_q, rank_feat, gap_top5, gap_top6, m_std,
        ease_q, dae_q, disc_q, vote5 / M, query_norm(cond_compat),
        query_norm(np.take_along_axis(bge_max, cand_idx, axis=1)),
        query_norm(np.take_along_axis(char_max, cand_idx, axis=1)),
        query_norm(pop[cand_idx]),
    ]
    return cand_idx, base_q, np.stack(feats, axis=-1).astype(np.float32)


def show_row(name, oof_t5, te_t5):
    hm = (Y_train[np.arange(N_tr)[:, None], oof_t5] > 0).astype(np.float32)
    f1 = 2.0 * hm.sum(axis=1) / (5.0 + tc)
    hd = (2.0 * (hm * top10_mask[oof_t5]).sum(axis=1) / (5.0 + tc)).mean()
    tl = (2.0 * (hm * (~top10_mask[oof_t5])).sum(axis=1) / (5.0 + tc)).mean()
    flat = te_t5.reshape(-1)
    cnt = Counter(flat)
    t10 = sum(v for _, v in cnt.most_common(10)) / len(flat)
    chg = int(sum(set(a) != set(b) for a, b in zip(te_t5, v79_te_t5)))
    print(f"{name:24s} | all={f1.mean():.5f} lr01={np.average(f1,weights=w_lr01):.5f} unsp={np.average(f1,weights=w_unsp):.5f} "
          f"te_u={np.average(f1,weights=w_te_unsp):.5f} unsc={np.average(f1,weights=w_unsc):.5f} | "
          f"mid={np.average(f1,weights=len_mid):.5f} long={np.average(f1,weights=len_long):.5f} | "
          f"hd={hd:.5f} tl={tl:.5f} | t10={t10:.2%} cov={len(cnt)} chg={chg}", flush=True)


show_row("V79_rerank (LB=0.19403)", v79_oof_t5, v79_te_t5)

for tag, mix_10 in [("v90a_10f_full", 1.0), ("v90b_5f_10f_avg", 0.5)]:
    o12 = o12d.copy(); t12 = t12d.copy()
    o12[3] = (1 - mix_10) * o12l[3] + mix_10 * oof_m4_10
    t12[3] = (1 - mix_10) * t12l[3] + mix_10 * test_m4_10
    o12[4] = (1 - mix_10) * o12l[4] + mix_10 * oof_m5_10
    t12[4] = (1 - mix_10) * t12l[4] + mix_10 * test_m5_10
    o12[5] = (1 - mix_10) * o12d[5] + mix_10 * oof_m6_10
    t12[5] = (1 - mix_10) * t12d[5] + mix_10 * test_m6_10
    o13 = o13d.copy(); t13 = t13d.copy(); o13[3:5] = o13l[3:5]; t13[3:5] = t13l[3:5]
    o15 = o15o.copy(); t15 = t15o.copy()
    o15[0] = 0.80 * o15o[0] + 0.20 * o15d[0]; t15[0] = 0.80 * t15o[0] + 0.20 * t15d[0]
    o15[1:3] = o15d[1:3]; t15[1:3] = t15d[1:3]

    O_p = pwr(np.concatenate([o_ease, o12, o13, o15, o26d], axis=0))
    T_p = pwr(np.concatenate([t_ease, t12, t13, t15, t26d], axis=0))
    os1 = np.zeros((N_tr, num_items), dtype=np.float32)
    for fi, (_, vi) in enumerate(folds): os1[vi] = np.tensordot(fw[fi], O_p[:, vi, :], axes=(0, 0))
    ts1 = np.tensordot(aw, T_p, axes=(0, 0))

    oof_rk = np.zeros((N_tr, K_CAND), dtype=np.float32)
    te_rk = np.zeros((N_te, K_CAND), dtype=np.float32)
    cidx_all = np.zeros((N_tr, K_CAND), dtype=np.int64)
    bq_all = np.zeros((N_tr, K_CAND), dtype=np.float32)
    te_cidx_f, te_bq_f = None, None
    for fi, (tr_idx, val_idx) in enumerate(folds):
        G_hh, pop = fold_ghh_pop[fi]
        c_tr, _, X_tr = extract_13(os1[tr_idx], O_p[:, tr_idx, :], tr_bge[tr_idx], tr_chr[tr_idx], G_hh, pop)
        c_val, b_val, X_val = extract_13(os1[val_idx], O_p[:, val_idx, :], tr_bge[val_idx], tr_chr[val_idx], G_hh, pop)
        c_te, b_te, X_te = extract_13(ts1, T_p, te_bge, te_chr, G_hh, pop)
        cidx_all[val_idx], bq_all[val_idx] = c_val, b_val
        if te_cidx_f is None: te_cidx_f, te_bq_f = c_te, b_te
        y_tr = np.take_along_axis(Y_train[tr_idx], c_tr, axis=1).reshape(-1).astype(np.int32)
        y_val = np.take_along_axis(Y_train[val_idx], c_val, axis=1).reshape(-1).astype(np.int32)
        v_rk = np.zeros((len(val_idx), K_CAND), dtype=np.float32)
        t_rk = np.zeros((N_te, K_CAND), dtype=np.float32)
        for sd in [42, 2026, 777]:
            ranker = lgb.LGBMRanker(
                objective="lambdarank", metric="ndcg", ndcg_eval_at=[5],
                n_estimators=500, learning_rate=0.025, num_leaves=11, max_depth=4,
                min_child_samples=300, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_alpha=3.0, reg_lambda=8.0,
                random_state=sd + fi, n_jobs=-1, verbose=-1
            )
            ranker.fit(
                X_tr.reshape(-1, 13), y_tr, group=np.full(len(tr_idx), K_CAND, dtype=np.int32),
                eval_set=[(X_val.reshape(-1, 13), y_val)], eval_group=[np.full(len(val_idx), K_CAND, dtype=np.int32)],
                callbacks=[lgb.early_stopping(50, verbose=False)]
            )
            v_rk += query_norm(ranker.predict(X_val.reshape(-1, 13)).reshape(len(val_idx), K_CAND)) / 3.0
            t_rk += query_norm(ranker.predict(X_te.reshape(-1, 13)).reshape(N_te, K_CAND)) / 3.0
        oof_rk[val_idx] = v_rk
        te_rk += t_rk / 5.0

    alphas = [0.00, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]
    nested_cand = np.zeros_like(bq_all)
    chosen = []
    for tr_idx, val_idx in folds:
        best_a, best_sc = 0.0, -1.0
        for a in alphas:
            c = (1.0 - a) * bq_all[tr_idx] + a * oof_rk[tr_idx]
            t5 = np.take_along_axis(cidx_all[tr_idx], np.argsort(-c, axis=1)[:, :5], axis=1)
            hits = (Y_train[tr_idx][np.arange(len(tr_idx))[:, None], t5] > 0).sum(axis=1)
            sc = float((2.0 * hits / (5.0 + tc[tr_idx])).mean())
            if sc > best_sc: best_sc, best_a = sc, a
        chosen.append(best_a)
        nested_cand[val_idx] = (1.0 - best_a) * bq_all[val_idx] + best_a * oof_rk[val_idx]
    avg_a = float(np.mean(chosen))
    te_cand = (1.0 - avg_a) * te_bq_f + avg_a * te_rk
    oof_t5 = np.take_along_axis(cidx_all, np.argsort(-nested_cand, axis=1)[:, :5], axis=1)
    te_t5 = np.take_along_axis(te_cidx_f, np.argsort(-te_cand, axis=1)[:, :5], axis=1)
    show_row(f"{tag} a={avg_a:.2f}", oof_t5, te_t5)

    sub = pd.DataFrame({
        "user_id": test_df["user_id"],
        "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in te_t5]
    })
    assert len(sub) == 6753 and (sub["user_id"].values == test_df["user_id"].values).all() and not sub.isna().any().any()
    parsed = [ast.literal_eval(s) for s in sub["item_ids"]]
    assert all(len(x) == 5 and len(set(x)) == 5 and all(i in valid_item_set for i in x) for x in parsed)
    for root in [BASE_DIR, WIN_DIR]:
        od = os.path.join(root, "result", tag)
        os.makedirs(od, exist_ok=True)
        np.savez(
            os.path.join(od, f"{tag}_scores.npz"),
            test_stage1=ts1.astype(np.float32), test_cand_idx=te_cidx_f.astype(np.int32),
            test_base_q=te_bq_f.astype(np.float32), test_rank_cand=te_rk.astype(np.float32),
            test_final_cand=te_cand.astype(np.float32), oof_stage1=os1.astype(np.float32),
            oof_cand_idx=cidx_all.astype(np.int32), oof_base_q=bq_all.astype(np.float32),
            oof_rank_cand=oof_rk.astype(np.float32), nested_cand=nested_cand.astype(np.float32),
            chosen_alphas=np.asarray(chosen, dtype=np.float32), avg_alpha=np.float32(avg_a),
        )
        sub.to_csv(os.path.join(od, f"submission_{tag}.csv"), index=False)
    del O_p, T_p

print(f"V90 全部完成！总耗时: {time.time()-t0:.1f}s", flush=True)
