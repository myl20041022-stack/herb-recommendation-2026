#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V102 (Direction 2): Consistent 10-Fold Core Upgrade (77.0% V28 weight) + 10-Fold Stage-2 LGBMRanker + V100a PMI
- Reuses 10-fold v12b-M4 / M5 / M6 (42.67% wt) from result/v90/v90_10fold_m456.npz
- Trains 10-fold (KFold(10, shuffle=True, random_state=42), 3 seeds [42, 2026, 777]):
    * v26-M2 (DualScaleMultiDAETTA, 9.00% wt, dedup power=1.0)
    * v26-M3 (DenseCrossSwiGLUNet, 10.33% wt, dedup power=1.0 + strictly fold-internal teacher)
    * v15-S1 (DeepSwiGLUV3, 15.00% wt, gentle dedup power=0.15 + strictly fold-internal teacher)
- Runs consistent 10-Fold Stage-2 3-seed LGBMRanker (exact V79 13-dim features, K_CAND=30, nested alpha<=0.14).
- Evaluates V102a (pure 10f), V102b (V102a + PMI e5 g06), V102c (0.5*V79 + 0.5*V102a + PMI e5 g06)
  on the exact apple-to-apple diagnostic suite vs V79 (0.1940303) & V100a (0.1940866).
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
from sklearn.preprocessing import MultiLabelBinarizer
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
V102_DIR = os.path.join(RESULT_DIR, "v102")
os.makedirs(V102_DIR, exist_ok=True)
os.makedirs(os.path.join(WIN_DIR, "result", "v102"), exist_ok=True)

SEEDS = [42, 2026, 777]
N_FOLDS_10 = 10
BATCH_SIZE = 256
MAX_EPOCHS = 28
PATIENCE = 5
KD_WEIGHT = 0.35
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"启动 V102 (一致 10 折主力升级 + 10 折重排 + V100a PMI) | 设备: {DEVICE}", flush=True)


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
    w = np.array([1.0 / (counts[k] ** power) for k in keys], dtype=np.float32)
    return (w / w.mean()).astype(np.float32)


def load_bge_exact(npz_path, vec_key, id_key, target_ids, pad_zero=False):
    data = np.load(npz_path, allow_pickle=True)
    emb = data[vec_key].astype(np.float32)
    raw_ids = data[id_key]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    offset = 1 if pad_zero else 0
    out = np.zeros((len(target_ids) + offset, emb.shape[1]), dtype=np.float32)
    id2row = {int(rid): i for i, rid in enumerate(raw_ids)}
    for idx, tid in enumerate(target_ids):
        if tid in id2row:
            out[idx + offset] = emb[id2row[tid]]
    return out


# 1. Data & embeddings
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

sym_bge = load_bge_exact(os.path.join(FEAT_DIR, "symptom_bge.npz"), "vectors", "symptom_ids", sym_ids, pad_zero=True)
herb_bge = load_bge_exact(os.path.join(FEAT_DIR, "herb_bge.npz"), "vectors", "item_ids", item_ids, pad_zero=False)

sym_name_map = symptoms_df.set_index("symptom_id")["symptom_name"].fillna("").to_dict()
herb_name_map = items_df.set_index("item_id")["herb_name"].fillna("").to_dict()
ordered_sym_names = [str(sym_name_map.get(sid, "")) for sid in sym_ids]
ordered_herb_names = [str(herb_name_map.get(iid, "")) for iid in item_ids]

# Separate char vecs (matching v46_v26.py & v49_v15.py / run_v82)
sym_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
raw_sc = sym_char_vec.fit_transform(ordered_sym_names).toarray().astype(np.float32)
raw_sc /= (np.linalg.norm(raw_sc, axis=1, keepdims=True) + 1e-8)
sym_char_sep = np.vstack([np.zeros((1, raw_sc.shape[1]), dtype=np.float32), raw_sc])

herb_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
herb_char_sep = herb_char_vec.fit_transform(ordered_herb_names).toarray().astype(np.float32)
herb_char_sep /= (np.linalg.norm(herb_char_sep, axis=1, keepdims=True) + 1e-8)

# Shared char vec (for LGBMRanker)
shared_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
shared_char_vec.fit(ordered_sym_names + ordered_herb_names)
sc_sh = shared_char_vec.transform(ordered_sym_names).toarray().astype(np.float32)
sc_sh /= (np.linalg.norm(sc_sh, axis=1, keepdims=True) + 1e-8)
sym_char_sh = np.vstack([np.zeros((1, sc_sh.shape[1]), dtype=np.float32), sc_sh])
herb_char_sh = shared_char_vec.transform(ordered_herb_names).toarray().astype(np.float32)
herb_char_sh /= (np.linalg.norm(herb_char_sh, axis=1, keepdims=True) + 1e-8)

user_herbs = train_inter.groupby("user_id")["item_id"].apply(list).to_dict()
train_df = user_feat[user_feat["user_id"].isin(user_herbs.keys())].copy().reset_index(drop=True)
train_df["symptom_list"] = train_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
train_df["herb_list"] = train_df["user_id"].apply(lambda u: [item2idx[i] for i in user_herbs[u] if i in item2idx])
test_df["symptom_list"] = test_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])

N_tr, N_te = len(train_df), len(test_df)
Y_train = np.zeros((N_tr, num_items), dtype=np.float32)
for i, herbs in enumerate(train_df["herb_list"]):
    Y_train[i, herbs] = 1.0
true_counts = Y_train.sum(axis=1).astype(np.float32)


def build_sparse_symptom_matrix(df, num_cols):
    rows, cols = [], []
    for r, syms in enumerate(df["symptom_list"]):
        for s in set(syms):
            rows.append(r); cols.append(s)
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
        if len(syms) > 0:
            out[i] = sim_table[syms].max(axis=0)
    return out


# Losses & Architectures matching v46_v26.py and run_v82_s1_p035.py
class HybridRecLoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, weights=None):
        target_dist = targets / targets.sum(dim=1, keepdim=True).clamp(min=1.0)
        row = -(target_dist * F.log_softmax(logits, dim=-1)).sum(dim=1) + self.bce_weight * self.bce(logits, targets).mean(dim=1)
        return (row * weights).mean() if weights is not None else row.mean()


class SmoothedMultinomialDAELoss(nn.Module):
    def __init__(self, bce_weight=0.5, eps=0.02):
        super().__init__()
        self.bce_weight, self.eps = bce_weight, eps
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits, targets, weights=None):
        smooth_targets = targets * (1.0 - self.eps) + (self.eps / targets.shape[-1])
        row = -(smooth_targets * F.log_softmax(logits, dim=-1)).sum(dim=1) + self.bce_weight * self.bce(logits, targets).mean(dim=1)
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


class DualScaleMultiDAETTA(nn.Module):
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


class DeepSwiGLUV3(nn.Module):
    def __init__(self, in_dim, num_items, herb_gcn, herb_char, G_hh, hidden_dim=512, dropout=0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.input_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout))
        self.gate1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down1 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.gate2 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down2 = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim))
        self.direct_head = nn.Sequential(nn.SiLU(), nn.Dropout(dropout * 0.5), nn.Linear(hidden_dim, num_items))
        self.register_buffer("herb_gcn", torch.tensor(herb_gcn, dtype=torch.float32))
        self.register_buffer("herb_char", torch.tensor(herb_char, dtype=torch.float32))
        self.register_buffer("G_hh", torch.tensor(G_hh, dtype=torch.float32))
        self.user_sem_proj = nn.Linear(hidden_dim, herb_gcn.shape[1])
        self.user_char_proj = nn.Linear(hidden_dim, herb_char.shape[1])
        self.logit_scale = nn.Parameter(torch.tensor(10.0))
        self.char_scale = nn.Parameter(torch.tensor(5.0))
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
            + (F.normalize(self.user_char_proj(h), dim=-1) @ self.herb_char.T) * self.char_scale
            + self.prior_scale * sim_prior
        )
        return base_logits + self.cooc_alpha * (base_logits @ self.G_hh)


def fit_fold_ridge_test(X_tr, Y_tr, sw, X_te, reg=12.0):
    Xw = X_tr * np.sqrt(sw)[:, None]
    Yw = Y_tr * np.sqrt(sw)[:, None]
    G = (Xw.T @ Xw).astype(np.float64)
    G[np.diag_indices_from(G)] += reg
    W = np.linalg.solve(G, (Xw.T @ Yw).astype(np.float64))
    return row_zscore((X_te @ W).astype(np.float32))


# 2. Train or load 10-Fold v26-M2, v26-M3, v15-S1
extra_cache = os.path.join(V102_DIR, "v102_10fold_extra.npz")
folds10 = list(KFold(n_splits=N_FOLDS_10, shuffle=True, random_state=42).split(train_df))

if os.path.exists(extra_cache):
    print(f"加载已缓存 10 折额外主力矩阵: {extra_cache}", flush=True)
    ec = np.load(extra_cache)
    oof_v26m2_10, test_v26m2_10 = ec["oof_v26m2"], ec["test_v26m2"]
    oof_v26m3_10, test_v26m3_10 = ec["oof_v26m3"], ec["test_v26m3"]
    oof_v15s1_10, test_v15s1_10 = ec["oof_v15s1"], ec["test_v15s1"]
else:
    X_train_clean = build_clean_features(train_df, X_train_tfidf, sym_bge, sym_char_sep)
    X_test_clean = build_clean_features(test_df, X_test_tfidf, sym_bge, sym_char_sep)
    X_tr_clean_t = torch.from_numpy(X_train_clean).to(DEVICE)
    X_te_clean_t = torch.from_numpy(X_test_clean).to(DEVICE)
    Y_tr_t = torch.from_numpy(Y_train).to(DEVICE)

    oof_v26m2_10 = np.zeros((N_tr, num_items), dtype=np.float32)
    test_v26m2_10 = np.zeros((N_te, num_items), dtype=np.float32)
    oof_v26m3_10 = np.zeros((N_tr, num_items), dtype=np.float32)
    test_v26m3_10 = np.zeros((N_te, num_items), dtype=np.float32)
    oof_v15s1_10 = np.zeros((N_tr, num_items), dtype=np.float32)
    test_v15s1_10 = np.zeros((N_te, num_items), dtype=np.float32)

    @torch.no_grad()
    def predict_batches(model, is_dae, idx_t, X_den_t, X_sim_t, is_test=False, tta_dae=False):
        model.eval()
        n = N_te if is_test else len(idx_t)
        preds = []
        for start in range(0, n, 1024):
            xb = X_den_t[start:start + 1024] if is_test else X_den_t[idx_t[start:start + 1024]]
            if is_dae:
                out = model(xb)
                if tta_dae:
                    p1, p2 = model.drop_low.p, model.drop_high.p
                    try:
                        model.drop_low.p, model.drop_high.p = 0.10, 0.20
                        model.drop_low.train(); model.drop_high.train()
                        out = 0.6 * out + 0.4 * (sum(model(xb) for _ in range(4)) * 0.25)
                    finally:
                        model.drop_low.p, model.drop_high.p = p1, p2
                        model.drop_low.eval(); model.drop_high.eval()
            else:
                sb = X_sim_t[start:start + 1024] if is_test else X_sim_t[idx_t[start:start + 1024]]
                out = model(xb, sb)
            preds.append(out.cpu().numpy())
        return np.vstack(preds)

    def train_fold(model_fn, tr_idx_t, val_idx_t, val_y_np, criterion, X_tr_den_t, X_te_den_t,
                   X_tr_sim_t=None, X_te_sim_t=None, Y_te_soft_t=None, lr=1.1e-3, is_dae=False, w_t=None):
        val_sum = np.zeros((len(val_idx_t), num_items), dtype=np.float32)
        te_sum = np.zeros((N_te, num_items), dtype=np.float32)
        n_tr = len(tr_idx_t)
        for s in SEEDS:
            seed_everything(s)
            model = model_fn().to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
            best_f1, best_val, best_state, no_imp = 0.0, None, None, 0
            for epoch in range(MAX_EPOCHS):
                model.train()
                perm = tr_idx_t[torch.randperm(n_tr, device=DEVICE)]
                te_perm = torch.randperm(N_te, device=DEVICE)
                te_ptr = 0
                for start in range(0, n_tr, BATCH_SIZE):
                    idx = perm[start:start + BATCH_SIZE]
                    opt.zero_grad()
                    out_tr = model(X_tr_den_t[idx]) if is_dae else model(X_tr_den_t[idx], X_tr_sim_t[idx])
                    loss = criterion(out_tr, Y_tr_t[idx], w_t[idx])
                    if Y_te_soft_t is not None:
                        t_idx = te_perm[te_ptr:te_ptr + 128]
                        te_ptr = 0 if te_ptr + 128 >= N_te else te_ptr + 128
                        out_te = model(X_te_den_t[t_idx]) if is_dae else model(X_te_den_t[t_idx], X_te_sim_t[t_idx])
                        kd_loss = -(Y_te_soft_t[t_idx] * F.log_softmax(out_te, dim=-1)).sum(dim=1).mean()
                        loss = loss + KD_WEIGHT * kd_loss
                    loss.backward()
                    opt.step()
                sch.step()
                vp = predict_batches(model, is_dae, val_idx_t, X_tr_den_t, X_tr_sim_t, is_test=False, tta_dae=False)
                f1 = calc_f1_at_k_fast(val_y_np, vp)
                if f1 > best_f1:
                    best_f1, best_val = f1, vp
                    best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= PATIENCE: break
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
            if is_dae:
                best_val = predict_batches(model, is_dae, val_idx_t, X_tr_den_t, X_tr_sim_t, is_test=False, tta_dae=True)
            tp = predict_batches(model, is_dae, None, X_te_den_t, X_te_sim_t, is_test=True, tta_dae=is_dae)
            val_sum += row_zscore(best_val) / len(SEEDS)
            te_sum += row_zscore(tp) / len(SEEDS)
            del model, opt, sch, best_state
            torch.cuda.empty_cache()
        return calc_f1_at_k_fast(val_y_np, val_sum), val_sum, te_sum

    for fold, (tr_idx, val_idx) in enumerate(folds10):
        tf0 = time.time()
        val_y_np = Y_train[val_idx]
        tr_idx_t = torch.from_numpy(tr_idx).to(DEVICE)
        val_idx_t = torch.from_numpy(val_idx).to(DEVICE)

        w_ded_np = np.zeros(N_tr, dtype=np.float32)
        dw1 = duplicate_row_weights(Y_train[tr_idx], 1.0)
        w_ded_np[tr_idx] = dw1
        W_ded_t = torch.from_numpy(w_ded_np).to(DEVICE)

        w_s1_np = np.zeros(N_tr, dtype=np.float32)
        w_s1_np[tr_idx] = duplicate_row_weights(Y_train[tr_idx], 0.15)
        W_s1_t = torch.from_numpy(w_s1_np).to(DEVICE)

        sym_gcn, herb_gcn, G_hh = compute_graph_matrices(X_train_tfidf[tr_idx], Y_train[tr_idx], sym_bge, herb_bge)
        X_tr_graph_t = torch.from_numpy(build_graph_enriched_features(X_train_clean, X_train_tfidf, sym_gcn)).to(DEVICE)
        X_te_graph_t = torch.from_numpy(build_graph_enriched_features(X_test_clean, X_test_tfidf, sym_gcn)).to(DEVICE)
        X_tr_sim_t = torch.from_numpy(compute_max_gcn_sim(train_df, sym_gcn, herb_gcn)).to(DEVICE)
        X_te_sim_t = torch.from_numpy(compute_max_gcn_sim(test_df, sym_gcn, herb_gcn)).to(DEVICE)

        # (1) v26-M2 (9.00% wt, no test KD)
        f_m2, v_m2, t_m2 = train_fold(
            lambda: DualScaleMultiDAETTA(X_tr_clean_t.shape[1], num_items, herb_gcn, herb_char_sep, G_hh),
            tr_idx_t, val_idx_t, val_y_np, SmoothedMultinomialDAELoss(0.5, eps=0.02),
            X_tr_clean_t, X_te_clean_t, lr=1.2e-3, is_dae=True, w_t=W_ded_t
        )
        oof_v26m2_10[val_idx] = v_m2; test_v26m2_10 += t_m2 / N_FOLDS_10

        # Fold-internal zero-leakage teacher for M3 & S1: strictly fitted on tr_idx of fold f!
        te_ridge = fit_fold_ridge_test(X_train_tfidf[tr_idx], Y_train[tr_idx], dw1, X_test_tfidf, reg=12.0)
        te_teacher_z = 0.65 * row_zscore(t_m2) + 0.35 * te_ridge
        scaled = te_teacher_z / 0.80
        scaled -= scaled.max(axis=1, keepdims=True)
        te_soft = np.exp(scaled); te_soft /= (te_soft.sum(axis=1, keepdims=True) + 1e-8)
        Y_te_soft_t = torch.from_numpy(te_soft.astype(np.float32)).to(DEVICE)

        # (2) v26-M3 (10.33% wt, dedup power=1.0)
        f_m3, v_m3, t_m3 = train_fold(
            lambda: DenseCrossSwiGLUNet(X_tr_graph_t.shape[1], num_items, herb_gcn, herb_char_sep, G_hh),
            tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5),
            X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t,
            Y_te_soft_t=Y_te_soft_t, lr=1.1e-3, is_dae=False, w_t=W_ded_t
        )
        oof_v26m3_10[val_idx] = v_m3; test_v26m3_10 += t_m3 / N_FOLDS_10

        # (3) v15-S1 (15.00% wt, gentle dedup power=0.15 matching V79)
        f_s1, v_s1, t_s1 = train_fold(
            lambda: DeepSwiGLUV3(X_tr_graph_t.shape[1], num_items, herb_gcn, herb_char_sep, G_hh),
            tr_idx_t, val_idx_t, val_y_np, HybridRecLoss(0.5),
            X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t,
            Y_te_soft_t=Y_te_soft_t, lr=1.1e-3, is_dae=False, w_t=W_s1_t
        )
        oof_v15s1_10[val_idx] = v_s1; test_v15s1_10 += t_s1 / N_FOLDS_10

        print(f"10-Fold {fold+1:2d}/10 | M2={f_m2:.5f} M3={f_m3:.5f} S1(p0.15)={f_s1:.5f} ({time.time()-tf0:.1f}s)", flush=True)
        del X_tr_graph_t, X_te_graph_t, X_tr_sim_t, X_te_sim_t, Y_te_soft_t, tr_idx_t, val_idx_t, W_ded_t, W_s1_t
        torch.cuda.empty_cache()

    for root in [BASE_DIR, WIN_DIR]:
        np.savez(
            os.path.join(root, "result", "v102", "v102_10fold_extra.npz"),
            oof_v26m2=oof_v26m2_10, test_v26m2=test_v26m2_10,
            oof_v26m3=oof_v26m3_10, test_v26m3=test_v26m3_10,
            oof_v15s1=oof_v15s1_10, test_v15s1=test_v15s1_10,
        )
    del X_tr_clean_t, X_te_clean_t, Y_tr_t
    torch.cuda.empty_cache()

# 3. Assemble 77%-10-Fold Stage-1 ensemble using V28's fixed avg_w
v90 = np.load(os.path.join(RESULT_DIR, "v90", "v90_10fold_m456.npz"))
oof_ease, test_ease = np.load(f"{RESULT_DIR}/oof_ease.npy"), np.load(f"{RESULT_DIR}/test_ease.npy")
o12d, t12d = np.load(f"{RESULT_DIR}/v46/oof_v12b_dedup.npy"), np.load(f"{RESULT_DIR}/v46/test_v12b_dedup.npy")
o13d, t13d = np.load(f"{RESULT_DIR}/v46/oof_v13_dedup.npy"), np.load(f"{RESULT_DIR}/v46/test_v13_dedup.npy")
o13l, t13l = np.load(f"{RESULT_DIR}/v50/oof_v13_dedup_len.npy"), np.load(f"{RESULT_DIR}/v50/test_v13_dedup_len.npy")
o15d, t15d = np.load(f"{RESULT_DIR}/v49/oof_v15_dedup.npy"), np.load(f"{RESULT_DIR}/v49/test_v15_dedup.npy")

o12 = o12d.copy(); t12 = t12d.copy()
o12[3], t12[3] = v90["oof_m4"], v90["test_m4"]
o12[4], t12[4] = v90["oof_m5"], v90["test_m5"]
o12[5], t12[5] = v90["oof_m6"], v90["test_m6"]
o13 = o13d.copy(); t13 = t13d.copy()
o13[3:5], t13[3:5] = o13l[3:5], t13l[3:5]
o15 = o15d.copy(); t15 = t15d.copy()
o15[0], t15[0] = oof_v15s1_10, test_v15s1_10
o26 = np.stack([oof_v26m2_10, oof_v26m3_10], axis=0)
t26 = np.stack([test_v26m2_10, test_v26m3_10], axis=0)

print(f"\n单模 10-Fold OOF | v26-M2={calc_f1_at_k_fast(Y_train, oof_v26m2_10):.5f} "
      f"v26-M3={calc_f1_at_k_fast(Y_train, oof_v26m3_10):.5f} "
      f"v15-S1(p0.15)={calc_f1_at_k_fast(Y_train, oof_v15s1_10):.5f}", flush=True)

O_all = np.concatenate([oof_ease, o12, o13, o15, o26], axis=0)
T_all = np.concatenate([test_ease, t12, t13, t15, t26], axis=0)
M = O_all.shape[0]
for m in range(M):
    O_all[m] = pwr(O_all[m], 1.05)
    T_all[m] = pwr(T_all[m], 1.05)

p28 = np.load(os.path.join(RESULT_DIR, "v42", "v28_scores.npz"))
avg_w = p28["avg_w"].astype(np.float32)

oof_stage1_10 = np.tensordot(avg_w, O_all, axes=([0], [0])).astype(np.float32)
test_stage1_10 = np.tensordot(avg_w, T_all, axes=([0], [0])).astype(np.float32)
print(f"V102 Stage-1 10-Fold OOF F1@5: {calc_f1_at_k_fast(Y_train, oof_stage1_10):.5f}", flush=True)

# 4. Consistent 10-Fold Stage-2 3-seed LGBMRanker (exact V79 13-dim features)
bge_sim = (sym_bge @ herb_bge.T).astype(np.float32)
char_sim = (sym_char_sh @ herb_char_sh.T).astype(np.float32)

def max_sim(df, tab):
    out = np.zeros((len(df), num_items), dtype=np.float32)
    for i, syms in enumerate(df["symptom_list"]):
        if syms: out[i] = tab[syms].max(axis=0)
    return out

tr_bge, te_bge = max_sim(train_df, bge_sim), max_sim(test_df, bge_sim)
tr_chr, te_chr = max_sim(train_df, char_sim), max_sim(test_df, char_sim)

K_CAND = 30
def extract_13(stage1_scores, models_p, bge_max, char_max, G_hh, pop):
    N = len(stage1_scores)
    pi = np.argpartition(-stage1_scores, K_CAND, axis=1)[:, :K_CAND]
    ps = np.take_along_axis(stage1_scores, pi, axis=1)
    ord_ = np.argsort(-ps, axis=1)
    ci = np.take_along_axis(pi, ord_, axis=1)
    bq = query_norm(np.take_along_axis(ps, ord_, axis=1))
    rf = np.broadcast_to(np.arange(K_CAND, dtype=np.float32) / K_CAND, (N, K_CAND))
    mc = np.stack([query_norm(np.take_along_axis(models_p[m], ci, axis=1)) for m in range(M)], axis=0)
    vote5 = np.zeros((N, K_CAND), dtype=np.float32)
    ra = np.arange(N)[:, None]
    for m in range(M):
        t5 = np.argpartition(-models_p[m], 5, axis=1)[:, :5]
        mk = np.zeros((N, num_items), dtype=np.float32); mk[ra, t5] = 1.0
        vote5 += mk[ra, ci]
    top3 = ci[:, :3]
    w3 = np.exp(bq[:, :3] - bq[:, 0:1]); w3 /= (w3.sum(axis=1, keepdims=True) + 1e-8)
    cc = np.zeros((N, K_CAND), dtype=np.float32)
    for r in range(3):
        ji = top3[:, r:r + 1]
        cc += w3[:, r:r + 1] * G_hh[ji, ci] * (ci != ji)
    feats = [
        bq, rf, bq - bq[:, 4:5], bq - bq[:, 5:6], query_norm(mc.std(axis=0)),
        mc[0], query_norm((mc[6] + mc[12] + mc[15] + mc[16]) / 4.0),
        query_norm((mc[4] + mc[10] + mc[13] + mc[17]) / 4.0),
        vote5 / M, query_norm(cc),
        query_norm(np.take_along_axis(bge_max, ci, axis=1)),
        query_norm(np.take_along_axis(char_max, ci, axis=1)),
        query_norm(pop[ci]),
    ]
    return ci, bq, np.stack(feats, axis=-1).astype(np.float32)

oof_rk10 = np.zeros((N_tr, K_CAND), dtype=np.float32)
te_rk10 = np.zeros((N_te, K_CAND), dtype=np.float32)
tr_c_all = np.zeros((N_tr, K_CAND), dtype=np.int64)
tr_bq_all = np.zeros((N_tr, K_CAND), dtype=np.float32)
te_part = np.argpartition(-test_stage1_10, K_CAND, axis=1)[:, :K_CAND]
te_ord = np.argsort(-np.take_along_axis(test_stage1_10, te_part, axis=1), axis=1)
te_c_fix = np.take_along_axis(te_part, te_ord, axis=1)
te_bq_fix = query_norm(np.take_along_axis(test_stage1_10, te_c_fix, axis=1))

presc_keys = [tuple(sorted(h)) for h in train_df["herb_list"]]
fold_pmi10 = []
for fold, (tr_idx, val_idx) in enumerate(folds10):
    Yf = Y_train[tr_idx]
    C = Yf.T @ Yf; np.fill_diagonal(C, 0.0)
    dc = np.sqrt(C.sum(axis=1, keepdims=True) + 1e-8)
    G_hh = (0.5 * (C / (dc * dc.T)) + 0.5 * (C / (Yf.sum(axis=0, keepdims=True).T + 20.0))).astype(np.float32)
    pop = np.log1p(Yf.sum(axis=0)).astype(np.float32)

    cnt_p = Counter(presc_keys[i] for i in tr_idx)
    dw = np.array([1.0 / cnt_p[presc_keys[i]] for i in tr_idx], dtype=np.float64)
    Yw = Yf * dw[:, None]
    Cp = (Yw.T @ Yf).astype(np.float64)
    cp = Yw.sum(axis=0).astype(np.float64)
    pmi = np.log(((Cp + 5.0) * (float(dw.sum()) + 5.0)) / np.maximum(np.outer(cp + 5.0, cp + 5.0), 1e-12))
    np.fill_diagonal(pmi, 0.0)
    fold_pmi10.append((pmi / (np.std(pmi) + 1e-8)).astype(np.float32))

    c_tr, _, X_tr = extract_13(oof_stage1_10[tr_idx], O_all[:, tr_idx, :], tr_bge[tr_idx], tr_chr[tr_idx], G_hh, pop)
    c_va, b_va, X_va = extract_13(oof_stage1_10[val_idx], O_all[:, val_idx, :], tr_bge[val_idx], tr_chr[val_idx], G_hh, pop)
    _, _, X_te = extract_13(test_stage1_10, T_all, te_bge, te_chr, G_hh, pop)
    tr_c_all[val_idx], tr_bq_all[val_idx] = c_va, b_va

    y_tr = np.take_along_axis(Y_train[tr_idx], c_tr, axis=1).reshape(-1).astype(np.int32)
    y_va = np.take_along_axis(Y_train[val_idx], c_va, axis=1).reshape(-1).astype(np.int32)
    nf = X_tr.shape[-1]
    vr, tr_ = np.zeros((len(val_idx), K_CAND), dtype=np.float32), np.zeros((N_te, K_CAND), dtype=np.float32)
    for sd in SEEDS:
        rk = lgb.LGBMRanker(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[5],
            n_estimators=500, learning_rate=0.025, num_leaves=11, max_depth=4,
            min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_alpha=3.0, reg_lambda=8.0, random_state=sd + fold, n_jobs=-1, verbose=-1
        )
        rk.fit(X_tr.reshape(-1, nf), y_tr, group=[K_CAND] * len(tr_idx),
               eval_set=[(X_va.reshape(-1, nf), y_va)], eval_group=[[K_CAND] * len(val_idx)],
               callbacks=[lgb.early_stopping(50, verbose=False)])
        vr += rk.predict(X_va.reshape(-1, nf)).reshape(len(val_idx), K_CAND) / len(SEEDS)
        tr_ += rk.predict(X_te.reshape(-1, nf)).reshape(N_te, K_CAND) / len(SEEDS)
    oof_rk10[val_idx] = query_norm(vr)
    te_rk10 += query_norm(tr_) / N_FOLDS_10

avg_pmi10 = np.mean(fold_pmi10, axis=0).astype(np.float32)

alphas = np.linspace(0.0, 0.14, 15)
nested10 = np.zeros((N_tr, K_CAND), dtype=np.float32); chosen = []
for f, (tr_idx, val_idx) in enumerate(folds10):
    best_a, best_sc = 0.0, -1.0; rs = np.arange(len(tr_idx))[:, None]
    for a in alphas:
        cs = (1.0 - a) * tr_bq_all[tr_idx] + a * oof_rk10[tr_idx]
        fs = np.full((len(tr_idx), num_items), -100.0, dtype=np.float32)
        fs[rs, tr_c_all[tr_idx]] = cs
        sc = calc_f1_at_k_fast(Y_train[tr_idx], fs)
        if sc > best_sc: best_sc, best_a = sc, a
    chosen.append(best_a)
    nested10[val_idx] = (1.0 - best_a) * tr_bq_all[val_idx] + best_a * oof_rk10[val_idx]

avg_a = float(np.mean(chosen))
te_fin10 = (1.0 - avg_a) * te_bq_fix + avg_a * te_rk10

for root in [BASE_DIR, WIN_DIR]:
    np.savez(
        os.path.join(root, "result", "v102", "v102_scores.npz"),
        oof_cand_idx=tr_c_all.astype(np.int32),
        nested_cand=nested10.astype(np.float32),
        test_cand_idx=te_c_fix.astype(np.int32),
        test_final_cand=te_fin10.astype(np.float32),
        chosen_alphas=np.array(chosen, dtype=np.float32),
        avg_alpha=np.float32(avg_a),
    )

# 5. Apple-to-apple diagnostic evaluation (using consistent 5-fold masks matching V79/V100a)
folds5 = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train_df))
mlb = MultiLabelBinarizer(classes=list(range(1, len(sym_ids) + 1)))
X_tr_bin = mlb.fit_transform(train_df["symptom_list"])
X_te_bin = mlb.transform(test_df["symptom_list"])
lr = LogisticRegression(C=0.1, max_iter=500, random_state=42)
lr.fit(np.vstack([X_tr_bin, X_te_bin]), np.concatenate([np.zeros(N_tr), np.ones(N_te)]))
p_te = np.clip(lr.predict_proba(X_tr_bin)[:, 1], 1e-4, 1 - 1e-4)
w_lr01 = (p_te / (1.0 - p_te)) * (N_tr / N_te); w_lr01 /= w_lr01.mean()

combo_tr = [tuple(sorted(s)) for s in train_df["symptom_list"]]
combo_te_set = set(tuple(sorted(s)) for s in test_df["symptom_list"])
unsp_mask, unsc_mask = np.zeros(N_tr, dtype=bool), np.zeros(N_tr, dtype=bool)
fold_pmi5 = []
for tr_idx, val_idx in folds5:
    tr_p, tr_c = set(presc_keys[i] for i in tr_idx), set(combo_tr[i] for i in tr_idx)
    for i in val_idx:
        if presc_keys[i] not in tr_p: unsp_mask[i] = True
        if combo_tr[i] not in tr_c: unsc_mask[i] = True
    cnt_p = Counter(presc_keys[i] for i in tr_idx)
    dw = np.array([1.0 / cnt_p[presc_keys[i]] for i in tr_idx], dtype=np.float64)
    Yw = Y_train[tr_idx] * dw[:, None]
    Cp = (Yw.T @ Y_train[tr_idx]).astype(np.float64)
    cp = Yw.sum(axis=0).astype(np.float64)
    pmi = np.log(((Cp + 5.0) * (float(dw.sum()) + 5.0)) / np.maximum(np.outer(cp + 5.0, cp + 5.0), 1e-12))
    np.fill_diagonal(pmi, 0.0)
    fold_pmi5.append((pmi / (np.std(pmi) + 1e-8)).astype(np.float32))
avg_pmi5 = np.mean(fold_pmi5, axis=0).astype(np.float32)

te_u_mask = np.array([c in combo_te_set for c in combo_tr], dtype=bool) & unsp_mask
long_mask = true_counts >= 9
Y_tail = Y_train.copy()
for idx in np.argsort(-Y_train.sum(axis=0))[:30]: Y_tail[:, idx] = 0.0
tail_counts = Y_tail.sum(axis=1)

v79 = np.load(os.path.join(RESULT_DIR, "v79", "v79_scores.npz"))


def greedy1_pmi(cand_idx, cand_scores, M_mat, gamma=0.06):
    N = len(cand_idx)
    order = np.argsort(-cand_scores, axis=1)
    c_idx = np.take_along_axis(cand_idx, order, axis=1)[:, :15]
    c_sc = np.take_along_axis(cand_scores, order, axis=1)[:, :15]
    out = np.empty((N, 5), dtype=np.int32)
    for r in range(N):
        idxs, scs = c_idx[r], c_sc[r]
        subM = M_mat[np.ix_(idxs, idxs)]
        ch = [0]; used = np.zeros(15, dtype=bool); used[0] = True; csum = subM[0].copy()
        for step in range(1, 5):
            adj = scs + gamma * (csum / step); adj[used] = -1e9
            b = int(np.argmax(adj)); ch.append(b); used[b] = True; csum += subM[b]
        out[r] = idxs[ch]
    return out


v79_te = np.take_along_axis(v79["test_cand_idx"], np.argsort(-v79["test_final_cand"], axis=1)[:, :5], axis=1)
v100a_oof = np.empty((N_tr, 5), dtype=np.int32)
for f, (_, val_idx) in enumerate(folds5):
    v100a_oof[val_idx] = greedy1_pmi(v79["oof_cand_idx"][val_idx], v79["nested_cand"][val_idx], fold_pmi5[f], gamma=0.06)
v100a_te = greedy1_pmi(v79["test_cand_idx"], v79["test_final_cand"], avg_pmi5, gamma=0.06)


def report_and_save(oof_t5, te_t5, label, fname=None):
    ri = np.arange(N_tr)[:, None]
    hits = (Y_train[ri, oof_t5] > 0).sum(axis=1).astype(np.float32)
    f1 = 2.0 * hits / (5.0 + np.maximum(true_counts, 1.0))
    thits = (Y_tail[ri, oof_t5] > 0).sum(axis=1).astype(np.float32)
    tf1 = np.where(tail_counts > 0, 2.0 * thits / (5.0 + np.maximum(tail_counts, 1.0)), 0.0)
    cnt = Counter(te_t5.ravel())
    t10 = sum(v for _, v in cnt.most_common(10)) / (N_te * 5)
    d79 = int(sum(set(a) != set(b) for a, b in zip(te_t5, v79_te)))
    d100a = int(sum(set(a) != set(b) for a, b in zip(te_t5, v100a_te)))
    print(
        f"{label:28s} | all={f1.mean():.5f} lr01={np.average(f1, weights=w_lr01):.5f} "
        f"unsp={f1[unsp_mask].mean():.5f} te_u={f1[te_u_mask].mean():.5f} unsc={f1[unsc_mask].mean():.5f} "
        f"long={f1[long_mask].mean():.5f} tl={tf1.mean():.5f} | T10={t10:.2%} cov={len(cnt):3d} "
        f"d79={d79:3d} d100a={d100a:3d}",
        flush=True,
    )
    if fname:
        sub = pd.DataFrame({
            "user_id": test_df["user_id"],
            "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in te_t5]
        })
        sub.to_csv(os.path.join(WIN_DIR, fname), index=False)
        assert len(sub) == 6753 and (sub["user_id"].values == test_df["user_id"].values).all() and not sub.isna().any().any()
        parsed = [ast.literal_eval(s) for s in sub["item_ids"]]
        assert all(len(x) == 5 and len(set(x)) == 5 and all(i in valid_item_set for i in x) for x in parsed)
        assert t10 < 0.63
        print(f"  [VERIFIED 6/6] {fname}", flush=True)


print(f"\n=== V102 Comparison (avg_alpha={avg_a:.3f}) ===")
report_and_save(v100a_oof, v100a_te, "V100a_ref (LB=0.1940866)")

# V102a: Pure consistent 10-Fold Stage-1 + 10-Fold Stage-2
v102a_oof = np.take_along_axis(tr_c_all, np.argsort(-nested10, axis=1)[:, :5], axis=1)
v102a_te = np.take_along_axis(te_c_fix, np.argsort(-te_fin10, axis=1)[:, :5], axis=1)
report_and_save(v102a_oof, v102a_te, "V102a_10f_core_only", "submission_v102a_10f_core.csv")

# V102b: V102a + 10-fold PMI (eps=5.0, g=0.06)
v102b_oof = np.empty((N_tr, 5), dtype=np.int32)
for f, (_, val_idx) in enumerate(folds10):
    v102b_oof[val_idx] = greedy1_pmi(tr_c_all[val_idx], nested10[val_idx], fold_pmi10[f], gamma=0.06)
v102b_te = greedy1_pmi(te_c_fix, te_fin10, avg_pmi10, gamma=0.06)
report_and_save(v102b_oof, v102b_te, "V102b_10f_core+PMI06", "submission_v102b_10f_core_pmi06.csv")

# V102c: 0.50*V79 + 0.50*V102a + PMI (5f+10f blend matching V92 spirit + PMI!)
def scatter_full(c_idx, c_sc):
    full = np.full((len(c_idx), num_items), -50.0, dtype=np.float32)
    full[np.arange(len(c_idx))[:, None], c_idx] = c_sc
    return full

def topk_from_full(full, k=30):
    pi = np.argpartition(-full, k, axis=1)[:, :k]
    ps = np.take_along_axis(full, pi, axis=1)
    ord_ = np.argsort(-ps, axis=1)
    return np.take_along_axis(pi, ord_, axis=1), np.take_along_axis(ps, ord_, axis=1)

blend_oof_full = 0.50 * scatter_full(v79["oof_cand_idx"], v79["nested_cand"]) + 0.50 * scatter_full(tr_c_all, nested10)
blend_te_full = 0.50 * scatter_full(v79["test_cand_idx"], v79["test_final_cand"]) + 0.50 * scatter_full(te_c_fix, te_fin10)
bc_oof, bs_oof = topk_from_full(blend_oof_full, 30)
bc_te, bs_te = topk_from_full(blend_te_full, 30)
v102c_oof = np.empty((N_tr, 5), dtype=np.int32)
for f, (_, val_idx) in enumerate(folds10):
    v102c_oof[val_idx] = greedy1_pmi(bc_oof[val_idx], bs_oof[val_idx], fold_pmi10[f], gamma=0.06)
v102c_te = greedy1_pmi(bc_te, bs_te, avg_pmi10, gamma=0.06)
report_and_save(v102c_oof, v102c_te, "V102c_5f10f_blend+PMI06", "submission_v102c_5f10f_pmi06.csv")

print(f"V102 Done in {time.time() - t0:.1f}s", flush=True)
