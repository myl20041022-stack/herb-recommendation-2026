#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V21 — Joint Symptom-Herb EASE^R（闭式）+ 查询内归一化 LambdaRank 重排

相对原脚本的改动（均为修复性，非算法变更）：
 1) 修复字符词表维度不匹配：原脚本症状/药材各用独立 TfidfVectorizer，
    维度不同（236 vs 488），char_sim_table = sym_char @ herb_char.T 直接崩溃。
    改为共享词表拟合后分别 transform。
 2) 幂变换内存安全化（原地逐模型）。
 3) 其余算法与参数完全一致。
"""
import os
import ast
import time
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfTransformer, TfidfVectorizer
import torch

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGB = False

warnings.filterwarnings("ignore")
t0 = time.time()

BASE_DIR = os.environ.get("HERB_BASE", "/home/lmy/projects/Herb_Recommendation_2026")
DATA_DIR = os.path.join(BASE_DIR, "data")
FEAT_DIR = os.path.join(BASE_DIR, "features")
RESULT_DIR = os.path.join(BASE_DIR, "result")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"运行设备: {DEVICE} | 重排器: {'LightGBM' if HAS_LGB else 'HistGradientBoosting'}", flush=True)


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

# 共享字符词表（修复原脚本维度不匹配）
shared_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
shared_char_vec.fit(ordered_sym_names + ordered_herb_names)

raw_sym_char = shared_char_vec.transform(ordered_sym_names).toarray().astype(np.float32)
raw_sym_char /= (np.linalg.norm(raw_sym_char, axis=1, keepdims=True) + 1e-8)
sym_char = np.vstack([np.zeros((1, raw_sym_char.shape[1]), dtype=np.float32), raw_sym_char])

herb_char = shared_char_vec.transform(ordered_herb_names).toarray().astype(np.float32)
herb_char /= (np.linalg.norm(herb_char, axis=1, keepdims=True) + 1e-8)
print(f"共享字符词表维度: {sym_char.shape[1] - 1}", flush=True)

user_herbs = train_inter.groupby("user_id")["item_id"].apply(list).to_dict()
train_df = user_feat[user_feat["user_id"].isin(user_herbs.keys())].copy().reset_index(drop=True)
train_df["symptom_list"] = train_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
train_df["herb_list"] = train_df["user_id"].apply(lambda u: [item2idx[i] for i in user_herbs[u] if i in item2idx])
test_df["symptom_list"] = test_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])

Y_train = np.zeros((len(train_df), num_items), dtype=np.float32)
for i, herbs in enumerate(train_df["herb_list"]):
    Y_train[i, herbs] = 1.0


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


def power_inplace(src, p):
    buf = np.empty((src.shape[1], num_items), dtype=np.float32)
    for m in range(src.shape[0]):
        d = src[m]
        np.sign(d, out=buf)
        np.abs(d, out=d)
        np.power(d, p, out=d)
        d *= buf
    return src


# ======================== 1. 闭式 Joint Symptom-Herb EASE^R ========================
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


def build_dense_sym(df, tfidf_mat):
    w = tfidf_mat / (tfidf_mat.sum(axis=1, keepdims=True) + 1e-8)
    return np.hstack([tfidf_mat, 0.8 * (w @ sym_bge), 0.35 * (w @ sym_char)]).astype(np.float32)


X_tr_ease = build_dense_sym(train_df, X_train_tfidf)
X_te_ease = build_dense_sym(test_df, X_test_tfidf)
D_x = X_tr_ease.shape[1]
print(f"EASE 输入维度 D_x={D_x}", flush=True)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(train_df))
oof_ease = np.zeros((1, len(train_df), num_items), dtype=np.float32)
test_ease = np.zeros((1, len(test_df), num_items), dtype=np.float32)

for tr_idx, val_idx in folds:
    Z_tr = np.hstack([X_tr_ease[tr_idx], Y_train[tr_idx]]).astype(np.float64)
    G = Z_tr.T @ Z_tr
    G[np.diag_indices_from(G)] += 35.0
    P = np.linalg.inv(G)
    B = -P / np.diag(P)[None, :]
    np.fill_diagonal(B, 0.0)

    B_xy = B[:D_x, D_x:].astype(np.float32)
    B_yy = B[D_x:, D_x:].astype(np.float32)

    v_raw = X_tr_ease[val_idx] @ B_xy
    v_score = row_zscore(v_raw + 0.35 * (v_raw @ B_yy))
    t_raw = X_te_ease @ B_xy
    t_score = row_zscore(t_raw + 0.35 * (t_raw @ B_yy))

    oof_ease[0, val_idx] = v_score
    test_ease[0] += t_score / 5.0

ease_f1 = calc_f1_at_k_fast(Y_train, oof_ease[0])
np.save(os.path.join(RESULT_DIR, "oof_ease.npy"), oof_ease)
np.save(os.path.join(RESULT_DIR, "test_ease.npy"), test_ease)
print(f">>> 闭式 Joint-EASE^R 单模 5-Fold OOF F1@5: {ease_f1:.5f} (耗时 {time.time()-t0:.1f}s)", flush=True)

# ======================== 2. 16 路模型池严格嵌套贪心融合 ========================
oof_list, test_list = [oof_ease], [test_ease]
for tag in ["v12b", "v13", "v15"]:
    oof_list.append(np.load(os.path.join(RESULT_DIR, f"oof_{tag}.npy")))
    test_list.append(np.load(os.path.join(RESULT_DIR, f"test_{tag}.npy")))

oof_all = np.concatenate(oof_list, axis=0)
test_all = np.concatenate(test_list, axis=0)
del oof_list, test_list
M = oof_all.shape[0]
print(f"模型池 M={M}", flush=True)

POWER = 1.05
oof_p = power_inplace(oof_all, POWER)
test_p = power_inplace(test_all, POWER)

oof_stage1 = np.zeros_like(Y_train)
fold_ws = []
# 显存安全：把 oof_p 一次性搬到 GPU 会产生 16×N×805 的 cands 临时张量（约 1.35GB），
# 叠加常驻矩阵后超过 4GB 上限导致性能崩塌。改为按模型分批在 GPU 上累加评估。
BATCH_MODELS = 4
for tr_idx, val_idx in folds:
    Y_tr_t = torch.from_numpy(Y_train[tr_idx] > 0.5).to(DEVICE)
    true_cnt = Y_tr_t.sum(dim=1).float()
    valid_t = true_cnt > 0
    true_cnt_v = true_cnt[valid_t].unsqueeze(0)

    oof_tr_np = np.ascontiguousarray(oof_p[:, tr_idx, :])  # (M, N_tr, 805) 常驻 CPU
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
            local_best = int(torch.argmax(f1s).item())
            local_sc = float(f1s[local_best].item())
            if local_sc > best_sc:
                best_sc = local_sc
                best_m = m0 + local_best
            del blk, cands, topk, hits, prec, rec, denom, f1s
        counts[best_m] += 1.0
        cur_sum.add_(torch.from_numpy(np.ascontiguousarray(oof_tr_np[best_m])).to(DEVICE))

    w_fold = counts / counts.sum()
    fold_ws.append(w_fold)
    oof_stage1[val_idx] = np.tensordot(w_fold, oof_p[:, val_idx, :], axes=(0, 0))
    del oof_tr_np, Y_tr_t, true_cnt, valid_t, true_cnt_v, cur_sum
    torch.cuda.empty_cache()

avg_w = np.mean(fold_ws, axis=0)
test_stage1 = np.tensordot(avg_w, test_p, axes=(0, 0))
stage1_f1 = calc_f1_at_k_fast(Y_train, oof_stage1)
print(f">>> 16 路池 (+Joint-EASE^R) 严格嵌套 OOF F1@5: {stage1_f1:.5f} (原 15 路基准: 0.24218)", flush=True)

# ======================== 3. 查询内尺度对齐的 LambdaRank 二阶段重排 ========================
K_CAND = 30
bge_sim_table = (sym_bge @ herb_bge.T).astype(np.float32)
char_sim_table = (sym_char @ herb_char.T).astype(np.float32)


def compute_static_max_sim(df, sim_tab):
    out = np.zeros((len(df), num_items), dtype=np.float32)
    for i, syms in enumerate(df["symptom_list"]):
        if len(syms) > 0:
            out[i] = sim_tab[syms].max(axis=0)
    return out


tr_bge_max = compute_static_max_sim(train_df, bge_sim_table)
te_bge_max = compute_static_max_sim(test_df, bge_sim_table)
tr_char_max = compute_static_max_sim(train_df, char_sim_table)
te_char_max = compute_static_max_sim(test_df, char_sim_table)
del bge_sim_table, char_sim_table


def query_norm(mat_2d):
    return (mat_2d - mat_2d.mean(axis=1, keepdims=True)) / (mat_2d.std(axis=1, keepdims=True) + 1e-6)


def extract_query_aligned_features(df, stage1_scores, models_p, bge_max, char_max, G_hh, pop):
    N = len(df)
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
    dae_q = query_norm((m_cands_q[6] + m_cands_q[12] + m_cands_q[15]) / 3.0)
    disc_q = query_norm((m_cands_q[4] + m_cands_q[10] + m_cands_q[13]) / 3.0)
    dae_vs_disc = dae_q - disc_q

    vote5 = np.zeros((N, K_CAND), dtype=np.float32)
    row_ar = np.arange(N)[:, None]
    for m in range(M):
        t5 = np.argpartition(-models_p[m], 5, axis=1)[:, :5]
        mask5 = np.zeros((N, num_items), dtype=np.float32)
        mask5[row_ar, t5] = 1.0
        vote5 += mask5[row_ar, cand_idx]
        del mask5, t5

    top3_idx = cand_idx[:, :3]
    w3 = np.exp(base_q[:, :3] - base_q[:, 0:1])
    w3 /= (w3.sum(axis=1, keepdims=True) + 1e-8)
    cond_compat = np.zeros((N, K_CAND), dtype=np.float32)
    for r in range(3):
        jun_items = top3_idx[:, r:r + 1]
        not_self = (cand_idx != jun_items).astype(np.float32)
        cond_compat += w3[:, r:r + 1] * G_hh[jun_items, cand_idx] * not_self
    cond_compat_q = query_norm(cond_compat)

    bge_q = query_norm(np.take_along_axis(bge_max, cand_idx, axis=1))
    char_q = query_norm(np.take_along_axis(char_max, cand_idx, axis=1))
    pop_q = query_norm(pop[cand_idx])

    feats = [
        base_q, rank_feat, gap_top5, gap_top6, m_std,
        ease_q, dae_q, disc_q, dae_vs_disc,
        vote5 / M, cond_compat_q, bge_q, char_q, pop_q
    ] + [m_cands_q[m] for m in range(M)]
    X = np.stack(feats, axis=-1).astype(np.float32)
    del feats, m_cands_q
    return cand_idx, base_q, X


oof_rank_cand = np.zeros((len(train_df), K_CAND), dtype=np.float32)
test_rank_cand = np.zeros((len(test_df), K_CAND), dtype=np.float32)
tr_cand_idx_all = np.zeros((len(train_df), K_CAND), dtype=np.int64)
tr_base_q_all = np.zeros((len(train_df), K_CAND), dtype=np.float32)

te_part = np.argpartition(-test_stage1, K_CAND, axis=1)[:, :K_CAND]
te_ord = np.argsort(-np.take_along_axis(test_stage1, te_part, axis=1), axis=1)
te_cand_idx_fixed = np.take_along_axis(te_part, te_ord, axis=1)
te_base_q_fixed = query_norm(np.take_along_axis(test_stage1, te_cand_idx_fixed, axis=1))

for fold, (tr_idx, val_idx) in enumerate(folds):
    f_t = time.time()
    Y_tr_f = Y_train[tr_idx]
    C = Y_tr_f.T @ Y_tr_f
    np.fill_diagonal(C, 0.0)
    deg_c = np.sqrt(C.sum(axis=1, keepdims=True) + 1e-8)
    G_hh = (0.5 * (C / (deg_c * deg_c.T)) + 0.5 * (C / (Y_tr_f.sum(axis=0, keepdims=True).T + 20.0))).astype(np.float32)
    pop = np.log1p(Y_tr_f.sum(axis=0)).astype(np.float32)

    c_tr, _, X_tr_3d = extract_query_aligned_features(
        train_df.iloc[tr_idx].reset_index(drop=True), oof_stage1[tr_idx], oof_p[:, tr_idx, :],
        tr_bge_max[tr_idx], tr_char_max[tr_idx], G_hh, pop
    )
    c_val, b_val, X_val_3d = extract_query_aligned_features(
        train_df.iloc[val_idx].reset_index(drop=True), oof_stage1[val_idx], oof_p[:, val_idx, :],
        tr_bge_max[val_idx], tr_char_max[val_idx], G_hh, pop
    )
    _, _, X_te_3d = extract_query_aligned_features(
        test_df, test_stage1, test_p, te_bge_max, te_char_max, G_hh, pop
    )

    tr_cand_idx_all[val_idx] = c_val
    tr_base_q_all[val_idx] = b_val
    y_tr_flat = np.take_along_axis(Y_train[tr_idx], c_tr, axis=1).reshape(-1).astype(np.int32)
    y_val_flat = np.take_along_axis(Y_train[val_idx], c_val, axis=1).reshape(-1).astype(np.int32)
    n_feat = X_tr_3d.shape[-1]

    if HAS_LGB:
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            metric="ndcg",
            ndcg_eval_at=[5],
            n_estimators=600,
            learning_rate=0.025,
            num_leaves=15,
            max_depth=4,
            min_child_samples=250,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=3.0,
            reg_lambda=8.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1
        )
        ranker.fit(
            X_tr_3d.reshape(-1, n_feat), y_tr_flat,
            group=np.full(len(tr_idx), K_CAND, dtype=np.int32),
            eval_set=[(X_val_3d.reshape(-1, n_feat), y_val_flat)],
            eval_group=[np.full(len(val_idx), K_CAND, dtype=np.int32)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        val_pred = ranker.predict(X_val_3d.reshape(-1, n_feat)).reshape(len(val_idx), K_CAND)
        te_pred = ranker.predict(X_te_3d.reshape(-1, n_feat)).reshape(len(test_df), K_CAND)
    else:
        clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.03, max_leaf_nodes=15,
                                             min_samples_leaf=250, l2_regularization=8.0, random_state=42 + fold)
        clf.fit(X_tr_3d.reshape(-1, n_feat), y_tr_flat)
        val_pred = clf.predict_proba(X_val_3d.reshape(-1, n_feat))[:, 1].reshape(len(val_idx), K_CAND)
        te_pred = clf.predict_proba(X_te_3d.reshape(-1, n_feat))[:, 1].reshape(len(test_df), K_CAND)

    oof_rank_cand[val_idx] = query_norm(val_pred)
    test_rank_cand += query_norm(te_pred) / 5.0
    print(f"Fold {fold+1}/5 重排完成 ({time.time()-f_t:.1f}s)", flush=True)
    del X_tr_3d, X_val_3d, X_te_3d, G_hh, pop

# ======================== 4. 严格嵌套 5 折评估 LambdaRank 融合 ========================
row_ar_tr = np.arange(len(train_df))[:, None]
alphas = [0.00, 0.04, 0.08, 0.12, 0.16, 0.20]
nested_pred_cand = np.zeros_like(tr_base_q_all)
chosen_alphas = []

for tr_idx, val_idx in folds:
    best_a, best_sc = 0.0, -1.0
    r_sub = np.arange(len(tr_idx))[:, None]
    for a in alphas:
        cand_sc = (1.0 - a) * tr_base_q_all[tr_idx] + a * oof_rank_cand[tr_idx]
        full_sc = np.full((len(tr_idx), num_items), -100.0, dtype=np.float32)
        full_sc[r_sub, tr_cand_idx_all[tr_idx]] = cand_sc
        sc = calc_f1_at_k_fast(Y_train[tr_idx], full_sc)
        if sc > best_sc:
            best_sc, best_a = sc, a
    chosen_alphas.append(best_a)
    nested_pred_cand[val_idx] = (1.0 - best_a) * tr_base_q_all[val_idx] + best_a * oof_rank_cand[val_idx]

full_nested_sc = np.full_like(Y_train, -100.0)
full_nested_sc[row_ar_tr, tr_cand_idx_all] = nested_pred_cand
final_nested_f1 = calc_f1_at_k_fast(Y_train, full_nested_sc)
avg_alpha = float(np.mean(chosen_alphas))
print(f">>> V21 严格嵌套 5-Fold OOF F1@5: {final_nested_f1:.5f} (各折 alpha: {chosen_alphas} "
      f"| 原最佳: 0.24218) | 总耗时: {time.time()-t0:.1f}s", flush=True)

final_te_cand = (1.0 - avg_alpha) * te_base_q_fixed + avg_alpha * test_rank_cand
top5_in_cand = np.argsort(-final_te_cand, axis=1)[:, :5]
final_top5_items = np.take_along_axis(te_cand_idx_fixed, top5_in_cand, axis=1)

sub_df = pd.DataFrame({
    "user_id": test_df["user_id"],
    "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in final_top5_items]
})
out_path = os.path.join(RESULT_DIR, "submission_v21.csv")
sub_df.to_csv(out_path, index=False)
print("已保存至:", out_path, flush=True)
