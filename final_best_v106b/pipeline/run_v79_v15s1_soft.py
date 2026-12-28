#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V79 — V55 底座 + v15-S1 温和去重插值（0.80 * orig + 0.20 * v49_dedup）+ V55 同款 3 种子 LGBMRanker

动机：
- V55 18 路底座中，除 v15-S1（权重 0.15，Fold 0 权重 0.317）外，其余所有非零权重模型均已完成去重或去重+长度升级。
- 直接 100% 替换 v15-S1 为 v49 去重版过猛（−0.00058），而 20% 温和插值在所有与真实 LB 强相关的指标上全面转正：
  lr01 +0.00006、unsp +0.00019、te_unsp +0.00004、unsc +0.00085、mid +0.00009、long +0.00049，
  同时 Top-10 保持在 59.64%（紧贴 V55 的 59.61% 黄金区间），测试改动仅 138/6753（2.04%）。
"""
import os
import ast
import time
import warnings
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
import lightgbm as lgb

warnings.filterwarnings("ignore")
t0 = time.time()

BASE_DIR = os.environ.get("HERB_BASE", "/home/lmy/projects/Herb_Recommendation_2026")
WIN_DIR = "/mnt/d/Jupyter/Herb_Recommendation_2026"
DATA_DIR = os.path.join(BASE_DIR, "data")
FEAT_DIR = os.path.join(BASE_DIR, "features")
RESULT_DIR = os.path.join(BASE_DIR, "result")

print(f"启动 V79 (V55 + v15-S1 20% dedup 温和插值) | BASE_DIR={BASE_DIR}", flush=True)


def parse_list(val):
    if isinstance(val, list): return val
    val = str(val).strip()
    return ast.literal_eval(val) if val.startswith("[") else [int(x) for x in val.split(",") if x.strip()]


def query_norm(mat_2d):
    return (mat_2d - mat_2d.mean(axis=1, keepdims=True)) / (mat_2d.std(axis=1, keepdims=True) + 1e-6)


def power_inplace(src, p):
    buf = np.empty((src.shape[1], src.shape[2]), dtype=np.float32)
    for m in range(src.shape[0]):
        d = src[m]
        np.sign(d, out=buf)
        np.abs(d, out=d)
        np.power(d, p, out=d)
        d *= buf
    return src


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


user_feat = pd.read_csv(os.path.join(DATA_DIR, "user_features.csv"))
items_df = pd.read_csv(os.path.join(DATA_DIR, "items.csv"))
symptoms_df = pd.read_csv(os.path.join(DATA_DIR, "symptoms.csv"))
train_inter = pd.read_csv(os.path.join(DATA_DIR, "train_interactions.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

sym_ids = sorted(symptoms_df["symptom_id"].unique())
sym2idx = {sid: idx + 1 for idx, sid in enumerate(sym_ids)}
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

shared_char_vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=2)
shared_char_vec.fit(ordered_sym_names + ordered_herb_names)
raw_sym_char = shared_char_vec.transform(ordered_sym_names).toarray().astype(np.float32)
raw_sym_char /= (np.linalg.norm(raw_sym_char, axis=1, keepdims=True) + 1e-8)
sym_char = np.vstack([np.zeros((1, raw_sym_char.shape[1]), dtype=np.float32), raw_sym_char])
herb_char = shared_char_vec.transform(ordered_herb_names).toarray().astype(np.float32)
herb_char /= (np.linalg.norm(herb_char, axis=1, keepdims=True) + 1e-8)

user_herbs = train_inter.groupby("user_id")["item_id"].apply(list).to_dict()
train_df = user_feat[user_feat["user_id"].isin(user_herbs.keys())].copy().reset_index(drop=True)
train_df["symptom_list"] = train_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
train_df["herb_list"] = train_df["user_id"].apply(lambda u: [item2idx[i] for i in user_herbs[u] if i in item2idx])
test_df["symptom_list"] = test_df["symptom_ids"].apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])

Y_train = np.zeros((len(train_df), num_items), dtype=np.float32)
for i, herbs in enumerate(train_df["herb_list"]):
    Y_train[i, herbs] = 1.0

# 加载 18 路底座（与 V55 仅差 v15-S1 做 20% dedup 温和插值）
oof_ease = np.load(os.path.join(RESULT_DIR, "oof_ease.npy"))
test_ease = np.load(os.path.join(RESULT_DIR, "test_ease.npy"))
V46_DIR = os.path.join(RESULT_DIR, "v46")
V50_DIR = os.path.join(RESULT_DIR, "v50")
V49_DIR = os.path.join(RESULT_DIR, "v49")
oof_v26 = np.load(os.path.join(V46_DIR, "oof_v26_dedup.npy"))[1:3]
test_v26 = np.load(os.path.join(V46_DIR, "test_v26_dedup.npy"))[1:3]

oof_list, test_list = [oof_ease], [test_ease]
for tag in ["v12b", "v13"]:
    o = np.load(os.path.join(V46_DIR, f"oof_{tag}_dedup.npy"))
    t = np.load(os.path.join(V46_DIR, f"test_{tag}_dedup.npy"))
    o50 = np.load(os.path.join(V50_DIR, f"oof_{tag}_dedup_len.npy"))
    t50 = np.load(os.path.join(V50_DIR, f"test_{tag}_dedup_len.npy"))
    o[3:5] = o50[3:5]
    t[3:5] = t50[3:5]
    del o50, t50
    oof_list.append(o)
    test_list.append(t)

o15 = np.load(os.path.join(RESULT_DIR, "oof_v15.npy"))
t15 = np.load(os.path.join(RESULT_DIR, "test_v15.npy"))
o15d = np.load(os.path.join(V49_DIR, "oof_v15_dedup.npy"))
t15d = np.load(os.path.join(V49_DIR, "test_v15_dedup.npy"))
# V79 核心改动：v15-S1 做 20% 温和去重插值；S2/S3 沿用 V52/V55 去重版
BETA_S1 = 0.20
o15[0] = (1.0 - BETA_S1) * o15[0] + BETA_S1 * o15d[0]
t15[0] = (1.0 - BETA_S1) * t15[0] + BETA_S1 * t15d[0]
o15[1:3] = o15d[1:3]
t15[1:3] = t15d[1:3]
del o15d, t15d
oof_list.append(o15)
test_list.append(t15)
oof_list.append(oof_v26)
test_list.append(test_v26)

oof_all = np.concatenate(oof_list, axis=0)
test_all = np.concatenate(test_list, axis=0)
del oof_list, test_list, oof_ease, test_ease, oof_v26, test_v26
M = oof_all.shape[0]
POWER = 1.05
oof_p = power_inplace(oof_all, POWER)
test_p = power_inplace(test_all, POWER)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
folds = list(kf.split(train_df))
p28 = np.load(os.path.join(RESULT_DIR, "v42", "v28_scores.npz"))
v28_fold_ws = p28["fold_ws"].astype(np.float32)
v28_avg_w = p28["avg_w"].astype(np.float32)

oof_stage1 = np.zeros_like(Y_train)
for fi, (_, val_idx) in enumerate(folds):
    oof_stage1[val_idx] = np.tensordot(v28_fold_ws[fi], oof_p[:, val_idx, :], axes=(0, 0))
test_stage1 = np.tensordot(v28_avg_w, test_p, axes=(0, 0))
print(f"V79 Stage1 OOF F1@5: {calc_f1_at_k_fast(Y_train, oof_stage1):.5f} ({time.time()-t0:.1f}s)", flush=True)

# 13 维特征 + V55 同款 3 种子 LGBMRanker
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


def extract_compact_features(stage1_scores, models_p, bge_max, char_max, G_hh, pop):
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


oof_rank_cand = np.zeros((len(train_df), K_CAND), dtype=np.float32)
test_rank_cand = np.zeros((len(test_df), K_CAND), dtype=np.float32)
tr_cand_idx_all = np.zeros((len(train_df), K_CAND), dtype=np.int64)
tr_base_q_all = np.zeros((len(train_df), K_CAND), dtype=np.float32)

te_part = np.argpartition(-test_stage1, K_CAND, axis=1)[:, :K_CAND]
te_ord = np.argsort(-np.take_along_axis(test_stage1, te_part, axis=1), axis=1)
te_cand_idx_fixed = np.take_along_axis(te_part, te_ord, axis=1)
te_base_q_fixed = query_norm(np.take_along_axis(test_stage1, te_cand_idx_fixed, axis=1))

for fold, (tr_idx, val_idx) in enumerate(folds):
    Y_tr_f = Y_train[tr_idx]
    C = Y_tr_f.T @ Y_tr_f
    np.fill_diagonal(C, 0.0)
    deg_c = np.sqrt(C.sum(axis=1, keepdims=True) + 1e-8)
    G_hh = (0.5 * (C / (deg_c * deg_c.T)) + 0.5 * (C / (Y_tr_f.sum(axis=0, keepdims=True).T + 20.0))).astype(np.float32)
    pop = np.log1p(Y_tr_f.sum(axis=0)).astype(np.float32)

    c_tr, _, X_tr_3d = extract_compact_features(oof_stage1[tr_idx], oof_p[:, tr_idx, :], tr_bge_max[tr_idx], tr_char_max[tr_idx], G_hh, pop)
    c_val, b_val, X_val_3d = extract_compact_features(oof_stage1[val_idx], oof_p[:, val_idx, :], tr_bge_max[val_idx], tr_char_max[val_idx], G_hh, pop)
    _, _, X_te_3d = extract_compact_features(test_stage1, test_p, te_bge_max, te_char_max, G_hh, pop)

    tr_cand_idx_all[val_idx] = c_val
    tr_base_q_all[val_idx] = b_val
    y_tr_flat = np.take_along_axis(Y_train[tr_idx], c_tr, axis=1).reshape(-1).astype(np.int32)
    y_val_flat = np.take_along_axis(Y_train[val_idx], c_val, axis=1).reshape(-1).astype(np.int32)
    n_feat = X_tr_3d.shape[-1]

    v_rk = np.zeros((len(val_idx), K_CAND), dtype=np.float32)
    t_rk = np.zeros((len(test_df), K_CAND), dtype=np.float32)
    for sd in [42, 2026, 777]:
        ranker = lgb.LGBMRanker(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[5],
            n_estimators=500, learning_rate=0.025, num_leaves=11, max_depth=4,
            min_child_samples=300, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_alpha=3.0, reg_lambda=8.0,
            random_state=sd + fold, n_jobs=-1, verbose=-1
        )
        ranker.fit(
            X_tr_3d.reshape(-1, n_feat), y_tr_flat,
            group=np.full(len(tr_idx), K_CAND, dtype=np.int32),
            eval_set=[(X_val_3d.reshape(-1, n_feat), y_val_flat)],
            eval_group=[np.full(len(val_idx), K_CAND, dtype=np.int32)],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        v_rk += query_norm(ranker.predict(X_val_3d.reshape(-1, n_feat)).reshape(len(val_idx), K_CAND)) / 3.0
        t_rk += query_norm(ranker.predict(X_te_3d.reshape(-1, n_feat)).reshape(len(test_df), K_CAND)) / 3.0
    oof_rank_cand[val_idx] = v_rk
    test_rank_cand += t_rk / 5.0
    print(f"Fold {fold+1}/5 完成 ({time.time()-t0:.1f}s)", flush=True)

alphas = [0.00, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]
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

avg_alpha = float(np.mean(chosen_alphas))
final_te_cand = (1.0 - avg_alpha) * te_base_q_fixed + avg_alpha * test_rank_cand

# 保存到 WSL 与 Windows 工作区
for root in [BASE_DIR, WIN_DIR]:
    out_dir = os.path.join(root, "result", "v79")
    os.makedirs(out_dir, exist_ok=True)
    np.savez(
        os.path.join(out_dir, "v79_scores.npz"),
        test_stage1=test_stage1.astype(np.float32),
        test_cand_idx=te_cand_idx_fixed.astype(np.int32),
        test_base_q=te_base_q_fixed.astype(np.float32),
        test_rank_cand=test_rank_cand.astype(np.float32),
        test_final_cand=final_te_cand.astype(np.float32),
        oof_stage1=oof_stage1.astype(np.float32),
        oof_cand_idx=tr_cand_idx_all.astype(np.int32),
        oof_base_q=tr_base_q_all.astype(np.float32),
        oof_rank_cand=oof_rank_cand.astype(np.float32),
        nested_cand=nested_pred_cand.astype(np.float32),
        chosen_alphas=np.asarray(chosen_alphas, dtype=np.float32),
        avg_alpha=np.float32(avg_alpha),
    )

top5_in_cand = np.argsort(-final_te_cand, axis=1)[:, :5]
final_top5_items = np.take_along_axis(te_cand_idx_fixed, top5_in_cand, axis=1)
sub_rk = pd.DataFrame({
    "user_id": test_df["user_id"],
    "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in final_top5_items]
})

for path in [
    os.path.join(BASE_DIR, "result", "v79", "submission_v79_v15s1_soft20.csv"),
    os.path.join(WIN_DIR, "result", "v79", "submission_v79_v15s1_soft20.csv"),
    os.path.join(WIN_DIR, "submission_v79_v15s1_soft20.csv"),
]:
    sub_rk.to_csv(path, index=False)

# 6 项强制校验
assert len(sub_rk) == 6753
assert (sub_rk["user_id"].values == test_df["user_id"].values).all()
assert not sub_rk.isna().any().any()
parsed = [ast.literal_eval(s) for s in sub_rk["item_ids"]]
assert all(len(x) == 5 and len(set(x)) == 5 and all(i in valid_item_set for i in x) for x in parsed)

p55_path = os.path.join(RESULT_DIR, "v55", "v55_scores.npz")
if os.path.exists(p55_path):
    p55 = np.load(p55_path)
    v55_t5 = np.take_along_axis(p55["test_cand_idx"], np.argsort(-p55["test_final_cand"], axis=1)[:, :5], axis=1)
    chg = int(sum(set(a) != set(b) for a, b in zip(final_top5_items, v55_t5)))
else:
    chg = -1
flat = [i for row in parsed for i in row]
cnt = Counter(flat)
t10 = sum(v for _, v in cnt.most_common(10)) / len(flat)
print(f">>> V79 完成 | chosen_alphas={chosen_alphas} (avg={avg_alpha:.3f}) | chg={chg}/6753 ({chg/6753:.2%}) | Top-10={t10:.2%} | cov={len(cnt)} | 耗时 {time.time()-t0:.1f}s", flush=True)
