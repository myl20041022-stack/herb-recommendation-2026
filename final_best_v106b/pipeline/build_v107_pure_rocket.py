#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V107 Pure Rocket Sweep (Benchmark: V106b = 0.1942740, ZERO TCMprin!):
Drops TCMprin/V98c completely after V106c online score (0.1941441, -0.000130 vs V106b).
Sweeps PURE (1 - w102) * V79 + w102 * V102a across:
  w102 in [0.15, 0.18, 0.20, 0.22, 0.25]
  (top_m, al, g) in [(250, 0.35, 0.060), (250, 0.45, 0.065), (400, 0.35, 0.060), (400, 0.45, 0.065)]
Reproduces V106b identically (d106b=0), selects & 6/6-verifies:
  - submission_v107a_w15_loc_opt.csv
  - submission_v107b_w_high_loc_opt.csv
"""
import os
import ast
import time
import warnings
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.feature_extraction.text import TfidfTransformer
import torch

warnings.filterwarnings("ignore")
t0 = time.time()

BASE_DIR = "/home/lmy/projects/Herb_Recommendation_2026"
WIN_DIR = "/mnt/d/Jupyter/Herb_Recommendation_2026"
DATA_DIR = os.path.join(BASE_DIR, "data")
FEAT_DIR = os.path.join(BASE_DIR, "features")
RESULT_DIR = os.path.join(BASE_DIR, "result")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_list(val):
    if isinstance(val, list): return val
    val = str(val).strip()
    return ast.literal_eval(val) if val.startswith("[") else [int(x) for x in val.split(",") if x.strip()]


def load_bge_exact(npz_path, vec_key, id_key, target_ids, pad_zero=False):
    data = np.load(npz_path, allow_pickle=True)
    emb = data[vec_key].astype(np.float32); raw_ids = data[id_key]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
    offset = 1 if pad_zero else 0
    out = np.zeros((len(target_ids) + offset, emb.shape[1]), dtype=np.float32)
    id2row = {int(rid): i for i, rid in enumerate(raw_ids)}
    for idx, tid in enumerate(target_ids):
        if tid in id2row: out[idx + offset] = emb[id2row[tid]]
    return out


# 1. Data & symptom similarity vectors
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
        for s in set(syms): rows.append(r); cols.append(s)
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(df), num_cols))


tfidf = TfidfTransformer(sublinear_tf=True)
X_tr_tfidf = tfidf.fit_transform(build_sparse_symptom_matrix(train_df, num_symptoms)).toarray().astype(np.float32)
X_te_tfidf = tfidf.transform(build_sparse_symptom_matrix(test_df, num_symptoms)).toarray().astype(np.float32)

w_tr = X_tr_tfidf / (X_tr_tfidf.sum(axis=1, keepdims=True) + 1e-8)
w_te = X_te_tfidf / (X_te_tfidf.sum(axis=1, keepdims=True) + 1e-8)
S_tr = np.hstack([X_tr_tfidf / (np.linalg.norm(X_tr_tfidf, axis=1, keepdims=True) + 1e-8),
                  0.6 * (w_tr @ sym_bge) / (np.linalg.norm(w_tr @ sym_bge, axis=1, keepdims=True) + 1e-8)]).astype(np.float32)
S_tr /= (np.linalg.norm(S_tr, axis=1, keepdims=True) + 1e-8)
S_te = np.hstack([X_te_tfidf / (np.linalg.norm(X_te_tfidf, axis=1, keepdims=True) + 1e-8),
                  0.6 * (w_te @ sym_bge) / (np.linalg.norm(w_te @ sym_bge, axis=1, keepdims=True) + 1e-8)]).astype(np.float32)
S_te /= (np.linalg.norm(S_te, axis=1, keepdims=True) + 1e-8)

folds = list(KFold(n_splits=5, shuffle=True, random_state=42).split(train_df))

# Diagnostic masks & fold global PMI
mlb = MultiLabelBinarizer(classes=list(range(1, len(sym_ids) + 1)))
X_tr_bin = mlb.fit_transform(train_df["symptom_list"])
X_te_bin = mlb.transform(test_df["symptom_list"])
lr = LogisticRegression(C=0.1, max_iter=500, random_state=42)
lr.fit(np.vstack([X_tr_bin, X_te_bin]), np.concatenate([np.zeros(N_tr), np.ones(N_te)]))
p_te = np.clip(lr.predict_proba(X_tr_bin)[:, 1], 1e-4, 1 - 1e-4)
w_lr01 = (p_te / (1.0 - p_te)) * (N_tr / N_te); w_lr01 /= w_lr01.mean()

presc_keys = [tuple(sorted(h)) for h in train_df["herb_list"]]
combo_tr = [tuple(sorted(s)) for s in train_df["symptom_list"]]
combo_te_set = set(tuple(sorted(s)) for s in test_df["symptom_list"])
unsp_mask, unsc_mask = np.zeros(N_tr, dtype=bool), np.zeros(N_tr, dtype=bool)
fold_pmi5, fold_dw = [], []
for tr_idx, val_idx in folds:
    tr_p, tr_c = set(presc_keys[i] for i in tr_idx), set(combo_tr[i] for i in tr_idx)
    for i in val_idx:
        if presc_keys[i] not in tr_p: unsp_mask[i] = True
        if combo_tr[i] not in tr_c: unsc_mask[i] = True
    cnt_p = Counter(presc_keys[i] for i in tr_idx)
    dw = np.array([1.0 / cnt_p[presc_keys[i]] for i in tr_idx], dtype=np.float32)
    fold_dw.append(dw)
    Yw = Y_train[tr_idx] * dw[:, None]
    C = (Yw.T @ Y_train[tr_idx]).astype(np.float64)
    c = Yw.sum(axis=0).astype(np.float64)
    W = float(dw.sum())
    pmi = np.log(((C + 5.0) * (W + 5.0)) / np.maximum(np.outer(c + 5.0, c + 5.0), 1e-12))
    np.fill_diagonal(pmi, 0.0)
    fold_pmi5.append((pmi / (np.std(pmi) + 1e-8)).astype(np.float32))
avg_pmi5 = np.mean(fold_pmi5, axis=0).astype(np.float32)

cnt_all = Counter(presc_keys)
dw_all = np.array([1.0 / cnt_all[k] for k in presc_keys], dtype=np.float32)

te_u_mask = np.array([c in combo_te_set for c in combo_tr], dtype=bool) & unsp_mask
long_mask = true_counts >= 9
Y_tail = Y_train.copy()
for idx in np.argsort(-Y_train.sum(axis=0))[:30]: Y_tail[:, idx] = 0.0
tail_counts = Y_tail.sum(axis=1)

# 2. Load cached V79 & V102a ONLY (zero TCMprin!)
v79 = np.load(os.path.join(RESULT_DIR, "v79", "v79_scores.npz"))
v102 = np.load(os.path.join(RESULT_DIR, "v102", "v102_scores.npz"))

def scatter_full(ci, cs):
    full = np.full((len(ci), num_items), -50.0, dtype=np.float32)
    full[np.arange(len(ci))[:, None], ci] = cs
    return full

f79_tr = scatter_full(v79["oof_cand_idx"], v79["nested_cand"])
f79_te = scatter_full(v79["test_cand_idx"], v79["test_final_cand"])
f102_tr = scatter_full(v102["oof_cand_idx"], v102["nested_cand"])
f102_te = scatter_full(v102["test_cand_idx"], v102["test_final_cand"])


def top15_from_full(bt):
    p = np.argpartition(-bt, 15, axis=1)[:, :15]
    o = np.argsort(-np.take_along_axis(bt, p, axis=1), axis=1)
    c15 = np.take_along_axis(p, o, axis=1)
    return c15, np.take_along_axis(bt, c15, axis=1)


@torch.no_grad()
def extract_local_pmi_15x15(S_q, c15, S_tr_f, Y_tr_f, dw_f, top_m=400, power_sim=2.0, bs_sz=128):
    N = len(S_q)
    S_q_t = torch.tensor(S_q, device=DEVICE)
    S_f_t = torch.tensor(S_tr_f, device=DEVICE)
    Y_f_t = torch.tensor(Y_tr_f, device=DEVICE)
    dw_t = torch.tensor(dw_f, device=DEVICE)
    out = np.empty((N, 15, 15), dtype=np.float32)
    eye = torch.eye(15, device=DEVICE).bool().unsqueeze(0)
    for bs in range(0, N, bs_sz):
        sim = S_q_t[bs:bs + bs_sz] @ S_f_t.T
        vals, idx = torch.topk(sim, k=top_m, dim=1)
        w = (torch.clamp(vals, min=0.0) ** power_sim) * dw_t[idx]
        w_sum = w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        Y_nb = Y_f_t[idx]
        c_loc = (Y_nb * w.unsqueeze(-1)).sum(dim=1)
        c15_b = torch.tensor(c15[bs:bs + bs_sz], dtype=torch.long, device=DEVICE)
        Y_c = torch.gather(Y_nb, 2, c15_b.unsqueeze(1).expand(-1, top_m, -1))
        Yw_c = Y_c * w.unsqueeze(-1)
        C_sub = torch.bmm(Yw_c.transpose(1, 2), Y_c)
        c_sub = torch.gather(c_loc, 1, c15_b)
        p_ij = (C_sub + 2.0) / (w_sum.unsqueeze(-1) + 2.0)
        p_i = (c_sub + 2.0) / (w_sum + 2.0)
        pmi_loc = torch.log(p_ij / (p_i.unsqueeze(2) * p_i.unsqueeze(1)).clamp(min=1e-12)).masked_fill(eye, 0.0)
        out[bs:bs + bs_sz] = pmi_loc.cpu().numpy()
    del S_q_t, S_f_t, Y_f_t, dw_t
    torch.cuda.empty_cache()
    return out


def run_greedy(c15, s15, M_glob, loc_15, al=0.35, gamma=0.060):
    N = len(c15)
    out = np.empty((N, 5), dtype=np.int32)
    for r in range(N):
        idxs, scs = c15[r], s15[r]
        subG = M_glob[np.ix_(idxs, idxs)]
        subL = loc_15[r]
        subL = subL / (np.std(subL) + 1e-6) * (np.std(subG) + 1e-6)
        subM = (1.0 - al) * subG + al * subL
        ch = [0]; used = np.zeros(15, dtype=bool); used[0] = True; csum = subM[0].copy()
        for step in range(1, 5):
            adj = scs + gamma * (csum / step); adj[used] = -1e9
            b = int(np.argmax(adj)); ch.append(b); used[b] = True; csum += subM[b]
        out[r] = idxs[ch]
    return out


def get_loc_mats(c15_tr, c15_te, top_m=400, power_sim=2.0):
    oof_l = np.empty((N_tr, 15, 15), dtype=np.float32)
    for f, (tr_idx, val_idx) in enumerate(folds):
        oof_l[val_idx] = extract_local_pmi_15x15(S_tr[val_idx], c15_tr[val_idx], S_tr[tr_idx], Y_train[tr_idx], fold_dw[f], top_m, power_sim)
    te_l = extract_local_pmi_15x15(S_te, c15_te, S_tr, Y_train, dw_all, top_m, power_sim)
    return oof_l, te_l


# 3. Reproduce V106b exactly
v106b_csv = pd.read_csv(os.path.join(WIN_DIR, "submission_v106b_w15_loc35.csv"))
v106b_sets = [set(ast.literal_eval(s)) for s in v106b_csv["item_ids"]]

c_tr15, s_tr15 = top15_from_full(0.85 * f79_tr + 0.15 * f102_tr)
c_te15, s_te15 = top15_from_full(0.85 * f79_te + 0.15 * f102_te)
ol15_400, tl15_400 = get_loc_mats(c_tr15, c_te15, top_m=400, power_sim=2.0)

v106b_oof = np.empty((N_tr, 5), dtype=np.int32)
for f, (_, val_idx) in enumerate(folds):
    v106b_oof[val_idx] = run_greedy(c_tr15[val_idx], s_tr15[val_idx], fold_pmi5[f], ol15_400[val_idx], al=0.35, gamma=0.060)
v106b_te = run_greedy(c_te15, s_te15, avg_pmi5, tl15_400, al=0.35, gamma=0.060)
assert [set(int(idx2item[i]) for i in row) for row in v106b_te] == v106b_sets, "V106b exact reproduction failed!"


def eval_print(oof_t5, te_t5, label, w102):
    ri = np.arange(N_tr)[:, None]
    hits = (Y_train[ri, oof_t5] > 0).sum(axis=1).astype(np.float32)
    f1 = 2.0 * hits / (5.0 + np.maximum(true_counts, 1.0))
    thits = (Y_tail[ri, oof_t5] > 0).sum(axis=1).astype(np.float32)
    tf1 = np.where(tail_counts > 0, 2.0 * thits / (5.0 + np.maximum(tail_counts, 1.0)), 0.0)
    cnt = Counter(te_t5.ravel())
    t10 = sum(v for _, v in cnt.most_common(10)) / (N_te * 5)
    d106b = int(sum(set(a) != set(b) for a, b in zip(te_t5, v106b_te)))
    res = {
        "label": label, "w102": w102,
        "all": float(f1.mean()), "lr01": float(np.average(f1, weights=w_lr01)),
        "unsp": float(f1[unsp_mask].mean()), "te_u": float(f1[te_u_mask].mean()),
        "unsc": float(f1[unsc_mask].mean()), "long": float(f1[long_mask].mean()),
        "tl": float(tf1.mean()), "t10": t10, "cov": len(cnt), "d106b": d106b, "te_t5": te_t5,
    }
    print(
        f"{label:28s} | all={res['all']:.5f} lr01={res['lr01']:.5f} "
        f"unsp={res['unsp']:.5f} te_u={res['te_u']:.5f} unsc={res['unsc']:.5f} "
        f"long={res['long']:.5f} tl={res['tl']:.5f} | T10={res['t10']:.2%} cov={res['cov']:3d} d106b={d106b:3d}",
        flush=True,
    )
    return res


print("=== V106b Benchmark (LB=0.1942740) ===", flush=True)
base = eval_print(v106b_oof, v106b_te, "V106b_ref (LB=0.1942740)", 0.15)

print("\n=== V107 Pure Sweep (ZERO TCMprin) ===", flush=True)
all_res = []
for w102 in [0.15, 0.18, 0.20, 0.22, 0.25]:
    if abs(w102 - 0.15) < 1e-6:
        c_tr, s_tr, c_te, s_te = c_tr15, s_tr15, c_te15, s_te15
        ol_400, tl_400 = ol15_400, tl15_400
    else:
        c_tr, s_tr = top15_from_full((1.0 - w102) * f79_tr + w102 * f102_tr)
        c_te, s_te = top15_from_full((1.0 - w102) * f79_te + w102 * f102_te)
        ol_400, tl_400 = get_loc_mats(c_tr, c_te, top_m=400, power_sim=2.0)
    ol_250, tl_250 = get_loc_mats(c_tr, c_te, top_m=250, power_sim=2.0)

    for top_m, al, g in [(250, 0.35, 0.060), (250, 0.45, 0.065), (400, 0.35, 0.060), (400, 0.45, 0.065)]:
        if abs(w102 - 0.15) < 1e-6 and top_m == 400 and abs(al - 0.35) < 1e-6 and abs(g - 0.060) < 1e-6:
            continue
        ol, tl_m = (ol_250, tl_250) if top_m == 250 else (ol_400, tl_400)
        oof_t5 = np.empty((N_tr, 5), dtype=np.int32)
        for f, (_, val_idx) in enumerate(folds):
            oof_t5[val_idx] = run_greedy(c_tr[val_idx], s_tr[val_idx], fold_pmi5[f], ol[val_idx], al=al, gamma=g)
        te_t5 = run_greedy(c_te, s_te, avg_pmi5, tl_m, al=al, gamma=g)
        lbl = f"w{int(w102*100)}_m{top_m}_al{int(al*100)}_g{int(g*1000)}"
        all_res.append(eval_print(oof_t5, te_t5, lbl, w102))


def comp_score(r):
    return (
        2.0 * (r["all"] - base["all"])
        + 2.0 * (r["lr01"] - base["lr01"])
        + 2.0 * (r["unsp"] - base["unsp"])
        + 2.0 * (r["te_u"] - base["te_u"])
        + 1.5 * (r["unsc"] - base["unsc"])
        + 1.5 * (r["long"] - base["long"])
        + 0.5 * (r["tl"] - base["tl"])
    )


def export_verified(r, fname):
    te_t5 = r["te_t5"]
    sub = pd.DataFrame({
        "user_id": test_df["user_id"],
        "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in te_t5]
    })
    sub.to_csv(os.path.join(WIN_DIR, fname), index=False)
    assert len(sub) == 6753 and (sub["user_id"].values == test_df["user_id"].values).all() and not sub.isna().any().any()
    parsed = [ast.literal_eval(s) for s in sub["item_ids"]]
    assert all(len(x) == 5 and len(set(x)) == 5 and all(i in valid_item_set for i in x) for x in parsed)
    flat = [i for row in parsed for i in row]
    t10 = sum(v for _, v in Counter(flat).most_common(10)) / len(flat)
    assert t10 < 0.63
    print(f"  [VERIFIED 6/6] {fname} | {r['label']} | T10={t10:.2%} | cov={len(Counter(flat))} | d106b={r['d106b']}", flush=True)


# Pick V107a (best kernel on w102=15%, Top-10 <= 59.68%) & V107b (best w102>=18%, Top-10 <= 59.72%)
cands_15 = [r for r in all_res if abs(r["w102"] - 0.15) < 1e-6 and r["t10"] <= 0.5968]
best_15 = max(cands_15, key=comp_score)

cands_hi = [r for r in all_res if r["w102"] >= 0.18 and r["t10"] <= 0.5972]
best_hi = max(cands_hi, key=comp_score)

print(f"\n>>> SELECTED V107a (w15 opt): {best_15['label']} (gain={comp_score(best_15):+.5f})", flush=True)
export_verified(best_15, "submission_v107a_w15_loc_opt.csv")

print(f">>> SELECTED V107b (w_high opt): {best_hi['label']} (gain={comp_score(best_hi):+.5f})", flush=True)
export_verified(best_hi, "submission_v107b_w_high_loc_opt.csv")

print(f"Done in {time.time() - t0:.1f}s", flush=True)
