#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V106 Follow-up Suite (Benchmark: V105 = 0.1942195, Rank #10):
1. Reproduces V105 (w102=10%, tcm=0%, loc=25%, top_m=400, power=2.0, g=0.060) identically.
2. Evaluates & exports (6/6 verified) the 4 direct follow-ups:
     - submission_v106a_w10_loc35.csv      (w102=10%, tcm=0%,  loc=35%, g=0.060)
     - submission_v106b_w15_loc35.csv      (w102=15%, tcm=0%,  loc=35%, g=0.060)
     - submission_v106c_w18_tcm20_loc35.csv(w102=18%, tcm=20%, loc=35%, g=0.060)
     - submission_v106d_w20_loc25.csv      (w102=20%, tcm=0%,  loc=25%, g=0.060)
3. Sweeps LocalPMI kernel parameters on V105's proven 0.90*V79 + 0.10*V102a base:
     (top_m, power_sim) in [(250, 2.0), (400, 2.0), (400, 3.0), (700, 2.0)]
     x al in [0.35, 0.45, 0.55] x g in [0.060, 0.065]
   If an improved Goldilocks (Top-10 in [59.55%, 59.66%], tl >= 0.04995) beats V106a on composite,
   exports & 6/6-verifies submission_v106e_w10_loc_opt.csv.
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

# 2. Load cached scores
v79 = np.load(os.path.join(RESULT_DIR, "v79", "v79_scores.npz"))
v102 = np.load(os.path.join(RESULT_DIR, "v102", "v102_scores.npz"))
v98c = np.load(os.path.join(RESULT_DIR, "v103", "v98c_scores.npz"))

def scatter_full(ci, cs):
    full = np.full((len(ci), num_items), -50.0, dtype=np.float32)
    full[np.arange(len(ci))[:, None], ci] = cs
    return full

f79_tr = scatter_full(v79["oof_cand_idx"], v79["nested_cand"])
f79_te = scatter_full(v79["test_cand_idx"], v79["test_final_cand"])
f102_tr = scatter_full(v102["oof_cand_idx"], v102["nested_cand"])
f102_te = scatter_full(v102["test_cand_idx"], v102["test_final_cand"])
f98c_tr = scatter_full(v98c["oof_cand_idx"], v98c["nested_cand"])
f98c_te = scatter_full(v98c["test_cand_idx"], v98c["test_final_cand"])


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


def run_greedy(c15, s15, M_glob, loc_15, al=0.0, gamma=0.06):
    N = len(c15)
    out = np.empty((N, 5), dtype=np.int32)
    for r in range(N):
        idxs, scs = c15[r], s15[r]
        subG = M_glob[np.ix_(idxs, idxs)]
        if al > 0:
            subL = loc_15[r]
            subL = subL / (np.std(subL) + 1e-6) * (np.std(subG) + 1e-6)
            subM = (1.0 - al) * subG + al * subL
        else:
            subM = subG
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


# 3. Reproduce V105 baseline exactly
v105_csv = pd.read_csv(os.path.join(WIN_DIR, "submission_v105_final_combo.csv"))
v105_sets = [set(ast.literal_eval(s)) for s in v105_csv["item_ids"]]

c15_w10_tr, s15_w10_tr = top15_from_full(0.90 * f79_tr + 0.10 * f102_tr)
c15_w10_te, s15_w10_te = top15_from_full(0.90 * f79_te + 0.10 * f102_te)
oof_l400_p2, te_l400_p2 = get_loc_mats(c15_w10_tr, c15_w10_te, top_m=400, power_sim=2.0)

v105_oof = np.empty((N_tr, 5), dtype=np.int32)
for f, (_, val_idx) in enumerate(folds):
    v105_oof[val_idx] = run_greedy(c15_w10_tr[val_idx], s15_w10_tr[val_idx], fold_pmi5[f], oof_l400_p2[val_idx], al=0.25, gamma=0.06)
v105_te = run_greedy(c15_w10_te, s15_w10_te, avg_pmi5, te_l400_p2, al=0.25, gamma=0.06)
v105_te_sets = [set(int(idx2item[i]) for i in row) for row in v105_te]
assert v105_te_sets == v105_sets, "V105 exact reproduction failed!"


def eval_and_print(oof_t5, te_t5, label):
    ri = np.arange(N_tr)[:, None]
    hits = (Y_train[ri, oof_t5] > 0).sum(axis=1).astype(np.float32)
    f1 = 2.0 * hits / (5.0 + np.maximum(true_counts, 1.0))
    thits = (Y_tail[ri, oof_t5] > 0).sum(axis=1).astype(np.float32)
    tf1 = np.where(tail_counts > 0, 2.0 * thits / (5.0 + np.maximum(tail_counts, 1.0)), 0.0)
    cnt = Counter(te_t5.ravel())
    t10 = sum(v for _, v in cnt.most_common(10)) / (N_te * 5)
    d105 = int(sum(set(a) != set(b) for a, b in zip(te_t5, v105_te)))
    res = {
        "label": label,
        "all": float(f1.mean()), "lr01": float(np.average(f1, weights=w_lr01)),
        "unsp": float(f1[unsp_mask].mean()), "te_u": float(f1[te_u_mask].mean()),
        "unsc": float(f1[unsc_mask].mean()), "long": float(f1[long_mask].mean()),
        "tl": float(tf1.mean()), "t10": t10, "cov": len(cnt), "d105": d105, "te_t5": te_t5,
    }
    print(
        f"{label:32s} | all={res['all']:.5f} lr01={res['lr01']:.5f} "
        f"unsp={res['unsp']:.5f} te_u={res['te_u']:.5f} unsc={res['unsc']:.5f} "
        f"long={res['long']:.5f} tl={res['tl']:.5f} | T10={res['t10']:.2%} cov={res['cov']:3d} d105={d105:3d}",
        flush=True,
    )
    return res


def export_verified(te_t5, fname):
    sub = pd.DataFrame({
        "user_id": test_df["user_id"],
        "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in te_t5]
    })
    out_p = os.path.join(WIN_DIR, fname)
    sub.to_csv(out_p, index=False)
    assert len(sub) == 6753 and (sub["user_id"].values == test_df["user_id"].values).all() and not sub.isna().any().any()
    parsed = [ast.literal_eval(s) for s in sub["item_ids"]]
    assert all(len(x) == 5 and len(set(x)) == 5 and all(i in valid_item_set for i in x) for x in parsed)
    flat = [i for row in parsed for i in row]
    t10 = sum(v for _, v in Counter(flat).most_common(10)) / len(flat)
    assert t10 < 0.63
    d105 = int(sum(set(a) != set(b) for a, b in zip(te_t5, v105_te)))
    print(f"  [VERIFIED 6/6] {fname} | T10={t10:.2%} | cov={len(Counter(flat))} | d105={d105}", flush=True)


print("=== V105 Baseline (LB=0.1942195, Rank #10) ===", flush=True)
r_v105 = eval_and_print(v105_oof, v105_te, "V105_baseline (LB=0.1942195)")

# 4. Direct Follow-ups V106a/b/c/d
print("\n=== V106 Direct Follow-ups ===", flush=True)
direct_specs = [
    (0.10, 0.00, 0.35, 0.060, "V106a_w10_loc35", "submission_v106a_w10_loc35.csv"),
    (0.15, 0.00, 0.35, 0.060, "V106b_w15_loc35", "submission_v106b_w15_loc35.csv"),
    (0.18, 0.20, 0.35, 0.060, "V106c_w18_tcm20_loc35", "submission_v106c_w18_tcm20_loc35.csv"),
    (0.20, 0.00, 0.25, 0.060, "V106d_w20_loc25", "submission_v106d_w20_loc25.csv"),
]

r_v106a = None
for w102, wtcm, al, g, lbl, fname in direct_specs:
    w79 = 1.0 - w102 - wtcm
    if abs(w102 - 0.10) < 1e-6 and abs(wtcm) < 1e-6:
        c_tr, s_tr, c_te, s_te = c15_w10_tr, s15_w10_tr, c15_w10_te, s15_w10_te
        ol, tl_mat = oof_l400_p2, te_l400_p2
    else:
        c_tr, s_tr = top15_from_full(w79 * f79_tr + w102 * f102_tr + wtcm * f98c_tr)
        c_te, s_te = top15_from_full(w79 * f79_te + w102 * f102_te + wtcm * f98c_te)
        ol, tl_mat = get_loc_mats(c_tr, c_te, top_m=400, power_sim=2.0)

    oof_t5 = np.empty((N_tr, 5), dtype=np.int32)
    for f, (_, val_idx) in enumerate(folds):
        oof_t5[val_idx] = run_greedy(c_tr[val_idx], s_tr[val_idx], fold_pmi5[f], ol[val_idx], al=al, gamma=g)
    te_t5 = run_greedy(c_te, s_te, avg_pmi5, tl_mat, al=al, gamma=g)
    res = eval_and_print(oof_t5, te_t5, lbl)
    export_verified(te_t5, fname)
    if lbl == "V106a_w10_loc35":
        r_v106a = res

# 5. Kernel Refinement Sweep on V105's 0.90*V79 + 0.10*V102a base
print("\n=== LocalPMI Kernel Sweep on 0.90*V79 + 0.10*V102a ===", flush=True)
sweep_res = []
for top_m, pwr_sim in [(250, 2.0), (400, 2.0), (400, 3.0), (700, 2.0)]:
    if top_m == 400 and abs(pwr_sim - 2.0) < 1e-6:
        ol, tl_mat = oof_l400_p2, te_l400_p2
    else:
        ol, tl_mat = get_loc_mats(c15_w10_tr, c15_w10_te, top_m=top_m, power_sim=pwr_sim)
    for al in [0.35, 0.45, 0.55]:
        for g in [0.060, 0.065]:
            if top_m == 400 and abs(pwr_sim - 2.0) < 1e-6 and abs(al - 0.35) < 1e-6 and abs(g - 0.060) < 1e-6:
                continue
            oof_t5 = np.empty((N_tr, 5), dtype=np.int32)
            for f, (_, val_idx) in enumerate(folds):
                oof_t5[val_idx] = run_greedy(c15_w10_tr[val_idx], s15_w10_tr[val_idx], fold_pmi5[f], ol[val_idx], al=al, gamma=g)
            te_t5 = run_greedy(c15_w10_te, s15_w10_te, avg_pmi5, tl_mat, al=al, gamma=g)
            lbl = f"m={top_m}_p={int(pwr_sim)}_al={int(al*100)}_g={int(g*1000):02d}"
            sweep_res.append(eval_and_print(oof_t5, te_t5, lbl))

def comp_score(r):
    return (
        2.0 * (r["all"] - r_v106a["all"])
        + 2.0 * (r["lr01"] - r_v106a["lr01"])
        + 2.0 * (r["unsp"] - r_v106a["unsp"])
        + 2.0 * (r["te_u"] - r_v106a["te_u"])
        + 1.5 * (r["unsc"] - r_v106a["unsc"])
        + 1.5 * (r["long"] - r_v106a["long"])
        + 1.0 * (r["tl"] - r_v106a["tl"])
    )

gold_sweep = [r for r in sweep_res if 0.5955 <= r["t10"] <= 0.5966 and r["tl"] >= 0.04995]
if gold_sweep:
    best_opt = max(gold_sweep, key=comp_score)
    gain_vs_106a = comp_score(best_opt)
    print(f"\nTop Kernel Sweep vs V106a: {best_opt['label']} (composite gain={gain_vs_106a:+.5f})", flush=True)
    if gain_vs_106a > 0:
        export_verified(best_opt["te_t5"], "submission_v106e_w10_loc_opt.csv")
    else:
        print("V106a remains unbeaten in Goldilocks kernel sweep.", flush=True)

print(f"\nDone in {time.time() - t0:.1f}s", flush=True)
