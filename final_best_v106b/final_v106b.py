#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
final_v106b.py  —  最好那次提交 (V106b, 线上 F1@5 = 0.19427398889596653) 的"最后一段"完整代码，可独立运行。

输入（均为前面阶段产出的缓存，见 README.md）：
  data/{items,symptoms,user_features,train_interactions,test}.csv
  features/symptom_bge.npz
  result/v79/v79_scores.npz     ← 5 折底座 + 重排器（run_v79_v15s1_soft.py 产出）
  result/v102/v102_scores.npz   ← 一致 10 折底座 + 重排器（run_v102_full_10fold.py 产出）
输出：
  submission_v106b_w15_loc35_REPRO.csv

流程：
  1) 分数混合： score = 0.85 * V79 + 0.15 * V102a          （缺失候选按 -50 填充，再取 top-15）
  2) 折内去重 PMI（eps=5）5 折矩阵取平均 → 全局药对矩阵
  3) 症状局部核 PMI：训练集内按症状余弦取 top-400 近邻，权重 sim^2 * 去重权重，
     在 15x15 候选子矩阵上算局部 PMI(eps=2)
  4) 逐位贪心（锁定第 1 名）：adj_j = score_j + 0.060 * mean_{i in chosen}[(1-0.35)*PMI_glob + 0.35*PMI_loc_scaled]
"""
import os, ast, sys, warnings
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfTransformer
import torch

warnings.filterwarnings("ignore")
ROOT = os.environ.get("HERB_ROOT", os.path.dirname(os.path.abspath(__file__)))
DATA, FEAT, RES = (os.path.join(ROOT, p) for p in ("data", "features", "result"))
OUT = os.path.join(ROOT, "submission_v106b_w15_loc35_REPRO.csv")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- 超参（即最终冠军配置） ----
W102, EPS_G, GAMMA, AL, TOP_M, POW, K = 0.15, 5.0, 0.060, 0.35, 400, 2.0, 15


def parse_list(v):
    v = str(v).strip()
    return ast.literal_eval(v) if v.startswith("[") else [int(x) for x in v.split(",") if x.strip()]


# ---------------- 数据 ----------------
items = pd.read_csv(f"{DATA}/items.csv"); syms = pd.read_csv(f"{DATA}/symptoms.csv")
uf = pd.read_csv(f"{DATA}/user_features.csv"); inter = pd.read_csv(f"{DATA}/train_interactions.csv")
test = pd.read_csv(f"{DATA}/test.csv")
sym_ids = sorted(syms.symptom_id.unique()); sym2idx = {s: i + 1 for i, s in enumerate(sym_ids)}
item_ids = sorted(items.item_id.unique()); item2idx = {i: k for k, i in enumerate(item_ids)}
idx2item = {k: i for i, k in item2idx.items()}; M = len(item_ids); n_sym = len(sym_ids) + 1

uh = inter.groupby("user_id")["item_id"].apply(list).to_dict()
tr = uf[uf.user_id.isin(uh.keys())].reset_index(drop=True)
tr["sl"] = tr.symptom_ids.apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
tr["hl"] = tr.user_id.apply(lambda u: [item2idx[i] for i in uh[u] if i in item2idx])
test["sl"] = test.symptom_ids.apply(lambda x: [sym2idx[s] for s in parse_list(x) if s in sym2idx])
N_tr, N_te = len(tr), len(test)
Y = np.zeros((N_tr, M), np.float32)
for r, hl in enumerate(tr.hl):
    Y[r, hl] = 1.0
pkeys = [tuple(sorted(h)) for h in tr.hl]                       # 处方键，用于去重
folds = list(KFold(5, shuffle=True, random_state=42).split(tr))  # 必须与前序阶段一致

# ---------------- 症状相似度向量 ----------------
d = np.load(f"{FEAT}/symptom_bge.npz", allow_pickle=True)
e = d["vectors"].astype(np.float32); e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
sb = np.zeros((n_sym, e.shape[1]), np.float32)
row = {int(r): i for i, r in enumerate(d["symptom_ids"])}
for k, sid in enumerate(sym_ids):
    if sid in row:
        sb[k + 1] = e[row[sid]]


def sp(df):
    rr, cc = [], []
    for r, sl in enumerate(df.sl):
        for s in set(sl):
            rr.append(r); cc.append(s)
    return csr_matrix((np.ones(len(rr), np.float32), (rr, cc)), shape=(len(df), n_sym))


tf = TfidfTransformer(sublinear_tf=True)
Xtr = tf.fit_transform(sp(tr)).toarray().astype(np.float32)
Xte = tf.transform(sp(test)).toarray().astype(np.float32)


def sym_vec(X):
    w = X / (X.sum(1, keepdims=True) + 1e-8); m = w @ sb
    v = np.hstack([X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8),
                   0.6 * m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)]).astype(np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)


S_tr, S_te = sym_vec(Xtr), sym_vec(Xte)

# ---------------- 全局 PMI：5 折内、去重加权、取平均 ----------------
pmis = []
for ti, _ in folds:
    cnt = Counter(pkeys[i] for i in ti)
    dw = np.array([1.0 / cnt[pkeys[i]] for i in ti], np.float32)
    Yw = Y[ti] * dw[:, None]
    C = (Yw.T @ Y[ti]).astype(np.float64); c = Yw.sum(0).astype(np.float64); W = float(dw.sum())
    pmi = np.log(((C + EPS_G) * (W + EPS_G)) / np.maximum(np.outer(c + EPS_G, c + EPS_G), 1e-12))
    np.fill_diagonal(pmi, 0.0)
    pmis.append((pmi / (np.std(pmi) + 1e-8)).astype(np.float32))
PMI_G = np.mean(pmis, 0).astype(np.float32)
cnt_all = Counter(pkeys); dw_all = np.array([1.0 / cnt_all[k] for k in pkeys], np.float32)

# ---------------- 混合 V79 与 V102a，取 top-15 ----------------
v79 = np.load(f"{RES}/v79/v79_scores.npz"); v102 = np.load(f"{RES}/v102/v102_scores.npz")


def scatter(ci, cs):
    f = np.full((len(ci), M), -50.0, np.float32)
    f[np.arange(len(ci))[:, None], ci] = cs
    return f


blend = (1.0 - W102) * scatter(v79["test_cand_idx"], v79["test_final_cand"]) \
        + W102 * scatter(v102["test_cand_idx"], v102["test_final_cand"])
p = np.argpartition(-blend, K, axis=1)[:, :K]
o = np.argsort(-np.take_along_axis(blend, p, 1), 1)
cand = np.take_along_axis(p, o, 1); sc = np.take_along_axis(blend, cand, 1)


# ---------------- 症状局部核 PMI（15x15） ----------------
@torch.no_grad()
def local_pmi(Sq, c15, Sf, Yf, dwf, m=TOP_M, power=POW, bs=128):
    Sq_t, Sf_t, Y_t, dw_t = (torch.tensor(a, device=DEVICE) for a in (Sq, Sf, Yf, dwf))
    out = np.empty((len(Sq), K, K), np.float32)
    eye = torch.eye(K, device=DEVICE).bool().unsqueeze(0)
    for b in range(0, len(Sq), bs):
        vals, idx = torch.topk(Sq_t[b:b + bs] @ Sf_t.T, k=m, dim=1)
        w = (torch.clamp(vals, min=0.0) ** power) * dw_t[idx]
        ws = w.sum(1, keepdim=True).clamp(min=1e-6)
        Ynb = Y_t[idx]
        cloc = (Ynb * w.unsqueeze(-1)).sum(1)
        cb = torch.tensor(c15[b:b + bs], dtype=torch.long, device=DEVICE)
        Yc = torch.gather(Ynb, 2, cb.unsqueeze(1).expand(-1, m, -1))
        Cs = torch.bmm((Yc * w.unsqueeze(-1)).transpose(1, 2), Yc)
        cs = torch.gather(cloc, 1, cb)
        pij = (Cs + 2.0) / (ws.unsqueeze(-1) + 2.0); pi = (cs + 2.0) / (ws + 2.0)
        pmi = torch.log(pij / (pi.unsqueeze(2) * pi.unsqueeze(1)).clamp(min=1e-12)).masked_fill(eye, 0.0)
        out[b:b + bs] = pmi.cpu().numpy()
    return out


LOC = local_pmi(S_te, cand, S_tr, Y, dw_all)

# ---------------- 逐位贪心（锁定第 1 名） ----------------
final = np.empty((N_te, 5), np.int32)
for r in range(N_te):
    ids, s = cand[r], sc[r]
    sg = PMI_G[np.ix_(ids, ids)]; sl = LOC[r]
    sm = (1 - AL) * sg + AL * (sl / (np.std(sl) + 1e-6) * (np.std(sg) + 1e-6))
    ch = [0]; used = np.zeros(K, bool); used[0] = True; cs_ = sm[0].copy()
    for step in range(1, 5):
        adj = s + GAMMA * (cs_ / step); adj[used] = -1e9
        b = int(np.argmax(adj)); ch.append(b); used[b] = True; cs_ += sm[b]
    final[r] = ids[ch]

sub = pd.DataFrame({"user_id": test.user_id,
                    "item_ids": ["[" + ",".join(str(int(idx2item[i])) for i in row) + "]" for row in final]})
sub.to_csv(OUT, index=False)

# ---------------- 6 项强制校验 ----------------
parsed = [ast.literal_eval(s) for s in sub.item_ids]
valid = set(item_ids)
assert len(sub) == N_te and (sub.user_id.values == test.user_id.values).all() and not sub.isna().any().any()
assert all(len(x) == 5 and len(set(x)) == 5 and all(i in valid for i in x) for x in parsed)
cnt = Counter(i for r in parsed for i in r)
t10 = sum(v for _, v in cnt.most_common(10)) / (5 * N_te)
assert t10 < 0.63
print(f"saved {OUT} | rows={len(sub)} Top-10={t10:.2%} cov={len(cnt)}")

ref = os.path.join(ROOT, "submission_v106b_w15_loc35.csv")
if os.path.exists(ref):
    a = [set(ast.literal_eval(s)) for s in pd.read_csv(ref).item_ids]
    diff = sum(x != set(y) for x, y in zip(a, parsed))
    print(f"与已提交的 V106b 逐行集合比较：不同行数 = {diff}  (应为 0)")
