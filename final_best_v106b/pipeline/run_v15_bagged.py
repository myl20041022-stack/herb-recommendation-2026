import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch

BASE_DIR = "/home/lmy/projects/Herb_Recommendation_2026"
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULT_DIR = os.path.join(BASE_DIR, "result")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

user_feat = pd.read_csv(os.path.join(DATA_DIR, "user_features.csv"))
items_df = pd.read_csv(os.path.join(DATA_DIR, "items.csv"))
train_inter = pd.read_csv(os.path.join(DATA_DIR, "train_interactions.csv"))
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

item_ids = sorted(items_df["item_id"].unique())
item2idx = {iid: idx for idx, iid in enumerate(item_ids)}
idx2item = {idx: iid for idx, iid in enumerate(item_ids)}
num_items = len(item_ids)

user_herbs = train_inter.groupby("user_id")["item_id"].apply(list).to_dict()
train_df = user_feat[user_feat["user_id"].isin(user_herbs.keys())].copy().reset_index(drop=True)
train_df["herb_list"] = train_df["user_id"].apply(lambda u: [item2idx[i] for i in user_herbs[u] if i in item2idx])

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


def calc_f1_torch(y_bool_t, scores_t, valid_t, true_cnt_valid_t, k=5):
    _, topk = torch.topk(scores_t, k, dim=1, sorted=False)
    hits = y_bool_t.gather(1, topk).sum(dim=1).float()[valid_t]
    prec = hits / k
    rec = hits / true_cnt_valid_t
    denom = prec + rec
    return torch.where(denom > 0, 2.0 * prec * rec / denom, torch.zeros_like(denom)).mean().item()


def row_zscore(mat):
    return (mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-8)


def to_rank_zscore(mat):
    ranks = np.argsort(np.argsort(mat, axis=1), axis=1).astype(np.float32)
    return row_zscore(ranks)


oof_list, test_list, names = [], [], []
for tag in ["v12b", "v13", "v15"]:
    op, tp = os.path.join(RESULT_DIR, f"oof_{tag}.npy"), os.path.join(RESULT_DIR, f"test_{tag}.npy")
    if os.path.exists(op) and os.path.exists(tp):
        ov, tv = np.load(op), np.load(tp)
        oof_list.append(ov)
        test_list.append(tv)
        for idx in range(ov.shape[0]):
            names.append(f"{tag}-M{idx+1}")
    else:
        print(f"[提示] 未检测到 {tag} 矩阵文件，请确认是否已上传至 {RESULT_DIR}")

oof_raw = np.concatenate(oof_list, axis=0)
test_raw = np.concatenate(test_list, axis=0)
M = oof_raw.shape[0]
print(f"当前运行设备: {DEVICE} | 成功加载 {M} 路模型", flush=True)

oof_rank = np.stack([to_rank_zscore(oof_raw[m]) for m in range(M)], axis=0)
test_rank = np.stack([to_rank_zscore(test_raw[m]) for m in range(M)], axis=0)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
rng = np.random.default_rng(2026)

best_cfg = (0.0, 1.05, 0.0, None)
for rank_alpha in [0.0, 0.08, 0.15]:
    oof_mix = (1.0 - rank_alpha) * oof_raw + rank_alpha * oof_rank
    for p in [1.02, 1.05, 1.08]:
        oof_p = np.sign(oof_mix) * (np.abs(oof_mix) ** p)
        nested_oof = np.zeros_like(Y_train)
        fold_ws = []

        for tr_idx, val_idx in kf.split(train_df):
            Y_tr_t = torch.from_numpy(Y_train[tr_idx] > 0.5).to(DEVICE)
            oof_tr_t = torch.from_numpy(oof_p[:, tr_idx, :]).to(DEVICE)
            n_tr_f = len(tr_idx)
            bag_counts = np.zeros(M, dtype=np.float32)

            for _ in range(15):
                sub = torch.from_numpy(rng.choice(n_tr_f, size=int(n_tr_f * 0.8), replace=False)).to(DEVICE)
                Y_sub = Y_tr_t[sub]
                true_cnt = Y_sub.sum(dim=1).float()
                valid_t = true_cnt > 0
                true_cnt_v = true_cnt[valid_t]
                oof_sub = oof_tr_t[:, sub, :]
                cur_sum = torch.zeros((len(sub), num_items), dtype=torch.float32, device=DEVICE)

                for _ in range(40):
                    best_m, best_sc = 0, -1.0
                    for m in range(M):
                        sc = calc_f1_torch(Y_sub, cur_sum + oof_sub[m], valid_t, true_cnt_v)
                        if sc > best_sc:
                            best_sc = sc
                            best_m = m
                    bag_counts[best_m] += 1.0
                    cur_sum += oof_sub[best_m]

            w_fold = bag_counts / bag_counts.sum()
            fold_ws.append(w_fold)
            nested_oof[val_idx] = np.tensordot(w_fold, oof_p[:, val_idx, :], axes=(0, 0))

        nf1 = calc_f1_at_k_fast(Y_train, nested_oof)
        avg_w = np.mean(fold_ws, axis=0)
        print(f"rank_alpha={rank_alpha:.2f} | power={p:.2f} | Bagged 嵌套 5-Fold OOF F1@5: {nf1:.5f}", flush=True)
        if nf1 > best_cfg[0]:
            best_cfg = (nf1, p, rank_alpha, avg_w)

best_f1, best_p, best_ra, best_w = best_cfg
print(f"\n>>> 最优 Bagged 嵌套 OOF F1@5: {best_f1:.5f} (power={best_p}, rank_alpha={best_ra}, 原最佳: 0.24218)", flush=True)
for name, w in zip(names, best_w):
    if w >= 0.005:
        print(f"  * {name:12s}: {w:.3f}", flush=True)

test_mix = (1.0 - best_ra) * test_raw + best_ra * test_rank
test_p = np.sign(test_mix) * (np.abs(test_mix) ** best_p)
final_scores = np.tensordot(best_w, test_p, axes=(0, 0))
top5_indices = np.argsort(-final_scores, axis=1)[:, :5]

sub_df = pd.DataFrame({
    "user_id": test_df["user_id"],
    "item_ids": ["[" + ",".join(str(int(idx2item[idx])) for idx in top5) + "]" for top5 in top5_indices]
})
out_path = os.path.join(RESULT_DIR, "submission_v15_bagged.csv")
sub_df.to_csv(out_path, index=False)
print("已保存至:", out_path, flush=True)
