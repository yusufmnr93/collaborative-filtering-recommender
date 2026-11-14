"""Eksperimen: rekomendasi produk berbasis Collaborative Filtering pada data transaksi simulasi."""
import json, numpy as np, pandas as pd, itertools
from scipy.stats import wilcoxon
from generate_dataset import build, N_CUST, N_PROD

KS = [1, 3, 5, 10]
TEST_START, VAL_START = "2025-10-01", "2025-07-01"

def mats(df, cust, prod):
    ci = {c: i for i, c in enumerate(cust)}; pi = {p: i for i, p in enumerate(prod)}
    R = np.zeros((len(cust), len(prod)))
    for c, p in zip(df.customer_id, df.product_id): R[ci[c], pi[p]] += 1
    return R

def cos(M, shrink=0.0):
    n = np.linalg.norm(M, axis=1)
    S = (M @ M.T) / (np.outer(n, n) + shrink + 1e-12)
    np.fill_diagonal(S, 0.0); return S

def topk_rows(S, k):
    if k >= S.shape[0] - 1: return S
    out = np.zeros_like(S); idx = np.argpartition(-S, k, axis=1)[:, :k]
    r = np.arange(S.shape[0])[:, None]; out[r, idx] = S[r, idx]; return out

def score_item_knn(R, k, shrink):
    X = np.log1p(R); S = topk_rows(cos(X.T, shrink), k); return X @ S
def score_user_knn(R, k, shrink):
    X = np.log1p(R); S = topk_rows(cos(X, shrink), k); return S @ X
def score_svd(R, rank):
    X = np.log1p(R); U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return (U[:, :rank] * s[:rank]) @ Vt[:rank]
def score_pop(R): return np.tile((R > 0).sum(0).astype(float), (R.shape[0], 1))

def split(df, cust, prod, cut):
    tr = df[df.transaction_date < cut]; te = df[df.transaction_date >= cut]
    Rtr = mats(tr, cust, prod); Rte = mats(te, cust, prod)
    return tr, te, Rtr, Rte

def evaluate(score, Rtr, Rte, pop_tiebreak, Ks=KS, rng=None, random_mode=False):
    """Per-pengguna: kandidat = produk yang belum pernah dibeli di data latih; target = produk baru di data uji."""
    rows = []; recs = {}
    for u in range(Rtr.shape[0]):
        if Rtr[u].sum() == 0: continue
        cand = np.where(Rtr[u] == 0)[0]; rel = set(np.where((Rte[u] > 0) & (Rtr[u] == 0))[0])
        if not rel: continue
        if random_mode: order = cand[rng.permutation(len(cand))]
        else:
            s = score[u, cand]; order = cand[np.lexsort((cand, -pop_tiebreak[cand], -s))]
        recs[u] = order[:max(Ks)]
        r = {"u": u, "n_rel": len(rel), "n_hist": int((Rtr[u] > 0).sum())}
        for K in Ks:
            top = order[:K]; hit = np.zeros(K); hit[:len(top)] = [i in rel for i in top]
            r[f"P@{K}"] = hit.mean(); r[f"R@{K}"] = hit.sum() / len(rel); r[f"HR@{K}"] = float(hit.sum() > 0)
            dcg = (hit / np.log2(np.arange(2, K + 2))).sum()
            idcg = (1 / np.log2(np.arange(2, min(len(rel), K) + 2))).sum(); r[f"NDCG@{K}"] = dcg / idcg
        rows.append(r)
    return pd.DataFrame(rows), recs

def tune(df, cust, prod):
    tr, va, Rtr, Rva = split(df, cust, prod, VAL_START)
    pop = (Rtr > 0).sum(0).astype(float); best = {}
    grids = {"item_knn": [(k, s) for k in (5, 10, 20, 40, N_PROD) for s in (0, 1, 5)],
             "user_knn": [(k, s) for k in (5, 10, 20, 40, N_CUST) for s in (0, 1, 5)],
             "svd": [(r,) for r in (2, 3, 5, 8, 12)]}
    fn = {"item_knn": lambda p: score_item_knn(Rtr, *p), "user_knn": lambda p: score_user_knn(Rtr, *p), "svd": lambda p: score_svd(Rtr, *p)}
    # validasi: latih Jan-Jun, uji Jul-Sep (kriteria NDCG@10)
    va_df = df[(df.transaction_date >= VAL_START) & (df.transaction_date < TEST_START)]
    tr_df = df[df.transaction_date < VAL_START]
    Rtr = mats(tr_df, cust, prod); Rva = mats(va_df, cust, prod)
    pop = (Rtr > 0).sum(0).astype(float); log = {}
    for m, g in grids.items():
        res = []
        for p in g:
            e, _ = evaluate(fn[m](p), Rtr, Rva, pop); res.append((e["NDCG@10"].mean(), p))
        res.sort(key=lambda x: (-x[0], x[1])); best[m] = res[0][1]; log[m] = [(list(p), round(v, 4)) for v, p in res]
    return best, log

def run_all(df, truth, cust, prod, best, seed_rng):
    tr, te, Rtr, Rte = split(df, cust, prod, TEST_START)
    pop = (Rtr > 0).sum(0).astype(float)
    scores = {"Popularitas": score_pop(Rtr),
              "User-based CF": score_user_knn(Rtr, *best["user_knn"]),
              "Item-based CF": score_item_knn(Rtr, *best["item_knn"]),
              "SVD (matrix factorization)": score_svd(Rtr, *best["svd"]),
              "Oracle (probabilitas sebenarnya)": truth["P_late"]}
    out = {}; recs = {}
    # Acak: rata-rata 200 pengacakan
    rnd = []
    for _ in range(200):
        e, _ = evaluate(None, Rtr, Rte, pop, rng=seed_rng, random_mode=True); rnd.append(e.set_index("u"))
    out["Acak"] = sum(rnd) / len(rnd)
    for m, s in scores.items():
        e, r = evaluate(s, Rtr, Rte, pop); out[m] = e.set_index("u"); recs[m] = r
    return out, recs, (tr, te, Rtr, Rte, scores)

def boot(vals, n=2000, rng=None):
    vals = np.asarray(vals); idx = rng.integers(0, len(vals), (n, len(vals)))
    m = vals[idx].mean(1); return np.percentile(m, [2.5, 97.5])

if __name__ == "__main__":
    rng = np.random.default_rng(2025)
    df, prods, truth = build(42)
    cust = [f"C{i+1:03d}" for i in range(N_CUST)]; prod = list(prods.product_id)
    best, tlog = tune(df, cust, prod)
    out, recs, (tr, te, Rtr, Rte, scores) = run_all(df, truth, cust, prod, best, rng)
    R = {"best_params": {k: list(map(int, v)) for k, v in best.items()}, "tuning": tlog,
         "n_train": len(tr), "n_test": len(te), "n_users_train": int((Rtr.sum(1) > 0).sum()),
         "n_eval_users": len(out["Popularitas"]), "n_new_pairs": int(((Rte > 0) & (Rtr == 0)).sum()),
         "n_test_users": int((Rte.sum(1) > 0).sum()),
         "n_test_repeat_pairs": int(((Rte > 0) & (Rtr > 0)).sum()), "metrics": {}, "ci": {}}
    for m, e in out.items():
        R["metrics"][m] = {c: float(e[c].mean()) for c in e.columns if "@" in c}
        R["ci"][m] = {c: [float(x) for x in boot(e[c].values, rng=rng)] for c in ("NDCG@10", "HR@10", "P@5", "R@10")}
    # beda berpasangan terhadap Popularitas (bootstrap pengguna)
    pairs = {}
    for m in ("Item-based CF", "User-based CF", "SVD (matrix factorization)"):
        for c in ("NDCG@10", "HR@10"):
            d = out[m][c].values - out["Popularitas"][c].values; lo, hi = boot(d, rng=rng)
            pairs[f"{m}|{c}"] = [float(d.mean()), float(lo), float(hi)]
    R["paired_vs_pop"] = pairs
    # cakupan katalog @10
    cov = {}
    for m, r in recs.items():
        items = set(); [items.update(v[:10]) for v in r.values()]; cov[m] = len(items) / N_PROD
    R["coverage@10"] = cov
    # analisis berdasar tingkat riwayat
    ev = out["Item-based CF"].copy(); ev["grp"] = pd.cut(ev.n_hist, [0, 5, 8, 100], labels=["<=5", "6-8", ">=9"])
    g = {}
    for m in ("Popularitas", "User-based CF", "Item-based CF", "SVD (matrix factorization)"):
        e = out[m].copy(); e["grp"] = ev.grp
        g[m] = {str(k): [float(v["NDCG@10"].mean()), int(len(v))] for k, v in e.groupby("grp", observed=True)}
    R["by_history"] = g
    # contoh produk serupa (Item-based CF)
    X = np.log1p(Rtr); S = cos(X.T, 0 if best["item_knn"][1] == 0 else best["item_knn"][1])
    pn = dict(zip(prods.product_id, prods.product_name)); ex = {}
    for name in ("Popok Bayi (isi 30)", "Mi Instan (5 pcs)", "Sampo 170 ml"):
        i = list(prods.product_name).index(name); top = np.argsort(-S[i])[:3]
        ex[name] = [(prods.product_name[j], prods.category[j], round(float(S[i, j]), 3)) for j in top]
    R["similar_items"] = ex
    # studi kasus satu pelanggan
    best_m = "Item-based CF"; case = None
    for u, rr in recs[best_m].items():
        rel = np.where((Rte[u] > 0) & (Rtr[u] == 0))[0]
        if (Rtr[u] > 0).sum() >= 5 and len(rel) >= 2: case = u; break
    if case is not None:
        u = case; R["case"] = {"customer": cust[u],
            "history": [(prods.product_name[i], prods.category[i], int(Rtr[u, i])) for i in np.where(Rtr[u] > 0)[0]],
            "top5": [(prods.product_name[i], bool(Rte[u, i] > 0)) for i in recs[best_m][u][:5]],
            "actual_new": [prods.product_name[i] for i in np.where((Rte[u] > 0) & (Rtr[u] == 0))[0]]}
    # ---- robustness: 30 seed pembangkitan data
    rob = []
    for sd in range(1, 31):
        d2, p2, t2 = build(1000 + sd); b2, _ = tune(d2, cust, prod)
        o2, rc2, _ = run_all(d2, t2, cust, prod, b2, np.random.default_rng(sd))
        def cv(m):
            if m not in rc2: return float("nan")
            it = set(); [it.update(v[:10]) for v in rc2[m].values()]; return len(it) / N_PROD
        rob.append({m: [float(o2[m]["NDCG@10"].mean()), float(o2[m]["HR@10"].mean()), float(o2[m]["P@5"].mean()),
                        float(o2[m]["R@10"].mean()), cv(m)] for m in o2})
    R["robust"] = rob
    names = list(rob[0]); arr = {m: np.array([r[m] for r in rob]) for m in names}
    R["robust_summary"] = {m: {"NDCG@10": [float(arr[m][:, 0].mean()), float(arr[m][:, 0].std(ddof=1))],
                                "HR@10": [float(arr[m][:, 1].mean()), float(arr[m][:, 1].std(ddof=1))],
                                "P@5": [float(arr[m][:, 2].mean()), float(arr[m][:, 2].std(ddof=1))],
                                "R@10": [float(arr[m][:, 3].mean()), float(arr[m][:, 3].std(ddof=1))],
                                "Cov@10": [float(np.nanmean(arr[m][:, 4])), float(np.nanstd(arr[m][:, 4], ddof=1)) if not np.isnan(arr[m][:, 4]).all() else float("nan")]} for m in names}
    comp = {}
    for m in ("Item-based CF", "User-based CF", "SVD (matrix factorization)"):
        d = arr[m][:, 0] - arr["Popularitas"][:, 0]
        d2r = arr[m][:, 3] - arr["Popularitas"][:, 3]
        comp[m] = {"mean_diff": float(d.mean()), "wins": int((d > 0).sum()), "n": 30,
                   "wilcoxon_p": float(wilcoxon(d).pvalue),
                   "R10_mean_diff": float(d2r.mean()), "R10_wins": int((d2r > 0).sum()), "R10_p": float(wilcoxon(d2r).pvalue)}
    R["robust_vs_pop"] = comp
    # ---- sensitivitas: kekuatan efek popularitas pada pembangkitan data (20 seed per kondisi)
    sens = {}
    for pe in (0.0, 0.6, 1.2):
        rows = []
        for sd in range(1, 21):
            d3, p3, t3 = build(5000 + sd, pop_exp=pe); b3, _ = tune(d3, cust, prod)
            o3, _, _ = run_all(d3, t3, cust, prod, b3, np.random.default_rng(sd))
            rows.append({m: float(o3[m]["NDCG@10"].mean()) for m in ("Acak", "Popularitas", "User-based CF", "Item-based CF", "Oracle (probabilitas sebenarnya)")})
        a = pd.DataFrame(rows)
        sens[str(pe)] = {"mean": a.mean().to_dict(), "sd": a.std(ddof=1).to_dict(),
                         "item_wins": int((a["Item-based CF"] > a["Popularitas"]).sum()),
                         "user_wins": int((a["User-based CF"] > a["Popularitas"]).sum()),
                         "item_p": float(wilcoxon(a["Item-based CF"] - a["Popularitas"]).pvalue),
                         "user_p": float(wilcoxon(a["User-based CF"] - a["Popularitas"]).pvalue)}
    R["sensitivity"] = sens
    # ---- sensitivitas: kepadatan data (jumlah transaksi total), 20 seed per kondisi
    dens = {}
    for n in (1000, 2000, 4000):
        rows = []
        for sd in range(1, 21):
            d3, p3, t3 = build(7000 + sd, n_trx=n); b3, _ = tune(d3, cust, prod)
            o3, _, _ = run_all(d3, t3, cust, prod, b3, np.random.default_rng(sd))
            rows.append({m: float(o3[m]["NDCG@10"].mean()) for m in ("Acak", "Popularitas", "User-based CF", "Item-based CF", "Oracle (probabilitas sebenarnya)")})
        a = pd.DataFrame(rows)
        dens[str(n)] = {"mean": a.mean().to_dict(), "sd": a.std(ddof=1).to_dict(),
                        "item_wins": int((a["Item-based CF"] > a["Popularitas"]).sum()),
                        "user_wins": int((a["User-based CF"] > a["Popularitas"]).sum()),
                        "item_p": float(wilcoxon(a["Item-based CF"] - a["Popularitas"]).pvalue),
                        "user_p": float(wilcoxon(a["User-based CF"] - a["Popularitas"]).pvalue)}
        print("dens", n, dens[str(n)]["mean"], flush=True)
    R["density"] = dens
    # simpan
    json.dump(R, open("results/results.json", "w"), indent=1, ensure_ascii=False, default=float)
    tab = pd.DataFrame(R["metrics"]).T; tab.to_csv("results/metrik_data_uji.csv")
    pd.concat({m: e for m, e in out.items()}).to_csv("results/metrik_per_pengguna.csv")
    print(tab[["P@5", "R@10", "HR@10", "NDCG@10"]].round(4).to_string())
    print("best", R["best_params"]); print({k: v for k, v in R.items() if k.startswith("n_")})
    print("cov", {k: round(v, 3) for k, v in cov.items()})
    print("paired", {k: [round(x, 4) for x in v] for k, v in pairs.items()})
    print("ci NDCG@10", {m: [round(x, 3) for x in R["ci"][m]["NDCG@10"]] for m in R["ci"]})
    print("by_history", g); print("robust_vs_pop", comp)
    print("robust NDCG@10", {m: [round(x, 3) for x in v["NDCG@10"]] for m, v in R["robust_summary"].items()})
    print("sens", json.dumps(sens, indent=0)[:1800]); print("robsum", {m:{k:[round(x,3) for x in v] for k,v in d.items()} for m,d in R["robust_summary"].items()}); print("case", R.get("case")); print("similar", ex)
