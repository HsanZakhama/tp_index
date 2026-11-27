import csv, math, re, sys, itertools
from collections import Counter, defaultdict

# On réutilise le prétraitement de TP3
#EX1
from tp3 import preprocess

def raw_preprocess(text):
    """Sans stopwords ni stemming (exercice 4)."""
    return re.findall(r"[a-z0-9]+", text.lower())

def construire_index_enrichi(documents, prep=preprocess):
    """index[t] = {"df": int, "postings": {doc_id: {"tf": int}}}
    dict de dict : accès O(1) à la postings list d'un terme et au tf d'un doc."""
    index = {}
    for doc_id, texte in documents.items():
        for t, tf in Counter(prep(texte)).items():
            e = index.setdefault(t, {"df": 0, "postings": {}})
            e["postings"][doc_id] = {"tf": tf}
            e["df"] += 1
    return index

def construire_stats(documents, prep=preprocess):
    """|D| = nombre de termes indexés (après prétraitement, répétitions comprises)."""
    doc_len = {d: len(prep(t)) for d, t in documents.items()}
    avgdl = sum(doc_len.values()) / len(doc_len)
    return doc_len, avgdl


# Chargement des fichiers

def load_tsv(path, header_ok=True):
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.reader(f, delimiter="\t") if r]
    if header_ok and rows and rows[0][0].lower() in ("docid", "queryid", "id"):
        rows = rows[1:]
    return rows

def load_documents(path="documents.tsv"):
    return {r[0]: r[-1] if len(r) == 2 else " ".join(r[1:]) for r in load_tsv(path)}

def load_queries(path="queries.tsv"):
    return {r[0]: r[1] for r in load_tsv(path)}

def load_qrels(path="qrels.tsv"):
    q = defaultdict(dict)
    for qid, did, g in load_tsv(path):
        q[qid][did] = int(g)
    return dict(q)

# Ex. 2 
def idf_tfidf(terme, index, N):
    return math.log10(N / index[terme]["df"])

def idf_bm25(terme, index, N):
    df = index[terme]["df"]
    return math.log(1 + (N - df + 0.5) / (df + 0.5))

def idf_rsj(terme, index, N):
    df = index[terme]["df"]
    return math.log((N - df + 0.5) / (df + 0.5))

# Ex. 3 
def bm25_scores(weights, index, doc_len, avgdl, N, k1=1.2, b=0.75, detail=False):
    """weights : dict terme -> poids de requête (1 par défaut).
    Retourne (scores, nb_docs_visités[, contributions])."""
    scores = {}
    contrib = defaultdict(dict) if detail else None
    for t, w in weights.items():
        if t not in index:
            continue
        idf = idf_bm25(t, index, N)
        for doc_id, info in index[t]["postings"].items():
            tf = info["tf"]
            K = k1 * (1 - b + b * doc_len[doc_id] / avgdl)
            c = w * idf * tf * (k1 + 1) / (tf + K)
            scores[doc_id] = scores.get(doc_id, 0.0) + c
            if detail:
                contrib[doc_id][t] = c
    return (scores, len(scores), contrib) if detail else (scores, len(scores))

def query_weights(query, prep=preprocess, dup=False):
    """Choix : un terme répété dans la requête compte UNE fois (dup=False)
    ou qtf fois (dup=True)."""
    terms = prep(query)
    return dict(Counter(terms)) if dup else {t: 1 for t in terms}

def rank(scores, k=None):
    r = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return r if k is None else r[:k]

def bm25_search(query, index, doc_len, avgdl, N, k1=1.2, b=0.75, k=5,
                prep=preprocess, dup=False):
    w = query_weights(query, prep, dup)
    scores, _ = bm25_scores(w, index, doc_len, avgdl, N, k1, b)
    return [(i + 1, d, s) for i, (d, s) in enumerate(rank(scores, k))]

def build_tfidf_vectors(index, N, doc_ids):
    vecs = {d: {} for d in doc_ids}
    for t, e in index.items():
        idf = math.log10(N / e["df"])
        for d, info in e["postings"].items():
            vecs[d][t] = (1 + math.log10(info["tf"])) * idf
    norms = {d: math.sqrt(sum(v * v for v in vec.values())) for d, vec in vecs.items()}
    return vecs, norms

def cosine_scores(query, vecs, norms, index, N, prep=preprocess):
    q = {t: (1 + math.log10(c)) * math.log10(N / index[t]["df"])
         for t, c in Counter(prep(query)).items() if t in index}
    qn = math.sqrt(sum(v * v for v in q.values()))
    scores = {}
    if qn == 0:
        return scores
    for d, vec in vecs.items():          
        dot = sum(w * vec.get(t, 0.0) for t, w in q.items())
        if dot > 0 and norms[d] > 0:
            scores[d] = dot / (qn * norms[d])
    return scores

def boolean_and(query, index, prep=preprocess):
    terms = set(prep(query))
    if not terms or any(t not in index for t in terms):
        return []
    sets = [set(index[t]["postings"]) for t in terms]
    return sorted(set.intersection(*sets), key=lambda d: (re.sub(r'\d+', '', d), int(re.sub(r'\D', '', d) or 0)))

# Ex. 9 
def precision_at_k(ranking, qrels_q, k):
    return sum(1 for d in ranking[:k] if qrels_q.get(d, 0) >= 1) / k

def recall_at_k(ranking, qrels_q, k):
    nrel = sum(1 for g in qrels_q.values() if g >= 1)
    return sum(1 for d in ranking[:k] if qrels_q.get(d, 0) >= 1) / nrel if nrel else 0.0

def average_precision(ranking, qrels_q):
    nrel = sum(1 for g in qrels_q.values() if g >= 1)
    if not nrel:
        return 0.0
    hits, total = 0, 0.0
    for i, d in enumerate(ranking, 1):
        if qrels_q.get(d, 0) >= 1:
            hits += 1
            total += hits / i            
    return total / nrel                  

def dcg(grades, k):
    return sum(g / math.log2(i + 1) for i, g in enumerate(grades[:k], 1))

def ndcg_at_k(ranking, qrels_q, k):
    ideal = dcg(sorted(qrels_q.values(), reverse=True), k)
    return dcg([qrels_q.get(d, 0) for d in ranking[:k]], k) / ideal if ideal else 0.0

def test_metriques():
    qrels_q = {"a": 2, "b": 2, "c": 1, "d": 1}
    ranking = ["a", "x", "c", "b", "y"]            
    assert abs(precision_at_k(ranking, qrels_q, 5) - 0.6000) < 1e-3
    assert abs(recall_at_k(ranking, qrels_q, 5) - 0.7500) < 1e-3
    assert abs(average_precision(ranking, qrels_q) - 0.6042) < 1e-3
    assert abs(ndcg_at_k(ranking, qrels_q, 5) - 0.8017) < 1e-3
    print("Test métriques (ex. 9) : OK")
# modeles uni
class Moteur:
    def __init__(self, documents, prep=preprocess):
        self.docs, self.prep = documents, prep
        self.N = len(documents)
        self.index = construire_index_enrichi(documents, prep)
        self.doc_len, self.avgdl = construire_stats(documents, prep)
        self.vecs, self.norms = build_tfidf_vectors(self.index, self.N, documents)
        self.k1, self.b = 1.2, 0.75

    def ranking(self, query, model="bm25", k1=None, b=None):
        k1 = self.k1 if k1 is None else k1
        b = self.b if b is None else b
        if model == "bm25":
            s, _ = bm25_scores(query_weights(query, self.prep), self.index,
                               self.doc_len, self.avgdl, self.N, k1, b)
            return [d for d, _ in rank(s)]
        if model == "tfidf":
            return [d for d, _ in rank(cosine_scores(query, self.vecs, self.norms,
                                                     self.index, self.N, self.prep))]
        if model == "bool":
            return boolean_and(query, self.index, self.prep)
        raise ValueError(model)

    def scored(self, query, model, k1=None, b=None):
        k1 = self.k1 if k1 is None else k1
        b = self.b if b is None else b
        if model == "bm25":
            s, _ = bm25_scores(query_weights(query, self.prep), self.index,
                               self.doc_len, self.avgdl, self.N, k1, b)
        elif model == "tfidf":
            s = cosine_scores(query, self.vecs, self.norms, self.index, self.N, self.prep)
        else:
            s = {d: 1.0 for d in boolean_and(query, self.index, self.prep)}
        return rank(s)

def evaluer(eng, queries, qrels, model="bm25", k=5, k1=None, b=None, qids=None):
    qids = qids or [q for q in queries if q in qrels]
    P = R = M = N_ = 0.0
    for q in qids:
        r = eng.ranking(queries[q], model, k1, b)
        P += precision_at_k(r, qrels[q], k); R += recall_at_k(r, qrels[q], k)
        M += average_precision(r, qrels[q]); N_ += ndcg_at_k(r, qrels[q], k)
    n = len(qids)
    return P / n, R / n, M / n, N_ / n

# Exercices

def ex1(docs):
    doc_len, avgdl = construire_stats(docs)
    tri = sorted(doc_len.items(), key=lambda x: (x[1], x[0]))
    print("5 plus courts :", tri[:5]); print("5 plus longs  :", tri[-5:][::-1])
    print(f"N = {len(docs)}   avgdl = {avgdl:.3f}")
    # Réponse attendue à rédiger toi-même : |D| sur texte brut ou après prétraitement ?

def ex2(docs):
    idx = construire_index_enrichi(docs); N = len(docs)
    print(f"{'terme':<15}{'DF':>4}{'TF-IDF':>9}{'BM25':>9}{'RSJ':>9}")
    for t in sorted(idx, key=lambda t: idx[t]["df"]):
        print(f"{t:<15}{idx[t]['df']:>4}{idf_tfidf(t, idx, N):>9.4f}"
              f"{idf_bm25(t, idx, N):>9.4f}{idf_rsj(t, idx, N):>9.4f}")
    print("RSJ < 0  <=>  (N-df+0.5)/(df+0.5) < 1  <=>  df > N/2")
    print("Termes avec RSJ négatif :", [t for t in idx if idf_rsj(t, idx, N) < 0])

def ex3(docs, queries):
    eng = Moteur(docs)
    print("Ex3.1 choix : un terme répété compte une fois (dup=False) ; dup=True = qtf fois")
    for qid, q in queries.items():
        _, nb_bm = bm25_scores(query_weights(q), eng.index, eng.doc_len, eng.avgdl, eng.N)
        print(f"\n{qid} > {q}  | visités BM25 = {nb_bm} | cosinus TP3 = {eng.N} (tous les docs)")
        print("Rank | DocID | Score | Document")
        for r, d, s in bm25_search(q, eng.index, eng.doc_len, eng.avgdl, eng.N):
            print(f"{r:>4} | {d} | {s:.4f} | {docs[d][:60]}...")

COURS = {"D1": "information retrieval systems", "D2": "information retrieval models vector",
         "D3": "boolean retrieval model", "D4": "vector space model information"}
ATTENDU = {"D3": 1.1150, "D4": 0.9919, "D1": 0.7576, "D2": 0.6740}

def test_ex4(verbose=True):
    idx = construire_index_enrichi(COURS, raw_preprocess)
    dl, avgdl = construire_stats(COURS, raw_preprocess); N = len(COURS)
    assert N == 4 and abs(avgdl - 3.5) < 1e-9
    res = bm25_search("information retrieval model", idx, dl, avgdl, N, k=4, prep=raw_preprocess)
    for _, d, s in res:
        assert abs(s - ATTENDU[d]) < 1e-3, (d, s, ATTENDU[d])
    assert [d for _, d, _ in res] == ["D3", "D4", "D1", "D2"]
    if verbose:
        for r, d, s in res: print(f"{d}  {s:.4f}  rang {r}")
        K = 1.2 * (1 - 0.75 + 0.75 * dl["D3"] / avgdl)
        print(f"\nDétail D3 : avgdl={avgdl}, K_D={K:.4f}")
        for t in ("information", "retrieval", "model"):
            if t in idx and "D3" in idx[t]["postings"]:
                tf = idx[t]["postings"]["D3"]["tf"]; idf = idf_bm25(t, idx, N)
                print(f"  {t:<12} IDF={idf:.4f}  contribution={idf * tf * 2.2 / (tf + K):.4f}")
    print("Test ex. 4 : OK")
    return idx, dl, avgdl, N

def ex4_rank_bm25():
    idx, dl, avgdl, N = test_ex4(verbose=True)
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        print("pip install rank_bm25 pour la comparaison"); return
    ids = list(COURS)
    bm = BM25Okapi([COURS[d].split() for d in ids], k1=1.2, b=0.75)
    sc = bm.get_scores("information retrieval model".split())
    for d, s in zip(ids, sc): print(f"rank_bm25 {d}: {s:.4f}")
    print("Écarts : rank_bm25 utilise IDF = ln((N-df+0.5)/(df+0.5)) avec un plancher "
          "epsilon*idf_moyen quand l'IDF est négatif (pas la variante Lucene).")

# ---- Ex. 5 & 6 : corpus enrichi
FILL = "zeta"
def doc_blockchain(tf, longueur):
    return " ".join(["blockchain"] * tf + [FILL] * (longueur - tf))

def corpus_etendu(docs):
    d = dict(docs)
    for tf in (1, 3, 10):
        d[f"BC{tf:02d}"] = doc_blockchain(tf, 30)           # même longueur : 30
    d["COURT"] = doc_blockchain(3, 6)                       # ~6 termes
    d["LONG"] = doc_blockchain(3, 60)                       # ~60 termes
    return d

def ex5(docs, show=False):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = corpus_etendu(docs); eng = Moteur(d)
    print(f"{'k1':>5} | " + " | ".join(f"TFsat BC{t:02d}" for t in (1, 3, 10)) + " | scores")
    for k1 in (0, 0.5, 1.2, 2, 10):
        row, scs = [], []
        s, _ = bm25_scores({"blockchain": 1}, eng.index, eng.doc_len, eng.avgdl, eng.N, k1, 0.75)
        for tf in (1, 3, 10):
            K = k1 * (1 - 0.75 + 0.75 * eng.doc_len[f"BC{tf:02d}"] / eng.avgdl)
            row.append(tf * (k1 + 1) / (tf + K) if (tf + K) else float("nan")); scs.append(s[f"BC{tf:02d}"])
        print(f"{k1:>5} | " + " | ".join(f"{x:>10.4f}" for x in row) + " | " +
              " ".join(f"{x:.4f}" for x in scs))
    # courbes (|D| = avgdl => K_D = k1)
    tfs = [i / 2 for i in range(0, 61)]
    plt.figure(figsize=(8, 5))
    for k1, c in zip((0.5, 1.2, 2, 10), "bgrm"):
        plt.plot(tfs, [t * (k1 + 1) / (t + k1) for t in tfs], c, label=f"k1={k1}")
        plt.axhline(k1 + 1, color=c, ls=":")
    plt.plot(tfs, [1 + math.log10(t) if t > 0 else 0 for t in tfs], "k--", label="TF brut TP3 (1+log10 tf)")
    plt.xlabel("tf"); plt.ylabel("composante TF"); plt.legend(); plt.title("Saturation du TF (b=0.75, |D|=avgdl)")
    plt.savefig("ex5_saturation.png", dpi=150)
    if show: plt.show()
    print("Graphique : ex5_saturation.png")

def ex6(docs, show=False):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = corpus_etendu(docs); eng = Moteur(d); k1 = 1.2
    bs, rhos = (0, 0.25, 0.5, 0.75, 1), []
    print(f"|court|={eng.doc_len['COURT']} |long|={eng.doc_len['LONG']} avgdl={eng.avgdl:.2f}")
    for b in bs:
        s, _ = bm25_scores({"blockchain": 1}, eng.index, eng.doc_len, eng.avgdl, eng.N, k1, b)
        out = []
        for n in ("COURT", "LONG"):
            K = k1 * (1 - b + b * eng.doc_len[n] / eng.avgdl)
            out.append(f"K={K:.3f} TF={3 * (k1 + 1) / (3 + K):.3f} score={s[n]:.4f}")
        rhos.append(s["COURT"] / s["LONG"])
        print(f"b={b:<5}| court: {out[0]} | long: {out[1]} | rho={rhos[-1]:.3f}")
    plt.figure(); plt.plot(bs, rhos, "o-"); plt.axhline(1, ls=":")
    plt.xlabel("b"); plt.ylabel("rho(b) = score court / score long"); plt.savefig("ex6_rho.png", dpi=150)
    print("Graphique : ex6_rho.png")

def ex7(docs, queries, qids=None):
    eng = Moteur(docs)
    try:
        from scipy.stats import spearmanr
    except ImportError:
        spearmanr = None
    for qid, q in queries.items():
        tf_ = eng.scored(q, "tfidf"); bm = eng.scored(q, "bm25")
        print(f"\nQuery > {q}\nRank | TF-IDF cosinus | BM25 (k1=1.2, b=0.75)\n-----+-----------------+----------------------")
        for i in range(5):
            a = f"{tf_[i][0]} {tf_[i][1]:.4f}" if i < len(tf_) else "-"
            c = f"{bm[i][0]} {bm[i][1]:.4f}" if i < len(bm) else "-"
            print(f"{i + 1:>4} | {a:<15} | {c}")
        common = {d for d, _ in tf_[:5]} & {d for d, _ in bm[:5]}
        # classements complets sur la collection : les non-retrouvés sont ex aequo en fin
        def full(r):
            pos = {d: i + 1 for i, (d, _) in enumerate(r)}; last = (len(r) + 1 + len(docs)) / 2
            return [pos.get(d, last) for d in docs]
        r1, r2 = full(tf_), full(bm)
        if spearmanr:
            rho = spearmanr(r1, r2).correlation
        else:
            n = len(docs); rho = 1 - 6 * sum((a - b) ** 2 for a, b in zip(r1, r2)) / (n * (n * n - 1))
        move = max(docs, key=lambda d: abs(r1[list(docs).index(d)] - r2[list(docs).index(d)]))
        print(f"communs top-5 : {len(common)} | Spearman = {rho:.3f} | doc au plus grand changement de rang : {move} "
              f"(|D|={eng.doc_len[move]})")

def ex8_gabarit():
    print("Crée à la main (en lisant les documents) queries.tsv (QueryID<TAB>texte) et qrels.tsv "
          "(QueryID<TAB>DocID<TAB>Grade), >= 8 requêtes, AVANT de lancer les modèles.")

def ex9(docs, queries, qrels):
    test_metriques()
    eng = Moteur(docs)
    print(f"\n{'Modèle':<22}{'P@5':>8}{'R@5':>8}{'MAP':>8}{'nDCG@5':>9}")
    for nom, m in (("Booléen AND", "bool"), ("TF-IDF + cosinus", "tfidf"), ("BM25 (1.2 ; 0.75)", "bm25")):
        p, r, ap, nd = evaluer(eng, queries, qrels, m)
        print(f"{nom:<22}{p:>8.4f}{r:>8.4f}{ap:>8.4f}{nd:>9.4f}")
    print("\nPar requête (AP) : requêtes où TF-IDF > BM25")
    for q in queries:
        if q in qrels:
            a = average_precision(eng.ranking(queries[q], "tfidf"), qrels[q])
            b_ = average_precision(eng.ranking(queries[q], "bm25"), qrels[q])
            print(f"  {q}: TF-IDF={a:.3f} BM25={b_:.3f}" + ("  <== TF-IDF bat BM25" if a > b_ else ""))
    print("Note : pour le booléen AND, l'ordre est celui des DocID.")

K1S, BS = (0.5, 0.8, 1.2, 1.6, 2.0), (0, 0.25, 0.5, 0.75, 1)

def ex10(docs, queries, qrels):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    eng = Moteur(docs); qids = [q for q in queries if q in qrels]
    grid = [[evaluer(eng, queries, qrels, "bm25", 5, k1, b, qids)[2] for b in BS] for k1 in K1S]
    for k1, row in zip(K1S, grid): print(f"k1={k1:<4}" + " ".join(f"{x:.4f}" for x in row))
    plt.figure(); plt.imshow(grid, cmap="viridis")
    plt.xticks(range(5), BS); plt.yticks(range(5), K1S); plt.colorbar(label="MAP")
    for i in range(5):
        for j in range(5): plt.text(j, i, f"{grid[i][j]:.2f}", ha="center", color="w", fontsize=8)
    plt.xlabel("b"); plt.ylabel("k1"); plt.savefig("ex10_heatmap.png", dpi=150)
    print("Graphique : ex10_heatmap.png")
    # apprentissage / test
    app, test = qids[:5], qids[5:8]
    best = max(itertools.product(K1S, BS), key=lambda kb: evaluer(eng, queries, qrels, "bm25", 5, *kb, app)[2])
    print(f"\n{'Configuration':<22}{'MAP app.':>10}{'MAP test':>10}")
    for nom, (k1, b) in (("Défaut (1.2 ; 0.75)", (1.2, 0.75)), (f"Meilleur {best}", best)):
        print(f"{nom:<22}{evaluer(eng, queries, qrels, 'bm25', 5, k1, b, app)[2]:>10.4f}"
              f"{evaluer(eng, queries, qrels, 'bm25', 5, k1, b, test)[2]:>10.4f}")

def ex11(docs, queries, qrels, m=3, e=5, alpha=0.5, k1=1.2, b=0.75):
    eng = Moteur(docs)
    fwd = defaultdict(dict)                       # index direct reconstruit depuis l'index inversé
    for t, en in eng.index.items():
        for d, info in en["postings"].items(): fwd[d][t] = info["tf"]
    tot = [0.0, 0.0]; n = 0
    for qid, q in queries.items():
        if qid not in qrels: continue
        w0 = query_weights(q, eng.prep)
        s0, _ = bm25_scores(w0, eng.index, eng.doc_len, eng.avgdl, eng.N, k1, b)
        F = [d for d, _ in rank(s0, m)]
        cand = Counter()
        for d in F:
            for t, tf in fwd[d].items():
                if t not in w0:
                    cand[t] += (1 + math.log10(tf)) * math.log10(eng.N / eng.index[t]["df"])
        E = [t for t, _ in sorted(cand.items(), key=lambda x: (-x[1], x[0]))[:e]]
        w1 = dict(w0); w1.update({t: alpha for t in E})
        s1, _ = bm25_scores(w1, eng.index, eng.doc_len, eng.avgdl, eng.N, k1, b)
        a0 = average_precision([d for d, _ in rank(s0)], qrels[qid])
        a1 = average_precision([d for d, _ in rank(s1)], qrels[qid])
        tot[0] += a0; tot[1] += a1; n += 1
        print(f"{qid}: AP {a0:.3f} -> {a1:.3f} | termes ajoutés : {E}")
    print(f"MAP sans expansion = {tot[0] / n:.4f} | avec expansion = {tot[1] / n:.4f}")

def ex12(docs, queries, qrels):
    eng = Moteur(docs); model, k = "bm25", 5
    names = {"1": "tfidf", "2": "bm25", "3": "bool"}
    print("=" * 40 + "\n FIGL SEARCH ENGINE V3\n" + "=" * 40)
    print(f"Documents indexed : {eng.N}\nVocabulary size : {len(eng.index)}\navgdl : {eng.avgdl:.2f}")
    print("Model : [1] TF-IDF cosinus [2] BM25 [3] Booléen AND")
    print("Commandes : :model 2 :k 5 :params 1.2 0.75 :eval :quit\n" + "-" * 40)
    while True:
        try: line = input("Query > ").strip()
        except EOFError: break
        if not line: continue
        if line.startswith(":"):
            p = line.split()
            if p[0] == ":quit": break
            elif p[0] == ":model" and len(p) > 1 and p[1] in names: model = names[p[1]]
            elif p[0] == ":k" and len(p) > 1 and p[1] in ("3", "5", "10"): k = int(p[1])
            elif p[0] == ":params" and len(p) > 2: eng.k1, eng.b = float(p[1]), float(p[2])   # sans réindexer
            elif p[0] == ":eval":
                pr, _, ap, nd = evaluer(eng, queries, qrels, model, 5)
                print(f"[{model}] P@5={pr:.4f} MAP={ap:.4f} nDCG@5={nd:.4f}")
            else: print("commande inconnue")
            continue
        if model == "bm25":
            sc, _, ct = bm25_scores(query_weights(line), eng.index, eng.doc_len, eng.avgdl, eng.N,
                                    eng.k1, eng.b, detail=True)
            res = rank(sc, k)
            for i, (d, s) in enumerate(res, 1):
                print(f"{i}. {d} score = {s:.4f}\n   {docs[d][:70]}...")
                print("   [" + " | ".join(f"{t}: {c:.2f}" for t, c in ct[d].items()) + "]")
        else:
            res = eng.scored(line, model)[:k]
            for i, (d, s) in enumerate(res, 1): print(f"{i}. {d} score = {s:.4f}\n   {docs[d][:70]}...")
        if not res: print("(aucun résultat)")

# ----------------------------------------------------------------------------
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "tests"
    if cmd == "tests":
        test_ex4(); test_metriques(); sys.exit()
    if cmd == "ex4":
        ex4_rank_bm25(); sys.exit()
    docs = load_documents()
    need_q = cmd in ("ex3", "ex7", "ex9", "ex10", "ex11", "ex12", "all")
    queries = load_queries() if need_q else {}
    qrels = load_qrels() if cmd in ("ex9", "ex10", "ex11", "ex12", "all") else {}
    runs = {"ex1": lambda: ex1(docs), "ex2": lambda: ex2(docs), "ex3": lambda: ex3(docs, queries),
            "ex5": lambda: ex5(docs), "ex6": lambda: ex6(docs), "ex7": lambda: ex7(docs, queries),
            "ex8": ex8_gabarit, "ex9": lambda: ex9(docs, queries, qrels),
            "ex10": lambda: ex10(docs, queries, qrels), "ex11": lambda: ex11(docs, queries, qrels),
            "ex12": lambda: ex12(docs, queries, qrels)}
    if cmd == "all":
        test_ex4(); test_metriques()
        for c in ("ex1", "ex2", "ex3", "ex5", "ex6", "ex7", "ex9", "ex10", "ex11"):
            print(f"\n######## {c} ########"); runs[c]()
    else:
        runs[cmd]()
