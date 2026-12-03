#!/usr/bin/env python3
"""Per-question nDCG@10 and paired stratified bootstrap intervals, from the released raw files.

Usage:  python per_question_bootstrap.py <path to clone of Savirinc/toolret-open-weights> <path to main.tex> <out dir>

It reuses the clone's own functions (load_labels, ndcg10) by import, so the per-question score is computed by the
same code that makes the paper's tables. Nothing in the clone is written.

Outputs in <out dir>:
  per_question_ndcg.npz   pipeline nDCG@10 per question, shape (6 settings, 4 systems, 7961), plus stage scores
  bootstrap.json          point values, differences, 95% percentile intervals, checks against the paper's tables
"""
import gzip, json, os, re, sys
import numpy as np

sys.dont_write_bytecode = True
CLONE, TEX, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, CLONE)
import rescore_trained as R  # the clone's script; main() is not run on import

SEED, B = 20261203, 10000
SETTINGS = R.SETTINGS  # six (label, folder suffix, stage-1 file)
SYSTEMS = R.SYSTEMS    # released, trained embedder, trained reranker, trained both
SYS_NAMES = ["Neither", "Embedder", "Reranker", "Both"]
STAGES = [("BM25", "words"), ("Dense", "dense"), ("Fused", "fused")]


def score_all():
    queries = [json.loads(l) for l in open(os.path.join(CLONE, "order/query-order.jsonl"))]
    ids = [l.rstrip("\n") for l in open(os.path.join(CLONE, "order/corpus-order.txt"))]
    tasks = sorted({q["task"] for q in queries})
    labels = R.load_labels(tasks)
    n = len(queries)
    pipe = np.zeros((len(SETTINGS), len(SYSTEMS), n))
    stage = np.zeros((len(SETTINGS), len(STAGES), n))  # released system only
    for si, (label, suffix, stage1) in enumerate(SETTINGS):
        for yi, (system, prefix) in enumerate(SYSTEMS):
            folder = os.path.join(CLONE, prefix + suffix)
            z = np.load(os.path.join(folder, "rr-scores.npz"))
            sc = {(int(q), int(d)): float(l) for q, d, l in zip(z["q"], z["d"], z["l"])}
            cand = json.load(gzip.open(os.path.join(folder, stage1)))
            assert len(cand) == n
            for k, (q, c) in enumerate(zip(queries, cand)):
                rel = labels[q["task"]].get(q["id"], {})
                f = (c.get("fused") or [])[:60]
                pipe[si, yi, k] = R.ndcg10(sorted(f, key=lambda i: -sc[(k, i)]), rel, ids) if f else 0.0
                if yi == 0:
                    for gi, (_, key) in enumerate(STAGES):
                        lst = c.get(key) or []
                        stage[si, gi, k] = R.ndcg10(lst, rel, ids) if lst else 0.0
            print("scored", label, "|", system, flush=True)
    return queries, pipe, stage


def groups(queries, keep, cats, by_category):
    """-> list of (weight, index array) per subset. Statistic = sum_t weight_t * mean(values[idx_t])."""
    by_task = {}
    for k, q in enumerate(queries):
        if keep[k]:
            by_task.setdefault(q["task"], []).append(k)
    if by_category:   # mean of subset means inside each category, then over the categories present
        ncat = {}
        for t in by_task:
            ncat[cats[t]] = ncat.get(cats[t], 0) + 1
        w = {t: 1.0 / (len(ncat) * ncat[cats[t]]) for t in by_task}
    else:             # plain mean over the subsets
        w = {t: 1.0 / len(by_task) for t in by_task}
    return [(w[t], np.array(ix)) for t, ix in sorted(by_task.items())]


def point(vals, grp):
    """vals: (..., n questions). -> (...,) statistic on the 0-100 scale."""
    return 100 * sum(w * vals[..., ix].mean(axis=-1) for w, ix in grp)


def boot(vals, grp, rng):
    """vals: (m, n questions). Same resampled questions for every row (paired). -> (B, m)."""
    out = np.zeros((B, vals.shape[0]))
    for w, ix in grp:                       # stratified: resample questions inside each subset
        nt = len(ix)
        counts = rng.multinomial(nt, np.full(nt, 1.0 / nt), size=B)   # (B, nt) = draws with replacement
        out += w * (counts @ vals[:, ix].T) / nt
    return 100 * out


def paper_tables():
    """Read the printed values of tab:stages, tab:ood, tab:id, tab:full from main.tex."""
    tex = open(TEX).read()
    out = {}
    for lab in ("stages", "ood", "id", "full"):
        end = tex.index("\\label{tab:%s}" % lab)
        body = tex[tex.rindex("\\begin{tabular}", 0, end):end]
        rows = []
        for line in body.split("\n"):
            if line.startswith(("Question alone", "With instruction")):
                cells = [re.sub(r"\\textbf\{([^}]*)\}", r"\1", c).replace("\\\\", "").strip() for c in line.split("&")]
                rows.append([float(c) for c in cells[2:]])
        assert len(rows) == 6, (lab, len(rows))
        out[lab] = rows
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    queries, pipe, stage = score_all()
    cats = json.load(open(os.path.join(CLONE, "scripts/toolret-categories.json")))
    dropped = set(json.load(open(os.path.join(CLONE, "slices/dedup-test-matched.json"))))
    kept = [q["id"] not in dropped for q in queries]
    ood = [k and q["task"] not in R.IN_DOMAIN for k, q in zip(kept, queries)]
    ind = [k and q["task"] in R.IN_DOMAIN for k, q in zip(kept, queries)]
    full = [True] * len(queries)
    np.savez_compressed(os.path.join(OUT, "per_question_ndcg.npz"), pipeline=pipe, stage_released=stage,
                        query_ids=np.array([q["id"] for q in queries]), tasks=np.array([q["task"] for q in queries]),
                        settings=np.array([s[0] for s in SETTINGS]), systems=np.array(SYS_NAMES),
                        stages=np.array([s[0] for s in STAGES]), out_of_domain=np.array(ood), in_domain=np.array(ind))
    paper = paper_tables()
    labels = [s[0] for s in SETTINGS]
    res = {"seed": SEED, "resamples": B, "settings": labels, "systems": SYS_NAMES,
           "n": {"out_of_domain": int(sum(ood)), "in_domain": int(sum(ind)), "full": len(queries)}}

    flat = pipe.reshape(-1, pipe.shape[-1])            # (24, n): setting-major, system-minor
    for name, keep, bycat, tab in (("out_of_domain", ood, True, "ood"), ("in_domain", ind, False, "id")):
        grp = groups(queries, keep, cats, bycat)
        rng = np.random.default_rng(SEED)              # one generator per slice, same fixed seed
        pt = point(pipe, grp)                          # (6, 4)
        bs = boot(flat, grp, rng).reshape(B, len(SETTINGS), len(SYSTEMS))
        rows = []
        for si, lab in enumerate(labels):
            pv = paper[tab][si][2:]                    # Neither, Embedder, Reranker, Both (after the 2 embedder-alone cols)
            for yi in (1, 2, 3):
                d = float(pt[si, yi] - pt[si, 0])
                lo, hi = np.percentile(bs[:, si, yi] - bs[:, si, 0], [2.5, 97.5])
                pd = round(pv[yi] - pv[0], 2)
                rows.append({"setting": lab, "system": SYS_NAMES[yi], "neither": float(pt[si, 0]), "system_score": float(pt[si, yi]),
                             "diff": d, "lo": float(lo), "hi": float(hi), "excludes_zero": bool(lo > 0 or hi < 0),
                             "paper_neither": pv[0], "paper_system": pv[yi], "paper_diff": pd,
                             "diff_minus_paper_diff": d - pd, "diff_ok": bool(abs(d - pd) <= 0.02 + 1e-9),
                             "scores_ok": bool(abs(pt[si, 0] - pv[0]) < 0.005 + 1e-9 and abs(pt[si, yi] - pv[yi]) < 0.005 + 1e-9)})
        res[name] = {"subsets": len(grp), "rows": rows}

    grp = groups(queries, full, cats, True)
    rng = np.random.default_rng(SEED)
    pt = point(pipe[:, 0, :], grp)
    bs = boot(pipe[:, 0, :], grp, rng)
    res["headline"] = []
    for si, lab in enumerate(labels):
        lo, hi = np.percentile(bs[:, si], [2.5, 97.5])
        res["headline"].append({"setting": lab, "score": float(pt[si]), "lo": float(lo), "hi": float(hi),
                                "paper": paper["stages"][si][3], "ok": bool(abs(pt[si] - paper["stages"][si][3]) < 0.005 + 1e-9)})
    # stage means (BM25, dense, fused) on all questions, for the stage figure cross-check
    st = point(stage, grp)
    res["stages"] = [{"setting": lab, "BM25": float(st[si, 0]), "Dense": float(st[si, 1]), "Fused": float(st[si, 2]),
                      "Fused + reranker": float(pt[si]), "paper": paper["stages"][si]} for si, lab in enumerate(labels)]
    res["paper_tables"] = paper
    json.dump(res, open(os.path.join(OUT, "bootstrap.json"), "w"), indent=1)

    for name in ("out_of_domain", "in_domain"):
        print(f"\n{name}  (n={res['n'][name]}, subsets={res[name]['subsets']})")
        for r in res[name]["rows"]:
            print(f"{r['setting']:38} {r['system']:9} diff {r['diff']:+6.2f}  [{r['lo']:+6.2f}, {r['hi']:+6.2f}]  "
                  f"excl0={'yes' if r['excludes_zero'] else 'no ':3} paper diff {r['paper_diff']:+6.2f} "
                  f"{'ok' if r['diff_ok'] else 'MISMATCH'} {'' if r['scores_ok'] else 'SCORE MISMATCH'}")
    print("\nheadline (all 7,961)")
    for r in res["headline"]:
        print(f"{r['setting']:38} {r['score']:6.2f} [{r['lo']:6.2f}, {r['hi']:6.2f}] paper {r['paper']:.2f} {'ok' if r['ok'] else 'MISMATCH'}")
    for r in res["stages"]:
        print(r["setting"], [round(r[k], 2) for k in ("BM25", "Dense", "Fused", "Fused + reranker")], r["paper"])


if __name__ == "__main__":
    main()
