import argparse
import os
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from mpi4py import MPI

from intel_metrics import metrics, FIELDS

pa.set_cpu_count(1)                      # one thread per MPI rank
STAT_COLS = FIELDS + ["voted_up"]
GENRE_DROP = {"Early Access"}            # release status, not a genre


def score_part(path):
    df = pq.read_table(path, columns=["appid", "game_name", "genres",
                                      "voted_up", "review"]).to_pandas()
    m = pd.DataFrame([metrics(t) for t in df["review"]], columns=FIELDS)
    df = df.drop(columns=["review"]).reset_index(drop=True)
    return pd.concat([df, m], axis=1)


def explode_genres(df):
    def clean(s):
        if not isinstance(s, str):
            return ["Unknown"]
        g = [x.strip() for x in s.split(",") if x.strip() and x.strip() not in GENRE_DROP]
        return g or ["Unknown"]
    out = df.copy()
    out["genre"] = out["genres"].map(clean)
    return out.explode("genre").reset_index(drop=True)


def partial_stats(df, key):
    """count, sum and sum of squares per group, so partial results can be added up."""
    cols = {"n_reviews": np.ones(len(df))}
    for c in STAT_COLS:
        x = df[c].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        x0 = np.where(ok, x, 0.0)
        cols[c + "__n"] = ok.astype(float)
        cols[c + "__s"] = x0
        cols[c + "__ss"] = x0 * x0
    tmp = pd.DataFrame(cols)
    tmp[key] = df[key].to_numpy()
    return tmp.groupby(key).sum()


def merge(frames):
    frames = [f for f in frames if f is not None and len(f)]
    return pd.concat(frames).groupby(level=0).sum() if frames else None


def merge_first(frames):
    frames = [f for f in frames if f is not None and len(f)]
    return pd.concat(frames).groupby(level=0).first() if frames else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partlist", default="partlist.txt")
    ap.add_argument("--nparts", type=int, default=0)      # 0 = all parts
    ap.add_argument("--sample", type=float, default=0.005)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    parts = [l.strip() for l in open(a.partlist) if l.strip()]
    if a.nparts > 0:
        parts = parts[:a.nparts]
    mine = parts[rank::size]             # rank r takes parts r, r+size, r+2*size, ...

    comm.Barrier()
    t0 = MPI.Wtime()

    genre_stats, game_stats, game_info, samples = [], [], [], []
    n_rev = 0
    for p in mine:
        df = score_part(p)
        n_rev += len(df)
        game_stats.append(partial_stats(df, "appid"))
        genre_stats.append(partial_stats(explode_genres(df), "genre"))
        game_info.append(df.groupby("appid")[["game_name", "genres"]].first())
        samples.append(df.sample(frac=a.sample, random_state=1))

    t_local = MPI.Wtime() - t0

    g_all = comm.gather(merge(genre_stats), root=0)
    p_all = comm.gather(merge(game_stats), root=0)
    i_all = comm.gather(merge_first(game_info), root=0)
    s_all = comm.gather(pd.concat(samples) if samples else None, root=0)
    n_total = comm.reduce(n_rev, op=MPI.SUM, root=0)
    t_max = comm.reduce(t_local, op=MPI.MAX, root=0)    # slowest rank = parallel runtime

    if rank == 0:
        os.makedirs(a.out, exist_ok=True)
        merge(g_all).to_csv(f"{a.out}/{a.tag}_genre_stats.csv")
        merge(p_all).to_csv(f"{a.out}/{a.tag}_game_stats.csv")
        merge_first(i_all).to_csv(f"{a.out}/{a.tag}_game_info.csv")
        pd.concat([s for s in s_all if s is not None]).to_parquet(
            f"{a.out}/{a.tag}_sample.parquet", index=False)
        row = pd.DataFrame([{
            "tag": a.tag, "ranks": size,
            "nodes": os.environ.get("SLURM_JOB_NUM_NODES", "1"),
            "parts": len(parts), "reviews": n_total,
            "seconds": round(t_max, 2),
            "reviews_per_sec": round(n_total / t_max, 1)}])
        bench = f"{a.out}/benchmark.csv"
        row.to_csv(bench, mode="a", header=not os.path.exists(bench), index=False)
        print(row.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
