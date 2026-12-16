#!/usr/bin/env python3
import argparse, os, re, math, random, time
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
URL = re.compile(r'https?://\S+|www\.\S+', re.I)
NAN = float('nan')

def init(mode, academic):
    global freq, vader, lexicon, tool
    if mode == 'vocabulary':
        from wordfreq import zipf_frequency
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        freq = lru_cache(maxsize=100000)(lambda w: zipf_frequency(w, 'en'))
        vader = SentimentIntensityAnalyzer()
        lexicon = academic

def mtld(words):
    if len(words) < 50: return NAN
    def direction(seq):
        types, n, factors = set(), 0, 0.0
        for w in seq:
            types.add(w); n += 1
            if len(types)/n <= .72:
                factors += 1; types.clear(); n = 0
        if n: factors += (1-len(types)/n)/.28
        return len(words)/factors if factors else NAN
    return (direction(words)+direction(reversed(words)))/2

def vocabulary(text):
    clean = URL.sub(' ', text)
    words = [w.lower().replace('’', "'") for w in WORD.findall(clean)]
    n = len(words)
    scores = [freq(w) for w in words]
    known = [s for s in scores if s > 0]
    k = len(known)
    avg = sum(known)/k if k else NAN
    s = vader.polarity_scores(clean)
    return dict(word_count=n, recognized_word_count=k, average_word_zipf=avg,
        average_word_rarity=7-avg, rare_word_percentage=100*sum(x<3.5 for x in known)/k if k else NAN,
        very_rare_word_percentage=100*sum(x<2.5 for x in known)/k if k else NAN,
        unknown_word_percentage=100*(n-k)/n if n else NAN,
        academic_word_percentage=100*sum(w in lexicon for w in words)/n if n and lexicon is not None else NAN,
        lexical_diversity_mtld=mtld(words), long_word_percentage=100*sum(len(w.replace("'",''))>=8 for w in words)/n if n else NAN,
        text_sentiment_compound=s['compound'], text_sentiment_positive=s['pos'], text_sentiment_negative=s['neg'], text_sentiment_neutral=s['neu'],
        text_sentiment_intensity=abs(s['compound']), text_sentiment_category='positive' if s['compound']>=.05 else 'negative' if s['compound']<=-.05 else 'neutral')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode', choices=['vocabulary'], default='vocabulary')
    p.add_argument('--input',required=True); p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=int(os.getenv('SLURM_CPUS_PER_TASK','24')))
    p.add_argument('--chunksize',type=int,default=20000)
    p.add_argument('--sample-rate',type=float,default=1.0)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--academic-words')
    p.add_argument('--overwrite',action='store_true'); p.add_argument('--max-reviews',type=int,default=0)
    p.add_argument('--summary-dir',default='advanced_statistics')
    p.add_argument('--min-reviews',type=int,default=20)
    a=p.parse_args()
    stats=Statistics()
    if not 0<a.sample_rate<=1 or min(a.workers,a.chunksize)<1 or a.max_reviews<0: p.error('Invalid processing settings')
    out=Path(a.output); inp=Path(a.input)
    if out.resolve()==inp.resolve(): p.error('Input and output must differ')
    if out.exists() and not a.overwrite: p.error('Output exists; use --overwrite')
    out.parent.mkdir(parents=True,exist_ok=True)
    partial=out.with_name('partial_'+out.name)
    if partial.exists(): p.error(f'Remove or rename previous partial output: {partial}')
    academic=None
    if a.academic_words:
        academic={w.strip().lower() for w in Path(a.academic_words).read_text(encoding='utf-8-sig').splitlines() if w.strip() and not w.startswith('#')}
    cols=['appid','recommendationid','female_player_percentage','voted_up','language','review']
    rng=random.Random(a.seed); done=0; read=0; start=time.monotonic()
    fn=vocabulary
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(a.mode,academic)) as pool:
        for chunk in pd.read_csv(inp,usecols=cols,dtype={'appid':str,'recommendationid':str,'review':str},chunksize=a.chunksize,keep_default_na=False):
            read+=len(chunk)
            chunk=chunk.loc[chunk.language.str.strip().str.lower().isin(['english','en']) & chunk.review.str.strip().ne('')].copy()
            if a.sample_rate<1: chunk=chunk.loc[[rng.random()<a.sample_rate for _ in range(len(chunk))]]
            if a.max_reviews: chunk=chunk.iloc[:a.max_reviews-done]
            if chunk.empty: continue
            metrics=list(pool.map(fn,chunk.review,chunksize=250))
            result=pd.concat([chunk.drop(columns=['review','language']).reset_index(drop=True),pd.DataFrame(metrics)],axis=1)
            stats.update(result)
            result.to_csv(partial,index=False,mode='a',header=done==0, compression={'method':'gzip','compresslevel':1} if out.suffix=='.gz' else None)
            done+=len(result)
            print(f'Read {read:,} | analyzed {done:,} | {done/max(time.monotonic()-start,.001):.1f} reviews/s',flush=True)
            if a.max_reviews and done>=a.max_reviews: break
    if not done: raise RuntimeError('No eligible reviews')
    stats.finish(Path(a.summary_dir), a.min_reviews, done, read, time.monotonic()-start, a)
    partial.replace(out)
    print(f'COMPLETE: {out} ({done:,} reviews)',flush=True)

import numpy as np

class Statistics:
    def __init__(self):
        self.sums = self.counts = self.minimum = self.maximum = None
        self.moments = {}
        self.valid = 0

    def update(self, result):
        d = result.copy()
        x = 'female_player_percentage'
        d[x] = pd.to_numeric(d[x], errors='coerce')
        d = d.loc[d[x].between(0,100) & d.appid.str.strip().ne('')].copy()
        self.valid += len(d)
        if d.empty: return
        d['voted_up'] = pd.to_numeric(d.voted_up.astype(str).str.lower().replace({'true':'1','false':'0'}),errors='coerce')
        d.loc[~d.voted_up.isin([0,1]),'voted_up'] = np.nan
        for category in ('positive','negative','neutral'):
            d['sentiment_'+category+'_review'] = (d.text_sentiment_category == category).astype(float)
        d['review_count'] = 1
        cols = [c for c in d.columns if c not in ('appid','recommendationid','text_sentiment_category')]
        d[cols] = d[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        for c in cols:
            if c in (x,'review_count'): continue
            pair = d[[x,c]].dropna().to_numpy(dtype=float)
            u,v = pair.T
            m = np.array([len(u),u.sum(),v.sum(),u@u,v@v,u@v])
            self.moments[c] = self.moments.get(c,np.zeros(6))+m
        g = d.groupby('appid')[cols]
        sums,counts = g.sum(),g.count()
        lo,hi = d.groupby('appid')[x].min(),d.groupby('appid')[x].max()
        if self.sums is None:
            self.sums,self.counts,self.minimum,self.maximum = sums,counts,lo,hi
        else:
            self.sums=self.sums.add(sums,fill_value=0)
            self.counts=self.counts.add(counts,fill_value=0)
            self.minimum=pd.concat([self.minimum,lo],axis=1).min(axis=1)
            self.maximum=pd.concat([self.maximum,hi],axis=1).max(axis=1)

    def finish(self, out, minimum, done, read, elapsed, args):
        from scipy.stats import pearsonr,spearmanr
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        out.mkdir(parents=True,exist_ok=True)
        if self.sums is None: raise RuntimeError('No valid female-player percentages')
        x='female_player_percentage'
        games=self.sums/self.counts.replace(0,np.nan)
        games['review_count']=self.sums.review_count
        games=games.loc[(games.review_count>=minimum)&((self.maximum-self.minimum).abs()<1e-6)]
        games.to_csv(out/'game_level_summary.csv')
        features=[c for c in self.moments if games[c].notna().any()]
        games[[x]+features].describe().T.to_csv(out/'descriptive_statistics.csv')
        rows=[]
        for c,m in self.moments.items():
            pair=games[[x,c]].dropna()
            r=p=s=q=np.nan
            if len(pair)>=3 and pair[x].nunique()>1 and pair[c].nunique()>1:
                r,p=pearsonr(pair[x],pair[c]); s,q=spearmanr(pair[x],pair[c])
            n,a,b,aa,bb,ab=m
            vx=n*aa-a*a; vy=n*bb-b*b
            rr=np.clip((n*ab-a*b)/np.sqrt(vx*vy),-1,1) if n>1 and vx>0 and vy>0 else np.nan
            rows.append([c,len(pair),r,p,s,q,int(n),rr])
        res=pd.DataFrame(rows,columns=['feature','number_of_games','pearson_r','pearson_p','spearman_rho','spearman_p','number_of_reviews','review_pearson_r'])
        for method in ('pearson','spearman'):
            p=res[method+'_p'].dropna().sort_values(); res[method+'_q']=np.nan
            if len(p): res.loc[p.index,method+'_q']=np.minimum(1,np.minimum.accumulate((p.to_numpy()*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
        res=res.sort_values('pearson_r',key=lambda v:v.abs(),ascending=False)
        res.to_csv(out/'correlation_results.csv',index=False)
        bins=pd.cut(games[x],np.arange(0,110,10),include_lowest=True)
        grouped=games.groupby(bins,observed=True)
        summary=grouped[features].agg(['mean','median','std','count'])
        summary.columns=['_'.join(c) for c in summary.columns]
        summary['number_of_games']=grouped.size(); summary['number_of_reviews']=grouped.review_count.sum()
        summary.to_csv(out/'female_percentage_bin_summary.csv')
        report=f'ADVANCED STEAM LINGUISTIC ANALYSIS\nReviews read: {read:,}\nReviews analyzed: {done:,}\nReviews with valid game ID and percentage: {self.valid:,}\nEligible games: {len(games):,}\nMinimum reviews per game: {minimum}\nProcessing seconds: {elapsed:.1f}\nAcademic list: {args.academic_words or "Not supplied"}\nSample rate: {args.sample_rate}\nMaximum reviews: {args.max_reviews or "Unlimited"}\n\nGame-level correlations (exploratory; genre-derived estimates):\n'
        report+=res.round(5).to_string(index=False)+'\n\nReview correlations include all valid reviews, including games below the game-level threshold. Missing metrics are excluded pairwise. MTLD requires 50 tokens. VADER is not actual reviewer gender or recommendation.\n'
        (out/'statistical_summary.txt').write_text(report,encoding='utf-8')
        print(report,flush=True)
        ranked=res.dropna(subset=['pearson_r']).sort_values('pearson_r')
        if not ranked.empty:
            fig,ax=plt.subplots(figsize=(11, max(5,len(ranked)*.38)))
            ax.barh(ranked.feature.str.replace('_',' '),ranked.pearson_r); ax.axvline(0,color='black',lw=.8); ax.set_xlabel('Game-level Pearson r'); ax.set_title('Correlation with estimated female-player percentage'); fig.tight_layout(); fig.savefig(out/'female_percentage_correlations.png',dpi=250); plt.close(fig)
        matrix=games[[x]+features].corr(); matrix.to_csv(out/'correlation_matrix.csv')
        fig,ax=plt.subplots(figsize=(14,12)); im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu'); labels=matrix.columns.str.replace('_',' '); ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels,rotation=90,fontsize=8); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels,fontsize=8); fig.colorbar(im,ax=ax); fig.tight_layout(); fig.savefig(out/'correlation_heatmap.png',dpi=250); plt.close(fig)
        folder=out/'individual_graphs'; folder.mkdir(exist_ok=True)
        for c in features:
            pair=games[[x,c]].dropna()
            if pair.empty: continue
            fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(pair[x],pair[c],s=10,alpha=.2,label='Games'); means=grouped[[x,c]].mean().dropna(); ax.plot(means[x],means[c],marker='o',label='Bin means'); ax.set(xlabel='Estimated female-player percentage',ylabel=c.replace('_',' '),title=c.replace('_',' ').capitalize()); ax.legend(); fig.tight_layout(); fig.savefig(folder/(c+'.png'),dpi=200); plt.close(fig)

if __name__=='__main__': main()
