import os
import re
from collections import Counter
from functools import lru_cache
from wordfreq import zipf_frequency

URL = re.compile(r"https?://\S+")
TAG = re.compile(r"\[/?[A-Za-z0-9]+(?:=[^\]]*)?\]")    # Steam markup: [b], [h1], [url=...]
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
SENT = re.compile(r"[.!?\n]+")

MIN_WORDS = int(os.environ.get("MIN_WORDS", "25"))            # cutoff, same as the MATTR window
MIN_STOP = 0.15           # below this share of English stop words -> treated as non-English
MAX_SENT_FOR_FK = 40      # longer "sentences" mean no usable punctuation -> skip FK

STOP = frozenset("""a an the and or but if so of to in on at for with from by as about into than
then i me my we our you your he she it its they them their this that these those is am are was
were be been being do does did have has had not no yes can could will would should just very
really too also there here what which who when where why how all any more most some such only
own same it's i'm i've i'd i'll don't doesn't didn't can't won't isn't wasn't that's there's
you're they're we're""".split())

FIELDS = ["n_words", "avg_word_len", "avg_sent_len", "fk_grade",
          "uncommon_ratio", "oov_ratio", "mattr", "caps_ratio", "stop_ratio"]
UNCOMMON_ZIPF = 3.7       # 0 < zipf < 3.7: rarer than ~5 per million words
NAN = float("nan")
MATTR_WINDOW = int(os.environ.get("MATTR_WINDOW", "25"))


def clean(text):
    text = URL.sub(" ", text)
    text = TAG.sub(" ", text)
    return text.replace("\u2019", "'").replace("\u2018", "'")


@lru_cache(maxsize=500_000)
def zipf(w):
    return zipf_frequency(w, "en")


def syllables(w):
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)


def mattr(tokens, w=25):
    n = len(tokens)
    if n < w:
        return NAN
    c = Counter(tokens[:w]); uniq = len(c); total = uniq
    for i in range(w, n):
        out = tokens[i - w]
        c[out] -= 1
        if c[out] == 0:
            uniq -= 1
        inn = tokens[i]
        if c[inn] == 0:
            uniq += 1
        c[inn] += 1
        total += uniq
    return total / ((n - w + 1) * w)


def metrics(text):
    if not isinstance(text, str):
        return (0,) + (NAN,) * 8
    text = clean(text)
    words = WORD.findall(text)
    n = len(words)
    if n < MIN_WORDS:                                   # too short
        return (n,) + (NAN,) * 8
    low = [w.lower() for w in words]
    stop = sum(w in STOP for w in low) / n
    if stop < MIN_STOP:                                 # probably not English
        return (n,) + (NAN,) * 7 + (stop,)
    sents = max(sum(1 for s in SENT.split(text) if s.strip()), 1)
    avg_sent = n / sents
    syl = sum(syllables(w) for w in low)
    if avg_sent > MAX_SENT_FOR_FK:
        fk = NAN
    else:
        fk = min(max(0.39 * avg_sent + 11.8 * syl / n - 15.59, 0.0), 25.0)
    letters = [c for c in text if c.isalpha()]
    return (n,
            sum(map(len, words)) / n,
            avg_sent,
            fk,
            sum(0 < zipf(w) < UNCOMMON_ZIPF for w in low) / n,
            sum(zipf(w) == 0 for w in low) / n,
            mattr(low, MATTR_WINDOW),
            sum(c.isupper() for c in letters) / max(len(letters), 1),
            stop)
