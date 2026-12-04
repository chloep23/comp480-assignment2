import hashlib
import random
import re

NUM_PERM = 128
SHINGLE_SIZE = 3
SEED = 480
PRIME = (1 << 61) - 1         
MAX_HASH = PRIME             

_rng = random.Random(SEED)
_A = [_rng.randrange(1, PRIME) for _ in range(NUM_PERM)]
_B = [_rng.randrange(0, PRIME) for _ in range(NUM_PERM)]

_WORD = re.compile(r"[a-z0-9]+(?:[-_.:/][a-z0-9]+)*")


def words(text):
    return _WORD.findall(text.lower())


def shingles(text, k=SHINGLE_SIZE):
    """The set of k-word shingles; a text shorter than k words is one shingle."""
    tokens = words(text)
    if len(tokens) <= k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def _base_hash(shingle):
    """A stable 64-bit hash of one shingle (Python's hash() is salted per process)."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")


def signature_of_set(items):
    """MinHash signature of a set of strings: per hash function, the minimum value."""
    if not items:
        return [MAX_HASH] * NUM_PERM
    xs = [_base_hash(item) for item in items]
    return [min((a * x + b) % PRIME for x in xs) for a, b in zip(_A, _B)]


def signature(text):
    return signature_of_set(shingles(text))


def similarity(sig_a, sig_b):
    """Estimated Jaccard: the fraction of matching components."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def jaccard(set_a, set_b):
    """Exact Jaccard, for testing the estimate and for small final checks."""
    if not set_a and not set_b:
        return 1.0
    return len(set_a & set_b) / len(set_a | set_b)


class LSH:
    """Banded LSH over MinHash signatures."""

    def __init__(self, bands=32):
        if NUM_PERM % bands:
            raise ValueError("bands must divide %d" % NUM_PERM)
        self.bands, self.rows = bands, NUM_PERM // bands
        self.tables = [{} for _ in range(bands)]

    def _keys(self, sig):
        for i in range(self.bands):
            yield i, tuple(sig[i * self.rows:(i + 1) * self.rows])

    def add(self, key, sig):
        for i, band in self._keys(sig):
            self.tables[i].setdefault(band, []).append(key)

    def candidates(self, sig):
        found = {}  # a dict keeps insertion order and dedupes in O(1)
        for i, band in self._keys(sig):
            for key in self.tables[i].get(band, ()):
                found[key] = True
        return list(found)

    def threshold(self):
        """Approximate Jaccard at which a pair becomes a candidate half the time."""
        return (1 / self.bands) ** (1 / self.rows)


class MinHashIndex:
    """Signatures + LSH: add texts under keys, query for similar ones."""

    def __init__(self, bands=32):
        self.lsh = LSH(bands)
        self.sigs = {}

    def __len__(self):
        return len(self.sigs)

    def add(self, key, text=None, sig=None):
        sig = sig if sig is not None else signature(text)
        self.sigs[key] = sig
        self.lsh.add(key, sig)
        return sig

    def query(self, text=None, sig=None, min_sim=0.0):
        """[(estimated_similarity, key)] for LSH candidates >= min_sim, best first."""
        sig = sig if sig is not None else signature(text)
        scored = [(similarity(sig, self.sigs[key]), key) for key in self.lsh.candidates(sig)]
        return sorted((s for s in scored if s[0] >= min_sim), key=lambda s: -s[0])
