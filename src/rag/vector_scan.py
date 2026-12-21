"""Exact scoped top k for live SQLite rows or immutable verified blocks. NumPy is optional."""
from heapq import nlargest
from itertools import islice
import math


def scalar_dot(q, vector):
    dot = getattr(math, "sumprod", None)
    score = dot(q, vector) if dot else sum(a*b for a,b in zip(q,vector))
    if not math.isfinite(score):
        raise ValueError("non-finite stored vector")
    return score


def blocks(rows, dim, np):
    rows = iter(rows)
    size = max(1,min(4096,4*1024**2//(4*dim)))
    while batch := list(islice(rows,size)):
        if any(len(blob)!=4*dim for _,blob in batch):
            raise ValueError("query dimension differs from stored vectors")
        ids = np.fromiter((cid for cid,_ in batch),dtype=np.int64,count=len(batch))
        matrix = np.frombuffer(b"".join(blob for _,blob in batch),dtype="=f4").reshape(-1,dim)
        bound = max(float(matrix.max()),-float(matrix.min()))
        if not math.isfinite(bound):
            raise ValueError("non-finite stored vector")
        ids.flags.writeable = False
        yield ids,matrix,bound


def score_blocks(parts,q,k,np):
    """Rank each block conservatively; final scores and tie order are scalar-exact."""
    if k<=0:
        return []
    query = np.frombuffer(q,dtype="=f4")
    dim = len(q)
    eps = dim * 2.0**-52
    qmax = max(float(query.max()),-float(query.min()))
    best = []
    for ids,matrix,bound in parts:
        approx = np.einsum("ij,j->i",matrix,query,dtype=np.float64,optimize=False)
        if not np.isfinite(approx).all():
            raise ValueError("non-finite stored vector")
        # Using the previous global kth exact score tightens later block lookups.
        # Binary32 products are exactly representable in binary64; the conservative
        # roundoff envelope covers both approximate and reference accumulation.
        delta = 4*dim*bound*qmax*eps
        cut = best[-1][1] if len(best)==k else -math.inf
        if len(ids)>k and eps<.5:
            cut = max(cut, float(np.partition(approx,len(ids)-k)[len(ids)-k]))
        inds = range(len(ids)) if eps>=.5 else np.flatnonzero(approx>=cut-delta)
        best.extend((int(ids[i]),scalar_dot(q,memoryview(matrix[i]))) for i in inds)
        best = nlargest(k,best,key=lambda pair:(pair[1],-pair[0]))
    return best


def exact_topk(rows,q,k,np=None):
    if k<=0:
        return []
    if np is not None:
        return score_blocks(blocks(rows,len(q),np),q,k,np)
    def scores():
        for cid,blob in rows:
            if len(blob)!=4*len(q):
                raise ValueError("query dimension differs from stored vectors")
            yield cid,scalar_dot(q,memoryview(blob).cast("f"))
    return nlargest(k,scores(),key=lambda pair:(pair[1],-pair[0]))
