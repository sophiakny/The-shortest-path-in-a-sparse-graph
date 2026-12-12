"""
"Breaking the Sorting Barrier for Directed Single-Source Shortest Paths"
"""

import heapq
import math
import random
import time
from bisect import bisect_left
from collections import deque, defaultdict

INF = float("inf")
# межа нескінченність
B_INF = (INF,)
_rng = random.Random(12345)


def to_constant_degree(adj):
    # кожну вершину замінюємо циклом нульових ребер (по вершині циклу на кожного сусіда),
    # тоді в кожної вершини не більше 2 вхідних і 2 вихідних ребер
    n = len(adj)
    best = {}
    for u in range(n):
        for v, w in adj[u]:
            if u != v and w < best.get((u, v), INF):
                best[(u, v)] = w

    nbrs = [[] for _ in range(n)]
    seen = [set() for _ in range(n)]
    for u, v in best:
        for a, b in ((u, v), (v, u)):
            if b not in seen[a]:
                seen[a].add(b)
                nbrs[a].append(b)

    new_adj, idx, rep = [], {}, [0] * n
    for v in range(n):
        if not nbrs[v]:
            rep[v] = len(new_adj)
            new_adj.append([])
            continue
        cycle = []
        for w in nbrs[v]:
            idx[(v, w)] = len(new_adj)
            cycle.append(len(new_adj))
            new_adj.append([])
        rep[v] = cycle[0]
        if len(cycle) > 1:
            for i, x in enumerate(cycle):
                new_adj[x].append((cycle[(i + 1) % len(cycle)], 0.0))
    for (u, v), w in best.items():
        new_adj[idx[(u, v)]].append((idx[(v, u)], w))
    return new_adj, rep


def select(values, k):
    # k-те найменше значення без повного сортування (quickselect)
    while True:
        if len(values) <= 8:
            return sorted(values)[k]
        pivot = _rng.choice(values)
        lo = [x for x in values if x < pivot]
        hi = [x for x in values if x > pivot]
        n_eq = len(values) - len(lo) - len(hi)
        if k < len(lo):
            values = lo
        elif k < len(lo) + n_eq:
            return pivot
        else:
            k -= len(lo) + n_eq
            values = hi


# stucture D
# Блок — це список [словник {вершина: значення}, межа].

def d_new(M, B):
    return {"M": M, "B": B, "D0": deque(), "D1": [[{}, B]], "ubs": [B],
            "where": {}, "value": {}}


def d_is_empty(D):
    return not D["value"]


def d_put(D, blk, a, b):
    blk[0][a] = b
    D["where"][a] = blk
    D["value"][a] = b


def d_delete(D, a):
    blk = D["where"].pop(a)
    del D["value"][a]
    del blk[0][a]
    # порожній блок D1 прибираємо разом з межею, але блок з межею B лишаємо завжди
    if blk[1] is not None and not blk[0] and blk[1] != D["B"]:
        i = bisect_left(D["ubs"], blk[1])
        del D["ubs"][i]
        del D["D1"][i]


def d_split(D, i):
    blk = D["D1"][i]
    vals = list(blk[0].values())
    med = select(vals, len(vals) // 2)
    lo, hi = [{}, None], [{}, blk[1]]
    for a, b in blk[0].items():
        d_put(D, lo if b < med else hi, a, b)
    lo[1] = max(lo[0].values())
    D["D1"][i:i + 1] = [lo, hi]
    D["ubs"].insert(i, lo[1])


def d_insert(D, a, b):
    old = D["value"].get(a)
    if old is not None:
        if old <= b:
            return
        d_delete(D, a)
    # перший блок D1, межа якого не менша за b
    i = bisect_left(D["ubs"], b)
    d_put(D, D["D1"][i], a, b)
    if len(D["D1"][i][0]) > D["M"]:
        d_split(D, i)


def d_split_by_medians(L, cap):
    if len(L) <= cap:
        return [L]
    med = select([b for _, b in L], len(L) // 2)
    lo = [p for p in L if p[1] < med]
    hi = [p for p in L if p[1] >= med]
    return d_split_by_medians(lo, cap) + d_split_by_medians(hi, cap)


def d_batch_prepend(D, pairs):
    best = {}
    for a, b in pairs:
        if a not in best or b < best[a]:
            best[a] = b
    L = []
    for a, b in best.items():
        old = D["value"].get(a)
        if old is not None:
            if old <= b:
                continue
            d_delete(D, a)
        L.append((a, b))
    if not L:
        return
    if len(L) <= D["M"]:
        pieces = [L]
    else:
        pieces = d_split_by_medians(L, (D["M"] + 1) // 2)
    # усі ці значення менші за вміст D, тому нові блоки просто стають першими
    for piece in reversed(pieces):
        blk = [{}, None]
        for a, b in piece:
            d_put(D, blk, a, b)
        D["D0"].appendleft(blk)


def d_pull(D):
    M = D["M"]
    S0, c0 = [], 0
    for blk in D["D0"]:
        if c0 >= M:
            break
        S0.append(blk)
        c0 += len(blk[0])
    S1, c1 = [], 0
    for blk in D["D1"]:
        if c1 >= M:
            break
        S1.append(blk)
        c1 += len(blk[0])

    # M найменших гарантовано лежать серед зібраних блоків
    cand = [(b, a) for blk in S0 + S1 for a, b in blk[0].items()]
    if len(cand) <= M:
        chosen = [a for _, a in cand]
    else:
        mth = select([b for b, _ in cand], M - 1)
        chosen = [a for b, a in cand if b <= mth]
    for a in chosen:
        d_delete(D, a)
    while D["D0"] and not D["D0"][0][0]:
        D["D0"].popleft()

    # межа = найменше значення, що лишилося; шукаємо завжди,
    # бо в D0 можуть лишатися блоки, навіть якщо зібрано рівно M
    x = D["B"]
    for seq in (D["D0"], D["D1"]):
        for blk in seq:
            if blk[0]:
                x = min(x, min(blk[0].values()))
                break
    return x, chosen


# BMSSP

def sssp(adj, s, constant_degree=True):
    if any(w < 0 for edges in adj for _, w in edges):
        raise ValueError("ваги ребер мають бути невід'ємними")
    if constant_degree:
        g, rep = to_constant_degree(adj)
    else:
        g, rep = adj, list(range(len(adj)))
    src = rep[s]

    n = len(g)
    dist = [INF] * n
    hops = [0] * n
    pred = [-1] * n
    dist[src], hops[src] = 0.0, 1
    lg = math.log2(n) if n > 1 else 0.0
    k = max(1, math.floor(lg ** (1 / 3)))
    t = max(1, math.floor(lg ** (2 / 3)))
    top = math.ceil(lg / t)

    # ключ шляху: довжина, кількість вершин, сама вершина, попередник
    # так у будь-яких двох шляхів різні ключі навіть за однакової довжини
    def key(v):
        return (dist[v], hops[v], v, pred[v])

    def cand(u, v, w):
        return (dist[u] + w, hops[u] + 1, v, u)

    def relax(u, v, w):
        dist[v] = dist[u] + w
        hops[v] = hops[u] + 1
        pred[v] = u

    def tree_size(root, children):
        stack, cnt = [root], 0
        while stack and cnt < k:
            u = stack.pop()
            cnt += 1
            stack.extend(children[u])
        return cnt

    def find_pivots(B, S):
        W = set(S)
        layer = set(S)
        # k раундів Беллмана–Форда від усіх вершин S одночасно
        for _ in range(k):
            new = set()
            for u in layer:
                for v, w in g[u]:
                    c = cand(u, v, w)
                    if c <= key(v):
                        relax(u, v, w)
                        if c < B:
                            new.add(v)
            W |= new
            # досягли забагато вершин: опорними стають усі вершини S
            if len(W) > k * len(S):
                return set(S), W
            layer = new

        # ліс F: ребро u→v, якщо v отримала свою відстань саме через u
        children, has_parent = defaultdict(list), set()
        for u in W:
            for v, w in g[u]:
                if v in W and v not in has_parent and key(v) == cand(u, v, w):
                    children[u].append(v)
                    has_parent.add(v)

        # опорні вершини: корені дерев F, у яких щонайменше k вершин
        P = {u for u in S if u not in has_parent and tree_size(u, children) >= k}
        return P, W

    def base_case(B, S):
        (x,) = S
        U0 = {x}
        H = [(key(x), x)]
        done = set()
        # маленька Дейкстра: зупиняємось, щойно знайшли k + 1 вершину
        while H and len(U0) < k + 1:
            ku, u = heapq.heappop(H)
            if ku != key(u) or u in done:
                continue
            done.add(u)
            U0.add(u)
            for v, w in g[u]:
                c = cand(u, v, w)
                if c <= key(v) and c < B:
                    relax(u, v, w)
                    heapq.heappush(H, (c, v))
        if len(U0) <= k:
            return B, U0
        # знайшли багато: відкидаємо найдальшу, решту доробить рівень вище
        Bp = max(key(v) for v in U0)
        return Bp, {v for v in U0 if key(v) < Bp}

    def bmssp(l, B, S):
        if l == 0:
            return base_case(B, S)
        P, W = find_pivots(B, S)
        D = d_new(2 ** ((l - 1) * t), B)
        for x in P:
            d_insert(D, x, key(x))
        Bp_i = min((key(x) for x in P), default=B)
        U = set()
        while len(U) < k * 2 ** (l * t) and not d_is_empty(D):
            B_i, S_i = d_pull(D)
            Bp_i, U_i = bmssp(l - 1, B_i, S_i)
            U |= U_i
            K = []
            for u in U_i:
                for v, w in g[u]:
                    c = cand(u, v, w)
                    if c <= key(v):
                        relax(u, v, w)
                        # далекі сусіди через D звичайним Insert
                        if B_i <= c < B:
                            d_insert(D, v, c)
                        elif Bp_i <= c < B_i:
                            K.append((v, c))
            # недороблені вершини самої пачки теж повертаємо на початок
            K += [(x, key(x)) for x in S_i if Bp_i <= key(x) < B_i]
            d_batch_prepend(D, K)
        Bp = min(Bp_i, B)
        # готові вершини з малих дерев FindPivots у D не потрапляли — додаємо їх тут
        U |= {x for x in W if key(x) < Bp}
        return Bp, U

    bmssp(top, B_INF, {src})
    return [dist[rep[v]] for v in range(len(adj))]


# перевірка

def dijkstra(adj, s):
    d = [INF] * len(adj)
    d[s] = 0.0
    H = [(0.0, s)]
    while H:
        du, u = heapq.heappop(H)
        if du > d[u]:
            continue
        for v, w in adj[u]:
            if du + w < d[v]:
                d[v] = du + w
                heapq.heappush(H, (d[v], v))
    return d


def random_graph(n, m, rng, weights="real"):
    def wt():
        if weights == "int":
            return rng.randint(0, 4)
        return rng.random()
    edges = [[] for _ in range(n)]
    for v in range(1, n):
        edges[rng.randrange(v)].append((v, wt()))
    for _ in range(m):
        edges[rng.randrange(n)].append((rng.randrange(n), wt()))
    return edges


def same(a, b):
    return all(x == y or math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
               for x, y in zip(a, b))


def run_tests(trials=300, seed=1):
    rng = random.Random(seed)
    for i in range(trials):
        n = rng.randint(1, 150)
        g = random_graph(n, rng.randint(0, 3 * n), rng,
                         weights="int" if i % 2 else "real")
        s = rng.randrange(n)
        ref = dijkstra(g, s)
        assert same(sssp(g, s, constant_degree=True), ref), ("const", i)
        assert same(sssp(g, s, constant_degree=False), ref), ("plain", i)
    print(f"{trials} випадкових графів: усе збігається з Дейкстрою")


def benchmark(sizes=(10_000, 50_000), seed=3):
    rng = random.Random(seed)
    for n in sizes:
        g = random_graph(n, 2 * n, rng)
        t0 = time.perf_counter()
        ref = dijkstra(g, 0)
        t1 = time.perf_counter()
        a = sssp(g, 0, constant_degree=False)
        t2 = time.perf_counter()
        b = sssp(g, 0, constant_degree=True)
        t3 = time.perf_counter()
        assert same(a, ref) and same(b, ref)
        print(f"n={n}: Дейкстра {t1 - t0:.2f} с, BMSSP {t2 - t1:.2f} с, "
              f"BMSSP зі сталим степенем {t3 - t2:.2f} с")


if __name__ == "__main__":
    run_tests()
    benchmark()
