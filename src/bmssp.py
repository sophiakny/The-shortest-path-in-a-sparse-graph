"""
"Breaking the Sorting Barrier for Directed Single-Source Shortest Paths"
"""

import heapq
import math
import random
from bisect import bisect_left
from collections import deque, defaultdict

INF = float("inf")
# межа нескінченність
B_INF = (INF,)
_rng = random.Random(12345)


def to_constant_degree(
    adj: list[list[tuple[int, float]]]
) -> tuple[list[list[tuple[int, float]]], list[int], list[int]]:
    """Перетворює орієнтований граф на еквівалентний граф зі сталим степенем.

    Відкидає петлі та залишає найменшу вагу серед кратних ребер.

    Параметри:
        - adj (list[list[tuple[int, float]]]): початковий список суміжності.

    Повертає:
        tuple[list[list[tuple[int, float]]], list[int], list[int]]:
            - new_adj: розширений список суміжності.
            - rep: індекс вершини-представника в new_adj для кожної початкової вершини.
            - orig: відображення кожної вершини new_adj назад у початкову вершину.

    Приклади:
        >>> to_constant_degree([[(1, 5.0), (1, 2.0), (0, 1.0)], []])
        ([[(1, 2.0)], []], [0, 1], [0, 1])
        >>> to_constant_degree([[(1, 1.0), (2, 2.0)], [], []])
        ([[(1, 0.0), (2, 1.0)], [(0, 0.0), (3, 2.0)], [], []], [0, 2, 3], [0, 0, 1, 2])
    """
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

    new_adj, idx, rep, orig = [], {}, [0] * n, []
    for v in range(n):
        if not nbrs[v]:
            rep[v] = len(new_adj)
            new_adj.append([])
            orig.append(v)
            continue
        cycle = []
        for w in nbrs[v]:
            idx[(v, w)] = len(new_adj)
            cycle.append(len(new_adj))
            new_adj.append([])
            orig.append(v)
        rep[v] = cycle[0]
        if len(cycle) > 1:
            for i, x in enumerate(cycle):
                new_adj[x].append((cycle[(i + 1) % len(cycle)], 0.0))
    for (u, v), w in best.items():
        new_adj[idx[(u, v)]].append((idx[(v, u)], w))
    return new_adj, rep, orig


def select(values: list, k: int) -> float | tuple:
    """Повертає k-те найменше значення зі списку за 0-індексацією без повного сортування.

    Приклади:
        >>> select([5, 1, 3, 2, 4], 2)
        3
        >>> select([9, 3, 7, 1, 8, 2, 6, 4, 5, 0], 4)
        4
    """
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

def d_new(M: int, B: float | tuple) -> dict:
    """Створює порожню структуру даних D з місткістю блоку M та верхньою межею B.

    Приклади:
        >>> D = d_new(2, 10)
        >>> D["M"], D["B"], d_is_empty(D)
        (2, 10, True)
        >>> len(D["D1"])
        1
    """
    return {"M": M, "B": B, "D0": deque(), "D1": [[{}, B]], "ubs": [B],
            "where": {}, "value": {}}


def d_is_empty(D: dict) -> bool:
    """Перевіряє, чи структура D не містить жодного елемента.

    Приклади:
        >>> D = d_new(2, 10)
        >>> d_is_empty(D)
        True
        >>> d_insert(D, 0, 3)
        >>> d_is_empty(D)
        False
    """
    return not D["value"]


def d_put(D: dict, blk: list, a: int, b: float | tuple) -> None:
    """Записує пару (a, b) у вказаний блок blk та оновлює індекси D."""
    blk[0][a] = b
    D["where"][a] = blk
    D["value"][a] = b


def d_delete(D: dict, a: int) -> None:
    """Видаляє елемент a зі структури D і прибирає спорожнілий блок D1."""
    blk = D["where"].pop(a)
    del D["value"][a]
    del blk[0][a]
    # порожній блок D1 прибираємо разом з межею, але блок з межею B лишаємо завжди
    if blk[1] is not None and not blk[0] and blk[1] != D["B"]:
        i = bisect_left(D["ubs"], blk[1])
        del D["ubs"][i]
        del D["D1"][i]


def d_split(D: dict, i: int) -> None:
    """Розбиває переповнений i-й блок у D1 навпіл за медіаною значень."""
    blk = D["D1"][i]
    vals = list(blk[0].values())
    med = select(vals, len(vals) // 2)
    lo, hi = [{}, None], [{}, blk[1]]
    for a, b in blk[0].items():
        d_put(D, lo if b < med else hi, a, b)
    lo[1] = max(lo[0].values())
    D["D1"][i:i + 1] = [lo, hi]
    D["ubs"].insert(i, lo[1])


def d_insert(D: dict, a: int, b: float | tuple) -> None:
    """Вставляє ключ a зі значенням b або зменшує наявне значення для a.

    Приклади:
        >>> D = d_new(2, 10)
        >>> d_insert(D, 1, 5)
        >>> d_insert(D, 1, 7)
        >>> D["value"][1]
        5
        >>> d_insert(D, 1, 3)
        >>> D["value"][1]
        3
    """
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


def d_split_by_medians(
    L: list[tuple[int, float | tuple]],
    cap: int
) -> list[list[tuple[int, float | tuple]]]:
    """Рекурсивно ділить список пар (ключ, значення) на частини розміром не більше cap.

    Приклади:
        >>> d_split_by_medians([(0, 2), (1, 1)], 2)
        [[(0, 2), (1, 1)]]
        >>> d_split_by_medians([(0, 4), (1, 1), (2, 3), (3, 2)], 2)
        [[(1, 1), (3, 2)], [(0, 4), (2, 3)]]
    """
    if len(L) <= cap:
        return [L]
    med = select([b for _, b in L], len(L) // 2)
    lo = [p for p in L if p[1] < med]
    hi = [p for p in L if p[1] >= med]
    return d_split_by_medians(lo, cap) + d_split_by_medians(hi, cap)


def d_batch_prepend(D: dict, pairs: list[tuple[int, float | tuple]]) -> None:
    """Додає пакет пар з меншими значеннями на початок послідовності блоків D0.

    Приклади:
        >>> D = d_new(2, 10)
        >>> d_insert(D, 2, 8)
        >>> d_batch_prepend(D, [(0, 2), (1, 4), (1, 1)])
        >>> d_pull(D)
        (8, [0, 1])
        >>> D = d_new(1, 10)
        >>> d_insert(D, 1, 2)
        >>> d_batch_prepend(D, [(1, 5), (0, 1)])
        >>> d_pull(D)
        (2, [0])
    """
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


def d_pull(D: dict) -> tuple[float | tuple, list[int]]:
    """Витягує до M елементів із найменшими значеннями та повертає нову межу.

    Приклади:
        >>> D = d_new(2, 10)
        >>> d_insert(D, 0, 5)
        >>> d_pull(D)
        (10, [0])
        >>> D = d_new(2, 10)
        >>> for a, b in [(0, 5), (1, 2), (2, 4)]:
        ...     d_insert(D, a, b)
        >>> x, chosen = d_pull(D)
        >>> (x, sorted(chosen))
        (5, [1, 2])
    """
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

def sssp(
    adj: list[list[tuple[int, float]]],
    s: int,
    constant_degree: bool = True
) -> list[tuple[float, int | None]]:
    """Знаходить найкоротші відстані та попередників від вершини s алгоритмом BMSSP.

    Параметри:
        - adj (list[list[tuple[int, float]]]): список суміжності з невід'ємними вагами.
        - s (int): індекс початкової вершини.
        - constant_degree (bool): чи зводити граф до сталого степеня перед запуском.

    Повертає:
        list[tuple[float, int | None]]: пари (відстань, попередник) для кожної вершини.

    Винятки:
        ValueError: якщо в графі є від'ємна вага ребра.

    Приклади:
        >>> sssp([[(1, 5.0), (2, 2.0), (3, 1.0)], [], [(1, 1.0)], [(2, 0.5)]], 0)
        [(0.0, None), (2.5, 2), (1.5, 3), (1.0, 0)]
        >>> sssp([[(1, 4.0), (2, 1.0)], [], [(1, 2.0)], []], 0, constant_degree=False)
        [(0.0, None), (3.0, 2), (1.0, 0), (inf, None)]
        >>> sssp([[(1, -1.0)], []], 0)
        Traceback (most recent call last):
            ...
        ValueError: ваги ребер мають бути невід'ємними
    """
    if any(w < 0 for edges in adj for _, w in edges):
        raise ValueError("ваги ребер мають бути невід'ємними")
    if constant_degree:
        g, rep, orig = to_constant_degree(adj)
    else:
        g, rep, orig = adj, list(range(len(adj))), list(range(len(adj)))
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

        # ліс F: ребро u -> v, якщо v отримала свою відстань саме через u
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
    orig_dist = [dist[rep[v]] for v in range(len(adj))]
    orig_pred = []
    for v in range(len(adj)):
        cur = rep[v]
        while cur != -1 and orig[cur] == v:
            cur = pred[cur]
        orig_pred.append(None if cur == -1 else orig[cur])
    return list(zip(orig_dist, orig_pred))
