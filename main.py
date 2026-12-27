import sys, os, lzma, base64

sys.setrecursionlimit(10000)
M = 1 << 20  # slot size (5 tiles * 4 bits)
A = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
B = [[1, 5, 6, 9, 10], [2, 3, 4, 7, 8], [11, 12, 13, 14, 15]]
ORDER = [A[0], A[1], A[2], B[0], B[1]]  # order of tables inside tables.txt (after base85 + raw LZMA2 decode)


_TC = []


def load_tables():
    if _TC:
        return _TC[0]
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "tables.txt"), "rb") as f:
        raw = base64.b85decode(f.read())
    t = lzma.decompress(raw, format=lzma.FORMAT_RAW,
                        filters=[{"id": lzma.FILTER_LZMA2, "dict_size": 1 << 22}])
    _TC.append(t)
    return t


GOAL = list(range(1, 16)) + [0]


def all_solved(nums):
    # True if every 16-value board is exactly the goal (answer 0, no tables needed)
    n = len(nums) // 16 * 16
    return all(nums[k:k + 16] == GOAL for k in range(0, n, 16))


def solve_boards(nums, T):
    tp = [(p % 4) * 4 + p // 4 for p in range(16)]      # transposed square
    tl = [0] + [tp[t - 1] + 1 for t in range(1, 16)]    # transposed tile label
    toff = {tuple(g): i * M for i, g in enumerate(ORDER)}

    def views(P, tr):
        # per tile: (slot-id, shift); slot ids index into ix (offset baked in)
        res = {}
        for gi, g in enumerate(P):
            for j, t in enumerate(g):
                res[tl[t] if tr else t] = (gi, 4 * j)
        return res

    # slot layout in ix: A:0-2, A^T:3-5, B:6-8, B^T:9-11
    base_off = []
    for P in (A, A, B, B):
        for g in P:
            base_off.append(toff[tuple(g)])
    TI = [None] * 16
    vA, vA2, vB, vB2 = views(A, 0), views(A, 1), views(B, 0), views(B, 1)
    for t in range(1, 16):
        TI[t] = (vA[t][0], vA[t][1], 3 + vA2[t][0], vA2[t][1],
                 6 + vB[t][0], vB[t][1], 9 + vB2[t][0], vB2[t][1])
    # moves from blank square b: (q, b-q, tp[b]-tp[q])
    MV = []
    for b in range(16):
        r, c = divmod(b, 4)
        l = []
        for q in ((b - 4) if r > 0 else -1, (b + 4) if r < 3 else -1,
                  (b - 1) if c > 0 else -1, (b + 1) if c < 3 else -1):
            if q >= 0:
                l.append((q, b - q, tp[b] - tp[q]))
        MV.append(l)

    out = []
    for k in range(0, len(nums) - 15, 16):
        bd = nums[k:k + 16]
        ix = list(base_off)
        md = 0
        for p, t in enumerate(bd):
            if t:
                a, za, a2, za2, bb, zb, b2, zb2 = TI[t]
                ix[a] += p << za
                ix[a2] += tp[p] << za2
                ix[bb] += p << zb
                ix[b2] += tp[p] << zb2
                md += abs(p // 4 - (t - 1) // 4) + abs(p % 4 - (t - 1) % 4)
        hA = T[ix[0]] + T[ix[1]] + T[ix[2]]
        hA2 = T[ix[3]] + T[ix[4]] + T[ix[5]]
        hB = T[ix[6]] + T[ix[7]] + T[ix[8]]
        hB2 = T[ix[9]] + T[ix[10]] + T[ix[11]]
        h0 = max(hA, hA2, hB, hB2)
        bl = bd.index(0)
        par = md & 1
        if (h0 & 1) != par:
            h0 += 1
        bound = [h0]
        nb = [1000]

        def dfs(b, g, hA, hA2, hB, hB2, prev):
            g1 = g + 1
            lim = bound[0]
            for q, d, dt in MV[b]:
                if q == prev:
                    continue
                t = bd[q]
                a, za, a2, za2, bb, zb, b2, zb2 = TI[t]
                oa = ix[a]
                na = oa + (d << za)
                oa2 = ix[a2]
                na2 = oa2 + (dt << za2)
                nA = hA - T[oa] + T[na]
                nA2 = hA2 - T[oa2] + T[na2]
                f = g1 + (nA if nA > nA2 else nA2)
                if f > lim:
                    if f < nb[0]:
                        nb[0] = f
                    continue
                ob = ix[bb]
                nbb = ob + (d << zb)
                ob2 = ix[b2]
                nb2 = ob2 + (dt << zb2)
                nB = hB - T[ob] + T[nbb]
                nB2 = hB2 - T[ob2] + T[nb2]
                f = g1 + (nB if nB > nB2 else nB2)
                if f > lim:
                    if f < nb[0]:
                        nb[0] = f
                    continue
                if nA == 0:
                    return True
                ix[a] = na
                ix[a2] = na2
                ix[bb] = nbb
                ix[b2] = nb2
                bd[b] = t
                bd[q] = 0
                if dfs(q, g1, nA, nA2, nB, nB2, b):
                    return True
                ix[a] = oa
                ix[a2] = oa2
                ix[bb] = ob
                ix[b2] = ob2
                bd[b] = 0
                bd[q] = t
            return False

        if hA == 0:
            out.append(0)
            continue
        while True:
            nb[0] = 1000
            if dfs(bl, 0, hA, hA2, hB, hB2, -1):
                break
            n = nb[0]
            if (n & 1) != par:
                n += 1
            bound[0] = n
        out.append(bound[0])
    return out


def solve(nums, T):
    if T is None and all_solved(nums):
        return [0] * (len(nums) // 16)
    return solve_boards(nums, T if T is not None else load_tables())


def main():
    T = None
    if os.path.isdir("/input"):
        for fn in sorted(os.listdir("/input")):
            if not fn.endswith(".in"):
                continue
            with open(os.path.join("/input", fn)) as f:
                nums = list(map(int, f.read().split()))
            res = solve(nums, T)
            os.makedirs("/output", exist_ok=True)
            with open(os.path.join("/output", fn[:-3] + ".out"), "w") as f:
                f.write("".join("%d\n" % r for r in res))
    else:
        nums = list(map(int, sys.stdin.read().split()))
        res = solve(nums, T)
        sys.stdout.write("".join("%d\n" % r for r in res))


main()
