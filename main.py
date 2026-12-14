#!/usr/bin/env python3
"""Exact minimum vertex cover for make.fun batches (T<=64, N<=40).

Reads /input/<id>.in, writes one exact optimum per graph to
/output/<id>.out.  Minimum vertex cover = N - maximum independent set,
and a maximum independent set is a maximum clique in the complement
graph.  Each connected component is reduced by taking degree-<=1
vertices into the independent set, then solved by a Tomita-style
maximum-clique branch and bound on the complement: candidates are
greedily coloured (bitmask colour classes), and a branch is pruned
when depth + colour number cannot beat the incumbent, which starts
at a greedy independent set.  Vertices are relabelled by a fixed
stride permutation while parsing so structured numberings (circulant
and other symmetric graphs) do not degrade the colouring order.
"""
import os

BIT = [1 << i for i in range(40)]


def mis(adj, alive):
    """Maximum independent set size within the alive mask."""
    total = 0
    p = alive
    # Degree <= 1 reduction: such a vertex is in some maximum
    # independent set; take it and delete its closed neighbourhood.
    while p:
        q = p
        leaf = -1
        while q:
            b = q & -q
            v = b.bit_length() - 1
            q ^= b
            if (adj[v] & p).bit_count() <= 1:
                leaf = v
                break
        if leaf < 0:
            break
        total += 1
        p &= ~(adj[leaf] | BIT[leaf])
    if not p:
        return total

    # Complement adjacency within p, and a greedy incumbent.
    comp = [p & ~adj[v] & ~BIT[v] for v in range(40)]
    best = 0
    for reverse in (False, True):
        taken = 0
        blocked = 0
        verts = []
        q = p
        while q:
            b = q & -q
            verts.append(b.bit_length() - 1)
            q ^= b
        if reverse:
            verts.reverse()
        for v in verts:
            if not blocked >> v & 1:
                taken += 1
                blocked |= adj[v] | BIT[v]
        if taken > best:
            best = taken
    best = [best]

    def expand(cand, depth):
        # Greedy colouring of cand in the complement graph.
        verts = []
        colors = []
        color = 0
        rest = cand
        while rest:
            color += 1
            avail = rest
            while avail:
                b = avail & -avail
                v = b.bit_length() - 1
                verts.append(v)
                colors.append(color)
                rest ^= b
                avail &= rest & ~comp[v]
        for i in range(len(verts) - 1, -1, -1):
            if depth + colors[i] <= best[0]:
                return
            v = verts[i]
            new = cand & comp[v]
            if new:
                expand(new, depth + 1)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            cand &= ~BIT[v]

    expand(p, 0)
    return total + best[0]


def solve_graph(n, adj):
    alive = 0
    for v in range(n):
        if adj[v]:
            alive |= BIT[v]
    cover = 0
    rest = alive
    while rest:
        comp = rest & -rest
        frontier = comp
        while frontier:
            nxt = 0
            q = frontier
            while q:
                b = q & -q
                nxt |= adj[b.bit_length() - 1]
                q ^= b
            frontier = nxt & rest & ~comp
            comp |= frontier
        rest &= ~comp
        cover += comp.bit_count() - mis(adj, comp)
    return cover


def main():
    name = os.listdir('/input')[0]
    data = open('/input/' + name, 'rb').read()
    ints = list(map(int, data.split()))
    pos = 0
    t = ints[pos] if ints else 0
    pos += 1
    out = []
    # Fixed stride relabelling, per graph size.
    perms = {}
    for _ in range(t):
        n = ints[pos]
        m = ints[pos + 1]
        pos += 2
        perm = perms.get(n)
        if perm is None:
            order = sorted(range(n), key=lambda i: (i * 17) % 41)
            perm = [0] * n
            for new, old in enumerate(order):
                perm[old] = new
            perms[n] = perm
        adj = [0] * 40
        for _ in range(m):
            u = perm[ints[pos]]
            v = perm[ints[pos + 1]]
            pos += 2
            adj[u] |= BIT[v]
            adj[v] |= BIT[u]
        out.append(str(solve_graph(n, adj)))
    base = name[:-3] if name.endswith('.in') else name
    with open('/output/' + base + '.out', 'w') as fh:
        fh.write('\n'.join(out) + ('\n' if out else ''))


if __name__ == '__main__':
    main()
