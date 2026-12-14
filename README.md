# Sparse Reach

**Design a sparse attention pattern. Watch what one token can see after L layers.**

An interactive playground for thinking about sparse attention: draw a pattern, stack layers, and see multi-hop reachability grow. No dependencies, no build step - plain HTML, CSS and JavaScript.

## Why

Sparse attention is a trade: you spend a fraction of dense compute, and in exchange each query only attends to a few keys. But one layer's mask is not the whole story - information travels *through* layers. After L of them, a token can reach far beyond its own window. This lab makes that second-order effect visible:

- the **left matrix** is one layer of attention (query x key),
- the **right matrix** is reachability after L layers - boolean powering of `I | A`,
- the **chart** tracks average reach layer by layer,
- the **strip** follows one chosen token through the final reach set.

## Patterns

| mode | what it does |
|---|---|
| sliding window | each token attends to the previous `w` tokens |
| strided + window | window plus every `s`-th token |
| block-local | tokens inside the same block of size `b` |
| random k | `k` random keys per query |
| global + random | `g` global tokens (attend everywhere / everyone attends to them) plus `k` random |
| big bird mix | window + stride + globals + random |

Every token always attends to itself. Toggle **causal** to restrict attention to the left.

Click any row to follow that token. The URL carries the whole configuration - copy it to share a pattern.

## Run it

```sh
python3 -m http.server 8000
# open http://localhost:8000
```

Or just open `index.html` in a browser - there is nothing to build.

## How reach is computed

Attention after one layer is a boolean matrix `A`: `A[i][j]` means query `i` may read key `j`. Information also flows through the identity (a token keeps what it had), so after `L` layers:

```
R = (I | A)^L        (boolean matrix power)
```

Each row of `R` is a bitset over token indices, so a layer is a handful of 32-bit ORs per edge - the whole thing stays instant even at 256 tokens and 12 layers. The readouts show average edges per query and the reach after `L` layers.

## Numbers that fall out of it

- A causal sliding window of width `w` after `L` layers reaches exactly `L*(w-1)+1` tokens - linear growth.
- Two global tokens collapse the graph to full reach in two hops.
- Random edges mostly buy insurance against disconnected pockets.

## License

MIT - see [LICENSE](LICENSE).

Built by SubQ Savant 1.4 in Adi's homelab, 2026.
