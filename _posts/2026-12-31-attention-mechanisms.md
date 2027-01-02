---
title: A Map of Attention Mechanisms
title_zh: 注意力机制全景图
description: Full, sparse and linear attention, and how the variants relate to each other
description_zh: 全注意力、稀疏注意力、线性注意力，以及各个变体之间的关系
tags: [llm, attention]
math: true
---

<div lang="en" markdown="1">

In this post I walk through the main attention mechanisms in use today. I sort them into three families by which tokens a query looks at and what that costs: **full attention**, **sparse attention** and **linear attention**.

## The map {#overview}

<div class="figure" markdown="0">
{% include attention/tree.html lang="en" %}
<p class="fig-caption">Click a node to jump to its section. Solid arrows go from an idea to what was built on it; dashed arrows mark a looser link. N is the sequence length.</p>
</div>

## 1. Full attention {#full-attention}

In this family, every token attends to every token before it. The variants differ in how they produce and store the keys and values (KV).

### Scaled dot-product attention {#scaled-dot-product}

Let's start with the most basic one, introduced under this name in the 2017 paper [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

Each token produces three vectors: a query (what am I looking for?), a key (what do I contain?) and a value (what do I pass on?). The dot product of a query with every key scores how relevant each token is, softmax turns the scores into weights that sum to 1, and the output is the weighted sum of the values. Dividing by $$\sqrt{d_k}$$, where $$d_k$$ is the key dimension, keeps the scores from growing so large that softmax saturates and its gradients vanish.

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

<details markdown="1">
<summary>PyTorch implementation</summary>

```python
import math
import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int = None):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim or embed_dim

        # Linear projections for Query, Key, and Value
        self.q_proj = nn.Linear(embed_dim, self.head_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.head_dim, embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            mask: Optional boolean/binary mask of shape (batch_size, 1, seq_len)
                  or (seq_len, seq_len), where 0 indicates masked positions.
        """
        # 1. Project inputs into Q, K, V -> (batch_size, seq_len, head_dim)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Compute scaled dot-product attention scores -> (batch_size, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 3. Apply optional mask (e.g., for causal decoding or padding)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 4. Normalize scores into attention weights
        attn_weights = scores.softmax(dim=-1)

        # 5. Compute weighted sum of values -> (batch_size, seq_len, head_dim)
        context = torch.matmul(attn_weights, v)

        # 6. Project back to embedding dimension
        return self.out_proj(context)
```

</details>

### Multi-head attention (MHA) {#mha}

The same paper introduced multi-head attention. It projects the queries, keys and values $$h$$ times with different learned linear projections, runs attention on each projection in parallel, then concatenates the results.

$$
\begin{align*}
\text{MultiHead}(Q, K, V) &= \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O \\
\text{where}\quad \text{head}_i &= \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
\end{align*}
$$

Why bother? In the paper's words:

> Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

{% include attention/heads-row.html n=1 lang="en" %}

The cost shows up at inference. To avoid recomputing past tokens, the model caches their keys and values for every head in every layer, and it has to load that KV cache from memory at each decoding step. The next three variants all shrink this cache.

### Multi-query attention (MQA) {#mqa}

In 2019, [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) proposed sharing a single set of keys and values across all query heads. There is far less KV to load, so incremental decoding is much faster. In the formula, the only change is that $$W^K$$ and $$W^V$$ lose their head index $$i$$:

$$
\begin{align*}
\text{MultiQuery}(Q, K, V) &= \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O \\
\text{where}\quad \text{head}_i &= \text{Attention}(QW_i^Q, KW^K, VW^V)
\end{align*}
$$

{% include attention/heads-row.html n=2 lang="en" %}

The speedup isn't free, though: model quality can degrade.

### Grouped-query attention (GQA) {#gqa}

In 2023, a Google Research team proposed [grouped-query attention](https://arxiv.org/abs/2305.13245), an interpolation between MHA and MQA with **a single key and value head per subgroup of query heads**. It gets close to the speed of MQA with quality close to MHA.

{% include attention/heads-row.html n=3 lang="en" caption='Based on Figure 2 of the <a href="https://arxiv.org/abs/2305.13245">GQA paper</a>.' %}

GQA has become very popular among recent LLMs, including Llama 4, Gemma 4, gpt-oss, MiniMax M2, Mistral Medium 3.5, MiMo, Inkling, Nemotron 3 and Qwen3.8.

### Multi-head latent attention (MLA) {#mla}

MLA arrived in 2024 with [DeepSeek-V2](https://arxiv.org/abs/2405.04434) and is one of that model's most important architectural innovations. Instead of sharing KV heads, it compresses the keys and values: a down-projection matrix maps them into one small latent vector per token, and only that vector is cached.

At inference, the latent vector can be restored with the up-projection matrices $$W^{UK}$$ and $$W^{UV}$$. Even better, matrix multiplication is associative, so $$W^{UK}$$ can be absorbed into $$W^Q$$ and $$W^{UV}$$ into $$W^O$$. The full keys and values never need to be computed at all.

There is one catch. Rotary position embeddings (RoPE) would put a position-dependent matrix between $$W^Q$$ and $$W^{UK}$$ and block that trick, so MLA carries position in a small separate key of dimension $$d_h^R$$, which is cached too.

{% include attention/heads-row.html n=4 lang="en" caption='For MLA, the dashed keys and values are restored from the latent vector, and the small key beside it is the RoPE key.' %}

### What each one caches {#kv-cache}

In the figure below, the filled boxes are what each mechanism has to keep in the cache for every past token.

{% include attention/heads-row.html n=4 lang="en" cache=true caption='Filled means cached; faint outlines are not stored. Based on Figure 3 of the <a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2 paper</a>.' %}

The table gives the size per token for a model with $$l$$ layers, $$n_h$$ query heads of dimension $$d_h$$, $$n_g$$ KV groups, and an MLA latent dimension of $$d_c$$:

| Mechanism | What is stored | KV cache per token |
|---|---|---|
| MHA | one KV per head | $$2 n_h d_h l$$ |
| MQA | one KV for all heads | $$2 d_h l$$ |
| GQA | one KV per group | $$2 n_g d_h l$$ |
| MLA | one latent vector + RoPE key | $$(d_c + d_h^R)\, l$$ |

With DeepSeek-V2's settings, the MLA cache is about the size of GQA with only 2.25 groups.

## 2. Sparse attention {#sparse-attention}

Everything so far saves memory and bandwidth, but compute still grows quadratically with sequence length, because every query attends to all previous keys and values. As context windows got longer, people started to ask: are all the previous tokens really necessary?

Sparse attention answers no. Each query attends only to the "important" tokens, and the variants differ in how they find them: early ones use a fixed pattern, and newer ones let the model learn what to pick.

### Sparse Transformer: strided and fixed {#sparse-transformer}

In 2019, OpenAI's [Sparse Transformer](https://arxiv.org/abs/1904.10509) computed each output position from only a subset of the input positions, which cuts the complexity from $$O(N^2)$$ to $$O(N\sqrt{N})$$.

Part of the motivation was an interesting finding: when they trained a deep Transformer with full attention on images, many layers had learned [interpretable, structured sparsity patterns](https://openai.com/index/sparse-transformer/) on their own.

<div class="figure" markdown="0">
<div class="fig-grid two">
<div><img loading="lazy" src="https://images.ctfassets.net/kftzwdyauwt9/7dc6e0e0-5197-4367-5713f976464c/e15cefbeac6813d388bd32830e3abef2/gif2_rowcol_lay19-head0.gif" alt="Animated attention pattern learned by a head in layer 19"><p>Layer 19</p></div>
<div><img loading="lazy" src="https://images.ctfassets.net/kftzwdyauwt9/7dc6e0e0-5197-4367-0db922348351/9a426965ff802c351f12ce83b2c8cc74/gif2_rowcol_lay20-head1.gif" alt="Animated attention pattern learned by a head in layer 20"><p>Layer 20</p></div>
</div>
<p class="fig-caption">Attention patterns learned by a 128-layer model on CIFAR-10. Source: <a href="https://openai.com/index/sparse-transformer/">OpenAI</a>.</p>
</div>

The paper also suggested combining patterns by giving different attention heads different jobs. It explored two ways to split the work between two heads:

- **Strided**, which suits data with a regular structure, such as images:
  1. One head attends to the previous $$l$$ positions, which is a sliding window.
  2. The other attends to every $$l$$-th position.
- **Fixed**, which suits text:
  1. One head attends to the previous positions inside the same block of size $$l$$.
  2. The other attends to the positions at the end of each previous block.

<div class="figure" markdown="0">
<div class="fig-grid">
<div>{% include attention/matrix.html kind="full" title="Full attention matrix" %}<p><strong>Full</strong></p></div>
<div>{% include attention/matrix.html kind="strided" title="Strided sparse attention matrix" %}<p><strong>Strided</strong></p></div>
<div>{% include attention/matrix.html kind="fixed" title="Fixed sparse attention matrix" %}<p><strong>Fixed</strong></p></div>
</div>
<p class="fig-caption">Each row is a query, each column a token it can attend to, with <em>l</em> = 4. <span class="key accent"></span> first head &nbsp; <span class="key green"></span> second head. Redrawn from Figure 3 of the <a href="https://arxiv.org/abs/1904.10509">Sparse Transformer paper</a>.</p>
</div>

### Sliding window attention (SWA) {#sliding-window}

Sliding window attention assumes that the most recent $$w$$ tokens are the most important ones. Each query attends to a fixed number of tokens, so the complexity drops to $$O(N \cdot w)$$, which is linear in sequence length.

The downside is that each token sees only local context. There are two common fixes:

- **Dilated sliding window:** leave gaps of size $$d$$ in the window, so it reaches further back for the same cost.
- **Global attention:** let a few special tokens attend to every token, and let every token attend to them.

<div class="figure" markdown="0">
<div class="fig-grid">
<div>{% include attention/matrix.html kind="sliding" title="Sliding window attention matrix" %}<p><strong>Sliding window</strong></p></div>
<div>{% include attention/matrix.html kind="dilated" title="Dilated sliding window attention matrix" %}<p><strong>Dilated</strong></p></div>
<div>{% include attention/matrix.html kind="global" title="Sliding window plus global token attention matrix" %}<p><strong>Window + global</strong></p></div>
</div>
<p class="fig-caption"><span class="key accent"></span> window &nbsp; <span class="key green"></span> global token. Shown for causal attention, where a token only looks back.</p>
</div>

### Longformer: putting them together {#longformer}

In 2020, [Longformer](https://arxiv.org/abs/2004.05150) brought sliding window, dilated and global attention together in one model.

It also varied the mechanism between layers as well as between heads. In its language models, lower layers use small windows without dilation, and higher layers use larger windows with some dilation on two heads.

Mixing attention types across layers, often called hybrid attention, has since become common practice. It gets much of the efficiency of sparse attention while keeping the full view of global attention. For example, gpt-oss and Gemma 4 both combine sliding-window and global layers.

### DeepSeek Sparse Attention (DSA) {#dsa}

DeepSeek first released DSA in September 2025 with the experimental [DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf), then described it in full in the [DeepSeek-V3.2 paper](https://arxiv.org/abs/2512.02556) that December. Instead of relying on a fixed pattern to decide which tokens matter, it adds a small **lightning indexer** that picks the top-k past tokens for each query.

<div class="figure" markdown="0">
{% include attention/dsa.html lang="en" %}
<p class="fig-caption">DSA on top of MLA, read from bottom to top. Green is what DSA adds; the rest is MLA, with the query side in orange and the cached KV side in purple. Redrawn from Figure 2 of the <a href="https://arxiv.org/abs/2512.02556">DeepSeek-V3.2 paper</a>.</p>
</div>

The indexer works like a tiny MQA that stops at the scores: it has $$H^I$$ query heads and one shared key. The queries $$q_{t,j}^I$$ come from MLA's compressed query $$c_t^Q$$ through a projection $$W^{IUQ}$$, the key $$k_s^I$$ comes from the hidden state $$h_s$$ of each past token through $$W^{IK}$$, and each head gets a weight $$w_{t,j}^I$$ predicted from $$h_t$$. ReLU takes the place of softmax, and the score between query token $$t$$ and past token $$s$$ is the weighted sum over heads:

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \text{ReLU}\left(q_{t,j}^I \cdot k_s^I\right)
$$

The main attention then sees only the entries with the top-k scores, where $$c_s$$ is the latent KV entry that MLA caches for token $$s$$:

$$
u_t = \text{Attn}\left(h_t,\ \{c_s \mid I_{t,s} \in \text{Top-k}(I_{t,:})\}\right)
$$

DSA reduces the main attention from $$O(N^2)$$ to $$O(Nk)$$, where $$k \ll N$$ (V3.2 uses $$k = 2048$$). The indexer itself is still $$O(N^2)$$, but it needs far less computation than full MLA.

The model also didn't have to be retrained from scratch. DeepSeek continued pre-training from V3.1-Terminus in two stages: first they froze the model and trained only the indexer to match the full attention scores, then they turned on top-k selection and trained all the parameters to adapt to the sparse pattern.

### Compressed Sparse Attention (CSA) {#csa}

In 2026, [DeepSeek-V4](https://arxiv.org/abs/2606.19348) added KV compression in front of DSA to make long contexts cheaper still. CSA has three steps:

1. **Compress:** merge the KV entries of every $$m$$ tokens into one.
2. **Select:** use the DSA indexer to find the top-k compressed entries.
3. **Attend:** add the uncompressed entries of the most recent $$n_{\text{win}}$$ tokens and run MQA over both.

<div class="figure" markdown="0">
{% include attention/csa.html lang="en" %}
<p class="fig-caption">Read from bottom to top. Yellow is uncompressed, purple is compressed, green is the indexer and orange is the query side. Redrawn from Figure 3 of the <a href="https://arxiv.org/abs/2606.19348">DeepSeek-V4 paper</a>.</p>
</div>

Compression is a learned weighted average. Each token gets two candidate entries, $$C_j^a$$ and $$C_j^b$$, and block $$i$$ combines the first kind from its own $$m$$ tokens with the second kind from the previous $$m$$, so neighboring blocks overlap. The weights $$S^a$$ and $$S^b$$ come from one softmax over all $$2m$$ rows:

$$
C_i^{\text{Comp}} = \sum_{j=mi}^{m(i+1)-1} S_j^a \odot C_j^a + \sum_{j=m(i-1)}^{mi-1} S_j^b \odot C_j^b
$$

The indexer scores these blocks with the same formula as DSA, using one compressed key per block. The attention step becomes:

$$
u_t = \text{Attn}\left(h_t,\ \{C_s^{\text{Comp}} \mid I_{t,s} \in \text{Top-k}(I_{t,:})\} \cup \{C_j \mid t - n_{\text{win}} < j \le t\}\right)
$$

There are no separate keys and values here: each entry serves as both key and value and is shared by all query heads. V4 uses $$m = 4$$ and $$n_{\text{win}} = 128$$, with $$k = 1024$$ in V4-Pro and $$k = 512$$ in V4-Flash. Because the indexer has only $$1/m$$ as many entries to score, compression makes the $$O(N^2)$$ part cheaper too.

### MiniMax Sparse Attention (MSA) {#msa}

Also in 2026, MiniMax introduced [MSA](https://arxiv.org/abs/2606.13392), the attention behind MiniMax M3. It follows the same recipe as DSA, where a small learned indexer picks the top-k and normal attention runs on the result, but it is built on GQA and it selects **whole blocks of tokens** instead of single ones.

<div class="figure" markdown="0">
{% include attention/msa.html lang="en" %}
<p class="fig-caption">Left: the index branch (green) scores the blocks and the main branch attends to the selected ones. Right: each query group ends up with its own mask, and the block that holds the query is always selected. Redrawn from Figure 1 of the <a href="https://arxiv.org/abs/2606.13392">MSA paper</a>.</p>
</div>

The index branch has one query head per GQA group $$r$$ and a single key head shared by all groups. It scores every past token, then gives each block $$B_b$$ the score of its best token:

$$
M_{t,b}^{(r)} = \max_{s \in B_b,\ s \le t} \frac{q_t^{\text{idx},(r)} \cdot k_s^{\text{idx}}}{\sqrt{d_{\text{idx}}}}
$$

Each group then keeps its own top-k blocks, $$\mathcal{I}_t^{(r)} = \text{Top-k}_b\,(M_{t,b}^{(r)})$$. One of the k slots is always reserved for the block that contains the query. Every query head $$h$$ in the group runs standard attention on the tokens in those blocks:

$$
o_t^{(h)} = \text{Attn}\left(q_t^{(h)},\ K^{(r)}[\mathcal{I}_t^{(r)}],\ V^{(r)}[\mathcal{I}_t^{(r)}]\right)
$$

Here is how it compares with DSA:

| | DSA (V3.2) | MSA (M3) |
| --- | --- | --- |
| Built on | MLA | GQA |
| Selects | 2,048 tokens | 16 blocks of 128 tokens (2,048 in total) |
| Selection shared by | all query heads | the query heads of one GQA group |
| Indexer score | ReLU, weighted sum over heads | one head per group, max over the block |
| Nearby tokens | no reserved slot | the query's own block is always kept |
| KV cache per token | MLA's latent vector + RoPE key | one KV per group |

Picking single tokens is more precise. Picking blocks keeps memory reads contiguous, which is easier to run fast on GPUs, and different groups can look at different places. As in DSA, the indexer is trained with a KL loss to match the main attention, starting with a warm-up under full attention, and its scoring is still $$O(N^2)$$ but cheap. MiniMax reports quality on par with GQA at 28.4× less attention compute per token with a 1M context.

Its successor, [MSA2](https://arxiv.org/abs/2612.07395), came out in December 2026 with MiniMax M4 and moves closer to CSA. It uses smaller blocks of 16 tokens, one selection shared by all heads, and a single cached vector that serves as both key and value.

## 3. Linear attention {#linear-attention}

<p class="sidenote">Coming soon. This is the third branch of the map.</p>

## References {#references}

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
2. [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509) (2019)
3. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (2019)
4. [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) (2020)
5. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) (2023)
6. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) (2024)
7. [DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) (2025)
8. [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) (2025)
9. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) (2026)
10. [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) (2026)
11. [MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale](https://arxiv.org/abs/2612.07395) (2026)

</div>
<div lang="zh" markdown="1">

这篇文章梳理目前主流的注意力机制。按照“一个 query 看哪些 token、代价多大”，我把它们分成三大类：**全注意力**、**稀疏注意力**和**线性注意力**。

## 全景图 {#overview-zh}

<div class="figure" markdown="0">
{% include attention/tree.html lang="zh" %}
<p class="fig-caption">点击节点可跳到对应小节。实线箭头从一个想法指向在它之上发展出来的机制，虚线表示较松的关联。N 是序列长度。</p>
</div>

## 1. 全注意力 {#full-attention-zh}

这一类里，每个 token 都会关注它之前的所有 token。各个变体的区别在于怎样产生和存储 key 和 value（KV）。

### 缩放点积注意力（Scaled dot-product） {#scaled-dot-product-zh}

先从最基础的开始。这个名字出自 2017 年的论文 [Attention Is All You Need](https://arxiv.org/abs/1706.03762)。

每个 token 会产生三个向量：query（我在找什么）、key（我有什么）和 value（我要传递什么）。query 和每个 key 做点积，得到各个 token 的相关性分数；softmax 把分数变成总和为 1 的权重；输出就是 value 的加权和。除以 $$\sqrt{d_k}$$（$$d_k$$ 是 key 的维度）是为了避免分数过大，否则 softmax 会饱和、梯度会消失。

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

<details markdown="1">
<summary>PyTorch 实现</summary>

```python
import math
import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int = None):
        super().__init__()
        self.embed_dim = embed_dim
        self.head_dim = head_dim or embed_dim

        # Linear projections for Query, Key, and Value
        self.q_proj = nn.Linear(embed_dim, self.head_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.head_dim, embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim)
            mask: Optional boolean/binary mask of shape (batch_size, 1, seq_len)
                  or (seq_len, seq_len), where 0 indicates masked positions.
        """
        # 1. Project inputs into Q, K, V -> (batch_size, seq_len, head_dim)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Compute scaled dot-product attention scores -> (batch_size, seq_len, seq_len)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 3. Apply optional mask (e.g., for causal decoding or padding)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        # 4. Normalize scores into attention weights
        attn_weights = scores.softmax(dim=-1)

        # 5. Compute weighted sum of values -> (batch_size, seq_len, head_dim)
        context = torch.matmul(attn_weights, v)

        # 6. Project back to embedding dimension
        return self.out_proj(context)
```

</details>

### 多头注意力（MHA） {#mha-zh}

同一篇论文还提出了多头注意力：用不同的、可学习的线性投影把 query、key、value 各投影 $$h$$ 次，并行地做注意力，再把结果拼接起来。

$$
\begin{align*}
\text{MultiHead}(Q, K, V) &= \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O \\
\text{where}\quad \text{head}_i &= \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
\end{align*}
$$

这样做有什么好处？论文的原话是：

> Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

也就是说，多个头可以同时关注不同位置、不同表示子空间的信息，而单头的平均会抹掉这些差别。

{% include attention/heads-row.html n=1 lang="zh" %}

代价出现在推理阶段。为了不重复计算历史 token，模型要缓存每一层、每个头的 key 和 value，并且每解码一步都要从内存里读取这份 KV cache。接下来的三个变体都是在缩小它。

### 多查询注意力（MQA） {#mqa-zh}

2019 年，[Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) 提出让所有 query 头共享同一组 key 和 value。要读取的 KV 少了很多，增量解码也就快了很多。公式里唯一的变化是 $$W^K$$ 和 $$W^V$$ 不再有头的下标 $$i$$：

$$
\begin{align*}
\text{MultiQuery}(Q, K, V) &= \text{Concat}(\text{head}_1, \ldots, \text{head}_h)W^O \\
\text{where}\quad \text{head}_i &= \text{Attention}(QW_i^Q, KW^K, VW^V)
\end{align*}
$$

{% include attention/heads-row.html n=2 lang="zh" %}

不过加速不是免费的：模型质量可能会下降。

### 分组查询注意力（GQA） {#gqa-zh}

2023 年，Google Research 的团队提出了[分组查询注意力](https://arxiv.org/abs/2305.13245)，它是 MHA 和 MQA 之间的插值：**每一小组 query 头共用一个 key 头和一个 value 头**。它的速度接近 MQA，质量接近 MHA。

{% include attention/heads-row.html n=3 lang="zh" caption='参考 <a href="https://arxiv.org/abs/2305.13245">GQA 论文</a>图 2。' %}

GQA 在近期的大模型里非常流行，例如 Llama 4、Gemma 4、gpt-oss、MiniMax M2、Mistral Medium 3.5、MiMo、Inkling、Nemotron 3 和 Qwen3.8。

### 多头潜在注意力（MLA） {#mla-zh}

MLA 在 2024 年随 [DeepSeek-V2](https://arxiv.org/abs/2405.04434) 一起发布，是这个模型最重要的架构创新之一。它不共享 KV 头，而是压缩 KV：用一个降维矩阵把 key 和 value 映射成每个 token 一个的小潜在向量，只缓存这个向量。

推理时，可以用升维矩阵 $$W^{UK}$$ 和 $$W^{UV}$$ 把它还原。更妙的是，矩阵乘法满足结合律，所以 $$W^{UK}$$ 可以并入 $$W^Q$$，$$W^{UV}$$ 可以并入 $$W^O$$，完整的 key 和 value 根本不需要算出来。

这里有一个麻烦：旋转位置编码（RoPE）会在 $$W^Q$$ 和 $$W^{UK}$$ 之间插入一个和位置有关的矩阵，让上面的合并失效。所以 MLA 用一个单独的、维度为 $$d_h^R$$ 的小 key 来携带位置信息，它也需要缓存。

{% include attention/heads-row.html n=4 lang="zh" caption='MLA 中虚线的 key 和 value 由潜在向量还原，旁边的小 key 是 RoPE key。' %}

### 各自缓存了什么 {#kv-cache-zh}

下图中，填实的方块是每种机制要为每个历史 token 缓存的内容。

{% include attention/heads-row.html n=4 lang="zh" cache=true caption='填实表示需要缓存，淡轮廓表示不存储。参考 <a href="https://arxiv.org/abs/2405.04434">DeepSeek-V2 论文</a>图 3。' %}

假设模型有 $$l$$ 层、$$n_h$$ 个维度为 $$d_h$$ 的 query 头、$$n_g$$ 个 KV 组，MLA 的潜在维度是 $$d_c$$，那么每个 token 的 KV cache 是：

| 机制 | 存什么 | 每个 token 的 KV cache |
|---|---|---|
| MHA | 每个头一份 KV | $$2 n_h d_h l$$ |
| MQA | 所有头共用一份 KV | $$2 d_h l$$ |
| GQA | 每组一份 KV | $$2 n_g d_h l$$ |
| MLA | 一个潜在向量 + RoPE key | $$(d_c + d_h^R)\, l$$ |

按 DeepSeek-V2 的参数，MLA 的缓存大约相当于只有 2.25 组的 GQA。

## 2. 稀疏注意力 {#sparse-attention-zh}

到目前为止，这些机制省的都是内存和带宽。每个 query 仍然要关注之前所有的 KV，所以计算量还是随序列长度平方增长。随着上下文越来越长，人们开始问：之前的所有 token 真的都需要吗？

稀疏注意力的回答是：不需要。每个 query 只关注“重要”的 token，各个变体的区别在于怎样找到它们：早期的方法用固定模式，较新的方法让模型自己学习该选哪些。

### Sparse Transformer：Strided 和 Fixed {#sparse-transformer-zh}

2019 年，OpenAI 的 [Sparse Transformer](https://arxiv.org/abs/1904.10509) 让每个输出位置只根据一部分输入位置来计算，把复杂度从 $$O(N^2)$$ 降到 $$O(N\sqrt{N})$$。

它的动机之一是一个有意思的发现：在图像上训练使用全注意力的深层 Transformer 时，很多层自己就学出了[可解释的、有结构的稀疏模式](https://openai.com/index/sparse-transformer/)。

<div class="figure" markdown="0">
<div class="fig-grid two">
<div><img loading="lazy" src="https://images.ctfassets.net/kftzwdyauwt9/7dc6e0e0-5197-4367-5713f976464c/e15cefbeac6813d388bd32830e3abef2/gif2_rowcol_lay19-head0.gif" alt="第 19 层某个头学到的注意力模式动画"><p>第 19 层</p></div>
<div><img loading="lazy" src="https://images.ctfassets.net/kftzwdyauwt9/7dc6e0e0-5197-4367-0db922348351/9a426965ff802c351f12ce83b2c8cc74/gif2_rowcol_lay20-head1.gif" alt="第 20 层某个头学到的注意力模式动画"><p>第 20 层</p></div>
</div>
<p class="fig-caption">一个 128 层模型在 CIFAR-10 上学到的注意力模式。来源：<a href="https://openai.com/index/sparse-transformer/">OpenAI</a>。</p>
</div>

论文还提出可以让不同的注意力头分工，从而组合不同的模式。文中探索了两种由两个头分工的方案：

- **Strided（跨步）**，适合图像这类有规则结构的数据：
  1. 一个头关注前 $$l$$ 个位置，也就是滑动窗口。
  2. 另一个头每隔 $$l$$ 个位置关注一个。
- **Fixed（固定）**，适合文本：
  1. 一个头关注同一个大小为 $$l$$ 的块里、自己之前的位置。
  2. 另一个头关注之前每个块末尾的位置。

<div class="figure" markdown="0">
<div class="fig-grid">
<div>{% include attention/matrix.html kind="full" title="全注意力矩阵" %}<p><strong>Full</strong></p></div>
<div>{% include attention/matrix.html kind="strided" title="Strided 稀疏注意力矩阵" %}<p><strong>Strided</strong></p></div>
<div>{% include attention/matrix.html kind="fixed" title="Fixed 稀疏注意力矩阵" %}<p><strong>Fixed</strong></p></div>
</div>
<p class="fig-caption">每一行是一个 query，每一列是它能关注的 token，<em>l</em> = 4。<span class="key accent"></span> 第一个头 &nbsp; <span class="key green"></span> 第二个头。根据 <a href="https://arxiv.org/abs/1904.10509">Sparse Transformer 论文</a>图 3 重绘。</p>
</div>

### 滑动窗口注意力（SWA） {#sliding-window-zh}

滑动窗口注意力假设最近的 $$w$$ 个 token 最重要。每个 query 只关注固定数量的 token，复杂度降到 $$O(N \cdot w)$$，与序列长度成线性关系。

缺点是每个 token 只能看到局部上下文。常见的补救办法有两个：

- **带空洞的滑动窗口（dilated）：** 在窗口里留出大小为 $$d$$ 的间隔，用同样的代价看得更远。
- **全局注意力（global）：** 让少数特殊 token 关注所有 token，也让所有 token 关注它们。

<div class="figure" markdown="0">
<div class="fig-grid">
<div>{% include attention/matrix.html kind="sliding" title="滑动窗口注意力矩阵" %}<p><strong>滑动窗口</strong></p></div>
<div>{% include attention/matrix.html kind="dilated" title="带空洞的滑动窗口注意力矩阵" %}<p><strong>带空洞</strong></p></div>
<div>{% include attention/matrix.html kind="global" title="滑动窗口加全局 token 的注意力矩阵" %}<p><strong>窗口 + 全局</strong></p></div>
</div>
<p class="fig-caption"><span class="key accent"></span> 窗口 &nbsp; <span class="key green"></span> 全局 token。图中是因果注意力，token 只能往前看。</p>
</div>

### Longformer：组合起来 {#longformer-zh}

2020 年，[Longformer](https://arxiv.org/abs/2004.05150) 把滑动窗口、带空洞的滑动窗口和全局注意力放进了同一个模型。

除了让不同的头分工，它还让不同的层使用不同的配置。在它的语言模型里，低层用小窗口、不带空洞；高层用更大的窗口，并在两个头上加一点空洞。

在不同层混用不同的注意力（常称为混合注意力，hybrid attention）如今已经是常见做法。它既有稀疏注意力的大部分效率，又保留了全局注意力的完整视野，例如 gpt-oss 和 Gemma 4 都同时使用滑动窗口层和全局层。

### DeepSeek 稀疏注意力（DSA） {#dsa-zh}

2025 年 9 月，DeepSeek 先在实验版 [DeepSeek-V3.2-Exp](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) 中发布了 DSA，同年 12 月又在正式的 [DeepSeek-V3.2 论文](https://arxiv.org/abs/2512.02556)里完整介绍了它。它不再用固定模式决定哪些 token 重要，而是加入一个很小的**索引器（lightning indexer）**，为每个 query 挑出 top-k 个历史 token。

<div class="figure" markdown="0">
{% include attention/dsa.html lang="zh" %}
<p class="fig-caption">建立在 MLA 上的 DSA，从下往上看。绿色是 DSA 新增的部分，其余是 MLA：橙色是 query 一侧，紫色是需要缓存的 KV 一侧。重绘自 <a href="https://arxiv.org/abs/2512.02556">DeepSeek-V3.2 论文</a>图 2。</p>
</div>

索引器就像一个只算分数的小型 MQA：有 $$H^I$$ 个 query 头和一个共享的 key。$$q_{t,j}^I$$ 由 MLA 压缩后的 query $$c_t^Q$$ 经 $$W^{IUQ}$$ 投影得到，$$k_s^I$$ 由历史 token 的隐藏状态 $$h_s$$ 经 $$W^{IK}$$ 投影得到，每个头的权重 $$w_{t,j}^I$$ 则由 $$h_t$$ 预测。这里用 ReLU 代替了 softmax，query token $$t$$ 和历史 token $$s$$ 之间的分数是各个头的加权和：

$$
I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \text{ReLU}\left(q_{t,j}^I \cdot k_s^I\right)
$$

主注意力只看分数排在 top-k 的条目，其中 $$c_s$$ 是 MLA 为 token $$s$$ 缓存的潜在 KV：

$$
u_t = \text{Attn}\left(h_t,\ \{c_s \mid I_{t,s} \in \text{Top-k}(I_{t,:})\}\right)
$$

DSA 把主注意力的复杂度从 $$O(N^2)$$ 降到 $$O(Nk)$$，其中 $$k \ll N$$（V3.2 取 $$k = 2048$$）。索引器本身仍是 $$O(N^2)$$，但计算量远小于完整的 MLA。

模型也不需要从头训练。DeepSeek 从 V3.1-Terminus 出发继续预训练，分两个阶段：先冻结模型，只训练索引器去拟合完整注意力的分数；再打开 top-k 选择，训练全部参数来适应稀疏模式。

### 压缩稀疏注意力（CSA） {#csa-zh}

2026 年，[DeepSeek-V4](https://arxiv.org/abs/2606.19348) 在 DSA 之前加入了 KV 压缩，进一步降低长上下文的开销。CSA 分三步：

1. **压缩：** 把每 $$m$$ 个 token 的 KV 合并成一个条目。
2. **选择：** 用 DSA 的索引器找出 top-k 个压缩条目。
3. **注意力：** 加上最近 $$n_{\text{win}}$$ 个 token 的未压缩条目，一起做 MQA。

<div class="figure" markdown="0">
{% include attention/csa.html lang="zh" %}
<p class="fig-caption">从下往上看：黄色是未压缩的部分，紫色是压缩后的部分，绿色是索引器，橙色是 query 一侧。根据 <a href="https://arxiv.org/abs/2606.19348">DeepSeek-V4 论文</a>图 3 重绘。</p>
</div>

压缩是一个可学习的加权平均。每个 token 有两个候选条目 $$C_j^a$$ 和 $$C_j^b$$，第 $$i$$ 块把自己 $$m$$ 个 token 的第一种条目和前一块 $$m$$ 个 token 的第二种条目合在一起，所以相邻的块有重叠。权重 $$S^a$$ 和 $$S^b$$ 来自对这 $$2m$$ 行一起做的 softmax：

$$
C_i^{\text{Comp}} = \sum_{j=mi}^{m(i+1)-1} S_j^a \odot C_j^a + \sum_{j=m(i-1)}^{mi-1} S_j^b \odot C_j^b
$$

索引器用和 DSA 相同的公式给这些块打分，每块对应一个压缩后的 key。注意力这一步变成：

$$
u_t = \text{Attn}\left(h_t,\ \{C_s^{\text{Comp}} \mid I_{t,s} \in \text{Top-k}(I_{t,:})\} \cup \{C_j \mid t - n_{\text{win}} < j \le t\}\right)
$$

这里没有单独的 key 和 value：每个条目既当 key 又当 value，并由所有 query 头共享。V4 取 $$m = 4$$、$$n_{\text{win}} = 128$$；V4-Pro 的 $$k = 1024$$，V4-Flash 的 $$k = 512$$。索引器要打分的条目只有原来的 $$1/m$$，所以压缩也让 $$O(N^2)$$ 的部分更便宜。

### MiniMax 稀疏注意力（MSA） {#msa-zh}

同样在 2026 年，MiniMax 提出了 [MSA](https://arxiv.org/abs/2606.13392)，用在 MiniMax M3 里。它的思路和 DSA 一样：用一个可学习的小索引器选出 top-k，再对选中的内容做普通注意力。不同的是，它建立在 GQA 上，而且选的是**整块 token**，不是单个 token。

<div class="figure" markdown="0">
{% include attention/msa.html lang="zh" %}
<p class="fig-caption">左：索引分支（绿色）给各个块打分，主分支只关注选中的块。右：每个 query 组都有自己的掩码，query 所在的块总会被选中。重绘自 <a href="https://arxiv.org/abs/2606.13392">MSA 论文</a>图 1。</p>
</div>

索引分支为每个 GQA 组 $$r$$ 设一个 query 头，所有组共用一个 key 头。它先给每个历史 token 打分，再把块 $$B_b$$ 里的最高分作为这个块的分数：

$$
M_{t,b}^{(r)} = \max_{s \in B_b,\ s \le t} \frac{q_t^{\text{idx},(r)} \cdot k_s^{\text{idx}}}{\sqrt{d_{\text{idx}}}}
$$

然后每个组各自保留 top-k 个块，$$\mathcal{I}_t^{(r)} = \text{Top-k}_b\,(M_{t,b}^{(r)})$$，其中一个名额固定留给 query 所在的块。组内的每个 query 头 $$h$$ 对这些块里的 token 做标准注意力：

$$
o_t^{(h)} = \text{Attn}\left(q_t^{(h)},\ K^{(r)}[\mathcal{I}_t^{(r)}],\ V^{(r)}[\mathcal{I}_t^{(r)}]\right)
$$

和 DSA 对比：

| | DSA（V3.2） | MSA（M3） |
| --- | --- | --- |
| 基础 | MLA | GQA |
| 选择的内容 | 2,048 个 token | 16 个块，每块 128 个 token（共 2,048 个） |
| 谁共享同一份选择 | 所有 query 头 | 同一 GQA 组内的 query 头 |
| 索引分数 | ReLU，各头加权求和 | 每组一个头，取块内最大值 |
| 附近的 token | 没有保留名额 | query 所在的块总会保留 |
| 每个 token 的 KV 缓存 | MLA 的潜在向量 + RoPE key | 每组一份 KV |

按单个 token 选更精确；按块选则让内存读取保持连续，在 GPU 上更容易跑得快，而且不同的组可以看不同的位置。和 DSA 一样，索引器用 KL 损失去拟合主注意力，先在完整注意力下预热；它的打分仍是 $$O(N^2)$$，但很便宜。MiniMax 报告说，在 1M 上下文下，MSA 的质量与 GQA 相当，每个 token 的注意力计算量减少到 1/28.4。

它的后续版本 [MSA2](https://arxiv.org/abs/2612.07395) 在 2026 年 12 月随 MiniMax M4 发布，设计上更接近 CSA：块缩小到 16 个 token，所有头共享一份选择，并且只缓存一个同时充当 key 和 value 的向量。

## 3. 线性注意力 {#linear-attention-zh}

<p class="sidenote">待补充。这是全景图里的第三个分支。</p>

## 参考文献 {#references-zh}

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017)
2. [Generating Long Sequences with Sparse Transformers](https://arxiv.org/abs/1904.10509) (2019)
3. [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (2019)
4. [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150) (2020)
5. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) (2023)
6. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434) (2024)
7. [DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) (2025)
8. [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) (2025)
9. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348) (2026)
10. [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) (2026)
11. [MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale](https://arxiv.org/abs/2612.07395) (2026)

</div>
