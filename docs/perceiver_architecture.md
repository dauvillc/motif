# A Perceiver backbone for multi-source spatiotemporal interpolation

*Mathematical description of the architecture implemented in `src/motif/models/perceiver/`.*

---

## 1. Motivation and overview

The reference backbone of the model performs self-attention over the concatenation of all
observation tokens of a sample. Since the number of tokens $L$ grows linearly with the number of
observations available in the time window, and each observation contributes a full patch grid,
the quadratic cost $\mathcal{O}(L^2)$ of self-attention becomes the dominant constraint on the
number of sources the model can ingest.

The Perceiver backbone replaces the quadratic dependency by a linear one. All observation tokens
are compressed once into a fixed-size *latent array* of $N \ll L$ tokens through a single
cross-attention; the $N_b$ transformer blocks then operate on the latent array only, at cost
$\mathcal{O}(N^2)$ per block; a final cross-attention redistributes the latent information back onto
the observation tokens, which retain their original layout. The per-sample cost is therefore

$$
\mathcal{O}\big(\underbrace{2LN}_{\text{encode + decode}} + \underbrace{N_b N^2}_{\text{latent processing}}\big)
\qquad\text{instead of}\qquad
\mathcal{O}\big(N_b L^2\big).
$$

Two properties of the problem forbid a direct transposition of the original Perceiver
[Jaegle et al., 2021]:

1. **The output must live on the input grids.** The model reconstructs masked observations on the
   native grid of each source, so the decoder cannot use abstract task queries as in Perceiver IO;
   the observation tokens themselves are used as decoder queries.
2. **Attention is geometry- and condition-aware.** Attention logits carry a learned relative
   positional bias computed from embedded spatiotemporal coordinates, and every sublayer is
   modulated by a conditioning vector (DiT-style adaptive normalization) that carries, among other
   things, the flow-matching timestep. A latent token must therefore possess a *coordinate* and a
   *conditioning* vector, not only a feature vector.

The architecture below addresses both points by making the latent array a triplet of streams
— features, coordinates, conditioning — updated jointly by a single set of attention weights.

```
   inputs (L tokens)                                  latents (N tokens)
  ┌──────────────────┐                              ┌────────────────────┐
  │ X  features      │ ──── encoder cross-attn ───► │ Z  features        │
  │ C  coordinates   │      (latents query inputs)  │ U  coordinates     │
  │ Γ  conditioning  │                              │ Ψ  conditioning    │
  └──────────────────┘                              └────────────────────┘
          │                                                   │
          │                                          N_b × (self-attn + FFN)
          │                                                   │
          └──────── decoder cross-attn ◄──────────────────────┘
                  (inputs query latents)
```

---

## 2. Notation

A batch dimension is carried through every operation and is omitted throughout; all quantities
below describe a single sample. Let

| Symbol | Meaning | Value in the reference configuration |
|---|---|---|
| $\mathcal{S}$ | set of source instances (a source name together with its observation index) | — |
| $p$ | patch size of the embedding stage | $4$ |
| $L_s = h_s w_s$ | number of tokens of source $s$, with $h_s=\lceil H_s/p\rceil$, $w_s=\lceil W_s/p\rceil$ | — |
| $L = \sum_{s\in\mathcal S} L_s$ | total number of observation tokens | data-dependent |
| $N$ | number of latent tokens | $512$ |
| $N_b$ | number of latent transformer blocks | $12$ |
| $D$ | feature dimension | $512$ |
| $D_a$ | attention inner dimension | $512$ |
| $D_c$ | coordinate embedding dimension | $256$ |
| $D_c'$ | coordinate inner (projected) dimension | $256$ |
| $D_\gamma$ | conditioning dimension | $256$ |
| $H$ | number of attention heads | $8$ |
| $r$ | feed-forward expansion ratio | $2$ |

Per-head dimensions are written $d_a = D_a/H$, $d_c = D_c'/H$ and $d_\gamma = D_\gamma/H$; all three
ratios are required to be integers. We write $\mathrm{LN}$ for layer normalization,
$\mathrm{RMS}$ for root-mean-square normalization, and

$$
\mathrm{FFN}(y) \;=\; W_2\,\mathrm{GELU}(W_1 y + b_1) + b_2,
\qquad W_1\in\mathbb{R}^{rD\times D},\; W_2\in\mathbb{R}^{D\times rD}.
$$

---

## 3. Input tokens

The embedding stage (shared with all backbone variants) maps each source instance $s$ to three
tensors on a token grid of size $h_s\times w_s$. Writing $\mathrm{PE}_\theta$ for a strided
convolutional patch embedding of stride $p$:

$$
X_s = \mathrm{PE}_{\theta_v}\!\big([\,V_s,\; m_s^{\text{avail}},\; m_s^{\text{land}}\,]\big)
\in \mathbb{R}^{L_s\times D},
$$

$$
C_s = \mathrm{PE}_{\theta_c}\!\big(\phi(\lambda_s,\varphi_s,\tau_s)\big) \in \mathbb{R}^{L_s\times D_c},
$$

$$
\Gamma_s = \mathrm{LN}\Big(
\mathrm{PE}_{\theta_g}(m_s^{\text{land}})
\;+\; W_a\big[a_s,\, \kappa_s\big]
\;+\; \mathrm{MLP}\big(\psi(t)\big)
\Big) \in \mathbb{R}^{L_s\times D_\gamma},
$$

where $V_s$ are the (normalized, NaN-zeroed) channel values, $m_s^{\text{avail}}$ and
$m_s^{\text{land}}$ the availability and land–sea masks, $a_s\in\{-1,0,1\}$ the source availability
flag (available / to be reconstructed / missing), $\kappa_s$ the instrument characteristic
variables, and $t$ the flow-matching timestep. The map $\phi$ stacks Fourier features of latitude,
longitude and time offset,

$$
\phi(u) = \big[\cos(\omega_k u),\ \sin(\omega_k u)\big]_{k=0}^{F/2-1},
\qquad \omega_k = P^{-2k/F},\quad P = 10^4,
$$

applied independently to $\lambda_s$, $\varphi_s$ and $\tau_s$ and concatenated ($3F$ channels).
The last two terms of $\Gamma_s$ are constant over the token grid and are broadcast.

**Merging.** The per-source token grids are flattened in row-major order and concatenated along the
token axis, in the order in which sources appear in the sample:

$$
X = \big[X_{s_1}; \dots; X_{s_{|\mathcal S|}}\big]\in\mathbb{R}^{L\times D},\quad
C \in\mathbb{R}^{L\times D_c},\quad
\Gamma \in\mathbb{R}^{L\times D_\gamma}.
$$

The list of sizes $(L_{s_1},\dots)$ and grid shapes is retained so that the inverse operation can be
applied at the backbone exit. No ordering information is injected: token identity is carried
entirely by $C$ and $\Gamma$, which makes the merged sequence permutation-equivariant by
construction.

---

## 4. Coordinate-biased attention

All attention operations in the backbone share a single primitive. Given query-side feature and
coordinate representations $(Q_f, Q_c)$ for $L_q$ queries, key-side representations $(K_f, K_c)$ for
$L_k$ keys, and values $V$, the attention logits of head $h$ are

$$
e^{(h)}_{ij}
= \frac{\langle q^{(h)}_{f,i},\, k^{(h)}_{f,j}\rangle}{\sqrt{d_a}}
\;+\; \alpha_h\,\frac{\langle q^{(h)}_{c,i},\, k^{(h)}_{c,j}\rangle}{\sqrt{d_c}},
\tag{1}
$$

$$
A^{(h)} = \operatorname{softmax}_{j}\big(e^{(h)}_{i\cdot}\big) \in \mathbb{R}^{L_q\times L_k},
\qquad
\mathrm{Att}^{(h)} = A^{(h)} V^{(h)} .
\tag{2}
$$

The second term of (1) is a *learned relative positional bias*: since $q_c$ and $k_c$ are linear
projections of Fourier features of the spatiotemporal coordinates, their inner product is a learned,
head-specific kernel of the coordinate difference. The scalar $\alpha_h > 0$, one per head and
initialized at $1$, learns the weight of geometry relative to feature similarity, which lets some
heads specialize into near-geometric interpolation and others into feature matching.

**Single-kernel implementation.** Equation (1) is evaluated with one call to fused scaled
dot-product attention by concatenating the feature and coordinate channels. Naive concatenation
would divide the whole logit by $\sqrt{d_a + d_c}$, which would make the coordinate contribution
depend on the arbitrary ratio $d_c/d_a$. This is corrected by pre-scaling the queries:

> **Proposition.** Let $\tilde q^{(h)} = \big[\lambda_f\, q_f^{(h)},\; \alpha_h \lambda_c\, q_c^{(h)}\big]$
> and $\tilde k^{(h)} = \big[k_f^{(h)},\; k_c^{(h)}\big]$ with
> $\lambda_f = \sqrt{(d_a+d_c)/d_a}$ and $\lambda_c = \sqrt{(d_a+d_c)/d_c}$. Then
> $$\frac{\langle \tilde q^{(h)}_i, \tilde k^{(h)}_j\rangle}{\sqrt{d_a+d_c}} = e^{(h)}_{ij}.$$

*Proof.* $\langle\tilde q,\tilde k\rangle = \lambda_f\langle q_f,k_f\rangle + \alpha_h\lambda_c\langle q_c,k_c\rangle$,
and $\lambda_f/\sqrt{d_a+d_c} = 1/\sqrt{d_a}$, $\lambda_c/\sqrt{d_a+d_c} = 1/\sqrt{d_c}$. $\square$

Queries and keys are additionally RMS-normalized after projection (QK-normalization), which bounds
the logits and stabilizes training at large $L$.

---

## 5. Multi-stream cross-attention

The encoder must transport more than features from the observation tokens to the latents: a latent
token that aggregates a given subset of observations should also inherit *where* and *under which
conditions* those observations were made. This is obtained by reusing a single attention matrix to
aggregate several value streams.

Let $\mathcal{Q} = (Q, Q^{\mathrm{coord}})$ be a query sequence of length $L_q$ and
$\mathcal{K} = (K, K^{\mathrm{coord}}, K^{\mathrm{cond}})$ a key/value sequence of length $L_k$.
Define the projections

$$
q_f = \mathrm{RMS}(W_q Q),\quad k_f = \mathrm{RMS}(W_k K),\quad
q_c = \mathrm{RMS}(W_{q}^{c} Q^{\mathrm{coord}}),\quad k_c = \mathrm{RMS}(W_{k}^{c} K^{\mathrm{coord}}),
$$

$$
V^{(1)} = W_v K \in \mathbb{R}^{L_k \times D_a},\qquad
V^{(2)} = W_v^{c} K^{\mathrm{coord}} \in \mathbb{R}^{L_k \times D_c'},\qquad
V^{(3)} = W_v^{g} K^{\mathrm{cond}} \in \mathbb{R}^{L_k \times D_\gamma},
$$

and let $A^{(h)}$ be the attention matrices given by (1)–(2), which depend only on
$(q_f,k_f,q_c,k_c)$. The block returns

$$
\Delta^{(m)} = W_o^{(m)}\,\Big[\,A^{(1)}V^{(1),m}\,\big\|\cdots\big\|\,A^{(H)}V^{(H),m}\,\Big],
\qquad m = 1,2,3,
\tag{3}
$$

i.e. **the same** attention weights aggregate the three streams. We write this operator

$$
\big(\Delta,\ \Delta^{\mathrm{coord}},\ \Delta^{\mathrm{cond}}\big)
= \mathrm{MSCA}\big[\mathcal{Q} \leftarrow \mathcal{K}\big].
$$

Two remarks are in order.

*Cost.* The attention matrices are computed once, so the marginal cost of the extra streams is a
single additional matrix product of inner dimension $D_c' + D_\gamma$ — negligible next to the
$\mathcal{O}(L_qL_k(D_a+D_c'))$ logit computation.

*Head-major packing.* In practice (3) is evaluated with one attention call over the concatenated
value tensor. Because the fused kernel splits channels head-major, the concatenation must be
performed **within** each head,

$$
\mathcal{P}(V^{(1)},V^{(2)},V^{(3)})
= \big[\,V^{(1),1}\|V^{(2),1}\|V^{(3),1}\;\big|\;\cdots\;\big|\;V^{(1),H}\|V^{(2),H}\|V^{(3),H}\,\big],
$$

so that head $h$ attends over the $h$-th slice of every stream; a naive concatenation along the
channel axis would pair the features of head $h$ with the coordinates of another head. The inverse
operation splits the output back into $(D_a, D_c', D_\gamma)$ per head. This is the only place where
the head layout is exposed, and it is the reason the constraint $H \mid D_\gamma$ is enforced.

---

## 6. Latent arrays

The latent array is a triplet of learned parameters, shared by all samples and broadcast over the
batch:

$$
Z_0 \in \mathbb{R}^{N\times D},\qquad
U_0 \in \mathbb{R}^{N\times D_c},\qquad
\Psi_0 \in \mathbb{R}^{N\times D_\gamma},
$$

each initialized from a truncated normal distribution of standard deviation $0.02$. $Z_0$ plays the
usual role of the Perceiver latent bank; $U_0$ and $\Psi_0$ endow each latent with a *learned
position* in the coordinate embedding space and a *learned conditioning*, so that latents can take
part in the coordinate-biased attention (1) on the same footing as observation tokens. Unlike
$Z_0$, these two streams are updated by the encoder, so that after encoding each latent carries a
data-dependent position and conditioning — in particular the flow-matching timestep, which is
otherwise absent from a sample-independent parameter.

---

## 7. Adaptive conditional normalization

Every sublayer of the backbone is wrapped in DiT-style adaptive layer normalization. For a token
sequence $Y \in \mathbb{R}^{M\times D}$ with conditioning $\Phi \in \mathbb{R}^{M\times D_\gamma}$,
define

$$
\big(\sigma,\ \mu,\ g\big) = W_\Phi\,\mathrm{SiLU}(\Phi) + b_\Phi \;\in\; \mathbb{R}^{M\times 3D},
\tag{4}
$$

$$
\mathcal{M}(Y;\Phi) = \mathrm{LN}(Y)\odot(1+\mu) + \sigma
\qquad\text{(modulation)},
$$

and, for a sublayer $\mathcal{F}$,

$$
\mathcal{A}\big[\mathcal{F}\big](Y;\Phi) = Y + g \odot \mathcal{F}\big(\mathcal{M}(Y;\Phi)\big)
\qquad\text{(gated residual)}.
\tag{5}
$$

The projection (4) is **zero-initialized** ($W_\Phi = 0$, $b_\Phi = 0$), so that at initialization
$g = 0$ and every sublayer is the identity: the network starts as a chain of identity maps and
departs from it only as the conditioning pathway learns. This is the standard DiT initialization,
and it is what makes deep conditional stacks trainable without warm-up tricks.

---

## 8. Encoder cross-attention block

The encoder is applied **once**, at the entry of the backbone. Latents are the queries; the merged
observation sequence is the key/value sequence. With $(\sigma,\mu,g)$ obtained from $\Psi_0$ by (4),

$$
\tilde Z = \mathrm{LN}(Z_0)\odot(1+\mu) + \sigma,
$$

$$
\big(\Delta Z,\ \Delta U,\ \Delta\Psi\big)
= \mathrm{MSCA}\Big[\big(\tilde Z, U_0\big)\ \leftarrow\ \big(X, C, \Gamma\big)\Big],
\tag{6}
$$

$$
Z^{+} = Z_0 + g\odot\Delta Z,
\qquad
U^{+} = U_0 + \Delta U,
\qquad
\Psi^{+} = \mathrm{LN}_\psi\big(\Psi_0 + \Delta\Psi\big),
\tag{7}
$$

followed by a feed-forward sublayer in the form (5), conditioned on the updated conditioning:

$$
Z_{\text{enc}} = \mathcal{A}\big[\mathrm{FFN}\big]\big(Z^{+};\,\Psi^{+}\big).
\tag{8}
$$

Three points deserve emphasis.

**(i) The feature update is gated, the two others are not.** Applying the gated form (5) to the
coordinate and conditioning streams would block them at initialization ($g=0$), leaving the latents
with sample-independent positions and, critically, with no access to the flow-matching timestep
during the first optimization steps — precisely the information the whole conditional model is
built around. Equations (7) therefore use plain residuals for $U$ and $\Psi$. The conditioning
residual is re-normalized by a dedicated $\mathrm{LN}_\psi$ so that downstream adaptive
normalization layers receive $\Psi$ at the same scale as the layer-normalized conditioning produced
by the embedding stage.

**(ii) The queries are modulated, the keys and values are not.** In (6) the observation streams
$(X,C,\Gamma)$ enter the projections directly. This is the usual convention for cross-attention:
the conditioning of the *reading* sequence controls what is read, while the source of information is
left untouched.

**(iii) The latent conditioning enters through the modulation only.** $\Psi$ appears in (4) but not
in the attention logits (1), which depend on features and coordinates alone.

---

## 9. Latent transformer blocks

The compressed representation is then processed by $N_b$ standard DiT blocks acting on the latent
sequence only. For $\ell = 1,\dots,N_b$, with $Z^{(0)} = Z_{\text{enc}}$:

$$
Z^{(\ell-\frac12)} = \mathcal{A}\big[\,\mathrm{SelfAtt}(\,\cdot\,;U^{+})\,\big]\big(Z^{(\ell-1)};\Psi^{+}\big),
\qquad
Z^{(\ell)} = \mathcal{A}\big[\mathrm{FFN}\big]\big(Z^{(\ell-\frac12)};\Psi^{+}\big),
\tag{9}
$$

where $\mathrm{SelfAtt}(\,\cdot\,;U^{+})$ is the coordinate-biased attention (1)–(2) applied with
queries and keys both drawn from the latent sequence, features from the modulated $Z$ and
coordinates from $U^{+}$.

The latent coordinates $U^{+}$ and conditioning $\Psi^{+}$ are **held fixed** across the $N_b$
blocks: only the feature stream is updated. The latents thus behave as a set of $N$ learned,
data-positioned "probes" whose geometry is decided once by the encoder and whose content is then
refined.

Because the observation sequence does not appear in (9), the information available to the latent
stack is entirely determined by the single aggregation (6). The architecture therefore realizes a
strict information bottleneck of capacity $N(D + D_c + D_\gamma)$ per sample, against
$L(D + D_c + D_\gamma)$ at the input; the compression ratio $\rho = N/L$ is the central
hyperparameter of the model.

---

## 10. Decoder cross-attention block

The decoder restores the observation layout. It is the mirror image of the encoder — observation
tokens are the queries, latents the keys and values — with two differences: only the feature stream
is aggregated (the observation tokens keep their own coordinates and conditioning), and the
modulation is driven by the observation conditioning $\Gamma$. With $(\sigma,\mu,g)$ from $\Gamma$:

$$
\tilde X = \mathrm{LN}(X)\odot(1+\mu)+\sigma,
\qquad
\Delta X = \mathrm{MSCA}_{f}\Big[\big(\tilde X, C\big)\ \leftarrow\ \big(Z^{(N_b)}, U^{+}\big)\Big],
\tag{10}
$$

$$
X^{+} = X + g\odot\Delta X,
\qquad
X_{\text{out}} = \mathcal{A}\big[\mathrm{FFN}\big]\big(X^{+};\,\Gamma\big).
\tag{11}
$$

The residual $X$ in (11) is the *original* embedded observation sequence. The backbone is thus a
residual refinement of the input tokens: the identity path preserves per-token detail at full
resolution $L$, while the latent bottleneck supplies the cross-source, long-range information. This
is what makes an aggressive compression ratio viable — the bottleneck never has to encode the
information the decoder can read off its own query token.

Finally, $X_{\text{out}}$ is split back into per-source blocks of sizes $(L_{s_1},\dots)$ and each
block is reshaped to its grid $h_s \times w_s$, so that the backbone's input and output contracts
are identical and the same output heads can be used for all backbone variants.

---

## 11. Complete forward pass

$$
\begin{aligned}
&\textbf{Input: } \{(X_s, C_s, \Gamma_s)\}_{s\in\mathcal{S}} \\[2pt]
&1.\quad (X, C, \Gamma) \leftarrow \text{merge}\big(\{(X_s,C_s,\Gamma_s)\}\big) && \mathbb{R}^{L\times\cdot}\\
&2.\quad (Z,U,\Psi) \leftarrow \big(Z_0, U_0, \Psi_0\big) && \mathbb{R}^{N\times\cdot}\\
&3.\quad (Z,U,\Psi) \leftarrow \text{Encoder}\big[(Z,U,\Psi) \leftarrow (X,C,\Gamma)\big] && \text{(6)–(8)}\\
&4.\quad \textbf{for } \ell = 1..N_b:\quad Z \leftarrow \text{Block}_\ell(Z; U,\Psi) && \text{(9)}\\
&5.\quad X \leftarrow \text{Decoder}\big[(X,C,\Gamma) \leftarrow (Z,U)\big] && \text{(10)–(11)}\\
&6.\quad \{\hat X_s\} \leftarrow \text{split}(X) && \mathbb{R}^{h_s\times w_s\times D}
\end{aligned}
$$

---

## 12. Cost and capacity

**Attention cost.** Counting multiply–accumulate operations in the attention layers, and writing
$D_\Sigma = D_a + D_c'$ for the logit inner dimension:

| Stage | Logits | Aggregation |
|---|---|---|
| Encoder | $L N D_\Sigma$ | $L N (D_a + D_c' + D_\gamma)$ |
| Latent blocks | $N_b N^2 D_\Sigma$ | $N_b N^2 D_a$ |
| Decoder | $L N D_\Sigma$ | $L N D_a$ |
| *Full-attention baseline* | $N_b L^2 D_\Sigma$ | $N_b L^2 D_a$ |

Writing $\rho = N/L$ for the compression ratio, the Perceiver backbone is cheaper than the
full-attention backbone as soon as

$$
2LN + N_b N^2 \;<\; N_b L^2
\qquad\Longleftrightarrow\qquad
\rho^2 + \frac{2}{N_b}\rho - 1 < 0
\qquad\Longleftrightarrow\qquad
\rho \;<\; \sqrt{1 + N_b^{-2}} - N_b^{-1},
$$

i.e. $\rho < 0.92$ for $N_b = 12$: the encode/decode overhead is amortized over the block stack as
soon as $N_b \gg 1$, and the speed-up is then essentially $\rho^{-2}$. The memory footprint follows
the same law: the largest attention matrix is $L\times N$ instead of $L\times L$, which is what
removes the practical ceiling on the number of sources per sample.

**Parameter count.** At leading order (biases and normalization scales omitted):

$$
\begin{aligned}
\text{latent arrays} &: \; N\,(D + D_c + D_\gamma), \\
\text{encoder} &: \; 4DD_a + 4D_cD_c' + 2D_\gamma^2 + 6DD_\gamma + 2rD^2, \\
\text{latent block} &: \; 4DD_a + 2D_cD_c' + 6DD_\gamma + 2rD^2, \\
\text{decoder} &: \; 4DD_a + 2D_cD_c' + 6DD_\gamma + 2rD^2 .
\end{aligned}
$$

The decoder and a latent block have identical parameter counts; the encoder carries the extra
$2D_cD_c' + 2D_\gamma^2$ parameters of the coordinate and conditioning value/output projections.
For the reference configuration ($D = 512$, $D_c = D_c' = D_\gamma = 256$, $N = 512$, $N_b = 12$,
$r = 2$, $H = 8$) the measured backbone size is

| Component | Parameters |
|---|---|
| Latent arrays | $0.52\,$M |
| Encoder block | $3.29\,$M |
| Latent blocks ($12\times 3.03\,$M) | $36.30\,$M |
| Decoder block | $3.03\,$M |
| **Total (backbone only)** | **$43.14\,$M** |

Embedding and output heads are excluded. Crucially, the parameter count is *independent of $L$*,
and depends on $N$ only through the $0.52\,$M latent arrays: $N$ trades computation and
representational capacity, not model size.

---

## 13. Relation to the Perceiver family

| | Perceiver | Perceiver IO | This work |
|---|---|---|---|
| Input→latent cross-attention | repeated, weight-shared | once | **once** |
| Latent → output | pooling + classifier | learned task queries | **input tokens as queries** |
| Latent positional information | none (fixed learned latents) | none | **learned + data-updated coordinate stream** |
| Conditioning | none | none | **adaptive normalization; data-updated latent conditioning stream** |
| Output layout | scalar / class | arbitrary query set | **identical to input (per-source grids)** |

Three departures are specific to the present setting.

1. **Single encode.** Information flows from the observations into the latents exactly once. The
   original Perceiver interleaves repeated cross-attends with the latent stack to let the model
   re-query the input after refining its latents. Here this is deliberately omitted to keep the cost
   at $2LN$, and because the decoder residual (11) already preserves a full-resolution path from
   input to output. Reintroducing periodic cross-attends is a natural extension: the encoder block
   has signature $(Z,U,\Psi)\times(X,C,\Gamma) \to (Z,U,\Psi)$ and can be re-applied every $k$
   blocks, either with fresh or with shared weights.

2. **Three-stream latents.** Latents are not featureless slots: they carry a coordinate embedding
   used in the relative positional bias and a conditioning vector used in the adaptive
   normalization, both initialized as free parameters and updated once from the data. This is what
   allows the same coordinate-biased attention operator to be used unchanged in the encoder, the
   latent stack and the decoder.

3. **Query-side output.** Because the reconstruction target lives on the observation grids, the
   decoder queries are the input tokens themselves rather than the task-specific queries of
   Perceiver IO. The architecture therefore keeps the exact input/output contract of the
   full-attention backbone and is substitutable for it without touching the embedding stage, the
   output heads, or the loss.

---

## Appendix: correspondence with the implementation

| Object in the text | Code |
|---|---|
| Merge / split (§3) | `merge_sources`, `split_sources` in `models/sequence_ops.py` |
| Coordinate-biased attention, Eq. (1)–(2), Proposition | `SpatiotemporalFlashAttention` in `models/flash_attention.py` |
| Multi-stream cross-attention, Eq. (3); head-major packing | `MultiStreamCrossAttention`, `pack_value_streams`, `unpack_value_streams` in `models/perceiver/cross_attention.py` |
| Adaptive conditional normalization, Eq. (4)–(5) | `SequenceAdaptiveConditionalNormalization` in `models/acn.py` |
| Encoder block, Eq. (6)–(8) | `PerceiverEncoderBlock` in `models/perceiver/blocks.py` |
| Latent blocks, Eq. (9) | `FullSequenceAttention` (`models/transformer/full_sequence_att.py`) + `SequenceFeedForward` |
| Decoder block, Eq. (10)–(11) | `PerceiverDecoderBlock` in `models/perceiver/blocks.py` |
| Full forward pass (§11) | `PerceiverBackbone.forward` in `models/perceiver/backbone.py` |
| Input embeddings (§3) | `SourcetypeEmbedding2d` in `models/embedding_layers.py` |
| Reference configuration | `configs/model/perceiver_12b_d512.yaml`, `configs/model/perceiver_12b_d256.yaml` |

Minor implementation details omitted from the presentation above:

- In the encoder and decoder blocks the adaptive normalization of the cross-attention sublayer is
  written inline rather than through the `SequenceAdaptiveConditionalNormalization` wrapper, because
  the wrapper assumes a single-sequence sublayer of signature
  `SourceEmbedding → Tensor`, whereas the cross-attention consumes two sequences and returns three
  streams. The computation is identical to Eq. (4)–(5).
- QK-normalization is applied jointly over the concatenated $[q\,\|\,k]$ vector in the latent
  self-attention (a single `Linear(D, 2D_a)` followed by one `RMSNorm`), and separately per
  projection in the cross-attention blocks.
- The key/value sequence of a cross-attention is not normalized before its projections; only the
  keys are RMS-normalized *after* projection, as part of QK-normalization.
- Only `positional_encoding="rpb"` (relative positional bias) is supported by this backbone; the
  RoPE variant available for the full-attention backbone is not implemented here, since latents have
  no physical coordinates on which a rotary encoding could be defined.
- Gradient checkpointing, when enabled, is applied at the granularity of the encoder block, of each
  sublayer of the latent blocks, and of the decoder block.
