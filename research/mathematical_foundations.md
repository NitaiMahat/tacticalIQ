# Mathematical foundations

| Concept | Definition and notation | Relevance, assumptions, limitations and approach |
|---|---|---|
| Position | $p_i(t)=(x_i(t),y_i(t))$ | Preserve original axes and units with metadata. |
| Team matrix | $P_t\in\mathbb{R}^{N\times2}$ | Rows represent observed players; retain identities and missingness. |
| Tracking tensor | $X\in\mathbb{R}^{T\times N\times2}$ | Requires consistent identity and time axes; use validity masks for incomplete records. |
| Euclidean distance | $d(p,q)=\sqrt{(p_x-q_x)^2+(p_y-q_y)^2}$ | Meaningful with equal metric units; normalized axes have unequal physical scale. |
| Centroid | $C(t)=N^{-1}\sum_i p_i(t)$ | Mean of observed positions, defined for $N>0$; missingness can bias it. |
| Centering | $p'_i=p_i-C$ | Preserves relative shape; save absolute positions too. |
| Translation invariance | $f(P+\mathbf{1}a^T)=f(P)$ | Centering has this algebraic property; usefulness for recognition is untested. |
| Permutation invariance | $f(\Pi P)=f(P)$ | Relevant to unordered formation shape, but identity remains essential for trajectories. Consider assignment or graph representations later. |
| Temporal autocorrelation | $\rho(k)=\operatorname{Cov}(X_t,X_{t+k})/\operatorname{Var}(X_t)$ | Under stationarity and finite nonzero variance; adjacent frames correlate, reducing effective sample size. |
| Leakage | Training receives information from held-out data. | Fit statistics on training only; prefer grouped splits. |
| Generalization | Expected loss on unseen observations from target distribution. | Requires independent representative holdouts; limited matches constrain estimates. |

Example: positions (2,4) and (6,8) have centroid (4,6) and centered positions (-2,-2), (2,2). Removing one player changes the observed centroid. Centering is a translation operation; imputation and statistical scaling solve different problems.

## Coordinate transformations (`src/tactiq/coordinates.py`)

Given physical pitch length $L > 0$ and width $W > 0$ (in meters; documented as $105 \times 68$ m for Metrica Samples 1–3, otherwise explicitly labeled `assumed`), all conversions execute in `float64`, preserve `NaN`s/partial pairs and out-of-bounds coordinates (no clipping), and do not flip attacking direction.

| Coordinate system | Unit | Origin | Axes | Nominal bounds |
| --- | --- | --- | --- | --- |
| `normalized_top_left` (Metrica raw) | normalized | top-left | $+x$ right, $+y$ down | $[0, 1] \times [0, 1]$ |
| `metric_top_left` | meters | top-left | $+x$ right, $+y$ down | $[0, L] \times [0, W]$ |
| `metric_bottom_left` (Cartesian / mplsoccer) | meters | bottom-left | $+x$ right, $+y$ up | $[0, L] \times [0, W]$ |
| `metric_center` | meters | center spot | $+x$ right, $+y$ up | $[-L/2, L/2] \times [-W/2, W/2]$ |

Forward and inverse mappings via `normalized_top_left` $(x, y)$:

- **To / from `metric_top_left`:** $x_m = x L$, $y_m = y W$; inverse $x = x_m / L$, $y = y_m / W$.
- **To / from `metric_bottom_left`:** $x_m = x L$, $y_m = (1 - y) W$; inverse $x = x_m / L$, $y = 1 - y_m / W$.
- **To / from `metric_center`:** $x_m = (x - 0.5) L$, $y_m = (0.5 - y) W$; inverse $x = x_m / L + 0.5$, $y = 0.5 - y_m / W$.

Note the physical aspect anisotropy in normalized Metrica units: $\Delta x = 0.01 \equiv 1.05$ m while $\Delta y = 0.01 \equiv 0.68$ m ($L/W \approx 1.54$). Euclidean distances and spatial areas must therefore be computed in verified metric units, never raw normalized coordinates.
