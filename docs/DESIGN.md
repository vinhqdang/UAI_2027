# Design: Conformal prediction from label proportions via partial identification

## Problem
Calibration data arrive as bags B_j = {X_{j1},...,X_{jn_j}} with only the label
count vector N_j in Z_{>=0}^K (sum N_j = n_j). Instance labels are hidden.
Goal: prediction sets C_lam(x) = {y : s(x,y) <= lam} (nested in lam) with
marginal coverage for a test item drawn uniformly from a new, exchangeable bag:
P(Y_test in C(X_test)) >= 1 - alpha, with NO assumption on how bags were formed
(no "X | Y invariant across bags" mixture assumption).

## Key object: worst-case (sharp) bag coverage
Sigma(N_j) = labelings of the n_j items with counts N_j.
m_j(lam) = min_{sigma in Sigma(N_j)} sum_i 1{sigma_i in C_lam(X_ji)}   (worst case)
M_j(lam) = max_{sigma in Sigma(N_j)} sum_i 1{sigma_i in C_lam(X_ji)}   (best case)

Hall-type closed forms (C_i as bitmask over K labels, U subset of [K], N(U)=sum_{k in U} N_k):
  m_j = max_{U subseteq [K]} ( N(U) - #{i : U not subseteq C_i} )         (U = empty gives 0)
  M_j = min_{U subseteq [K]} ( N([K]\U) + #{i : C_i cap U != empty} )
Fast evaluation: per bag build histogram h over 2^K masks; superset-sum
(zeta transform) f(U) = sum_{S superset U} h(S) = #{i : U subseteq C_i};
then m_j = max_U ( N(U) - n_j + f(U) ). O(K 2^K) per bag, vectorised over bags.
Best case: g(U) = #{i : C_i cap U = empty} = #{i: C_i subseteq complement(U)} = subset-sum
of h at complement(U);  M_j = min_U ( N(comp U) + n_j - g(U) ).

Worst-case bag loss: L_j(lam) = 1 - m_j(lam)/n_j  in [0,1], nonincreasing in lam.

## Methods (each returns a threshold lam_hat on the score)
1. oracle   : split CP on true instance labels of all calibration items (reference).
2. pi_crc   : (OURS) conformal risk control on L_j:
              lam_hat = inf{lam : (m/(m+1)) Rhat(lam) + 1/(m+1) <= alpha}, Rhat = mean_j L_j.
3. pi_ucb   : (OURS, PAC) lam_hat = inf{lam : Rhat(lam) + sqrt(log(1/delta)/(2m)) <= alpha}.
4. pseudo   : max-likelihood pseudo-labels consistent with N_j (linear_sum_assignment on
              -log p over label slots), then split CP.
5. soft     : rescale p_hat rows within bag to match N_j (Sinkhorn / IPF, 50 iters) giving q_ik;
              estimated coverage(lam) = mean over items of sum_k q_ik 1{k in C_lam(x_i)};
              smallest lam with estimate >= 1-alpha.
6. mixreg   : mixture-regression estimator in the spirit of CP-LLP (assumes X|Y invariant):
              f_jk(lam) = (1/n_j) sum_i 1{k in C_lam(X_ji)}; for each k least squares of
              f_.k on proportion matrix Pi (rows N_j/n_j), coefficient on column k = c_k;
              coverage estimate = sum_k pibar_k clip(c_k,0,1); smallest lam with >= 1-alpha.

Score: LAC s(x,y) = 1 - p_hat(y|x). Threshold search: bisection over sorted unique
calibration scores (all losses monotone); the "all labels" threshold lam_max = 1 + eps.

## Bag formation regimes (pool -> bags of size n -> random 50/50 split of bags into cal/test)
- random     : random permutation, chunk.
- cluster    : KMeans (k = pool/(4n) clusters, n_init=1) on standardized features
               (PCA-50 if dim>50); order by cluster then by 1st PC; chunk. Feature-defined bags.
- predclass  : order by model predicted class, then by confidence; chunk.
               (calibration-aware aggregation design; violates mixture assumption.)
- purity(rho): key = label w.p. rho else uniform random value; sort by key; chunk.

## Experiments (alpha=0.1, delta=0.1, R=100 repetitions; bag split and bag formation reseeded)
E1 main table: datasets x {random, cluster, predclass} at n=8: coverage (mean, sd), set size.
E2 bag size sweep n in {1,2,4,8,16,32,64}: coverage and size vs n (2 datasets, random/cluster).
E3 purity sweep rho in {0,.25,.5,.75,.9,1} at n=16: size; slack L_j - l_j vs bound min(1, 2(1-pmax_j)).
E4 runtime of m_j: zeta transform vs scipy max-flow vs brute force (small).
E5 alpha sweep {0.05,0.1,0.2}.

Datasets (OpenML via sklearn.fetch_openml, cached): satimage (6 cl), pendigits (10),
covertype (7, subsample 40k), Fashion-MNIST (10), plus synthetic Gaussian mixture (K=5).
Model: HistGradientBoosting (tabular), MLP (Fashion-MNIST), trained on a disjoint 40% split.
