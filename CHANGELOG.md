# Changelog

## 1.0.0

Persist composition graphs as versioned data and reuse prepared pair
comparisons during repeated evaluations.

## 0.6.8

Add versioned data records for supported compositions and primitive graphs.
Prepare pair comparisons once for repeated evaluation without intermediate arrays.

## 0.6.7

Reuse frequency counts when evaluating single and paired candidate changes.
Tests cover repeated values and NaN handling.

Respect solution-dependent time limits during local search. An expired
conditional limit still allows the solver to evaluate candidates until
it has a feasible solution. Strict deadlines still interrupt a scan.
