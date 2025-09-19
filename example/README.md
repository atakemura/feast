
# Decision Tree

## Sufficient

```
clingo tree_dt.lp dt_sufficient.lp --parallel-mode=8 --heuristic=Domain --dom-mod=5,16 --enum-mod=domRec 0
```

```
Answer: 1
selected_literal(2)
SATISFIABLE
```

So out of 3 nodes, selected_node(0) and selected_node(1) are the sufficient explanation.

## Contrastive

```
clingo tree_dt.lp dt_contrastive.lp --parallel-mode=8 --heuristic=Domain --dom-mod=5,16 --enum-mod=domRec 0
```

```
Answer: 1
selected_literal(1)
Answer: 2
selected_literal(0)
SATISFIABLE
```

These are the contrastive explanations.

----

# Random Forest

## Sufficient

To compute the MUS one must use WASP (another answer set solver).

```
python wasp_rewriter.py rf_sufficient_s1_enc.lp rf_sufficient_s1_ins.lp | clingo --output=smodels | ./wasp --mus=__debug__ -n0
```

```
WASP 2.0

[MUS #1]: __debug__(fix_lit(6)) __debug__(fix_lit(3))
[MUS #2]: __debug__(fix_lit(6)) __debug__(fix_lit(2)) __debug__(fix_lit(1))
[MUS #3]: __debug__(fix_lit(3)) __debug__(fix_lit(2)) __debug__(fix_lit(1))
```

## Contrastive

```
clingo tree_rf.lp rf_contrastive.lp --parallel-mode=8 --heuristic=Domain --dom-mod=5,16 --enum-mod=domRec 0
```

```
Answer: 1
selected_literal(1) selected_literal(3)
Answer: 2
selected_literal(1) selected_literal(6)
Answer: 3
selected_literal(2) selected_literal(6)
Answer: 4
selected_literal(3) selected_literal(6)
Answer: 5
selected_literal(2) selected_literal(3)
SATISFIABLE
```

These are the contrastive explanations.


## Majority

```
clingo tree_rf.lp rf_majority.lp --parallel-mode=8 --heuristic=Domain --dom-mod=5,16 --enum-mod=domRec 0
```

```
Answer: 1
selected_literal(3) selected_literal(4) selected_literal(5)
Answer: 2
selected_literal(1) selected_literal(2) selected_literal(4) selected_literal(5)
Answer: 3
selected_literal(4) selected_literal(5) selected_literal(6)
SATISFIABLE
```

which corresponds to
```
(1,2,6)
(3,6)
(1,2,3)
```
respectively.

----

# Boosting tree

## Tree Specific

```
clingo tree_xgb.lp xgb_tree_specific.lp --parallel-mode=8 --heuristic=Domain --dom-mod=5,16 --enum-mod=domRec 1
```

```
Answer: 1
selected_literal(6) selected_literal(5)
SATISFIABLE
```