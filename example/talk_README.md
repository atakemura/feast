
# Decision Tree

This decision tree can be represented as 7 literals.

0. checking_status_no_checking <= 0.50
1. duration <= 11.50
2. property_magnitude_real_estate <= 0.50
3. duration <= 47.50
4. other_payment_plans_none <= 0.50
5. purpose_new_car <= 0.50
6. age <= 32.50

Test instance

0. checking_status_no_checking        0.0
1. duration                          60.0
2. purpose_new_car                    0.0
3. property_magnitude_real_estate     0.0
4. age                               60.0
5. other_payment_plans_none           0.0

## Sufficient

```
clingo talk_ex_dt_tree.lp dt_sufficient.lp --heuristic=Domain --dom-mod=5,16 --enum-mod=domRec 0
```

```
Answer: 1
selected_literal(2) selected_literal(4) selected_literal(5) selected_literal(6)
SATISFIABLE
```

So out of 7 literals, selected_literal(0), selected_literal(1), selected_literal(3) are the sufficient explanation.

`checking_status_no_checking <= 0.50  &  duration > 11.50  &  duration > 47.50`  
which can be simplified to  
`checking_status_no_checking <= 0.50  &  duration > 11.50`  

## Contrastive

```
clingo talk_ex_dt_tree.lp dt_contrastive.lp --heuristic=Domain --dom-mod=5,16 --enum-mod=domRec 0
```

```
Answer: 1
selected_literal(3)
Answer: 2
selected_literal(1)
Answer: 3
selected_literal(0)
SATISFIABLE
```

All you have to do is flip one of
`checking_status_no_checking <= 0.50`
or
`duration > 11.50`
or
`duration > 47.50`  
then the prediction is flipped.

These are the contrastive explanations.
