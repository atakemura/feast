1{selected_node(F):node(X,B,F)}.

node(X,0..1,F) :- selected_node(F),node(X,B,F).

next_node(N2) :- node(0,B,F),left_node(0,N2),B=1.
next_node(N2) :- node(0,B,F),right_node(0,N2),B=0.

next_node(N2) :- next_node(N1),node(N1,B,F),left_node(N1,N2),B=1.
next_node(N2) :- next_node(N1),node(N1,B,F),right_node(N1,N2),B=0.

class(B):-next_node(N1),leaf_node(N1,B).

invalid :- class(0),class(1).

%valid :- not invalid,class(C),pre_class(P),C=P.

valid_node(F) :- selected_node(F),invalid.

1{valid_node(F): selected_node(F),invalid}.

#heuristic valid_node(F). [1,false]

#show valid_node/1.
