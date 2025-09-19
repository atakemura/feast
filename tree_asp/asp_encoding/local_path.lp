1{selected_node(X):node(X,B)}.

node(X,0..1) :- selected_node(X).

node(X2,0..1) :- selected_node(X),same(N1,X1),same(N2,X2),X=X1,N1=N2.

next_node(N2) :- node(0,B),left_node(0,N2),B=1.
next_node(N2) :- node(0,B),right_node(0,N2),B=0.

next_node(N2) :- next_node(N1),node(N1,B),left_node(N1,N2),B=1.
next_node(N2) :- next_node(N1),node(N1,B),right_node(N1,N2),B=0.

class(B):-next_node(N1),leaf_node(N1,B).

invalid :- class(0),class(1).

valid :- not invalid,class(C),pre_class(P),C=P.

valid_node(X) :- selected_node(X),valid.

1{valid_node(X): selected_node(X),valid}.

#heuristic valid_node(X). [1,true]

#show valid_node/1.