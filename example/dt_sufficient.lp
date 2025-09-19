1{selected_literal(L):node(X,L,B)}.

node(X,L,0..1) :- selected_literal(L),node(X,L,B).

next_node(LX) :- node(0,L,1),left_node(0,LX).
next_node(RX) :- node(0,L,0),right_node(0,RX).

next_node(LX) :- next_node(X),node(X,L,1),left_node(X,LX).
next_node(RX) :- next_node(X),node(X,L,0),right_node(X,RX).

class(C):-next_node(X),leaf_node(X,C).

invalid :- class(0),class(1).

:- invalid.

#heuristic selected_literal(L). [1,true]

#show selected_literal/1.