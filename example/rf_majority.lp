1{selected_literal(L):node(T,X,L,B)}.
node(T,X,L,0..1) :- selected_literal(L),node(T,X,L,B).

next_node(T,LX) :- node(T,0,L,1),left_node(T,0,LX).
next_node(T,RX) :- node(T,0,L,0),right_node(T,0,RX).

next_node(T,LX) :- next_node(T,X),node(T,X,L,1),left_node(T,X,LX).
next_node(T,RX) :- next_node(T,X),node(T,X,L,0),right_node(T,X,RX).

class(T,C):-next_node(T,X),leaf_node(T,X,C).

invalid_tree(T) :- class(T,C),pre_forest(FC),C!=FC.


va :- VT = #count{T : invalid_tree(T)},majo_tree_threshold(TH),VT<TH.
:- not va.

#heuristic selected_literal(L). [1,true]

#show selected_literal/1.
