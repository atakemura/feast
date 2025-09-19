1{selected_literal(L):node(T,X,L,B)}.
new_node(T,X,L,0) :- selected_literal(L),node(T,X,L,1).
new_node(T,X,L,1) :- selected_literal(L),node(T,X,L,0).

new_node(T,X,L,B) :- node(T,X,L,B),not selected_literal(L).

next_node(T,LX) :- new_node(T,0,L,1),left_node(T,0,LX).
next_node(T,RX) :- new_node(T,0,L,0),right_node(T,0,RX).

next_node(T,LX) :- next_node(T,X),new_node(T,X,L,1),left_node(T,X,LX).
next_node(T,RX) :- next_node(T,X),new_node(T,X,L,0),right_node(T,X,RX).

class(T,C):-next_node(T,X),leaf_node(T,X,C).

valid_tree(T) :- class(T,C),pre_forest(FC),C!=FC.

va :- VT = #count{T : valid_tree(T)},con_tree_threshold(TH),VT>TH.
:- not va.

#heuristic selected_literal(L). [1,false]

#show selected_literal/1.
