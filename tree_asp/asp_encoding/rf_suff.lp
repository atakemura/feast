{selected_literal(L):literal(L)}.

new_node(T,X,L,0) :- selected_literal(L),node(T,X,L,1).
new_node(T,X,L,1) :- selected_literal(L),node(T,X,L,0).
new_node(T,X,L,B) :- node(T,X,L,B),not selected_literal(L).

next_node(T,N2) :- new_node(T,0,L,1),left_node(T,0,N2).
next_node(T,N2) :- new_node(T,0,L,0),right_node(T,0,N2).

next_node(T,N2) :- next_node(T,N1),new_node(T,N1,L,1),left_node(T,N1,N2).
next_node(T,N2) :- next_node(T,N1),new_node(T,N1,L,0),right_node(T,N1,N2).

class(T,C):-next_node(T,N1),leaf_node(T,N1,C).

valid_tree(T) :- class(T,C),pre_forest(FC),C=FC.

true :- VT = #count{T : valid_tree(T)},con_tree_threshold(TH),VT>TH.

#show true/0.