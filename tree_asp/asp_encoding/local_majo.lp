1{selected_feature(F):node(T,X,F,B)}.
node(T,X,F,0..1) :- selected_feature(F),node(T,X,F,B).

next_node(T,N2) :- node(T,0,F,1),left_node(T,0,N2).
next_node(T,N2) :- node(T,0,F,0),right_node(T,0,N2).

next_node(T,N2) :- next_node(T,N1),node(T,N1,F,1),left_node(T,N1,N2).
next_node(T,N2) :- next_node(T,N1),node(T,N1,F,0),right_node(T,N1,N2).

class(T,C):-next_node(T,N1),leaf_node(T,N1,C).

invalid_tree(T) :- class(T,C),pre_forest(FC),C!=FC.


va :- VT = #count{T : invalid_tree(T)},majo_tree_threshold(TH),VT<TH.
:- not va.

#heuristic selected_feature(F). [1,true]

#show selected_feature/1.
