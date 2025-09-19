1{selected_feature(F):node(T,X,F,B)}.
new_node(T,X,F,0) :- selected_feature(F),node(T,X,F,1).
new_node(T,X,F,1) :- selected_feature(F),node(T,X,F,0).

new_node(T,X,F2,B) :- node(T,X,F2,B),not selected_feature(F2).

next_node(T,N2) :- new_node(T,0,F,1),left_node(T,0,N2).
next_node(T,N2) :- new_node(T,0,F,0),right_node(T,0,N2).

next_node(T,N2) :- next_node(T,N1),new_node(T,N1,F,1),left_node(T,N1,N2).
next_node(T,N2) :- next_node(T,N1),new_node(T,N1,F,0),right_node(T,N1,N2).

class(T,C):-next_node(T,N1),leaf_node(T,N1,C).

valid_tree(T) :- class(T,C),pre_forest(FC),C!=FC.

va :- VT = #count{T : valid_tree(T)},con_tree_threshold(TH),VT>TH.
:- not va.

#heuristic selected_feature(F). [1,false]

#show selected_feature/1.

