%% node status
feature(1,1).
feature(2,1).
feature(3,1).
feature(4,0).
feature(5,0).
feature(6,1).

%% generator
{change(L) : not fix_lit(L),L=1..6}.

%% sufficient condition
node(T,X,L) :- node(T,X,L,_).
new_node(T,X,L,0) :- change(L),node(T,X,L),feature(L,1).
new_node(T,X,L,1) :- change(L),node(T,X,L),feature(L,0).
new_node(T,X,L,B) :- node(T,X,L),feature(L,B),not change(L).
next_node(T,LX) :- new_node(T,0,L,1),left_node(T,0,LX).
next_node(T,RX) :- new_node(T,0,L,0),right_node(T,0,RX).
next_node(T,LX) :- next_node(T,X),new_node(T,X,L,1),left_node(T,X,LX).
next_node(T,RX) :- next_node(T,X),new_node(T,X,L,0),right_node(T,X,RX).
class(T,C) :- next_node(T,X),leaf_node(T,X,C).
invalid_tree(T) :- class(T,C),pre_forest(FC),C!=FC.
forest_changed :- VT=#count{T:invalid_tree(T)},con_tree_threshold(TH), VT>TH.
:- not forest_changed.

%% tree information
pre_forest(1).
con_tree_threshold(1).
majo_tree_threshold(2).

%% tree 1
%% node(T,X,L,B)
node(1,0,1,1).
node(1,1,2,1).
leaf_node(1,2,1).
leaf_node(1,3,0).
leaf_node(1,4,0).
left_node(1,0,1).
right_node(1,0,4).
left_node(1,1,2).
right_node(1,1,3).

%% tree 2
node(2,0,3,1).
node(2,2,4,0).
leaf_node(2,1,1).
leaf_node(2,3,1).
leaf_node(2,4,0).
left_node(2,0,1).
right_node(2,0,2).
left_node(2,2,3).
right_node(2,2,4).

%% tree 3
node(3,0,5,0).
node(3,2,6,1).
leaf_node(3,1,1).
leaf_node(3,3,1).
leaf_node(3,4,0).
left_node(3,0,1).
right_node(3,0,2).
left_node(3,2,3).
right_node(3,2,4).
