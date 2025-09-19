% for y=1, (1,1,1,1)
feature(1,1).
feature(2,1).
feature(3,1).
feature(4,1).
pre_forest(1).
%pre_class(0,1).
%pre_class(1,1).
%pre_class(2,1).

% for y=0, (0,1,0,0)
%feature(1,0).
%feature(2,1).
%feature(3,0).
%feature(4,0).
%pre_forest(0).
%pre_class(0,0).
%pre_class(1,1).
%pre_class(2,0).

{change(L) : not fix_lit(L),L=1..4}.

node(T,X,L) :- node(T,X,L,_).
new_node(T,X,L,0) :- change(L),node(T,X,L),feature(L,1).
new_node(T,X,L,1) :- change(L),node(T,X,L),feature(L,0).
new_node(T,X,L,B) :- node(T,X,L),feature(L,B),not change(L).
next_node(T,N2) :- new_node(T,0,L,1),left_node(T,0,N2).
next_node(T,N2) :- new_node(T,0,L,0),right_node(T,0,N2).
next_node(T,N2) :- next_node(T,N1),new_node(T,N1,L,1),left_node(T,N1,N2).
next_node(T,N2) :- next_node(T,N1),new_node(T,N1,L,0),right_node(T,N1,N2).
class(T,C) :- next_node(T,N1),leaf_node(T,N1,C).
invalid_tree(T) :- class(T,C),pre_forest(FC),C!=FC.
valid_tree(T) :- class(T,C),pre_forest(FC),C=FC.
valid_count(C) :- C=#count{T:valid_tree(T)}.
change_count(CL) :- CL=#count{L:change(L)}.
forest_changed :- VT=#count{T:invalid_tree(T)},con_tree_threshold(TH), VT>TH.
:- not forest_changed.

%#show class/2.
%#show change/1.
%#show next_node/2.
%#show new_node/4.
%#show valid_count/1.
%#show change_count/1.
#show forest_changed/0.
#show fix_lit/1.

%pre_forest(1).
majo_tree_threshold(2).
con_tree_threshold(1).
tree_threshold(1).
%pre_class(0,1).
tree(0).
node(0,0,4).
node(0,1,2).
node(0,2,3).
node(0,3,1).
leaf_node(0,4,1).
leaf_node(0,5,0).
leaf_node(0,6,0).
leaf_node(0,7,1).
leaf_node(0,8,0).
left_node(0,0,1).
right_node(0,0,8).
left_node(0,1,2).
right_node(0,1,7).
left_node(0,2,3).
right_node(0,2,6).
left_node(0,3,4).
right_node(0,3,5).

%pre_class(1,1).
tree(1).
node(1,0,2).
node(1,2,1).
node(1,3,4).
leaf_node(1,1,1).
leaf_node(1,4,1).
leaf_node(1,5,0).
leaf_node(1,6,0).
left_node(1,0,1).
right_node(1,0,2).
left_node(1,2,3).
right_node(1,2,6).
left_node(1,3,4).
right_node(1,3,5).

%pre_class(2,1).
tree(2).
node(2,0,3).
node(2,1,2).
node(2,2,4).
node(2,6,2).
node(2,7,4).
node(2,8,1).
node(2,12,1).
leaf_node(2,3,1).
leaf_node(2,4,0).
leaf_node(2,5,0).
leaf_node(2,9,1).
leaf_node(2,10,0).
leaf_node(2,11,0).
leaf_node(2,13,1).
leaf_node(2,14,0).
left_node(2,0,1).
right_node(2,0,6).
left_node(2,1,2).
right_node(2,1,5).
left_node(2,2,3).
right_node(2,2,4).
left_node(2,6,7).
right_node(2,6,12).
left_node(2,7,8).
right_node(2,7,11).
left_node(2,8,9).
right_node(2,8,10).
left_node(2,12,13).
right_node(2,12,14).