1{selected_literal(L):node(T,X,L,B)}.

node(T,X,L,0..1) :- node(T,X,L,B),not selected_literal(L).

next_node(T,LX) :- node(T,0,L,1),left_node(T,0,LX).
next_node(T,RX) :- node(T,0,L,0),right_node(T,0,RX).

next_node(T,LX) :- next_node(T,X),node(T,X,L,1),left_node(T,X,LX).
next_node(T,RX) :- next_node(T,X),node(T,X,L,0),right_node(T,X,RX).

weight(T,W):-next_node(T,X),leaf_node(T,X,W).

best_weight(T,BW) :- weight(T, _),BW = #max{W:weight(T,W)}.
worst_weight(T,WW) :- weight(T, _),WW = #min{W:weight(T,W)}.

valid :- SW = #sum{BW:best_weight(_,BW)},SW<=0,pre_forest(0).
valid :- SW = #sum{WW:worst_weight(_,WW)},SW>0,pre_forest(1).

:- not valid.

#heuristic selected_literal(F). [1,false]

#show selected_literal/1.
