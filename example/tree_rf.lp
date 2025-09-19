% Random Forest with 3 trees
% tree 1 - 2 node 3 leaves
% tree 2 - 2 node 3 leaves
% tree 3 - 2 node 3 leaves

% node (tree_id, node_id, feature_id, binary)
% instance 1,1,1,0,0,1 -> predict 1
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
