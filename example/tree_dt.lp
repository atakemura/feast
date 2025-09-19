% Decision Tree with 3 internal nodes and 4 leaves
% instance 1,1,0 -> predict 0

node(0,0,1).
node(1,1,1).
node(4,2,0).
leaf_node(2,1).
leaf_node(3,0).
leaf_node(5,1).
leaf_node(6,0).

left_node(0,1).
right_node(0,4).
left_node(1,2).
right_node(1,3).
left_node(4,5).
right_node(4,6).
