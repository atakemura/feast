
pre_forest(1).

node(0,0,1,0).
node(0,1,2,1).
node(0,4,3,0).
leaf_node(0,2,-500).
leaf_node(0,3,200).
leaf_node(0,5,100).
leaf_node(0,6,600).
left_node(0,0,1).
right_node(0,0,4).
left_node(0,1,2).
right_node(0,1,3).
left_node(0,4,5).
right_node(0,4,6).

node(1,0,4,0).
node(1,1,5,0).
leaf_node(1,2,-400).
leaf_node(1,3,300).
leaf_node(1,4,500).
left_node(1,0,1).
right_node(1,0,4).
left_node(1,1,2).
right_node(1,1,3).

node(2,0,6,0).
leaf_node(2,1,-200).
leaf_node(2,2,400).
left_node(2,0,1).
right_node(2,0,2).