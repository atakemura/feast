from pyxai import Builder, Explainer


nodeT1_1 = Builder.DecisionNode(2, operator=Builder.GT, threshold=1, left=0.2, right=-0.5)
nodeT1_2 = Builder.DecisionNode(3, operator=Builder.GT, threshold=3, left=0.6, right=0.1)
nodeT1_3 = Builder.DecisionNode(1, operator=Builder.GT, threshold=0.5, left=nodeT1_2, right=nodeT1_1)

tree1 = Builder.DecisionTree(6, nodeT1_3)

nodeT2_1 = Builder.DecisionNode(5, operator=Builder.GT, threshold=1, left=0.3, right=-0.4)
nodeT2_2 = Builder.DecisionNode(4, operator=Builder.GT, threshold=2, left=0.5, right=nodeT2_1)

tree2 = Builder.DecisionTree(6, nodeT2_2)

nodeT3_1 = Builder.DecisionNode(6, operator=Builder.GT, threshold=2, left=0.4, right=-0.2)

tree3 = Builder.DecisionTree(6, nodeT3_1)

forest = Builder.BoostedTrees([tree1, tree2, tree3], n_classes=2)

explainer = Explainer.initialize(forest)

#
explainer.set_instance((0,1,0,0,0,0))

# print(explainer.is_sufficient_reason(()))

ts = explainer.tree_specific_reason()

print('target', explainer.target_prediction)
print('tree-specific')
print(ts)
print('is -5, -6 ts', explainer.is_tree_specific_reason((-5,-6)))
print('is -4, -6 ts', explainer.is_tree_specific_reason((-4,-6)))
print('is -4, -1 ts', explainer.is_tree_specific_reason((-4,-1)))
print('is -5, -1 ts', explainer.is_tree_specific_reason((-5,-1)))
print('is -6, -1 ts', explainer.is_tree_specific_reason((-6,-1)))