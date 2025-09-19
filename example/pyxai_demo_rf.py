from pyxai import Builder, Explainer


nodeT1_1 = Builder.DecisionNode(2, left=0, right=1)
nodeT1_2 = Builder.DecisionNode(1, left=0, right=nodeT1_1)

tree1 = Builder.DecisionTree(6, nodeT1_2, force_features_equal_to_binaries=True)


nodeT2_1 = Builder.DecisionNode(4, left=0, right=1)
nodeT2_2 = Builder.DecisionNode(3, left=nodeT2_1, right=1)

tree2 = Builder.DecisionTree(6, nodeT2_2, force_features_equal_to_binaries=True) #4 features but only 3 used

nodeT3_1 = Builder.DecisionNode(6, left=0, right=1)
nodeT3_2 = Builder.DecisionNode(5, left=nodeT3_1, right=1)

tree3 = Builder.DecisionTree(6, nodeT3_2, force_features_equal_to_binaries=True)
forest = Builder.RandomForest([tree1, tree2, tree3], n_classes=2)

explainer = Explainer.initialize(forest)
# explainer.set_instance((0,1,0,0))
#

explainer.set_instance((1,1,1,0,0,1))

# print(explainer.is_sufficient_reason(()))

sufficient = explainer.sufficient_reason()
contrastive = explainer.minimal_contrastive_reason(n=None)
majority = explainer.majoritary_reason(n=None)

print('sufficient')
print(sufficient)

print('contrastive')
print(contrastive)

print('majority')
print(majority)

print('------')
print(explainer.is_sufficient_reason((1,2,)))
print(explainer.is_sufficient_reason((3,)))
print('is 1,2,3 sufficient?', explainer.is_sufficient_reason((1,2,3)))
print('is 1,2,5 sufficient?', explainer.is_sufficient_reason((1,2,5)))
print('is 1,2,6 sufficient?', explainer.is_sufficient_reason((1,2,6)))
print('is 3,6 sufficient?', explainer.is_sufficient_reason((3,6)))
#
print('is 1,2,3 majority?', explainer.is_majoritary_reason((1,2,3)))
print('is 1,2,6 majority?', explainer.is_majoritary_reason((1,2,6)))
print('is 3,6 majority?', explainer.is_majoritary_reason((3,6)))