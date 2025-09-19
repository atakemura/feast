from pyxai import Builder, Explainer


nodeT1_1 = Builder.DecisionNode(2, left=0, right=1)
nodeT1_3 = Builder.DecisionNode(3, left=0, right=1)
nodeT1_2 = Builder.DecisionNode(1, left=nodeT1_3, right=nodeT1_1)

tree1 = Builder.DecisionTree(3, nodeT1_2, force_features_equal_to_binaries=True)

explainer = Explainer.initialize(tree1)
# explainer.set_instance((0,1,0,0))
#

explainer.set_instance((1,1,0))

# print(explainer.is_sufficient_reason(()))

sufficient = explainer.sufficient_reason(n=None)
contrastive = explainer.contrastive_reason(n=None)

print('target:', explainer.target_prediction)

print('sufficient')
print(sufficient)

print('contrastive')
print(contrastive)
