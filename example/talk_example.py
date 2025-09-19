import os
import sys
import numpy as np
import subprocess
import time
import xgboost as xgb

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from pyxai import Learning, Explainer

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.data_preparation import load_data
from tree_asp.local_rule_extractor import DTLocalRuleExtractor


# Helper functions for human-readable explanations
def features_to_strings(feature_indices, feature_names):
    """Convert feature indices to readable feature names"""
    if not feature_indices:
        return "No features"
    return [feature_names[i-1] for i in feature_indices if i > 0]


def explanation_to_string(explanation_indices, feature_names):
    """Convert explanation indices to readable string"""
    if not explanation_indices:
        return "No explanation found"
    feature_strings = features_to_strings(explanation_indices, feature_names)
    return " AND ".join(feature_strings) if feature_strings else "No valid features"


def dt_get_identical_nodes_dict(tree_):
    # returns the dict of identical nodes (feature and threshold) in the tree
    node_dict = {}
    identical_nodes_dict = {}
    for node_id in range(tree_.node_count):
        if tree_.children_left[node_id] != tree_.children_right[node_id]:  # not a leaf
            feature_index = tree_.feature[node_id]
            threshold = tree_.threshold[node_id]
            key = (feature_index, threshold)
            if key in node_dict:
                node_dict[key].append(node_id)
            else:
                node_dict[key] = [node_id]

    for key, nodes in node_dict.items():
        if len(nodes) > 1:
            identical_nodes_dict[key] = nodes

    return identical_nodes_dict


# # Method 2: Manual tree traversal for custom formatting
# print("\nCustom Tree Structure:")
# def print_tree_structure(tree, feature_names, class_names, node=0, depth=0):
#     """Print decision tree structure in a custom format"""
#     indent = "  " * depth
#
#     if tree.feature[node] != -2:  # Not a leaf
#         feature_name = feature_names[tree.feature[node]]
#         threshold = tree.threshold[node]
#         print(f"{indent}if {feature_name} <= {threshold:.3f}")
#
#         # Left child
#         print_tree_structure(tree, feature_names, class_names, tree.children_left[node], depth + 1)
#
#         print(f"{indent}else  # {feature_name} > {threshold:.3f}")
#
#         # Right child
#         print_tree_structure(tree, feature_names, class_names, tree.children_right[node], depth + 1)
#     else:  # Leaf
#         class_counts = tree.value[node][0]
#         predicted_class = class_names[np.argmax(class_counts)]
#         total_samples = int(np.sum(class_counts))
#         confidence = np.max(class_counts) / total_samples
#         print(f"{indent}predict: {predicted_class} (samples={total_samples}, confidence={confidence:.3f})")
#
# print_tree_structure(dt.tree_, list(X.columns), label_names)


# load credit german
print("Loading credit german dataset...")
X, y, nnf, label_names, oh, le = load_data('credit_g', basepath='dataset')
print(f"Dataset shape: {X.shape}, Labels: {label_names}")

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# train a decision tree - 3 max depth (for interpretability)
print("\nTraining Decision Tree with max depth 3...")
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)

# check accuracy
y_pred = dt.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Decision Tree Accuracy: {accuracy:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_names))

# Print decision tree structure
print("\n" + "="*50)
print("Decision Tree Structure")
print("="*50)

# Text representation (most readable)
print("Text Representation:")
tree_rules = export_text(dt, feature_names=list(X.columns), class_names=label_names)
print(tree_rules)

# Tree statistics
# Show which features are actually used in the tree
used_features = set(dt.tree_.feature[dt.tree_.feature >= 0])
used_feature_names = [X.columns[i] for i in sorted(used_features)]
print(f"\nTree Statistics:")
print(f"  Max depth: {dt.get_depth()}")
print(f"  Number of leaves: {dt.get_n_leaves()}")
print(f"  Number of nodes: {dt.tree_.node_count}")
print(f"  Features used: {len(set(dt.tree_.feature[dt.tree_.feature >= 0]))}")
print(f"  Used feature names: {used_feature_names}")


EXAMPLE_INDEX = 45

# Proposed ASP method
identical_nodes_dict = dt_get_identical_nodes_dict(dt.tree_)
dt_extractor = DTLocalRuleExtractor()
dt_extractor.fit(X_train, y_train, X_test.iloc[[EXAMPLE_INDEX]], X_test.iloc[[EXAMPLE_INDEX]], 'dataset', identical_nodes_dict, model=dt,
                 n_explanations=0,
                 feature_names=X_test.columns.to_list())
print("\n" + "="*50)
print("ASP sufficient explanation")
print(dt_extractor.suf_result_dict[0])
print("="*50)

print("\n" + "="*50)
print("ASP contrastive explanation")
print(dt_extractor.con_result_dict[0])
print("="*50)

#### PYXAI
# Convert sklearn decision tree to PyXAI format for explanations
# print("\nConverting decision tree to PyXAI format...")
learner, model = Learning.import_models(dt, feature_names=list(X.columns))
explainer_dt = Explainer.initialize(model)

# Get a test instance for explanation
test_instance = X_test.iloc[EXAMPLE_INDEX].values
explainer_dt.set_instance(test_instance)
print(f"Test instance: \n{X_test.iloc[EXAMPLE_INDEX].loc[used_feature_names]}")
print(f"Test instance prediction: {explainer_dt.target_prediction}")

# run sufficient
print("\nGenerating sufficient explanation...")
sufficient = explainer_dt.sufficient_reason()
print(f"Sufficient reason: {sufficient}")
print(f"Sufficient reason (readable): {explainer_dt.to_features(sufficient, eliminate_redundant_features=False)}")

# run contrastive
print("\nGenerating contrastive explanation...")
contrastive = explainer_dt.contrastive_reason()
print(f"Contrastive reason: {contrastive}")
print(f"Contrastive reason (readable): {explainer_dt.to_features(contrastive, eliminate_redundant_features=False)}")

# # optional: run rf suf, con, maj
# print("\n" + "="*50)
# print("Optional: Random Forest Explanations")
# print("="*50)
#
# # Train Random Forest
# rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
# rf.fit(X_train, y_train)
#
# # Check RF accuracy
# rf_pred = rf.predict(X_test)
# rf_accuracy = accuracy_score(y_test, rf_pred)
# print(f"Random Forest Accuracy: {rf_accuracy:.4f}")
#
# # Convert to PyXAI format
# learner_rf, model_rf = Learning.import_models(rf, feature_names=list(X.columns))
# explainer_rf = Explainer.initialize(model_rf)
# explainer_rf.set_instance(test_instance)
#
# print(f"RF Test instance prediction: {explainer_rf.target_prediction}")
#
# # RF explanations
# rf_sufficient = explainer_rf.sufficient_reason()
# rf_contrastive = explainer_rf.minimal_contrastive_reason()
# rf_majority = explainer_rf.majoritary_reason()
#
# print(f"RF Sufficient reason: {rf_sufficient}")
# print(f"RF Sufficient reason (readable): {explanation_to_string(rf_sufficient, list(X.columns))}")
# print(f"RF Contrastive reason: {rf_contrastive}")
# print(f"RF Contrastive reason (readable): {explanation_to_string(rf_contrastive, list(X.columns))}")
# print(f"RF Majoritary reason: {rf_majority}")
# print(f"RF Majoritary reason (readable): {explanation_to_string(rf_majority, list(X.columns))}")
#
# # optional: run xgb tree specific
# print("\n" + "="*50)
# print("Optional: XGBoost Tree Specific Explanations")
# print("="*50)
#
# # Train XGBoost
# xgb_model = xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
# xgb_model.fit(X_train, y_train)
#
# # Check XGB accuracy
# xgb_pred = xgb_model.predict(X_test)
# xgb_accuracy = accuracy_score(y_test, xgb_pred)
# print(f"XGBoost Accuracy: {xgb_accuracy:.4f}")
#
# # Note: XGBoost explanations would require additional conversion
# # For demonstration, we'll show the feature importance
# print("XGBoost Feature Importance:")
# feature_importance = xgb_model.feature_importances_
# for i, importance in enumerate(feature_importance[:10]):  # Top 10 features
#     print(f"{X.columns[i]}: {importance:.4f}")
#
# # ASP Method - Our abductive explanation approach using clingo
# print("\n" + "="*50)
# print("ASP Method - Abductive Explanations using Clingo")
# print("="*50)
#
# print("Generating ASP-based explanations for Decision Tree...")
# asp_extractor = DTLocalRuleExtractor(verbose=True)
#
# # We need to prepare sample data for ASP explanations
# sample_X = X_test.iloc[:1]  # Use first test instance
# x_valid = test_instance.reshape(1, -1)
#
# try:
#     # Run ASP explanations - this will generate .lp files and call clingo
#     asp_extractor.fit(X_train, y_train, sample_X, x_valid,
#                      dataset='credit_g', node_kaburi=0, model=dt,
#                      feature_names=list(X.columns), n_explanations=1)
#
#     print("ASP Sufficient explanations:")
#     for i, exp in enumerate(asp_extractor.sufficient_explanations):
#         print(f"  {i+1}. Indices: {exp}")
#         readable_exp = explanation_to_string(exp, list(X.columns))
#         print(f"     Readable: {readable_exp}")
#
#     print("ASP Contrastive explanations:")
#     for i, exp in enumerate(asp_extractor.contrastive_explanations):
#         print(f"  {i+1}. Indices: {exp}")
#         readable_exp = explanation_to_string(exp, list(X.columns))
#         print(f"     Readable: {readable_exp}")
#
#     print(f"ASP Sufficient time: {asp_extractor.suf_time_list[0]:.4f}s" if asp_extractor.suf_time_list else "N/A")
#     print(f"ASP Contrastive time: {asp_extractor.con_time_list[0]:.4f}s" if asp_extractor.con_time_list else "N/A")
#
# except Exception as e:
#     print(f"ASP explanation failed: {e}")
#     print("Note: ASP explanations require clingo to be installed and .lp files to be generated")
#
# print("Summary")
# print("="*50)
# print("Model Accuracies:")
# print(f"  Decision Tree: {accuracy:.4f}")
# print(f"  Random Forest: {rf_accuracy:.4f}")
# print(f"  XGBoost: {xgb_accuracy:.4f}")
#
# print("\nPyXAI Explanations (indices):")
# print(f"  DT Sufficient: {sufficient}")
# print(f"  DT Contrastive: {contrastive}")
# print(f"  RF Sufficient: {rf_sufficient}")
# print(f"  RF Contrastive: {rf_contrastive}")
# print(f"  RF Majoritary: {rf_majority}")
#
# print("\nPyXAI Explanations (readable features):")
# print(f"  DT Sufficient: {explanation_to_string(sufficient, list(X.columns))}")
# print(f"  DT Contrastive: {explanation_to_string(contrastive, list(X.columns))}")
# print(f"  RF Sufficient: {explanation_to_string(rf_sufficient, list(X.columns))}")
# print(f"  RF Contrastive: {explanation_to_string(rf_contrastive, list(X.columns))}")
# print(f"  RF Majoritary: {explanation_to_string(rf_majority, list(X.columns))}")
#
# print("\nComparison:")
# print("- PyXAI: Fast, built-in formal methods")
# print("- ASP: More flexible, can handle complex constraints, generates .lp files for inspection")
# print("- Both provide exact explanations (unlike SHAP/LIME which are approximate)")