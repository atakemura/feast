from ast import YieldFrom
from unittest import result
import numpy as np
import json
import sys
import re
import math
import resource
import pandas as pd
import os
import subprocess
import itertools
import time
import csv
import warnings
import re

from functools import reduce
from sklearn.base import is_classifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from sklearn.tree import _tree
from sklearn.utils.validation import check_is_fitted
from collections import Counter


from copy import deepcopy
from collections import defaultdict
from functools import reduce, partial
from multiprocessing import Pool
from psutil import cpu_count
from operator import and_
import xgboost as xgb

from tree_asp.rule import Rule, Condition, Rule3
from tree_asp.rf_sufficient_explanation import rf_sufficient_explanation_test as rf_sufficient_explanation


TIMEOUT = 100  # TODO: 100


warnings.filterwarnings('ignore', category=UserWarning)


class OnlyLeafFoundException(BaseException):
    pass


def extract_solving_time(clingo_output: str):
    # Extract the solving time from the clingo output
    match = re.search(r'Solving:\s([0-9.]+)s', clingo_output)
    solving_time = match.group(1) if match else None
    return float(solving_time) if solving_time else None


def extract_wasp_solving_time(wasp_output: str):
    # Extract the solving time from the wasp output
    match = re.search(r'Solving time\s+:\s([0-9.]+)\s+s', wasp_output)
    solving_time = match.group(1) if match else None
    return float(solving_time) if solving_time else None


class DTLocalRuleExtractor:
    def __init__(self, verbose=False):
        self.feature_names = None
        self.verbose = verbose
        self.asp_fact_str = None
        self.fitted_ = False
        self.rules_ = None
        self.conditions_ = None
        self.metric_averaging = None
        self.model = None
        self.direct_len = []
        self.suf_len = []
        self.minimal_len = []
        self.con_len = []
        self.sufficient_explanations = []
        self.minimal_suf = []
        self.contrastive_explanations = []
        self.suf_time_list = []
        self.suf_solving_time_list = []
        self.con_time_list = []
        self.con_solving_time_list = []
        self.path_sufficient_explanation = []
        self.path_contrastive_explanations = []
        self.unique_node = None 
        self.literal_len = []
        ### result_dicts
        self.suf_result_dict = []
        self.con_result_dict = []

    def fit(self, X, y, sample_X, x_valid, dataset, node_kaburi, model=None, feature_names=None, n_explanations=0,
            **params):
        if n_explanations <= 0:
            n_exp = '0'
        else:
            n_exp = str(n_explanations)

        exp_dir = 'tree_asp/tmp/dt'
        suf_dir = 'tree_asp/asp_encoding/local_suf.lp'
        con_dir = 'tree_asp/asp_encoding/local_con.lp'
        suf_path_dir = 'tree_asp/asp_encoding/local_suf_path.lp'
        con_path_dir = 'tree_asp/asp_encoding/local_con_path.lp'
        # validate the input model
        if model is None:
            raise ValueError('model parameter is required.')
        if not isinstance(model, DecisionTreeClassifier):
            raise ValueError('only DecisionTreeClassifier is supported at the moment.')
        check_is_fitted(model, 'tree_')
        self.model = model

        rule_id = 0
        rule_dict = {}
        for j in range(sample_X.shape[0]):#Xの行数文実行

            rule_info = []
            
            decision_tree = model
            # 要素がそのサンプルがそのノードを通過したかどうか（通過した場合は1、そうでない場合は0） 、
            # toarrayメソッドを使用して、このスパース行列を密な（通常の）numpy配列に変換
            decision_path = decision_tree.decision_path(sample_X).toarray()
            prediction = decision_tree.predict(sample_X)
            node_indicator = decision_path[j]
            feature = decision_tree.tree_.feature
            threshold = decision_tree.tree_.threshold
            node_index = np.delete(node_indicator.nonzero()[0],-1)
            rule_str_list = []
            for node_id in node_index:
                if sample_X.iloc[j, feature[node_id]] <= threshold[node_id]:
                    threshold_sign = "<="
                else:
                    threshold_sign = ">"
                rule_str = str(feature_names[feature[node_id]])+' '+threshold_sign+' '+str(threshold[node_id])
                rule_str_list.append(rule_str)
            
            rule_info.append(Rule3(idx = rule_id,node_id=node_index,rule_str=rule_str_list,predict_class=prediction[j]))
            rule_id = rule_id +1
            rule_dict[j] = rule_info

        for j in range(sample_X.shape[0]): #ASP計算
            experiment_tag = 'dt_{}_{}'.format(dataset,j)
            tmp_pattern_file = os.path.join(exp_dir, '{}_asp.txt'.format(experiment_tag))
            tmp_path_file = os.path.join(exp_dir, '{}_asp_path.txt'.format(experiment_tag))

            node_path = rule_dict[j][0].node_id  # 例[  0   1   2 160 161 162 163 164 172 173]
            self.direct_len.append(len(node_path))
            node_str = rule_dict[j][0].rule_str

            asp_str, tree_dict, path_str, tree_path_dict = (
                self.display_decision_tree(model, feature_names,
                                           sample_X.iloc[j].values.reshape(1, -1), node_kaburi, node_path))

            self.unique_node = len(tree_dict)
            self.literal_len.append(len(tree_dict))
            
            with open(tmp_pattern_file, "w", encoding='utf-8') as f:
                f.write(str(asp_str))

            with open(tmp_path_file, "w", encoding='utf-8') as f:
                f.write(str(path_str))
            
            node_dict = dict(zip(node_path, node_str))

            node_path_list=[]
            for node_path_each in node_path:
                node_path_list.append('path({}).'.format(node_path_each))
            
            asp_path = '\n'.join(node_path_list)

            # with open('dir_reason_result_len.csv', 'a', newline='') as file:
            #     writer = csv.writer(file)
            #     writer.writerow(['direct',len(node_str)])

            suf_start_time = time.time()
            try:
                o = subprocess.run(['clingo',
                                    suf_dir,
                                    tmp_pattern_file,
                                    n_exp,
                                    '--parallel-mode=8,split',
                                    '--heuristic=Domain',
                                    '--dom-mod=5,16',
                                    '--enum-mod=domRec',
                                    '--stats=2'
                                    ], capture_output=True, timeout=TIMEOUT, text=True)
                clingo_completed = True
            except subprocess.TimeoutExpired:
                o = None
                clingo_completed = False

            suf_end_time = time.time()
            suf_total_time = suf_end_time - suf_start_time

            if clingo_completed:
                lines = o.stdout.strip().split('\n')
                results = []

                for line in lines:
                    matches = re.findall(r'selected_node\((\d+)\)', line)
                    if matches:
                        results.append([int(match) for match in matches])

                sufficient_reason_list = []

                if results != []:
                    for exclude_list in results:
                        keys_not_in_list = [key for key in tree_dict if key not in exclude_list]
                        sufficient_reason_list.append(keys_not_in_list)

                else:
                    sufficient_reason_list = [node_path]

                sufficient_reason_list_str = []

                for lst in sufficient_reason_list:
                    sublist = [tree_dict[val] for val in lst if val in tree_dict]
                    sufficient_reason_list_str.append(sublist)

                sufficient_reason_list_str_un = []

                for rules_list in sufficient_reason_list_str:
                    unique_rules = []
                    for rule in rules_list:
                        if rule not in unique_rules:
                            unique_rules.append(rule)
                    sufficient_reason_list_str_un.append(unique_rules)

                unique_lists = [list(x) for x in set(tuple(x) for x in sufficient_reason_list_str_un)]

                suf_reason_filter = []

                for fil_list in unique_lists:
                    suf_fil = []
                    suf_range = []
                    suf_fil = self.filter_rules(fil_list)
                    suf_range = self.convert_conditions_to_ranges(suf_fil)
                    suf_reason_filter.append(suf_range)

                solving_time = extract_solving_time(o.stdout)

                self.sufficient_explanations.append(suf_reason_filter)
                self.suf_len.append(len(suf_reason_filter))
                self.suf_time_list.append(suf_total_time)
                self.suf_solving_time_list.append(solving_time)
            else:
                suf_reason_filter = []
                solving_time = None
                self.sufficient_explanations.append([])
                self.suf_len.append(0)
                self.suf_time_list.append(TIMEOUT)
                self.suf_solving_time_list.append(solving_time)

            suf_result_dict = {
                'dataset': dataset,
                'internal_index': j,
                'model': 'dt',
                'source': 'asp',
                'type': 'sufficient',
                'n_explanations': n_explanations,
                'clingo_completed': clingo_completed,
                'explanation_length': len(suf_reason_filter),
                'explanation_list': suf_reason_filter,
                'time': suf_total_time,
                'solving_time': solving_time
            }
            self.suf_result_dict.append(suf_result_dict)

            # '''
            # lengths = [self.adjusted_length(sublist) for sublist in suf_reason_filter]
            #
            # # Find the minimum adjusted length
            # min_length = min(lengths)
            #
            # # Get all sublists with the minimum adjusted length
            # shortest_lists = [sublist for sublist, length in zip(suf_reason_filter, lengths) if length == min_length]
            #
            # #print(shortest_lists)
            # '''
            # # Find the minimum length from the lists
            # min_length = min(len(lst) for lst in unique_lists)
            #
            # # Extract lists that have the minimum length
            # min_suf_list = [lst for lst in unique_lists if len(lst) == min_length]
            #
            # min_suf_filter = []
            #
            # for fil_list in min_suf_list:
            #     min_fil = []
            #     min_range = []
            #     min_fil = self.filter_rules(fil_list)
            #     min_range = self.convert_conditions_to_ranges(min_fil)
            #     min_suf_filter.append(min_range)
            #
            # self.minimal_suf.append(min_suf_filter)
            # self.minimal_len.append(len(min_suf_filter))

            # #path_suf
            # try:
            #     o = subprocess.run(['clingo',
            #                         suf_path_dir,
            #                         tmp_pattern_file,
            #                         tmp_path_file,
            #                         n_exp,
            #                         '--parallel-mode=8,split',
            #                         '--heuristic=Domain',
            #                         '--dom-mod=5,16',
            #                         '--enum-mod=domRec'
            #                         ], capture_output=True, timeout=60, text=True)
            # except subprocess.TimeoutExpired:
            #     continue
            #
            # path_lines = o.stdout.strip().split('\n')
            # path_results = []
            #
            # for line in path_lines:
            #     matches = re.findall(r'selected_node\((\d+)\)', line)
            #     if matches:
            #         path_results.append([int(match) for match in matches])
            #
            # path_sufficient_reason_list = []
            #
            # if path_results !=[]:
            #     for exclude_list in path_results:
            #         keys_not_in_list = [key for key in tree_path_dict if key not in exclude_list]
            #         path_sufficient_reason_list.append(keys_not_in_list)
            #
            # else:
            #     path_sufficient_reason_list = [node_path]#node_pathは特徴量番号ではなく、ノード番号なことに注意
            #
            # self.path_sufficient_explanation.append(path_sufficient_reason_list)

            con_start_time = time.time()
            try:
                o = subprocess.run(['clingo',
                                    con_dir,
                                    tmp_pattern_file,
                                    n_exp,
                                    '--parallel-mode=8,split',
                                    '--heuristic=Domain',
                                    '--dom-mod=5,16',
                                    '--enum-mod=domRec',
                                    '--stats=2'
                                    ], capture_output=True, timeout=TIMEOUT, text=True)
                clingo_completed = True
            except subprocess.TimeoutExpired:
                o = None
                clingo_completed = False

            con_end_time = time.time()
            con_total_time = con_end_time - con_start_time

            if clingo_completed:
                lines = o.stdout.strip().split('\n')
                results = []

                for line in lines:
                    matches = re.findall(r'selected_node\((\d+)\)', line)
                    if matches:
                        results.append([int(match) for match in matches])

                contrastive_reason_list_str = []

                for lst in results:
                    sublist = [tree_dict[val] for val in lst if val in tree_dict]
                    contrastive_reason_list_str.append(sublist)

                con_unique_lists = [list(x) for x in set(tuple(x) for x in contrastive_reason_list_str)]
                con_reason_filter = []

                for fil_list in con_unique_lists:
                    con_fil = []
                    con_range = []
                    con_fil = self.filter_rules(fil_list)
                    con_range = self.convert_conditions_to_ranges(con_fil)
                    con_reason_filter.append(con_range)

                solving_time = extract_solving_time(o.stdout)

                self.contrastive_explanations.append(con_reason_filter)
                self.con_len.append(len(con_reason_filter))
                self.con_time_list.append(con_total_time)
                self.con_solving_time_list.append(solving_time)
            else:
                con_reason_filter = []
                solving_time = None
                self.contrastive_explanations.append([])
                self.con_len.append(0)
                self.con_time_list.append(TIMEOUT)

            con_result_dict = {
                'dataset': dataset,
                'internal_index': j,
                'model': 'dt',
                'source': 'asp',
                'type': 'contrastive',
                'n_explanations': n_explanations,
                'clingo_completed': clingo_completed,
                'explanation_length': len(con_reason_filter),
                'explanation_list': con_reason_filter,
                'time': con_total_time,
                'solving_time': solving_time
            }
            self.con_result_dict.append(con_result_dict)

            # try:
            #     o = subprocess.run(['clingo',
            #                         con_path_dir,
            #                         tmp_pattern_file,
            #                         tmp_path_file,
            #                         n_exp,
            #                         '--parallel-mode=8,split',
            #                         '--heuristic=Domain',
            #                         '--dom-mod=5,16',
            #                         '--enum-mod=domRec'
            #                         ], capture_output=True, timeout=60,text=True)
            # except subprocess.TimeoutExpired:
            #     continue
            #
            # path_con_lines = o.stdout.strip().split('\n')
            # path_con_results = []
            #
            # for line in path_con_lines:
            #     matches = re.findall(r'selected_node\((\d+)\)', line)
            #     if matches:
            #         path_con_results.append([int(match) for match in matches])
            #
            # self.path_contrastive_explanations.append(path_con_results)


    def display_decision_tree(self, tree, feature_names, data, node_kaburi, node_path):
        # 決定木の属性を取得
        n_nodes = tree.tree_.node_count
        children_left = tree.tree_.children_left
        children_right = tree.tree_.children_right
        feature = tree.tree_.feature
        threshold = tree.tree_.threshold
        values = tree.tree_.value
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prediction = tree.predict(data)

        pre_list = []
        pre_list.append('pre_class({}).'.format(int(prediction)))

        node_list = []
        node_child = []
        same = []
        unique_conditions=[]
        path_asp = []

        tree_dict = {}
        tree_path_dict = {}

        conditions_set = set()  # Using a set to automatically handle duplicates
        for i in range(n_nodes):
            if children_left[i] != children_right[i]:# Node is not a leaf
                condition = (feature_names[feature[i]],threshold[i])
                conditions_set.add(condition)

        unique_conditions = list(conditions_set)

        # 各ノードを表示
        for i in range(n_nodes):
            if children_left[i] != children_right[i]:  # これは内部ノード（葉でないノード）であることを確認します
                #print(f"Node {i}: {feature_names[feature[i]]} <= {threshold[i]:.2f} | Left Child: {children_left[i]} | Right Child: {children_right[i]}")
                node_child.append('left_node({},{}).'.format(int(i),int(children_left[i])))
                node_child.append('right_node({},{}).'.format(int(i),int(children_right[i])))
            else:
                distribution = values[i][0]
                predicted_class = distribution.argmax()
                predicted_class_prob = distribution[predicted_class] / distribution.sum()
                #print(f"Node {i}: Leaf node | Predicted Class: {predicted_class} | Probability: {predicted_class_prob:.2f}")
                node_list.append('leaf_node({},{}).'.format(int(i),int(predicted_class)))

        for node in range(n_nodes):
            if node in node_path:
                path_asp.append('path({},{}).'.format(int(node),unique_conditions.index((feature_names[feature[node]],threshold[node]))))
                tree_path_dict[unique_conditions.index((feature_names[feature[node]],threshold[node]))] =  f"{feature_names[feature[node]]} <= {threshold[node]}"
            if children_left[node] != children_right[node]:# 葉ノードでない場合、判定を評価
                if data[0, feature[node]] <= threshold[node]:
                    #print(f"Node {node}: Feature {feature_names[feature[node]]} ({data[0, feature[node]]:.2f}) <= {threshold[node]:.2f} -> Satisfies the condition (1)")
                    node_list.append('node({},{},{}).'.format(int(node),int(1),unique_conditions.index((feature_names[feature[node]],threshold[node]))))
                    tree_dict[unique_conditions.index((feature_names[feature[node]],threshold[node]))] =  f"{feature_names[feature[node]]} <= {threshold[node]}"

                else:
                    #print(f"Node {node}: Feature {feature_names[feature[node]]} ({data[0, feature[node]]:.2f}) > {threshold[node]:.2f} -> Does not satisfy the condition (0)")
                    node_list.append('node({},{},{}).'.format(int(node),int(0),unique_conditions.index((feature_names[feature[node]],threshold[node]))))
                    tree_dict[unique_conditions.index((feature_names[feature[node]],threshold[node]))] =  f"{feature_names[feature[node]]} > {threshold[node]}"
        
        
        '''
        for i,same_node in enumerate(node_kaburi.values()):
            for j in same_node:
                same.append('same({},{}).'.format(int(i),int(j)))

        asp_str = '\n'.join(pre_list) + '\n' + '\n'.join(node_list) + '\n' + '\n'.join(node_child)+ '\n'.join(same)
        '''

        asp_str = '\n'.join(pre_list) + '\n' + '\n'.join(node_list) + '\n' + '\n'.join(node_child)
        path_str = '\n'.join(path_asp)

        return asp_str, tree_dict, path_str, tree_path_dict
    
    def find_similar_nodes_from_input(self,node_id, identical_nodes_dict):
        node_id_int = int(node_id)  # 入力されたノードIDを整数に変換
        for nodes in identical_nodes_dict.values():
            if node_id_int in [int(node) for node in nodes]:  # 各ノードを整数として比較
                return [int(n) for n in nodes if n != node_id_int]
        return []
    
    def suf_len_make(self,model,X):
         return self.suf_len
    
    def con_len_make(self,model,X):
         return self.con_len
    
    def filter_rules(self,rules):
        rule_dict = {}

        for rule in rules:
            attribute, operator_and_value = rule.split(" ", 1)
            operator, value = operator_and_value.split(" ", 1)
            value = float(value)

            # If the attribute and operator combination doesn't exist in the dictionary, add it
            if (attribute, operator) not in rule_dict:
                rule_dict[(attribute, operator)] = value
            else:
                # For <= operator, store the smaller value
                if operator == "<=":
                    rule_dict[(attribute, operator)] = min(rule_dict[(attribute, operator)], value)
                # For > operator, store the larger value
                elif operator == ">":
                    rule_dict[(attribute, operator)] = max(rule_dict[(attribute, operator)], value)

        # Convert the dictionary back to a list of rules
        return [f"{attr} {op} {value}" for (attr, op), value in rule_dict.items()]
    
    def convert_conditions_to_ranges(self,conditions):
        # 変数の範囲を抽出
        ranges = {}
        for condition in conditions:
            variable, op_value = condition.split(' ', 1)
            operator, value = op_value.split(' ', 1)
            value = float(value)
            
            if variable not in ranges:
                if operator == '<=':
                    ranges[variable] = [None, value]
                elif operator == '>':
                    ranges[variable] = [value, None]
                else:
                    # 必要に応じて他のケースを処理
                    pass
            else:
                if operator == '<=':
                    ranges[variable][1] = min(ranges[variable][1], value) if ranges[variable][1] is not None else value
                elif operator == '>':
                    ranges[variable][0] = max(ranges[variable][0], value) if ranges[variable][0] is not None else value
                else:
                    # 必要に応じて他のケースを処理
                    pass

        # 望ましい出力形式にフォーマット
        formatted_ranges = []
        handled_variables = set()
        for condition in conditions:
            variable = condition.split(' ')[0]
            if variable in ranges and ranges[variable][0] is not None and ranges[variable][1] is not None and variable not in handled_variables:
                formatted_ranges.append(f"{variable} in ]{ranges[variable][0]}, {ranges[variable][1]}]")
                handled_variables.add(variable)
            elif variable not in handled_variables:
                formatted_ranges.append(condition)

        return formatted_ranges
    
    def adjusted_length(self,sublist):
        return sum(2 if re.search(r'in \]\d+\.\d+, \d+\.\d+\]', item) else 1 for item in sublist)



class CustomRuleClassifier:
    def __init__(self, rules):
        self.parsed_rules = [self.parse_rule(rule) for rule in rules]
    
    def parse_rule(self, rule):
        if "<=" in rule:
            feature, threshold = rule.split(" <= ")
            return (feature.strip(), float(threshold), "<=")
        elif "<" in rule:
            feature, threshold = rule.split(" < ")
            return (feature.strip(), float(threshold), "<")
        elif ">=" in rule:
            feature, threshold = rule.split(" >= ")
            return (feature.strip(), float(threshold), ">=")
        elif ">" in rule:
            feature, threshold = rule.split(" > ")
            return (feature.strip(), float(threshold), ">")
        else:
            raise ValueError(f"Unsupported rule: {rule}")
    
    def predict_single_row_cov(self, row):
        for feature, threshold, direction in self.parsed_rules:
            if direction == "<=" and not (row[feature] <= threshold):
                return False
            if direction == "<" and not (row[feature] < threshold):
                return False
            if direction == ">=" and not (row[feature] >= threshold):
                return False
            if direction == ">" and not (row[feature] > threshold):
                return False
        return True
    
    def predict_index(self, X):
        return X.index[X.apply(self.predict_single_row_cov, axis=1)].tolist()



class RFLocalRuleExtractor:
    def __init__(self, verbose=False):
        self.feature_names = None
        self.verbose = verbose
        self.asp_fact_str = None
        self.fitted_ = False
        self.rules_ = None
        self.conditions_ = None
        self.metric_averaging = None
        self.model = None
        self.direct_reason = None
        self.majo_reason = []
        self.rf_con_reason = []
        self.majo_time = []
        self.majo_solving_time = []
        self.con_time = []
        self.con_solving_time = []
        self.suf_time = []
        self.suf_solving_time = []
        self.literal_len = []
        self.suf_explanation = []
        self.suf_time = []
        ### result_dicts
        self.suf_result_dict = []
        self.con_result_dict = []
        self.maj_result_dict = []


    def fit(self, X, y, sample_X, x_valid, dataset, node_kaburi, model=None, feature_names=None, n_explanations=0,
            **params):
        if n_explanations <= 0:
            n_exp = '0'
        else:
            n_exp = str(n_explanations)

        # validate the input model
        exp_dir = 'tree_asp/tmp/rf'
        asp_dir = 'tree_asp/asp_encoding/local_ex.lp'
        suf_dir = 'tree_asp/asp_encoding/local_suf.lp'
        majo_dir = 'tree_asp/asp_encoding/local_majo.lp'
        rf_con_dir = 'tree_asp/asp_encoding/local_rf_con.lp'

        self.model = model
        self.direct_reason = []

        for input_instance_idx in range(sample_X.shape[0]):
            direct=[]
            direct = self.rf_direct_reason(sample_X.iloc[input_instance_idx].values.reshape(1, -1))
            self.direct_reason.append(direct)
        
        unique_conditions = self.extract_all_node_feature(model,feature_names)

        for instance_id in range(sample_X.shape[0]):
            print('processing instance: {}/{}'.format(instance_id, sample_X.shape[0]))

            experiment_tag = 'rf_{}_{}'.format(dataset,instance_id)
            tmp_pattern_file = os.path.join(exp_dir, '{}_asp.txt'.format(experiment_tag))
            tmp_dic_file = os.path.join(exp_dir, '{}_dic.txt'.format(experiment_tag))
            tmp_path_file = os.path.join(exp_dir, '{}_forest_pred.txt'.format(experiment_tag))
            marged_tree_dict = {}

            # asp_str, tree_dict, prediction = self.rf_to_asp(model, sample_X.iloc[instance_id].values.reshape(1, -1), unique_conditions, feature_names)
            asp_str, tree_dict, prediction, bool_instance, tree_pred_list = (
                self.rf_to_asp(model,
                               sample_X.iloc[instance_id].values.reshape(1, -1),
                               unique_conditions, feature_names))
            for each_tree_dic in tree_dict.values():
                marged_tree_dict.update(each_tree_dic)
            #prediction = model.predict(sample_X.iloc[instance_id].values.reshape(1, -1))
            tree_threshold = model.n_estimators
            #print(prediction)
            self.literal_len.append(len(marged_tree_dict))

            tree_asp_str = ('pre_forest({}).'.format(int(prediction)) +
                            'majo_tree_threshold({}).'.format(int(-((-tree_threshold) // 2))) +
                            'con_tree_threshold({}).'.format(int(tree_threshold) // 2) +
                            str(asp_str))

            with open(tmp_pattern_file, "w", encoding='utf-8') as f:
                f.write(tree_asp_str)
            
            with open(tmp_dic_file, "w", encoding='utf-8') as f:
                f.write(str(marged_tree_dict))

            ### SUFFICIENT ############################################################################################
            print('        sufficient explanation')

            suf_lit, suf_wasp_completed, suf_total_time, suf_solving_time = (
                self.mus_sufficient_reason(tree_asp_str, bool_instance, exp_dir,
                                           experiment_tag, n_explanations=n_explanations))

            expls = []
            for fs in suf_lit:
                if fs:
                    expl = []
                    for l in fs:
                        expl.append(marged_tree_dict[l])
                    expls.append(expl)

            self.suf_explanation.append(expls)
            self.suf_time.append(suf_total_time)
            self.suf_solving_time.append(suf_solving_time)

            suf_result_dict = {
                'dataset': dataset,
                'internal_index': instance_id,
                'model': 'rf',
                'source': 'asp',
                'type': 'sufficient',
                'n_explanations': n_explanations,
                'clingo_completed': suf_wasp_completed,
                'explanation_length': len(expls),
                'explanation_list': expls,
                'time': suf_total_time,
                'solving_time': suf_solving_time
            }
            self.suf_result_dict.append(suf_result_dict)

            ### MAJORITY ##############################################################################################
            print('        majority explanation')
            majo_start_time = time.time()

            try:
                o = subprocess.run(['clingo',
                                    majo_dir,
                                    tmp_pattern_file,
                                    n_exp,
                                    '--parallel-mode=8,split',
                                    '--heuristic=Domain',
                                    '--dom-mod=5,16',
                                    '--enum-mod=domRec',
                                    '--stats=2'
                                    ], capture_output=True, timeout=TIMEOUT, text=True)
                clingo_completed = True
            except subprocess.TimeoutExpired:
                o = None
                clingo_completed = False

            majo_end_time = time.time()
            majo_total_time = majo_end_time - majo_start_time

            if clingo_completed:
                lines = o.stdout.strip().split('\n')
                results = []

                for line in lines:
                    matches = re.findall(r'selected_feature\((\d+)\)', line)
                    if matches:
                        results.append([int(match) for match in matches])

                majo_reason_list = []

                if results !=[]:
                    for exclude_list in results:
                        keys_not_in_list = [key for key in marged_tree_dict if key not in exclude_list]
                        majo_reason_list.append(keys_not_in_list)

                else:
                    majo_reason_list = []

                majo_reason_str = []

                for lst in majo_reason_list:
                    sublist = [marged_tree_dict[val] for val in lst if val in marged_tree_dict]
                    majo_reason_str.append(sublist)

                solving_time = extract_solving_time(o.stdout)

                self.majo_reason.append(majo_reason_str)
                self.majo_time.append(majo_total_time)
                self.majo_solving_time.append(solving_time)
            else:
                majo_reason_str = []
                solving_time = None
                self.majo_solving_time.append(solving_time)
                self.majo_reason.append([])
                self.majo_time.append(TIMEOUT)

            maj_result_dict = {
                'dataset': dataset,
                'internal_index': instance_id,
                'model': 'rf',
                'source': 'asp',
                'type': 'majority',
                'n_explanations': n_explanations,
                'clingo_completed': clingo_completed,
                'explanation_length': len(majo_reason_str),
                'explanation_list': majo_reason_str,
                'time': majo_total_time,
                'solving_time': solving_time
            }
            self.maj_result_dict.append(maj_result_dict)

            ### CONTRASTIVE ###########################################################################################
            # contrastive reason計算
            print('        contrastive reason')
            con_start_time = time.time()
            try:
                o = subprocess.run(['clingo',
                                    rf_con_dir,
                                    tmp_pattern_file,
                                    n_exp,
                                    '--parallel-mode=8,split',
                                    '--heuristic=Domain',
                                    '--dom-mod=5,16',
                                    '--enum-mod=domRec',
                                    '--stats=2'
                                    ], capture_output=True, timeout=TIMEOUT, text=True)
                clingo_completed = True
            except subprocess.TimeoutExpired:
                o = None
                clingo_completed = False

            con_end_time = time.time()
            con_total_time = con_end_time - con_start_time

            if clingo_completed:
                lines = o.stdout.strip().split('\n')
                con_results = []

                for line in lines:
                    matches = re.findall(r'selected_feature\((\d+)\)', line)
                    if matches:
                        con_results.append([int(match) for match in matches])

                # 最も短いリストの長さを見つける
                min_length = min(len(lst) for lst in con_results)

                # 最も短いリストの長さと同じ長さのリストを抽出する
                con_shortest_lists = [lst for lst in con_results if len(lst) == min_length]

                contrastive_reason_list_str = []

                for lst in con_shortest_lists:
                    sublist = [marged_tree_dict[val] for val in lst if val in marged_tree_dict]
                    contrastive_reason_list_str.append(sublist)

                solving_time = extract_solving_time(o.stdout)
                #con_unique_lists = [list(x) for x in set(tuple(x) for x in contrastive_reason_list_str)]
                self.rf_con_reason.append(contrastive_reason_list_str)
                self.con_time.append(con_total_time)
                self.con_solving_time.append(solving_time)
            else:
                contrastive_reason_list_str = []
                solving_time = None
                self.rf_con_reason.append([])
                self.con_time.append(TIMEOUT)
                self.con_solving_time.append(solving_time)

            con_result_dict = {
                'dataset': dataset,
                'internal_index': instance_id,
                'model': 'rf',
                'source': 'asp',
                'type': 'contrastive',
                'n_explanations': n_explanations,
                'clingo_completed': clingo_completed,
                'explanation_length': len(contrastive_reason_list_str),
                'explanation_list': contrastive_reason_list_str,
                'time': con_total_time,
                'solving_time': solving_time
            }
            self.con_result_dict.append(con_result_dict)

    def rf_direct_reason(self,instance):
        pred_instance = self.model.predict(instance)
        paths = []
        for tree in self.model.estimators_:
            leaf_node = tree.apply(instance)
            path = tree.decision_path(instance).indices
            paths.append(path)

        feature_paths = []
        for tree, path in zip(self.model.estimators_, paths):
            features = [tree.tree_.feature[node] for node in path if tree.tree_.feature[node] != -2]
            feature_paths.append(features)

        detailed_paths = []
        for tree, path in zip(self.model.estimators_, paths):
            details = []
            for node in path:
                feature_index = tree.tree_.feature[node]
                threshold = tree.tree_.threshold[node] if feature_index != -2 else None
                if feature_index != -2:
                    details.append({
                        #"node": node,
                        "feature": feature_index if feature_index != -2 else None,
                        "threshold": threshold
                    })
            prediction = tree.predict(instance)[0]
            if prediction == pred_instance:
                detailed_paths.append(details)# "prediction": prediction
        
        return detailed_paths
    
    def find_similar_nodes_from_input(self,node_id, identical_nodes_dict):
        node_id_int = int(node_id)  # 入力されたノードIDを整数に変換
        for nodes in identical_nodes_dict.values():
            if node_id_int in [int(node) for node in nodes]:  # 各ノードを整数として比較
                return [int(n) for n in nodes if n != node_id_int]
        return []
    
    def transform_direct_reason(self,X):
        return self.direct_reason

    
    def extract_all_node_feature(self,rf,feature_names):
        all_conditions = set()
        for tree in rf.estimators_:
            conditions = self.extract_tree_conditions(tree, feature_names)
            all_conditions.update(conditions)

        return list(all_conditions)
    
    def extract_tree_conditions(self,tree, feature_names):
        tree_ = tree.tree_
        conditions = set()  # 重複を避けるためにsetを使用

        def recurse_tree(node):
            if tree_.feature[node] != -2:  # ノードがリーフでない場合
                name = feature_names[tree_.feature[node]]
                threshold = tree_.threshold[node]
                conditions.add((name, threshold))  # 名前と閾値のペアを追加
                recurse_tree(tree_.children_left[node])
                recurse_tree(tree_.children_right[node])

        recurse_tree(0)
        return conditions
    
    def rf_to_asp(self, rf, instance, unique_condition, feature_names):

        rf_asp_list = []
        rf_condition_dict = {}
        tree_pred_list = []
        lit_bool_set_list = []  # list of frozenset of tuples of ints

        for i, tree in enumerate(rf.estimators_):
            tree_asp_str,tree_dict,tree_pred,lit_bool_list = self.rf_display_decision_tree(i, tree, feature_names, instance, unique_condition)
            rf_asp_list.append(tree_asp_str)
            rf_condition_dict[i] = tree_dict
            tree_pred_list.append(tree_pred)
            lit_bool_set_list.append(lit_bool_list)
        
        forest_pred = max(tree_pred_list, key=tree_pred_list.count)
        
        rf_asp_list = '\n'.join([''.join(sublist) for sublist in rf_asp_list])

        # make boolean instance
        union = reduce(lambda x, y: x.union(y), lit_bool_set_list)
        bool_instance = [0] * len(union)
        for idx, val in union:
            bool_instance[idx] = val

        return rf_asp_list,rf_condition_dict,int(forest_pred), bool_instance, tree_pred_list

    def rf_display_decision_tree(self, tree_num, tree, feature_names, data, unique_conditions):
        # 決定木の属性を取得
        n_nodes = tree.tree_.node_count
        children_left = tree.tree_.children_left
        children_right = tree.tree_.children_right
        feature = tree.tree_.feature
        threshold = tree.tree_.threshold
        values = tree.tree_.value
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prediction = tree.predict(data)

        pre_list = []
        pre_list.append('pre_class({},{}).'.format(int(tree_num),int(prediction)))

        node_list = []
        node_child = []

        tree_dict = {}

        pre_list.append('tree({}).'.format(int(tree_num)))
        lit_bool_set = set()

        # 各ノードを表示
        for i in range(n_nodes):
            if children_left[i] != children_right[i]:  # これは内部ノード（葉でないノード）であることを確認します
                #print(f"Node {i}: {feature_names[feature[i]]} <= {threshold[i]:.2f} | Left Child: {children_left[i]} | Right Child: {children_right[i]}")
                node_child.append('left_node({},{},{}).'.format(int(tree_num),int(i),int(children_left[i])))
                node_child.append('right_node({},{},{}).'.format(int(tree_num),int(i),int(children_right[i])))
            else:
                distribution = values[i][0]
                predicted_class = distribution.argmax()
                predicted_class_prob = distribution[predicted_class] / distribution.sum()
                #print(f"Node {i}: Leaf node | Predicted Class: {predicted_class} | Probability: {predicted_class_prob:.2f}")
                node_list.append('leaf_node({},{},{}).'.format(int(tree_num),int(i),int(predicted_class)))

        for node in range(n_nodes):
            if children_left[node] != children_right[node]:# 葉ノードでない場合、判定を評価
                if data[0, feature[node]] <= threshold[node]:
                    #print(f"Node {node}: Feature {feature_names[feature[node]]} ({data[0, feature[node]]:.2f}) <= {threshold[node]:.2f} -> Satisfies the condition (1)")
                    node_list.append('node({},{},{},{}).'.format(int(tree_num),int(node),unique_conditions.index((feature_names[feature[node]],threshold[node])),int(1)))
                    tree_dict[unique_conditions.index((feature_names[feature[node]],threshold[node]))] =  f"{feature_names[feature[node]]} <= {threshold[node]}"
                    lit_bool_set.add((unique_conditions.index((feature_names[feature[node]], threshold[node])), int(1)))

                else:
                    #print(f"Node {node}: Feature {feature_names[feature[node]]} ({data[0, feature[node]]:.2f}) > {threshold[node]:.2f} -> Does not satisfy the condition (0)")
                    node_list.append('node({},{},{},{}).'.format(int(tree_num),int(node),unique_conditions.index((feature_names[feature[node]],threshold[node])),int(0)))
                    tree_dict[unique_conditions.index((feature_names[feature[node]],threshold[node]))] =  f"{feature_names[feature[node]]} > {threshold[node]}"
                    lit_bool_set.add(
                        (unique_conditions.index((feature_names[feature[node]], threshold[node])), int(0)))

        #asp_str = '\n'.join(pre_list) + '\n' + '\n'.join(node_list) + '\n' + '\n'.join(node_child)
        asp_str = pre_list+node_list+node_child

        return asp_str, tree_dict, int(prediction), frozenset(lit_bool_set)

    def mus_sufficient_reason(self, pgm, instance, exp_dir, experiment_tag, n_explanations=1):
        asp_base_encoding = """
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
        """

        ## list features
        asp_feature = [f'feature({i},{b}).' for i, b in enumerate(instance)]
        ## this is the 'guessing' atoms that needs to be in the separate file
        asp_lit = [f'fix_lit({i}).' for i in range(len(instance))]

        asp_instance = (''.join(asp_feature) +  # ''.join(asp_pre_forest) + ''.join(asp_pre_class) +
                        '{change(L) : not fix_lit(L),L=0..' + f'{len(instance) - 1}' + '}.')

        suf_start_time = time.time()
        tmp_pgm = asp_instance + '\n' + asp_base_encoding + '\n' + pgm

        tmp_enc_file = os.path.join(exp_dir, '{}_mus_enc.txt'.format(experiment_tag))
        tmp_ins_file = os.path.join(exp_dir, '{}_mus_ins.txt'.format(experiment_tag))

        with open(tmp_enc_file, 'w') as outfile:
            outfile.write(tmp_pgm)

        with open(tmp_ins_file, 'w') as outfile:
            outfile.write('\n'.join(asp_lit))

        # python ./wasp.py 04_enc.lp 04_ins.lp | clingo --output=smodels | ./wasp --mus=__debug__ -n0
        # o = subprocess.run(['/opt/conda/bin/python', './wasp_rewriter.py', './test_enc.lp', './test_ins',
        #                     '| /opt/conda/bin/clingo --output=smodels | ./wasp --mus=__debug__ -n0'], capture_output=True, timeout=120,
        #                    text=True)

        # First command
        p1 = subprocess.Popen(['/opt/conda/bin/python', 'tree_asp/wasp_rewriter.py', tmp_enc_file, tmp_ins_file],
                              stdout=subprocess.PIPE, text=True)

        # Second command
        p2 = subprocess.Popen(['/opt/conda/bin/clingo', '--output=smodels'],
                              stdin=p1.stdout, stdout=subprocess.PIPE, text=True)

        # Ensure the first process finishes to avoid a deadlock
        p1.stdout.close()

        # Third command
        try:
            p3 = subprocess.run(['tree_asp/wasp', '--mus=__debug__', '--stats=2', f'-n{n_explanations}'],
                                stdin=p2.stdout, capture_output=True, timeout=TIMEOUT, text=True)
            wasp_completed = True
        except subprocess.TimeoutExpired:
            p3 = None
            wasp_completed = False

        # Ensure the second process finishes to avoid a deadlock
        p2.stdout.close()

        if wasp_completed:
            # Get the output of the third command
            output = p3.stdout

            # Regular expression to match the numbers inside fix_lit()
            pattern = r'fix_lit\((\d+)\)'

            # Find all matches
            matches = re.findall(pattern, output)

            # Convert matches to integers (optional)
            matches = [int(match) for match in matches]

            end_suf_time = time.time()
            time_taken = end_suf_time - suf_start_time

            # get the solving time from stderr
            solving_time = extract_wasp_solving_time(p3.stderr)
        else:
            matches = None
            time_taken = None
            solving_time = None

        return [matches], wasp_completed, time_taken, solving_time


class XGLocalRuleExtractor:
    def __init__(self, verbose=False):
        self.feature_names = None
        self.verbose = verbose
        self.asp_fact_str = None
        self.fitted_ = False
        self.rules_ = None
        self.conditions_ = None
        self.metric_averaging = None
        self.model = None
        self.direct_reason = []
        self.ts_reason = []
        self.xg_con_reason = []
        self.ts_time = []
        self.ts_solving_time = []
        self.xg_con_time = []
        self.literal_len = []
        ### results
        self.ts_result_dict = []


    def fit(self, X, y, sample_X, sample_y, dataset,model=None, feature_names=None, **params):
        # validate the input model
        exp_dir = 'tree_asp/tmp/xg'
        ts_dir = 'tree_asp/asp_encoding/local_ts.lp'
        suf_dir = 'tree_asp/asp_encoding/local_suf.lp'

        self.model = model

        for instance_id in range(sample_X.shape[0]):
            experiment_tag = 'xg_{}_{}'.format(dataset, instance_id)
            tmp_pattern_file = os.path.join(exp_dir, '{}_asp.txt'.format(experiment_tag))
            tmp_dic_file = os.path.join(exp_dir, '{}_dic.txt'.format(experiment_tag))
            marged_tree_dict = {}

            prediction = model.predict(sample_X.iloc[instance_id].values.reshape(1, -1))
            
            asp_str, tree_dict = self.xg_to_asp(model, sample_X.iloc[instance_id].values.reshape(1, -1)[0], feature_names)
            #print(asp_str, tree_dict)
            direct = self.make_direct_reason(model,sample_X.iloc[instance_id].values.reshape(1, -1)[0],feature_names)
            self.direct_reason.append(direct)

            with open(tmp_pattern_file, "w", encoding='utf-8') as f:
                f.write('pre_forest({}).'.format(int(prediction[0]))+str(asp_str))

            with open(tmp_dic_file, "w", encoding='utf-8') as f:
                f.write(str(tree_dict))
            
            self.literal_len.append(len(tree_dict))
            

            ts_start_time = time.time()
            try:
                o = subprocess.run(['clingo',
                                    ts_dir,
                                    tmp_pattern_file,
                                    '1',
                                    '--parallel-mode=8,split',
                                    '--heuristic=Domain',
                                    '--dom-mod=5,16',
                                    '--enum-mod=domRec',
                                    '--stats=2'
                                    ], capture_output=True, timeout=TIMEOUT, text=True)
                clingo_completed = True
            except subprocess.TimeoutExpired:
                self.ts_time.append(TIMEOUT)
                o = None
                clingo_completed = False

            ts_end_time = time.time()
            ts_total_time = ts_end_time - ts_start_time

            if clingo_completed:
                lines = o.stdout.strip().split('\n')
                ts_results = []
                ts_result_str = []

                for line in lines:
                    matches = re.findall(r'selected_literal\((\d+)\)', line)
                    if matches:
                        ts_results.append([int(match) for match in matches])

                for lst in ts_results:
                    sublist = [tree_dict[val] for val in lst if val in tree_dict]
                    ts_result_str.append(sublist)

                solving_time = extract_solving_time(o.stdout)

                self.ts_reason.append(ts_result_str)
                self.ts_time.append(ts_total_time)
                self.ts_solving_time.append(solving_time)
            else:
                ts_result_str = []
                solving_time = None
                self.ts_reason.append([])
                self.ts_time.append(TIMEOUT)
                self.ts_solving_time.append(solving_time)

            ts_result_dict = {
                'dataset': dataset,
                'internal_index': instance_id,
                'model': 'xgb',
                'source': 'asp',
                'type': 'tree_specific',
                'clingo_completed': clingo_completed,
                'explanation_length': len(ts_result_str),
                'explanation_list': ts_result_str,
                'time': ts_total_time,
                'solving_time': solving_time
            }
            self.ts_result_dict.append(ts_result_dict)
    
    def xg_to_asp(self, model, instance, feature_names):
        trees = model.get_booster().get_dump()
        xg_literal_dict={}
        xg_asp_list = []
        for tree_index, tree in enumerate(trees):
            tree_asp_str, xg_new_dict = self.tree_to_asp(tree_index,tree,instance,feature_names,xg_literal_dict)
            xg_asp_list.append(tree_asp_str)
            xg_literal_dict.update(xg_new_dict)
        
        xg_asp_list = '\n'.join([''.join(sublist) for sublist in xg_asp_list])

        return xg_asp_list, xg_literal_dict

    def tree_to_asp(self,tree_num,tree,instance,feature_names,xg_literal_dict):
        node_list = []
        node_child = []
        nodes = tree.split('\n')
        for node in nodes:
            if node.strip():  # 空でない文字列を確認
                if 'leaf=' in node:
                    # リーフノードの処理
                    leaf_match = re.search(r'(\d+):leaf=([-\d.]+)', node)
                    if leaf_match:
                        leaf_id, leaf_value = leaf_match.groups()
                        #print(f"Leaf {leaf_id}: {leaf_value}")
                        node_list.append('leaf_node({},{},{}).'.format(int(tree_num),int(leaf_id),int(float(leaf_value)*1000)))
                else:
                    # 内部ノードの処理
                    internal_match = re.search(r'(\d+):\[(.+)<(.+)\] yes=(\d+),no=(\d+),missing=(\d+)', node)
                    # 辞書が空の場合、keyを0とする
                    if not xg_literal_dict:
                        new_key = 0
                    else:
                        # 辞書が空でない場合、最大のkeyに1を加える
                        new_key = max(xg_literal_dict.keys()) + 1

                    if internal_match:
                        node_id, feature, threshold, yes, no, missing = internal_match.groups()
                        node_child.append('left_node({},{},{}).'.format(int(tree_num),int(node_id),int(yes)))
                        node_child.append('right_node({},{},{}).'.format(int(tree_num),int(node_id),int(no)))
                        #print(f"Node {node_id}: Split on {feature} < {threshold}, Yes={yes}, No={no}, Missing={missing}")

                        #print(instance[feature_names.index(feature)])

                        if float(instance[feature_names.index(feature)]) < float(threshold):
                            condition = f'{feature} < {threshold}'
                            if condition not in xg_literal_dict.values():
                                xg_literal_dict[new_key] = condition
                            key = [k for k, v in xg_literal_dict.items() if v == condition]
                            node_list.append('node({},{},{},{}).'.format(int(tree_num),int(node_id),key[0],int(1)))
                            
                        else:
                            condition = f'{feature} >= {threshold}'
                            if condition not in xg_literal_dict.values():
                                xg_literal_dict[new_key] = condition
                            key = [k for k, v in xg_literal_dict.items() if v == condition]
                            node_list.append('node({},{},{},{}).'.format(int(tree_num),int(node_id),key[0],int(0)))
        asp_str = node_list+node_child
        return asp_str, xg_literal_dict
    
    def make_direct_reason(self,model,instance, feature_name):
        trees = model.get_booster().get_dump()
        xg_literal_dict={}
        xg_direct_reason = []
        for tree_index, tree in enumerate(trees):
            condition_list=self.get_path(tree, instance, feature_name)
            xg_direct_reason.extend(condition_list)
        unique_list = list(set(xg_direct_reason))

        return unique_list

    def get_path(self, tree, instance, feature_name):
        nodes = tree.split('\n')
        next_node = 0
        condition_list = []
        for node in nodes:
            if node:
                match_num = re.search(r'(\d+):', node)
                node_num = int(match_num.group(1))
                if next_node ==node_num:
                    condition, next_node = self.cheack_node(node, instance, feature_name)
                    if condition == 'node':
                        break
                    condition_list.append(condition)
        return condition_list
    
    def cheack_node(self, node, instance, feature_names):
        if 'leaf=' in node:
            return 'node',0
        else:
            # 内部ノードの処理
            internal_match = re.search(r'(\d+):\[(.+)<(.+)\] yes=(\d+),no=(\d+),missing=(\d+)', node)
            node_id, feature, threshold, yes, no, missing = internal_match.groups()
            if float(instance[feature_names.index(feature)]) < float(threshold):
                condition = f'{feature} < {threshold}'
                return condition, int(yes)
            else:
                condition = f'{feature} >= {threshold}'
                return condition, int(no)
