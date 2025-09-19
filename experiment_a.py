# run time measurement
# single explanation generation
# fixed parameters
# df: sufficient, contrastive
# rf: sufficient (seed not supported, n not supported),
#     contrastive (seed not supported, minimal only),
#     majority
# xgb: tree-specific

import pandas as pd
import shutil
import os
import warnings

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from timeout_decorator.timeout_decorator import TimeoutError
from timeout_decorator import timeout
from timeit import default_timer as timer
from pyxai import Learning, Explainer
from datetime import datetime
from xgboost import XGBClassifier

from dataset.data_preparation import load_data
from tree_asp.local_rule_extractor import DTLocalRuleExtractor, RFLocalRuleExtractor, XGLocalRuleExtractor


METRIC_AVG = 'weighted'
N_SPLITS = 5        # 5
N_INSTANCES = 5     # 100
SEED = 2020         # 2020
MAX_DEPTH = 3       # 6
N_ESTIMATORS = 5    # 100
TIMEOUT = 10        # 100
EXPERIMENT_DIR = 'result/experiment_a'


warnings.filterwarnings('ignore', category=UserWarning)


def print_time(s):
    # print with datetime
    print(f'{datetime.now()} {s}')


@timeout(TIMEOUT)
def sufficient_reason(explainer, n_explanations=0):
    start_time = timer()
    # RF explainer does not support 'n' and 'seed' parameters
    if 'rf' in str(type(explainer)).lower():
        sufficient_reasons = explainer.sufficient_reason()
    else:
        sufficient_reasons = explainer.sufficient_reason(n=Explainer.ALL if n_explanations == 0 else n_explanations)
    end_time   = timer()
    time_taken = end_time - start_time
    if n_explanations == 1 or 'rf' in str(type(explainer)).lower():
        sufficient_reasons_str = explainer.to_features(sufficient_reasons)
    else:
        sufficient_reasons_str = tuple(explainer.to_features(s) for s in sufficient_reasons)
    return sufficient_reasons, time_taken, sufficient_reasons_str


@timeout(TIMEOUT)
def minimal_sufficient_reason(explainer, n_explanations=0):
    start_time = timer()
    minimal_sufficient_reasons = explainer.minimal_sufficient_reason(
        n=Explainer.ALL if n_explanations == 0 else n_explanations, seed=SEED)
    end_time = timer()
    time_taken = end_time - start_time
    if n_explanations == 1:
        minimal_sufficient_reasons_str = explainer.to_features(minimal_sufficient_reasons)
    else:
        minimal_sufficient_reasons_str = tuple(explainer.to_features(s) for s in minimal_sufficient_reasons)
    return minimal_sufficient_reasons, time_taken, minimal_sufficient_reasons_str


@timeout(TIMEOUT)
def contrastive_reason(explainer, n_explanations=0):
    start_time = timer()
    contrastive_reasons = explainer.contrastive_reason(n=Explainer.ALL if n_explanations == 0 else n_explanations)
    end_time = timer()
    time_taken = end_time - start_time
    if n_explanations == 1:
        contrastive_reasons_str = explainer.to_features(contrastive_reasons)
    else:
        contrastive_reasons_str = tuple(explainer.to_features(s) for s in contrastive_reasons)
    return contrastive_reasons, time_taken, contrastive_reasons_str


@timeout(TIMEOUT)
def minimal_contrastive_reason(explainer, n_explanations=0):
    start_time = timer()
    contrastive_reasons = explainer.minimal_contrastive_reason(
        n=Explainer.ALL if n_explanations == 0 else n_explanations)
    end_time = timer()
    time_taken = end_time - start_time
    if n_explanations == 1:
        contrastive_reasons_str = explainer.to_features(contrastive_reasons)
    else:
        contrastive_reasons_str = tuple(explainer.to_features(s) for s in contrastive_reasons)
    return contrastive_reasons, time_taken, contrastive_reasons_str


@timeout(TIMEOUT)
def majority_reason(explainer, n_explanations=0):
    start_time = timer()
    majority_reasons = explainer.majoritary_reason(n=Explainer.ALL if n_explanations == 0 else n_explanations,
                                                   seed=SEED)
    end_time = timer()
    time_taken = end_time - start_time
    if n_explanations == 1:
        majority_reasons_str = explainer.to_features(majority_reasons)
    else:
        majority_reasons_str = tuple(explainer.to_features(s) for s in majority_reasons)
    return majority_reasons, time_taken, majority_reasons_str

@timeout(TIMEOUT)
def tree_specific_reason(explainer):
    ts_start_time = timer()
    tsr = explainer.tree_specific_reason()
    ts_str = explainer.to_features(tsr)
    ts_end_time = timer()
    ts_total_time = ts_end_time-ts_start_time
    return tsr, ts_total_time, ts_str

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


def rf_get_identical_nodes_dict(clf):
    all_nodes = []
    for tree_idx, tree in enumerate(clf.estimators_):
        feature = tree.tree_.feature
        threshold = tree.tree_.threshold
        node_info = list(zip(feature, threshold))

        for node_idx, info in enumerate(node_info):
            # (feature, threshold, tree index, node index)の形式で保存
            all_nodes.append((info[0], info[1], tree_idx, node_idx))

    # 重複するノードの情報を探す
    duplicates = {}
    for info in all_nodes:
        key = (info[0], info[1])  # featureとthresholdだけをキーとして使用
        if key in duplicates:
            duplicates[key].append((info[2], info[3]))  # tree indexとnode indexを保存
        else:
            duplicates[key] = [(info[2], info[3])]

    # 重複するノードの情報をフィルタリング
    duplicates = {key: val for key, val in duplicates.items() if len(val) > 1}

    return duplicates


def run_dt_experiment(dataset, n_explanations=0):
    X, y, nnf, label_names, oh, le = load_data(dataset, basepath='dataset')
    y = pd.Series(y)
    feature_names = X.columns.to_list()
    train_idx, valid_idx = train_test_split(X.index, test_size=0.2, random_state=SEED)

    dataset_tag = dataset.split('.')[0]
    experiment_tag = f'experiment_a_1_{dataset_tag}_dt'

    x_train = X.loc[train_idx]
    y_train = y.loc[train_idx]
    x_valid = X.loc[valid_idx]
    y_valid = y.loc[valid_idx]

    dt = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=SEED)
    dt.fit(x_train, y_train)
    dt_pred = dt.predict(x_valid)

    vanilla_metrics = {'accuracy':  accuracy_score(y_valid, dt_pred),
                       'precision': precision_score(y_valid, dt_pred, average=METRIC_AVG),
                       'recall':    recall_score(y_valid, dt_pred, average=METRIC_AVG),
                       'f1':        f1_score(y_valid, dt_pred, average=METRIC_AVG)}

    # learned tree parameters
    n_nodes = dt.tree_.node_count
    max_depth = dt.tree_.max_depth
    identical_nodes_dict = dt_get_identical_nodes_dict(dt.tree_)

    # sampled validation set
    sample_idx = x_valid.sample(n=N_INSTANCES, replace=True, random_state=SEED).index
    sampled_x_valid, sampled_y_valid = x_valid.loc[sample_idx], y_valid.loc[sample_idx]

    ### PYXAI #########################################################################################################
    # pyxai set up
    px_learner, px_model = Learning.import_models(dt, feature_names=feature_names)
    px_suf_results = []
    px_con_results = []
    for ins_idx in range(N_INSTANCES):
        explainer = Explainer.initialize(px_model, instance=sampled_x_valid.iloc[ins_idx].values)
        # sufficient reason
        try:
            suf_reasons, suf_time, suf_reasons_str = sufficient_reason(explainer, n_explanations)
            px_completed = True
        except TimeoutError:
            suf_reasons, suf_time, suf_reasons_str = [], TIMEOUT, []
            px_completed = False
        except Exception as e:
            print_time(f'Error in PyXAI DT sufficient reason: {str(e)}')
            suf_reasons, suf_time, suf_reasons_str = [], TIMEOUT, []
            px_completed = False
        px_suf_dict = {
            'dataset': dataset,
            'internal_index': ins_idx,
            'model': 'dt',
            'source': 'pyxai',
            'type': 'sufficient',
            'n_explanations': n_explanations,
            'pyxai_completed': px_completed,
            'explanation_length': len(suf_reasons),
            'explanation_str': suf_reasons_str,
            'explanation': suf_reasons,
            'time': suf_time,
            'vanilla_metrics': vanilla_metrics,
        }
        px_suf_results.append(px_suf_dict)

        # # minimal sufficient reason
        # try:
        #     min_suf_reasons, min_suf_time, min_suf_reasons_str = minimal_sufficient_reason(explainer)
        # except TimeoutError:
        #     min_suf_reasons, min_suf_time, min_suf_reasons_str = [], TIMEOUT, []

        # contrastive reason
        try:
            con_reasons, con_time, con_reasons_str = contrastive_reason(explainer, n_explanations)
            px_completed = True
        except TimeoutError:
            con_reasons, con_time, con_reasons_str = [], TIMEOUT, []
            px_completed = False
        except Exception as e:
            print_time(f'Error in PyXAI DT contrastive reason: {str(e)}')
            con_reasons, con_time, con_reasons_str = [], TIMEOUT, []
            px_completed = False
        px_con_dict = {
            'dataset': dataset,
            'internal_index': ins_idx,
            'model': 'dt',
            'source': 'pyxai',
            'type': 'contrastive',
            'n_explanations': n_explanations,
            'pyxai_completed': px_completed,
            'explanation_length': len(con_reasons),
            'explanation_str': con_reasons_str,
            'explanation': con_reasons,
            'time': con_time,
            'vanilla_metrics': vanilla_metrics,
        }
        px_con_results.append(px_con_dict)
    ### PYXAI #########################################################################################################

    ### ASP ###########################################################################################################
    dt_extractor = DTLocalRuleExtractor()
    dt_extractor.fit(x_train, y_train, sampled_x_valid, x_valid, dataset, identical_nodes_dict, model=dt,
                     n_explanations=n_explanations,
                     feature_names=feature_names)

    # sufficient reason
    suf = dt_extractor.suf_len_make(dt, sampled_x_valid)
    con = dt_extractor.con_len_make(dt, sampled_x_valid)
    ### ASP ###########################################################################################################

    # save the results
    px_suf_df = pd.DataFrame.from_records(px_suf_results)
    px_con_df = pd.DataFrame.from_records(px_con_results)
    asp_suf_df = pd.DataFrame.from_records(dt_extractor.suf_result_dict)
    asp_con_df = pd.DataFrame.from_records(dt_extractor.con_result_dict)
    concat_df = pd.concat([px_suf_df, px_con_df, asp_suf_df, asp_con_df], axis=0)

    with open(f'{EXPERIMENT_DIR}/{experiment_tag}.csv', 'a') as f:
        concat_df.to_csv(f, index=False)


def run_rf_experiment(dataset, n_explanations=0):
    X, y, nnf, label_names, oh, le = load_data(dataset, basepath='dataset')
    y = pd.Series(y)
    feature_names = X.columns.to_list()
    train_idx, valid_idx = train_test_split(X.index, test_size=0.2, random_state=SEED)

    dataset_tag = dataset.split('.')[0]
    experiment_tag = f'experiment_a_1_{dataset_tag}_rf'

    x_train = X.loc[train_idx]
    y_train = y.loc[train_idx]
    x_valid = X.loc[valid_idx]
    y_valid = y.loc[valid_idx]

    rf = RandomForestClassifier(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, n_jobs=8, random_state=SEED)
    rf.fit(x_train, y_train)
    rf_pred = rf.predict(x_valid)

    vanilla_metrics = {'accuracy':  accuracy_score(y_valid, rf_pred),
                       'precision': precision_score(y_valid, rf_pred, average=METRIC_AVG),
                       'recall':    recall_score(y_valid, rf_pred, average=METRIC_AVG),
                       'f1':        f1_score(y_valid, rf_pred, average=METRIC_AVG)}

    # learned tree parameters
    identical_nodes_dict = rf_get_identical_nodes_dict(rf)

    # sampled validation set
    sample_idx = x_valid.sample(n=N_INSTANCES, replace=True, random_state=SEED).index
    sampled_x_valid, sampled_y_valid = x_valid.loc[sample_idx], y_valid.loc[sample_idx]

    print_time("=" * 30 + " PYXAI start " + "=" * 30)
    ### PYXAI #########################################################################################################
    # pyxai set up
    px_learner, px_model = Learning.import_models(rf, feature_names=feature_names)
    px_suf_results = []
    px_con_results = []
    px_maj_results = []
    for ins_idx in range(N_INSTANCES):
        explainer = Explainer.initialize(px_model, instance=sampled_x_valid.iloc[ins_idx].values)
        # sufficient reason
        if n_explanations == 0:
            pass
        else:
            print_time("=" * 10 + " PYXAI Sufficient " + "=" * 30)
            try:
                suf_reasons, suf_time, suf_reasons_str = sufficient_reason(explainer, n_explanations)
                px_completed = True
            except TimeoutError:
                suf_reasons, suf_time, suf_reasons_str = [], TIMEOUT, []
                px_completed = False
                print_time('timed out')
            except Exception as e:
                print_time(f'Error in PyXAI RF sufficient reason: {str(e)}')
                suf_reasons, suf_time, suf_reasons_str = [], TIMEOUT, []
                px_completed = False
            px_suf_dict = {
                'dataset': dataset,
                'internal_index': ins_idx,
                'model': 'rf',
                'source': 'pyxai',
                'type': 'sufficient',
                'n_explanations': n_explanations,
                'pyxai_completed': px_completed,
                'explanation_length': len(suf_reasons),
                'explanation_str': suf_reasons_str,
                'explanation': suf_reasons,
                'time': suf_time,
                'vanilla_metrics': vanilla_metrics,
            }
            px_suf_results.append(px_suf_dict)

        # # minimal sufficient reason
        # try:
        #     min_suf_reasons, min_suf_time, min_suf_reasons_str = minimal_sufficient_reason(explainer)
        # except TimeoutError:
        #     min_suf_reasons, min_suf_time, min_suf_reasons_str = [], TIMEOUT, []

        # contrastive reason
        try:
            print_time("=" * 10 + " PYXAI Contrastive " + "=" * 30)
            con_reasons, con_time, con_reasons_str = minimal_contrastive_reason(explainer, n_explanations)
            px_completed = True
        except TimeoutError:
            con_reasons, con_time, con_reasons_str = [], TIMEOUT, []
            px_completed = False
            print_time('timed out')
        except Exception as e:
            print_time(f'Error in PyXAI RF contrastive reason: {str(e)}')
            con_reasons, con_time, con_reasons_str = [], TIMEOUT, []
            px_completed = False
        px_con_dict = {
            'dataset': dataset,
            'internal_index': ins_idx,
            'model': 'rf',
            'source': 'pyxai',
            'type': 'contrastive',
            'n_explanations': n_explanations,
            'pyxai_completed': px_completed,
            'explanation_length': len(con_reasons),
            'explanation_str': con_reasons_str,
            'explanation': con_reasons,
            'time': con_time,
            'vanilla_metrics': vanilla_metrics,
        }
        px_con_results.append(px_con_dict)

        # majority reason
        try:
            print_time("=" * 10 + " PYXAI Majority " + "=" * 30)
            maj_reasons, maj_time, maj_reasons_str = majority_reason(explainer, n_explanations)
            px_completed = True
        except TimeoutError:
            maj_reasons, maj_time, maj_reasons_str = [], TIMEOUT, []
            px_completed = False
            print_time('timed out')
        except Exception as e:
            print_time(f'Error in PyXAI RF majority reason: {str(e)}')
            maj_reasons, maj_time, maj_reasons_str = [], TIMEOUT, []
            px_completed = False
        px_maj_dict = {
            'dataset': dataset,
            'internal_index': ins_idx,
            'model': 'rf',
            'source': 'pyxai',
            'type': 'majority',
            'n_explanations': n_explanations,
            'pyxai_completed': px_completed,
            'explanation_length': len(maj_reasons),
            'explanation_str': maj_reasons_str,
            'explanation': maj_reasons,
            'time': maj_time,
            'vanilla_metrics': vanilla_metrics,
        }
        px_maj_results.append(px_maj_dict)
    ### PYXAI #########################################################################################################

    print_time("=" * 30 + " ASP start " + "=" * 30)
    ### ASP ###########################################################################################################
    rf_extractor = RFLocalRuleExtractor()
    rf_extractor.fit(x_train, y_train, sampled_x_valid, x_valid, dataset, identical_nodes_dict, model=rf,
                     n_explanations=n_explanations,
                     feature_names=feature_names)

    suf = len(rf_extractor.suf_result_dict)
    con = len(rf_extractor.con_result_dict)
    maj = len(rf_extractor.maj_result_dict)
    ### ASP ###########################################################################################################

    # save the results
    px_suf_df = pd.DataFrame.from_records(px_suf_results)
    px_con_df = pd.DataFrame.from_records(px_con_results)
    px_maj_df = pd.DataFrame.from_records(px_maj_results)
    asp_suf_df = pd.DataFrame.from_records(rf_extractor.suf_result_dict)
    asp_con_df = pd.DataFrame.from_records(rf_extractor.con_result_dict)
    asp_maj_df = pd.DataFrame.from_records(rf_extractor.maj_result_dict)
    concat_df = pd.concat([px_suf_df, px_con_df, px_maj_df,
                           asp_suf_df,
                           asp_con_df, asp_maj_df], axis=0)

    with open(f'{EXPERIMENT_DIR}/{experiment_tag}.csv', 'a') as f:
        concat_df.to_csv(f, index=False)


def run_xgb_experiment(dataset, n_explanations=0):
    X, y, nnf, label_names, oh, le = load_data(dataset, basepath='dataset')
    y = pd.Series(y)
    feature_names = X.columns.to_list()
    train_idx, valid_idx = train_test_split(X.index, test_size=0.2, random_state=SEED)

    dataset_tag = dataset.split('.')[0]
    experiment_tag = f'experiment_a_1_{dataset_tag}_xgb'

    x_train = X.loc[train_idx]
    y_train = y.loc[train_idx]
    x_valid = X.loc[valid_idx]
    y_valid = y.loc[valid_idx]

    xgb = XGBClassifier(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, n_jobs=8, random_state=SEED)
    xgb.fit(x_train, y_train)
    xgb_pred = xgb.predict(x_valid)

    vanilla_metrics = {'accuracy':  accuracy_score(y_valid, xgb_pred),
                       'precision': precision_score(y_valid, xgb_pred, average=METRIC_AVG),
                       'recall':    recall_score(y_valid, xgb_pred, average=METRIC_AVG),
                       'f1':        f1_score(y_valid, xgb_pred, average=METRIC_AVG)}

    # learned tree parameters
    # identical_nodes_dict = rf_get_identical_nodes_dict(rf)

    # sampled validation set
    sample_idx = x_valid.sample(n=N_INSTANCES, replace=True, random_state=SEED).index
    sampled_x_valid, sampled_y_valid = x_valid.loc[sample_idx], y_valid.loc[sample_idx]

    print_time("=" * 30 + " PYXAI start " + "=" * 30)
    ### PYXAI #########################################################################################################
    # pyxai set up
    px_learner, px_model = Learning.import_models(xgb, feature_names=feature_names)
    px_ts_results = []
    for ins_idx in range(N_INSTANCES):
        explainer = Explainer.initialize(px_model, instance=sampled_x_valid.iloc[ins_idx].values)
        # sufficient reason
        try:
            ts_reasons, ts_time, ts_reasons_str = tree_specific_reason(explainer)
            px_completed = True
        except TimeoutError:
            ts_reasons, ts_time, ts_reasons_str = [], TIMEOUT, []
            px_completed = False
        except Exception as e:
            print_time(f'Error in PyXAI XGB ts reason: {str(e)}')
            ts_reasons, ts_time, ts_reasons_str = [], TIMEOUT, []
            px_completed = False
        px_ts_dict = {
            'dataset': dataset,
            'internal_index': ins_idx,
            'model': 'xgb',
            'source': 'pyxai',
            'type': 'tree_specific',
            'n_explanations': n_explanations,
            'pyxai_completed': px_completed,
            'explanation_length': len(ts_reasons),
            'explanation_str': ts_reasons_str,
            'explanation': ts_reasons,
            'time': ts_time,
            'vanilla_metrics': vanilla_metrics,
        }
        px_ts_results.append(px_ts_dict)

    ### PYXAI #########################################################################################################

    print_time("=" * 30 + " ASP start " + "=" * 30)
    ### ASP ###########################################################################################################
    xgb_extractor = XGLocalRuleExtractor()
    xgb_extractor.fit(x_train, y_train, sampled_x_valid, sampled_y_valid, dataset, model=xgb,
                      n_explanations=n_explanations,
                      feature_names=feature_names)

    ### ASP ###########################################################################################################

    # save the results
    px_ts_df = pd.DataFrame.from_records(px_ts_results)
    asp_ts_df = pd.DataFrame.from_records(xgb_extractor.ts_result_dict)
    concat_df = pd.concat([px_ts_df, asp_ts_df], axis=0)

    with open(f'{EXPERIMENT_DIR}/{experiment_tag}.csv', 'a') as f:
        concat_df.to_csv(f, index=False)


if __name__ == '__main__':
    datasets = [
        'ad_data',
        'adult',
        # 'arcene',
        # 'australia',
        # 'banknote',
        # 'breast',
        # 'christine',
        # 'compas',
        # 'credit_g',
        # 'dexter',
        # 'diabetes',
        # 'divorce',
        # 'gina_agnostic',
        # 'heart',
        # 'indian_liver_patient',
        # 'qsar',
        # 'spambase',
        # 'startup',
        # 'titanic',
        # 'wine'
    ]
    # empty the result directory
    if os.path.exists(EXPERIMENT_DIR):
        shutil.rmtree(EXPERIMENT_DIR)
        os.makedirs(EXPERIMENT_DIR)

    for dataset in datasets:
        print_time("="*80)
        print_time(f'{"="*30} DECISION TREE {"="*30}')
        print_time("=" * 80)
        print_time(f'{"="*30} {dataset} start n=1 {"="*30}')
        run_dt_experiment(dataset, n_explanations=1)
        print_time(f'{"="*30} {dataset} end n=1 {"="*30}')
        print_time(f'{"="*30} {dataset} start n=0 {"="*30}')
        run_dt_experiment(dataset, n_explanations=0)
        print_time(f'{"="*30} {dataset} end n=0 {"="*30}')

        print_time("=" * 80)
        print_time(f'{"="*30} RANDOM FOREST {"="*30}')
        print_time("=" * 80)
        print_time(f'{"="*30} {dataset} start n=1 {"="*30}')
        run_rf_experiment(dataset, n_explanations=1)
        print_time(f'{"="*30} {dataset} end n=1 {"="*30}')
        print_time(f'{"="*30} {dataset} start n=0 {"="*30}')
        run_rf_experiment(dataset, n_explanations=0)
        print_time(f'{"="*30} {dataset} end n=0 {"="*30}')

        print_time("=" * 80)
        print_time(f'{"="*30} XGBOOST {"="*30}')
        print_time("=" * 80)
        print_time(f'{"="*30} {dataset} start n=1 {"="*30}')
        run_xgb_experiment(dataset, n_explanations=1)
        print_time(f'{"="*30} {dataset} end n=1 {"="*30}')

    print_time("=" * 80)
    print_time("="*30 + " Experiment A completed " + "="*30)
    print_time("=" * 80)
