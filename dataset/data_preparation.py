import os
import pandas as pd
import re
import arff

from category_encoders.one_hot import OneHotEncoder
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from pandas.api import types as pdtypes


# pure scipy version, cannot deal with string features
# def load_arff(filepath):
#     arff = loadarff(str(filepath))
#     df = pd.DataFrame(arff[0])
#     binary_columns = df.select_dtypes('object').columns
#     for c in binary_columns:
#         df.loc[:, c] = df.loc[:, c].str.decode('utf-8')
#     return df


def load_arff(filepath):
    with open(filepath, 'r') as infile:
        arff_data = arff.load(infile)
    attributes = [attr[0] for attr in arff_data['attributes']]
    df = pd.DataFrame(arff_data['data'], columns=attributes)
    return df


def non_numeric2cat(df, exclude=None):
    X = df.copy()
    # find non-numeric features (which are not just object)
    non_numeric_features = []
    for c in df.columns:
        if not pdtypes.is_numeric_dtype(X[c]) and c not in exclude:
            non_numeric_features.append(c)
            X[c] = X[c].astype('category')
    # print(f'non numeric features were all converted to categorical: {non_numeric_features}')
    return X, non_numeric_features


def cat2onehot_rename(df):
    X = df.copy()
    oh = None
    categorical_features = list(X.columns[X.dtypes == 'category'])
    if len(categorical_features) > 0:
        oh = OneHotEncoder(cols=categorical_features, use_cat_names=True)
        X = oh.fit_transform(X)
        # avoid special character error
        operators = [('>=', '_ge_'),
                     ('<=', '_le_'),
                     ('>',  '_gt_'),
                     ('<',  '_lt_'),
                     ('!=', '_nq_'),
                     ('=',  '_eq_')]
        for op_s, op_r in operators:
            X = X.rename(columns=lambda x: re.sub(op_s, op_r, x))
    X = X.rename(columns=lambda x: re.sub('[^A-Za-z0-9_]+', '_', x))
    # feat = X.columns
    return X, oh


def preproess_onehot(df, class_column):
    X, nnf = non_numeric2cat(df, exclude=[class_column])
    X, oh = cat2onehot_rename(X)
    le = LabelEncoder()
    y = X[class_column].copy()
    X.drop([class_column], axis=1, inplace=True)
    ye = le.fit_transform(y)
    label_names = le.classes_
    return X, ye, nnf, label_names, oh, le   # X, y, feature encoder, label encoder


def load_data(dataset, basepath='.'):

    if dataset == 'ad_data':
        class_column = 'class'
        df = load_arff(os.path.join(basepath, 'ad_data.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le   # X, y, feature encoder, label encoder

    elif dataset == 'adult':
        class_column = 'class'
        df = load_arff(os.path.join(basepath, 'adult.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'arcene':
        class_column = 'Class'
        df = load_arff(os.path.join(basepath, 'arcene.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'australia':
        class_column = 'A15'
        df = load_arff(os.path.join(basepath, 'australia.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'banknote':
        class_column = 'class'
        df = pd.read_csv(os.path.join(basepath, 'BankNote_Authentication.csv'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'breast':
        class_column = 'Class'
        df = load_arff(os.path.join(basepath, 'breast.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'christine':
        class_column = 'class'
        df = load_arff(os.path.join(basepath, 'christine.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'compas':
        class_column = 'Two_yr_Recidivism'
        df = pd.read_csv(os.path.join(basepath, 'compas.csv'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'credit_g':
        class_column = 'class'
        df = load_arff(os.path.join(basepath, 'credit_g.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'dexter':
        class_column = 'class'
        df = load_arff(os.path.join(basepath, 'dexter.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'diabetes':
        class_column = 'Outcome'
        df = pd.read_csv(os.path.join(basepath, 'diabetes.csv'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'divorce':
        class_column = 'Divorce'
        df = pd.read_csv(os.path.join(basepath, 'divorce_data.csv'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'gina_agnostic':
        class_column = 'label'
        df = load_arff(os.path.join(basepath, 'gina_agnostic.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'heart':
        class_column = 'target'
        df = pd.read_csv(os.path.join(basepath, 'heart.csv'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'indian_liver_patient':
        class_column = 'Dataset'
        df = pd.read_csv(os.path.join(basepath, 'indian_liver_patient.csv'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'qsar':
        class_column = 'class'
        df = load_arff(os.path.join(basepath, 'qsar.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'spambase':
        class_column = 'class'
        df = load_arff(os.path.join(basepath, 'spambase.arff'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'startup':
        class_column = 'status'
        df = pd.read_csv(os.path.join(basepath, 'startup_data.csv'))
        drop_cols = ['Unnamed: 0', 'Unnamed: 6', 'latitude', 'longitude', 'zip_code', 'object_id',
                     'name', 'founded_at', 'closed_at', 'first_funding_at', 'last_funding_at']
        df.drop(drop_cols, axis=1, inplace=True)
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'titanic':
        class_column = 'Survived'
        df = pd.read_csv(os.path.join(basepath, 'Titanic-Dataset.csv'))
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    elif dataset == 'wine':
        class_column = 'Type'
        df = pd.read_csv(os.path.join(basepath, 'WineQuality.csv'))
        drop_cols = ['Unnamed: 0']
        df.drop(drop_cols, axis=1, inplace=True)
        X, ye, nnf, label_names, oh, le = preproess_onehot(df, class_column)
        return X, ye, nnf, label_names, oh, le  # X, y, feature encoder, label encoder

    else:
        print('failed to locate a valid dataset')

    return None


if __name__ == '__main__':
    from sklearn.ensemble import RandomForestClassifier
    for data in [
        'ad_data', 'adult', 'arcene',
        'australia', 'banknote',
        'breast', 'christine', 'compas',
        'credit_g', 'dexter', 'diabetes',
        'divorce', 'gina_agnostic', 'heart',
        'indian_liver_patient', 'qsar', 'spambase',
        'startup', 'titanic', 'wine'
    ]:
        X, y, nnf, label_names, oh, le = load_data(data, basepath='.')
        print('=='*20, data, '=='*20)
        print(X.shape, y.shape, label_names)
        train_x, test_x, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42)
        rf = RandomForestClassifier(n_jobs=8, n_estimators=10)
        rf.fit(train_x, train_y)
        cr = classification_report(test_y, rf.predict(test_x))
        assert len(label_names) == 2
        print(cr)
