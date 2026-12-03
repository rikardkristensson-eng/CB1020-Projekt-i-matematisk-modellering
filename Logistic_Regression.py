def f_logreg(df):
    '''
    Implementation of a baseline Logistic Regression with fixed parameter values to a provided dataset.

    Params
    ------
    df: Dataframe to which the logistic regression is applied

    Returns five evaluation metrics of the logistic regression in the order: Classification Report, Confusion Matrix, 
    Macro F1-score, Precision and Recall
    '''
    
    import sklearn
    import numpy as np
    import pandas as pd

    X, y = df.iloc[:, :-1], df.iloc[:, -1]
    X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
        X, y, random_state=67, stratify=y
    )

    scaler = sklearn.preprocessing.StandardScaler().fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_test_sc = scaler.transform(X_test)

    clf = sklearn.linear_model.LogisticRegression().fit(X_train_sc, y_train)
    y_pred = clf.predict(X_test_sc)

    clf_report = sklearn.metrics.classification_report(y_test, y_pred)
    clf_matrix = sklearn.metrics.confusion_matrix(y_test, y_pred)
    macro_f1 = sklearn.metrics.f1_score(y_test, y_pred, average='macro')
    precision = sklearn.metrics.precision_score(y_test, y_pred, average='macro')
    recall = sklearn.metrics.recall_score(y_test, y_pred, average='macro')

    return clf_report, clf_matrix, macro_f1, precision, recall
