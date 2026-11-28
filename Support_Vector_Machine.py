def f_svm(df, C, gamma, tuning=False):
    '''
    Implementation of a Support Vector Machine trained on data in a provided dataframe.

    Params:
    -------
    df: Dataframe with target column at idx -1
    C: Hyperparameter
    gamma: Hyperparameter
    tuning: Contains a boolean value determining whether or not the program runs to optimize hyperparameters or to apply 
            a model to training data using previously optimized hyperparameters.

    Returns array with Macro F1-scores for each choice of hyperparameters if tuning==True
    Returns classification metrics for the SVM applied to the training data and evaluated on test data if tuning=False
    '''
    X, y = df.iloc[:, :-1], df.iloc[:, -1]
    X_nontest, X_test, y_nontest, y_test = sklearn.model_selection.train_test_split(X, y, test_size = 0.2, random_state = 67, stratify = y)
    X_train, X_val, y_train, y_val = sklearn.model_selection.train_test_split(X_nontest, y_nontest, test_size = 0.2, random_state = 67, stratify = y_nontest)
    
    scaler = sklearn.preprocessing.StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    if tuning:
        comb_list = list(itertools.product(C, gamma))
        
        for C, gamma in comb_list:
            clf = sklearn.svm.SVC(decision_function_shape='ovr', kernel='rbf', C=C, gamma=gamma)
            clf.fit(X_train_scaled, y_train)
            y_pred = clf.predict(X_val_scaled)
            macro_f1 = sklearn.metrics.f1_score(y_val, y_pred, average='macro')

            print(f'''C={C} and gamma={gamma}: Macro-F1={macro_f1:.3f}''')
            
    if tuning == False:
        svm_clf = sklearn.svm.SVC(decision_function_shape = 'ovr', kernel = 'rbf', C = C, gamma = gamma)
        svm_clf.fit(X_train_scaled, y_train)
        y_pred = svm_clf.predict(X_test_scaled)

        clf_report = sklearn.metrics.classification_report(y_test, y_pred, labels=np.sort(np.unique(y)))
        clf_matrix = sklearn.metrics.confusion_matrix(y_test, y_pred, labels = np.sort(np.unique(y)))
        macro_f1 = sklearn.metrics.f1_score(y_test, y_pred, average='macro')
        precision = sklearn.metrics.precision_score(y_test, y_pred, average='macro')
        recall = sklearn.metrics.recall_score(y_test, y_pred, average='macro')

        return clf_report, clf_matrix, macro_f1, precision, recall
