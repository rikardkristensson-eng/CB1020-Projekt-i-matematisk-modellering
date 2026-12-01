def f_gb(df, n_estimators, learning_rate, tuning=False):
    '''
    Implementaion of a Gradient Boosting model with modes for hyperparameter tuning on a validation set and performance
    evaluation metrics.

    Params:
    -------
    df: Pandas dataframe containing data and target column 'Stroke_Risk'
    n_estimators: Hyperparameter
    learining_rate: Hyperparameter
    tuning: contains a boolean value determining in which mode the function operates
    
    Prints Macro-F1 score for each GB implemented using a combination of hyperparameters if tuning == True
    Returns 5 evaluation metrics if tuning == False
    '''
    
    gb_model = sklearn.ensemble.GradientBoostingClassifier(
        n_estimators = n_estimators,
        learning_rate = learning_rate,
        max_depth=3, #värde från boken: 2, vi testade med 3 och resultatet blev bättre
        random_state=67) # värde: haha funny
    
    x = df.drop(columns=["Stroke_Risk"])
    y = df["Stroke_Risk"]
    x_nontest, x_test, y_nontest, y_test = sklearn.model_selection.train_test_split(
    x, y, test_size=0.2, random_state=67, stratify=y
    )

    x_train, x_val, y_train, y_val = sklearn.model_selection.train_test_split(x_nontest, y_nontest, test_size=0.2, random_state=67, stratify=y_nontest)

    
    if tuning:

        comb_list = list(itertools.product(n_estimators, learning_rate))

        for n, lr in comb_list:
            clf = sklearn.ensemble.GradientBoostingClassifier(n_estimators = n, learning_rate = lr, max_depth=3, random_state=67)
            clf.fit(x_train, y_train)
            y_pred = clf.predict(x_val)
            macro_f1 = sklearn.metrics.f1_score(y_val, y_pred, average='macro')

            print(f'n_estimators = {n} and Learning rate = {lr}: Macro F1 = {macro_f1}')
        
    if tuning == False:
        
        gb_model.fit(x_train, y_train)
        y_pred = gb_model.predict(x_test)
        
        clf_report = sklearn.metrics.classification_report(y_test, y_pred, labels = np.sort(np.unique(y)))
        clf_matrix = sklearn.metrics.confusion_matrix(y_test, y_pred, labels = np.sort(np.unique(y)))
        macro_f1 = sklearn.metrics.f1_score(y_test, y_pred, average="macro")
        precision = sklearn.metrics.precision_score(y_test, y_pred, average='macro')
        recall = sklearn.metrics.recall_score(y_test, y_pred, average='macro')
        
        return clf_report, clf_matrix, macro_f1, precision, recall
