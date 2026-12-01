def f_nn(df, layers, max_iter, tuning=False):
    '''
    This function trains a Multilayer Perceptron Classifier on provided health data to classify a patient into one of 
    three risk categories. The funtion has options for hyperparameter tuning.

    Params
    ------
    df: Dataframe containing health data and target variable Stroke_Risk.
    layers: Hyperparameter (dimensions of hidden layers).
    max_iter: Hyperparameter.
    tuning: Determines wheter or not the funtion runs to evaluate hyperparameters or to evaluate the model applied to 
        testing data.

    Returns Macro F1-scores for all combinations of hyperparameters if tuning==True and evaluation metrics for the
        model's prediction if tuning==False

    Required imports
    ----------------
    sklearn
    itertools
    pandas
    numpy as np
    '''

    X = df.drop(columns=["Stroke_Risk"])
    y = df["Stroke_Risk"]

    X_nontest, X_test, y_nontest, y_test = sklearn.model_selection.train_test_split(
        X, y, test_size=0.2, random_state=67, stratify=y
    )

    nn_model = sklearn.neural_network.MLPClassifier(
            hidden_layer_sizes=layers,
            activation="relu",
            solver="adam",
            max_iter=max_iter,
            random_state=67
        )

    X_train, X_val, y_train, y_val = sklearn.model_selection.train_test_split(
        X_nontest, y_nontest, test_size=0.2, random_state=67, stratify=y_nontest
    )

    scaler = sklearn.preprocessing.StandardScaler().fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)
    
    if tuning:

        combinations = list(itertools.product(layers, max_iter))

        for L, i in combinations:
            network = sklearn.neural_network.MLPClassifier(
                hidden_layer_sizes = L,
                activation = 'relu',
                solver = 'adam',
                max_iter = i,
                random_state=67
            )
            network.fit(X_train_sc, y_train)
            y_pred = network.predict(X_test_sc)
            F1 = sklearn.metrics.f1_score(y_test, y_pred, average='macro')

            print(f'Hidden layer dimensions = {L} and Max iterations = {i}: Macro-F1 = {F1}')

    if not tuning:
        nn_model.fit(X_train_sc, y_train)
        y_pred = nn_model.predict(X_test_sc)

        report = sklearn.metrics.classification_report(y_test, y_pred, labels = np.sort(np.unique(y)))
        
        cm = sklearn.metrics.confusion_matrix(y_test, y_pred, labels = np.sort(np.unique(y)))
        
        f1 = sklearn.metrics.f1_score(y_test, y_pred, average="macro")
        
        precision = sklearn.metrics.precision_score(y_test, y_pred, average="macro")
        
        recall = sklearn.metrics.recall_score(y_test, y_pred, average="macro")

        return report, cm, f1, precision, recall
