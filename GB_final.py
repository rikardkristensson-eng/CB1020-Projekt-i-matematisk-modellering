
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
        
        gb_model.fit(x_nontest, y_nontest) #changed from x_train, y_train to x_nontest, y_nontest so that the whole nontest data is used
        y_pred = gb_model.predict(x_test)

        labels=["Low", "Moderate", "High"] #new: making sure that the labels are in order (not alphabetical)
        
        clf_report = sklearn.metrics.classification_report(y_test, y_pred, labels=labels) #added labels=labels
        clf_matrix = sklearn.metrics.confusion_matrix(y_test, y_pred,  labels=labels) #added  labels=labels
        macro_f1 = sklearn.metrics.f1_score(y_test, y_pred, average="macro")
        precision = sklearn.metrics.precision_score(y_test, y_pred, average='macro')
        recall = sklearn.metrics.recall_score(y_test, y_pred, average='macro')
        
        return clf_report, clf_matrix, macro_f1, precision, recall
        

testdf = slice(df_final, 200)

a, b, c, d, e = f_gb(testdf, 100, 0.1)

print(a)
print(b)


def evaluate(y_test, y_pred, class_order=("Low", "Moderate", "High")):
    recalls = recall_score(y_test, y_pred, labels=list(class_order), average=None)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, labels=list(class_order), output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=list(class_order)),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "recall": dict(zip(class_order, recalls)),
        }


import time
from sklearn.metrics import ConfusionMatrixDisplay

start_time = time.perf_counter()

'''
1. Tuning (tuning=True)
Här letar vi efter de bästa hyperparametrarna. Vi skickar in listor med värden för n_estimators och learning_rate. Funktionen provar alla kombinationer.
Varje modell tränas på träningsdatan och utvärderas på valideringsdatan med Macro-F1. Resultatet skrivs ut av funktionen (inget returneras). Testdatan
används inte i det här steget.
'''
f_gb(df_final, n_estimators=[100, 200, 300], learning_rate=[0.05, 0.1, 0.2], tuning=True)

'''
2. Slutmodell och utvärdering (tuning=False) Här skickar vi in de bästa värdena från tuningen (ett enskilt värde för varje
hyperparameter). Modellen tränas på hela non-test-datan (träning + validering) och testas en enda gång på testdatan. Funktionen returnerar classification
report, confusion matrix, Macro-F1, precision och recall. Testdatan används alltså här.
'''
clf_report, clf_matrix, macro_f1, precision, recall = f_gb(
    df_final, n_estimators=200, learning_rate=0.1, tuning=False)

''' Utvärdering ''' 

print("Classification report:\n", clf_report)
print(f"Macro-F1: {macro_f1:.4f}")
print(f"Macro-precision: {precision:.4f}")
print(f"Macro-recall: {recall:.4f}")

disp = ConfusionMatrixDisplay(confusion_matrix=clf_matrix,
                              display_labels=["Low", "Moderate", "High"])
disp.plot(cmap=plt.cm.Blues)
plt.title("Gradient boosting confusion matrix")
plt.show()

stop_time = time.perf_counter()
print(f"\nRun time: {stop_time - start_time:.2f} sekunder")
