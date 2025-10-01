

def get_value_counts(df, columns):

    for column in columns:
        print(f'{df[column].value_counts()}')
        print('=============================')

def get_distribution_graph(df,columns,nb_colonne = 2,hue = None):
    import math
    import matplotlib.pyplot as plt
    import seaborn as sns
    nb_graph = len(columns)
    nb_ligne = math.ceil(nb_graph/nb_colonne)
    plt.figure(figsize=(20,6*nb_ligne))
    for i, column in enumerate(columns):
        plt.subplot(nb_ligne,nb_colonne,i+1)
        sns.histplot(x=df[column], hue=hue,multiple='stack')

    plt.tight_layout()
    plt.show()

def CompareModels(models,X,y,cv=5):
    from sklearn.model_selection import cross_validate,cross_val_predict
    from sklearn.metrics import classification_report
    import pandas as pd
    df_results = pd.DataFrame() #columns =['fit_time','score_time' ,'test_r2','train_r2','test_neg_mean_absolute_error','train_neg_mean_absolute_error','test_neg_mean_squared_error','train_neg_mean_squared_error']
    for model in models :
        model_name = model.__class__.__name__
        cv_result = cross_validate(model,X,y,n_jobs=-1,cv=cv, verbose=1,return_train_score=True,scoring=['accuracy','precision_macro','recall_macro','f1_macro']) 
        df_cv = pd.DataFrame(cv_result).mean().to_frame().T
        df_cv.index = [model_name]
    
        df_results = pd.concat([df_results,df_cv],axis = 0)
    
    return df_results
        

def GetPrecisionRecallCurve(y_proba,y_test):
    from sklearn.metrics import precision_recall_curve,PrecisionRecallDisplay
    import matplotlib.pyplot as plt
    
    precision_GB, recall_GB, threshold_GB = precision_recall_curve(y_test,y_proba[:,1])
    disp = PrecisionRecallDisplay(precision=precision_GB,recall=recall_GB)

    fig, axes = plt.subplots(1,2,figsize=(12,5))
    disp.plot(ax=axes[0])

    axes[1].hist(x=y_proba[:,1], bins=50)
    plt.show()
