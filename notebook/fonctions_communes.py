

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

def CompareModels(pipeline,models,X,y,cv=5):
    from sklearn.model_selection import cross_validate,cross_val_predict
    
    import pandas as pd
    df_results = pd.DataFrame() 
    for model in models :
        model_name = model.__class__.__name__
        cv_result = cross_validate(model,X,y,n_jobs=-1,cv=cv, verbose=1,return_train_score=True,scoring=['accuracy','precision_macro','recall_macro','f1_macro']) 
        df_cv = pd.DataFrame(cv_result).mean().to_frame().T
        df_cv.index = [model_name]
    
        df_results = pd.concat([df_results,df_cv],axis = 0)
    
    return df_results
        

def GetPrecisionRecallCurve(y_proba,y_test,couleur1,couleur2,couleur3,seuil_F1 = 0.5):
    from sklearn.metrics import precision_recall_curve,PrecisionRecallDisplay
    import matplotlib.pyplot as plt
    
    precision_GB, recall_GB, threshold_GB = precision_recall_curve(y_test,y_proba[:,1])
    disp = PrecisionRecallDisplay(precision=precision_GB,recall=recall_GB)

    fig, axes = plt.subplots(1,3,figsize=(12,5))
    disp.plot(ax=axes[0], color=couleur1)
    axes[0].set_title('courbe Precision/Recall')

    axes[1].hist(x=y_proba[:,1], bins=50,color = couleur1)
    axes[1].set_xlabel('Probabilité classe 1')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Distribution des probabilités classe 1')
    
    axes[2].plot(threshold_GB, precision_GB[:-1], label='Précision', color=couleur1)
    axes[2].plot(threshold_GB, recall_GB[:-1], label='Rappel', color=couleur2)
    axes[2].axvline(x=seuil_F1,color = couleur3)
    axes[2].text(seuil_F1, axes[2].get_ylim()[1]*0.95, f'Seuil F1 = {seuil_F1:.2f}',
             color=couleur3, ha='left', va='top', fontsize=10, rotation=90)
    axes[2].set_title("Précision & Rappel vs Seuil")
    axes[2].set_xlabel("Seuil")
    axes[2].set_ylabel("Score")
    axes[2].legend()
    axes[2].grid()

    plt.tight_layout()
    plt.show()

def seuil_optimal_f1(y_test, y_proba):
    from sklearn.metrics import precision_recall_curve
    import numpy as np
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba[:, 1])
    
    # Calcul du F1-score pour chaque seuil
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    
    # Trouver l'indice du meilleur F1
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    return best_threshold

def GetPredictionType(y_truth,y_pred):
    if (y_truth == 1) and (y_pred==1):
        return 'VP'
    elif (y_truth == 0) and (y_pred==0):
        return 'VN'
    elif (y_truth == 1) and (y_pred==0):
        return 'FN'
    elif (y_truth == 0) and (y_pred==1):
        return 'FP'
    else:
        'unknown'