

def get_value_counts(df, columns):

    for column in columns:
        print(f'{df[column].value_counts()}')
        print('=============================')

def get_distribution_graph(df,columns,nb_colonne = 2):
    import math
    import matplotlib.pyplot as plt
    import seaborn as sns
    nb_graph = len(columns)
    nb_ligne = math.ceil(nb_graph/nb_colonne)
    plt.figure(figsize=(20,6*nb_ligne))
    for i, column in enumerate(columns):
        plt.subplot(nb_ligne,nb_colonne,i+1)
        sns.histplot(x=df[column])

    plt.tight_layout()
    plt.show()