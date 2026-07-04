import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris

iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = [iris.target_names[t] for t in iris.target]

def plot_correlation_matrix(data, title='Correlation Matrix'):
    fig, ax = plt.subplots(figsize=(10, 8))
    correlation_matrix = data.corr(numeric_only=True)
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', ax=ax)
    ax.set_title(title)
    return fig

def plot_pairplot(data, title='Pairplot'):
    g = sns.pairplot(data, hue='species_name', corner=True)
    g.fig.suptitle(title, y=1.02)
    return g.fig

def plot_boxplots(data, title='Boxplots by Species'):
    fig, axes = plt.subplots(1, len(iris.feature_names), figsize=(16, 4))
    for i, feature in enumerate(iris.feature_names):
        sns.boxplot(x='species_name', y=feature, data=data, ax=axes[i])
        axes[i].set_title(feature)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig

def plot_histograms(data, title='Histograms'):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    for i, feature in enumerate(iris.feature_names):
        axes[i].hist(data[feature], bins=15, color=f'C{i}')
        axes[i].set_title(feature)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig

def show_all_plots(data):
    figs = [
        plot_correlation_matrix(data),
        plot_pairplot(data),
        plot_boxplots(data),
        plot_histograms(data),
    ]
    for fig in figs:
        try:
            fig.show()
        except Exception:
            # fallback to pyplot display
            plt.show()
        # block until the window is closed (interactive backends handle this)
        plt.show()
        plt.close(fig)


if __name__ == '__main__':
    show_all_plots(df)
