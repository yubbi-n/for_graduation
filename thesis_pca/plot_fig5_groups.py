"""fig5b(숫자 묶음별 PC1–PC2 산점도)만 따로 그린다.

데이터 로드와 PCA fit만 수행하고 로지스틱 회귀는 학습하지 않으므로 results/는 바뀌지 않는다.
"""
from src import config, data, pca_analysis, plots


def main():
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("MNIST 로드")
    X_train, X_test, _, y_test = data.load_mnist()
    print("PCA fit (train only)")
    pca = pca_analysis.fit_pca(X_train)
    path = plots.plot_pca_2d_groups(pca.transform(X_test)[:, :2], y_test)
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
