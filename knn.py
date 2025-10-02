import numpy as np
import matplotlib.pyplot as plt
from typing import TYPE_CHECKING
if not TYPE_CHECKING:
    from sklearn.datasets import load_iris, make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import accuracy_score

# --- Part 1: Euclidean Distance on Iris Dataset ---

# 1. Load dataset
iris = load_iris()
X_iris = iris.data
y_iris = iris.target

# 2a. Split into train/test
X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(
    X_iris, y_iris, test_size=0.3, random_state=42, stratify=y_iris
)

# 2b. Implement KNN (Euclidean distance)
knn_euclidean = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn_euclidean.fit(X_train_iris, y_train_iris)

# 2c. Evaluate accuracy
y_pred_iris = knn_euclidean.predict(X_test_iris)
acc_iris = accuracy_score(y_test_iris, y_pred_iris)
print(f"Part 1 (Iris, Euclidean) Accuracy: {acc_iris:.3f}")

# --- Part 2: Manhattan Distance on Grid-like Dataset ---

# 1. Create synthetic dataset (2 features, grid structure)
X_syn, y_syn = make_classification(n_samples=400, n_features=2, n_redundant=0,
                                   n_informative=2, n_clusters_per_class=1, n_classes=2,
                                   random_state=42)
X_syn = np.round(X_syn, 1)  # Simulate grid

# 2a. Split
X_train_syn, X_test_syn, y_train_syn, y_test_syn = train_test_split(
    X_syn, y_syn, test_size=0.3, random_state=42, stratify=y_syn
)

# 2b. KNN (Manhattan distance)
knn_manhattan = KNeighborsClassifier(n_neighbors=3, metric='manhattan')
knn_manhattan.fit(X_train_syn, y_train_syn)

# 2c. Evaluate
y_pred_syn = knn_manhattan.predict(X_test_syn)
acc_syn = accuracy_score(y_test_syn, y_pred_syn)
print(f"Part 2 (Grid, Manhattan) Accuracy: {acc_syn:.3f}")

# --- Part 3: Decision Boundary Visualization ---

def plot_decision_boundary(clf, X, y, metric, title):
    h = 0.05
    x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
    y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:,0], X[:,1], c=y, edgecolor='k', s=40, cmap=plt.cm.coolwarm)
    plt.title(f"{title}\n(metric: {metric})")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")

# Visualize decision boundaries for grid dataset
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plot_decision_boundary(knn_manhattan, X_syn, y_syn, "Manhattan", "KNN Decision Boundary (Manhattan)")

# Compare with Euclidean
knn_euclidean_syn = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn_euclidean_syn.fit(X_train_syn, y_train_syn)
plt.subplot(1,2,2)
plot_decision_boundary(knn_euclidean_syn, X_syn, y_syn, "Euclidean", "KNN Decision Boundary (Euclidean)")

plt.tight_layout()
plt.show()

# --- Part 4: Experimenting with K ---

k_values = list(range(1, 20)) #[1, 3, 5, 7, 15]
print("\nPart 4: Varying k on Grid Dataset (Manhattan):")
for k in k_values:
    clf = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    clf.fit(X_train_syn, y_train_syn)
    y_pred = clf.predict(X_test_syn)
    acc = accuracy_score(y_test_syn, y_pred)
    print(f"  k={k}: accuracy={acc:.3f}")

# Optional: plot how accuracy varies with k
accs = []
for k in range(1, 21):
    clf = KNeighborsClassifier(n_neighbors=k, metric='manhattan')
    clf.fit(X_train_syn, y_train_syn)
    y_pred = clf.predict(X_test_syn)
    accs.append(acc)
plt.plot(range(1, 21), accs, marker='o')
plt.title("Accuracy vs k (Grid Dataset, Manhattan)")
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.yticks(accs)
plt.grid()
plt.show()
