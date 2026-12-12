# %% CELL 1: Imports & Data Load

import numpy as np
import os
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


datafolder = "datafiles"
figuresfolder = "figures"
R = np.load(os.path.join(datafolder, "R_matrix.npy")).astype(np.float32)
n_users, m_items = R.shape
print(f"R loaded : {n_users} users x {m_items} items")


L_CLUSTERS = 3
K_NEIGHBORS = 5
RANDOM_SEED = 42
TEST_RATIO = 0.25
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# %% CELL 2: Βήμα 1 --  Jaccard distance && clustering

B = (R > 0).astype(np.float32)
inter = B @ B.T
sizes = B.sum(axis=1)
union = sizes[:, None] + sizes[None, :] - inter
W = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

Dist_Jaccard = (1.0 - W).astype(np.float64)
np.fill_diagonal(Dist_Jaccard, 0.0)
Dist_Jaccard = np.clip((Dist_Jaccard + Dist_Jaccard.T) / 2.0, 0.0, 1.0)

print(
    f"distance Jaccard: {Dist_Jaccard[np.triu_indices(n_users, 1)].mean():.4f}")


user_labels = KMeans(n_clusters=L_CLUSTERS, n_init=10,
                     random_state=RANDOM_SEED).fit_predict(Dist_Jaccard)

print(f"clustering Jaccard -- L = {L_CLUSTERS}")
for c in range(L_CLUSTERS):
    print(f"  Cluster {c}: {int((user_labels == c).sum())} users")


def find_neighbors_in_cluster(dist_matrix, member_indices, k):

    sub = dist_matrix[np.ix_(member_indices, member_indices)]
    np.fill_diagonal(sub, np.inf)
    order = np.argsort(sub, axis=1)[:, :k]

    return member_indices[order]


# %% CELL 3: creating vector dataset

def build_vector_dataset(user_indices, neighbor_indices, R_matrix):

    N = len(user_indices)
    X = R_matrix[neighbor_indices].reshape(
        N, -1).astype(np.float32)   # (N, k*m)
    Y = R_matrix[user_indices].astype(np.float32)                      # (N, m)
    Ymsk = (Y > 0).astype(np.float32)
    return X, Y, Ymsk


# %% CELL 4: Masked loss & masked MAE


def masked_mse(y_true, y_pred):

    mask = tf.cast(y_true > 0, tf.float32)
    sq = tf.square(y_pred - y_true) * mask
    denom = tf.reduce_sum(mask)

    return tf.reduce_sum(sq) / (denom + tf.keras.backend.epsilon())


def masked_mae(y_true, y_pred):

    mask = tf.cast(y_true > 0, tf.float32)
    sq = tf.abs(y_pred - y_true) * mask
    denom = tf.reduce_sum(mask)

    return tf.reduce_sum(sq) / (denom + tf.keras.backend.epsilon())


# %% CELL 5: network architec (encoder-bottleneck-decoder)

def build_network(input_dim, output_dim, seed=RANDOM_SEED):

    tf.random.set_seed(seed)
    inp = keras.Input(shape=(input_dim,))
    x = layers.Dense(256, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu',
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    out = layers.Dense(output_dim, activation='linear')(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss=masked_mse, metrics=[masked_mae])
    return model


# %% CELL 6: training  (PATCHED v3 - adaptive k, matches new 3-value build_vector_dataset)

rng = np.random.default_rng(RANDOM_SEED)
results = []
histories = {}

print("\n" + "="*60)
print("training")
print("=" * 60)

for c in range(L_CLUSTERS):

    members = np.where(user_labels == c)[0]
    n_members = len(members)

    k_eff = min(K_NEIGHBORS, n_members - 1)
    if k_eff < 1:
        print(
            f"\nCluster {c}: {n_members} users -> SKIPPED (χρειάζεται >=2 μέλη)")
        continue

    nbrs_all = find_neighbors_in_cluster(Dist_Jaccard, members, k_eff)

    perm = rng.permutation(n_members)
    n_test = max(1, int(round(TEST_RATIO * n_members)))
    n_test = min(n_test, n_members - 1)
    test_pos, train_pos = perm[:n_test], perm[n_test:]

    Xtr, Ytr, Ytr_m = build_vector_dataset(
        members[train_pos], nbrs_all[train_pos], R)
    Xte, Yte, Yte_m = build_vector_dataset(
        members[test_pos],  nbrs_all[test_pos],  R)

    print(f"\nCluster {c}: {n_members} χρήστες "
          f"({len(train_pos)} train / {len(test_pos)} test, k_eff={k_eff})")
    print(f"  X shape: {Xtr.shape}  Y shape: {Ytr.shape}")

    model = build_network(Xtr.shape[1], Ytr.shape[1])
    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=20,
                                       restore_best_weights=True)
    hist = model.fit(Xtr, Ytr, validation_data=(Xte, Yte),
                     epochs=300, batch_size=32, verbose=0, callbacks=[es])
    histories[c] = hist.history

    pred_tr = np.clip(model.predict(Xtr, verbose=0), 1, 10)
    pred_te = np.clip(model.predict(Xte, verbose=0), 1, 10)

    mae_tr = float(np.sum(np.abs(pred_tr - Ytr) * Ytr_m) / np.sum(Ytr_m))
    mae_te = float(np.sum(np.abs(pred_te - Yte) * Yte_m) / np.sum(Yte_m))

    results.append({
        "Cluster": c, "Users": n_members, "k (neighbors)": k_eff,
        "Train users": len(train_pos), "Test users": len(test_pos),
        "MAE (train)": round(mae_tr, 4), "MAE (test)": round(mae_te, 4),
        "Epochs": len(hist.history['loss']),
    })

    print(f"  -> MAE train = {mae_tr:.4f} | MAE test = {mae_te:.4f} "
          f"({len(hist.history['loss'])} epochs)")

    del Xtr, Xte, Ytr, Yte
# %% CELL 7: results (d)

results_df = pd.DataFrame(results)
print("\n" + "=" * 60)
print(f"MAE TABLE (L={L_CLUSTERS}, k={K_NEIGHBORS})")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(
        datafolder, f"nn_vector_results_L{L_CLUSTERS}_k{K_NEIGHBORS}.csv"),
    index=False)

# MAE plot per cluster
x = np.arange(len(results_df))
width = 0.35
plt.figure(figsize=(9, 5))
plt.bar(x - width/2, results_df["MAE (train)"], width, label='Train MAE',
        color='seagreen', edgecolor='black')
plt.bar(x + width/2, results_df["MAE (test)"], width, label='Test MAE',
        color='indianred', edgecolor='black')
plt.xticks(x, [f"Cluster {c}" for c in results_df["Cluster"]])
plt.ylabel("Masked MAE")
plt.title(f"MAE per Cluster (L={L_CLUSTERS}, k={K_NEIGHBORS})")
plt.legend()
plt.grid(axis='y', alpha=0.3)
plt.savefig(os.path.join(figuresfolder, f"nn_vector_mae_L{L_CLUSTERS}_k{K_NEIGHBORS}.png"),
            dpi=200, bbox_inches='tight')
plt.show()

# Training curves
plt.figure(figsize=(9, 5))
for c in range(L_CLUSTERS):
    if c in histories:
        plt.plot(histories[c]['val_masked_mae'], label=f'Cluster {c} (val)')
plt.xlabel("Epoch")
plt.ylabel("Masked MAE (validation)")
plt.title("Training Curves per Cluster")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(figuresfolder, "nn_vector_training_curves.png"),
            dpi=200, bbox_inches='tight')
plt.show()
