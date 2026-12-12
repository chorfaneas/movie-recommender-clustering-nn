# %% CELL 1: Imports and Data Loading
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt


datafolder = "datafiles"
figuresfolder = "figures"
pickle_file = os.path.join(datafolder, "dataframe.pkl")
dataframe = pd.read_pickle(pickle_file)
print("Data loaded successfully.")

# %% CELL 2: Step 1 & 2 - Filtering Users (U' and I')

# Step 1. Find the set of unique users U and the set of unique objects I
U = dataframe["user"].unique()
users_num = len(U)

I = dataframe["item"].unique()
items_num = len(I)

print("=" * 50)
print("QUESTION 1: Initial Sets U and I")
print("=" * 50)
print(f"Number of unique users |U| = {users_num}")
print(f"Number of unique items |I| = {items_num}")


# %% CELL 3: Step 3 - Restriction on the sets U_bar and I_bar such that R_min <= |phi_u| <= R_max

phi = dataframe.groupby("user")["item"].apply(set)
phi_size = phi.apply(len).reset_index(name="ratings_num")

R_min = 100
R_max = 300

filtered_users = phi_size.loc[
    (phi_size["ratings_num"] >= R_min) &
    (phi_size["ratings_num"] <= R_max),
    "user"
]

U_bar = filtered_users.values
n = len(U_bar)

filtered_df = dataframe[dataframe["user"].isin(U_bar)]
I_bar = filtered_df["item"].unique()
m = len(I_bar)

print("\n" + "=" * 50)
print("QUESTION 2: Filtered Sets U_bar and I_bar")
print("=" * 50)
print(f"Rating limits: R_min = {R_min}, R_max = {R_max}")
print(f"Reduced set of users:      |U_bar| = n = {n}  (< N = {users_num})")
print(f"Reduced set of items:      |I_bar| = m = {m}  (< M = {items_num})")


# %% CELL 4: Step 4 - Histograms

def plot_histogram(series, title_str, color='red'):
    fig, ax = plt.subplots(figsize=(10, 6))
    n_counts, bins, patches = ax.hist(series, bins='auto', color=color,
                                      alpha=0.7, rwidth=0.75, edgecolor='black')
    ax.grid(axis='y', alpha=0.75)
    ax.set_xlabel(series.name, fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title_str, fontsize=14)

    maxfreq = n_counts.max()
    ax.set_ylim(ymax=np.ceil(maxfreq / 10) * 10 if maxfreq %
                10 else maxfreq + 10)

    filename = series.name.replace(" ", "_") + ".png"
    figure_url = os.path.join(figuresfolder, filename)
    plt.savefig(figure_url, dpi=300, format='png', bbox_inches='tight')
    plt.show()
    print(f"Figure saved at: {figure_url}")


ratings_count = filtered_df.groupby("user")["item"].nunique()
ratings_count.name = "Number of Ratings per User"

ratings_span = filtered_df.groupby("user")["date"].apply(
    lambda d: (d.max() - d.min()).days)
ratings_span.name = "Time Span of Ratings per User"

print("\n" + "=" * 50)
print("QUESTION 3: Histograms")
print("=" * 50)
plot_histogram(ratings_count, "Histogram: Number of Ratings per User (U_bar)")
plot_histogram(
    ratings_span, "Histogram: Time Span of Ratings per User (U_bar)", color='skyblue')


# %% CELL 5: Step 5 - Preference Vectors Matrix R

sorted_U_bar = np.sort(U_bar)
sorted_I_bar = np.sort(I_bar)

user_index_map = {user: idx for idx, user in enumerate(sorted_U_bar)}
item_index_map = {item: idx for idx, item in enumerate(sorted_I_bar)}

filtered_df = filtered_df.copy()
filtered_df["user_idx"] = filtered_df["user"].map(user_index_map)
filtered_df["item_idx"] = filtered_df["item"].map(item_index_map)
R = np.zeros((n, m), dtype=np.float32)

filtered_df = filtered_df.drop_duplicates(
    subset=['user_idx', 'item_idx'], keep='last')

R_pivot = filtered_df.pivot(
    index='user_idx', columns='item_idx', values='rating').fillna(0).to_numpy()
R = R_pivot.astype(np.float32)


print("\n" + "=" * 50)
print("QUESTION 4: Preference Matrix R")
print("=" * 50)
print(f"Matrix R shape: {R.shape}  --> (n={n} users  x  m={m} items)")

sparsity = 100.0 * float((R == 0).sum()) / (n * m)
print(f"Sparsity: {sparsity:.2f}% of entries are zero")
print(f"Non-zero entries: {(R > 0).sum()}  (rated pairs)")

R_file = os.path.join(datafolder, "R_matrix.npy")
np.save(R_file, R)
