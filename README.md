# Movie Recommendation with Clustering and Neural Networks

Coursework for the MSc in *Advanced Informatics and Computing Systems – Software Development and Artificial Intelligence* (track: *Artificial Intelligence and Smart Software Applications*), Department of Informatics, University of Piraeus. Course: **Pattern Recognition and Machine Learning**.

## Purpose
Recommendation algorithms on a user–movie rating dataset (records `[user, movie, rating, timestamp]`).

- `01_preprocessing.py` – keeps users whose number of ratings lies in `[R_min, R_max]`, plots
  histograms of ratings per user and rating time span, and builds the user–item matrix `R_matrix.npy`.
- `02_clustering_kmeans.py` – a custom k-means that compares users only on the movies both have
  rated, with a masked Euclidean and a masked cosine distance, run for L = 3, 4, 5 clusters; the
  clusters are plotted on a 2-D PCA projection (`figures/kmeans_comparison_L*.png`).
- `03_neural_networks.py` – clusters users with k-means on Jaccard distances, then trains a Keras
  network (encoder–bottleneck–decoder, masked loss) that predicts a user's ratings from those of
  the *k* nearest neighbours in the same cluster; reports masked MAE and training curves.

`figures/` holds the plots from the original run.

## Technologies
Python, NumPy, pandas, scikit-learn, TensorFlow/Keras, Matplotlib.

## Data
The assignment uses the IMDB movie reviews dataset from IEEE DataPort
(https://ieee-dataport.org/open-access/imdb-movie-reviews-dataset); it is not redistributed here. The scripts expect a
`datafiles/` folder next to them; `01_preprocessing.py` reads `datafiles/dataframe.pkl`, produced by
the course's own preprocessing script (not included).

## Installation and running
```bash
pip install -r requirements.txt
python 01_preprocessing.py
python 02_clustering_kmeans.py
python 03_neural_networks.py
```
