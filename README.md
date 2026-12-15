# k-anonymity package

Evaluate if a tabular dataset respect k-anonymity handling missing values in the dataset.

## Installation

```bash
uv add kanonymity
```

or 

```bash
pip install kanonymity
```

## What is k-anonymity

K-anonymity is a data deidentification methods that counts the number of similar rows in a tabular dataset. To reach k-anonymity, there should be at least k similar rows in the dataset, including itself. The verification is done over the quasi-identifier feature combinations present in the dataset. A missing value has value of any other category, having missing values increase the deidentification. There are several ways to reach k-anonymity:
- removing some quasi-identifiers columns, the function `safe_combinations` can help making decisions of removing features
- removing some individuals at risk of reidentification
- merging categories to make broader groups
- adding missingness, the package contains two functions to add missingness to your dataset.

## Methods to add missing values and limit the risk of reidentification

Both functions blank (set to missing) some quasi-identifier values until every row has at least `k` similar rows, and both count a missing value as any other category. If k-anonymity can't be reached within the allowed missingness, both return the most deidentified dataframe they found. They differ in **which** values they blank and in how the maximum missingness is defined:

| | `random_combination_min_suppr_max_deid` | `cell_by_cell_min_suppr_max_deid` |
|---|---|---|
| Which values are blanked | Random values, the **same missingness percentage** in every quasi-identifier column | One value at a time, each time the one that fixes the most rows at risk, no matter distribution of missingness over columns |
| Number of values blanked | Sometimes more, depending on the number of random trials | Fewer if the original number of violating rows is small |
| Speed | Faster, but longer if you increase the number of random trials | Slower, especially with bigger datasets and when there is a lot of risk of reidentification |
| Result | Same result on every run (fixed seed) | Same result on every run |

**Which one to choose**

- `random_combination_min_suppr_max_deid` when missing values should be spread over every quasi-identifier column and for large datasets.
- `cell_by_cell_min_suppr_max_deid` when missing values can be unequally distributed over the quasi-identifier features and when the dataset is not too large and the original number of violating rows is small.

You can run both on the same data and compare the number of blanked values.

### Example

Run both functions on the same data and compare how many values they blank:

```python
import pandas as pd
import kanonymity as ka

df = pd.read_csv("example_dataset.csv")
df["age_categorical"] = pd.cut(df["age"], bins=(17, 35, 50, 66))
QI = ["age_categorical", "gender", "continent of birth"]

num_violating_rows, _ = ka.check_k_anonymity(df, QI, k=5)
print(f"{num_violating_rows} rows at risk of reidentification")

print(f"random_combination_missingness:")
deid_df_rd, per_col_missingness_rd, total_missingness_rd, nb_violating_rows_rd = ka.random_combination_missingness(df, QI, 5, n_random_trials=500)
print(f"cell_by_cell_missingness:")
deid_df_cell, per_col_missingness_cell, total_missingness_cell, nb_violating_rows_cell = ka.cell_by_cell_missingness(df, QI, 5)

deid_cell = ka.spread_categorical_missingness_to_numerical(deid_cell, ["age"])
```

Output on the example dataset (50 rows):

```
39 rows at risk of reidentification
random_combination_missingness:
age_categorical: 7 cells blanked (14.0% added), 22.0% missing in total
gender: 9 cells blanked (18.0% added), 22.0% missing in total
continent of birth: 8 cells blanked (16.0% added), 22.0% missing in total
Overall: 24 cells blanked (16.0% added to reach k-anonymity)
cell_by_cell_missingness:
age_categorical: 4 cells blanked (8.0% added), 16.0% missing in total
gender: 10 cells blanked (20.0% added), 24.0% missing in total
continent of birth: 8 cells blanked (16.0% added), 22.0% missing in total
Overall: 22 cells blanked (14.7% added to reach k-anonymity)
```

Both remove all risk of reidentification. The random method fills every column up to the same total missingness (22%), while cell by cell blanks more cells in `gender`. The behavior of the functions varies a lot depending on the dataset and it can one function or the other that allows minimum of missingness addition depending on the situations.


## Handling numerical features

K-anonymity cannot be measured on numerical features as it works based on combinations of categories of features. The numerical quasi-identifiers features (the age for example) have to be converted to categorical before. The function `convert_numerical_to_categorical` is included in the package for that. If you decide to add some missingness to your dataset to limit the risk of reidentification with one the the proposed functions, you can spread the blanked cells in the categorized features to the original numerical features with `spread_categorical_missingness_to_numerical`, this will also delete the created categorized version of the feature. 

## Handling longitudinal data

The package does not handle longitudinal data. You should take care of deciding how to consider duplicates subjects. One example here, where it is decided to keep most common answer, but you could also decide to replace answers that changes accross one subject by missing value, or consider the different rows as different individuals, among a lot of other solutions:

```python
# df is the original complete dataframe
# replace "subject_id" by the name of the ID column
# quasi_identifiers is a list of quasi-identifiers column names
# index_table helps to reduplicate rows in the end in case some modification of the dataframe is done
table = df.groupby(["subject_id"]+quasi_identifiers, dropna=False).size().to_frame('size').reset_index()
index_table = df.groupby(['subject_id'], dropna=False).apply(lambda x: x.index.tolist()).to_frame('original_index').reset_index()
index_table = index_table.sort_values(['subject_id'], ascending=[True]).reset_index(drop=True)
dedup_df = table.sort_values(["subject_id", "size"], ascending=[True, False]).drop_duplicates(subset=["subject_id"], keep="first")
dedup_df = dedup_df.drop('size', axis=1).reset_index(drop=True)
```

Here is how to reduplicate the subjects that had several rows in the original dataset:

```python
# deid_df is dedup_df after the modifications to increase deidentification (same rows in the same order)
# flat_df is the full dataframe with the modifications copied to every row of each subject
flat_df = df.copy()
for r in range(len(deid_df)):
    if not dedup_df.iloc[r].equals(deid_df.iloc[r]):
        indexes = index_table['original_index'].iloc[r]
        for i in indexes:
            for feature in quasi_identifiers:
                flat_df.loc[i, feature] = deid_df[feature].iloc[r]
```



## Functions description


- `check_k_anonymity(df, quasi_identifier_cols, k)` returns the number of rows that don't have enough similar rows, and are at risk of reidentification. The columns to considere are given in a list `quasi_identifers_cols` and the number of similar rows to have, including the row itself is `k`. It also returns a summary df of every combination of each categories combinations that exists in the dataset. Missing values are counting as if they could be any existing category. If a feature `A` can have `0` or `1` as categories, a row with missing `A` would count as two rows, one with `0` and one with `1`. The quasi-identifiers must be categorical, other columns of the dataframe can be numerical.
- `safe_combinations(df, quasi_identifiers, k, min_combi_size=2, max_combi_size=None)` checks which combinations of features validates k-anonymity. In case you have a large number of quasi-identifiers, you can set boundaries to the number of features to consider in your combinations. The result is given as a list of lists.
- `random_combination_missingness(df, QI, k, maximum_missingness=25, excluded_features=None, n_random_trials=100)` adds missing values in every quasi-identifier feature, to have an uniform distribution of missingness in every quasi-identifier column, with a maximum of `maximum_missingness`, to earase the risk of reidentification. Binary search is implemented to find the lowest percentage that allows no risk of reidentification, with several random trials as the position of the missing values impacts the k-anonymity. If the `maximum_missingness` threshold doesn't allow to erase the risk of reidentification, it returns the dataframe with the minimum number of rows at risk of reidentification. The columns in `excluded_features` are never blanked but still count in the k-anonymity check. The function returns the most deidentified dataframe with the minimum addition of missingness possible, the percentage of missingness added to each column and in total, and the number of rows that are at risk of reidentification.
- `cell_by_cell_missingness(df, quasi_identifier_cols, k, maximum_total_missingness=25, excluded_features=None, verbose=True)` blanks one cell at a time, each time the cell that fixes the most rows at risk, until k-anonymity is reached or no more cell can be blanked without a column exceeding `maximum_total_missingness` missing values in total. The columns in `excluded_features` are never blanked but still count in the k-anonymity check. If the `maximum_total_missingness` threshold doesn't allow to erase the risk of reidentification, it returns the dataframe with the minimum number of rows at risk of reidentification it found. The function returns the most deidentified dataframe with the minimum addition of missingness possible, the percentage of missingness added to each column and in total, and the number of rows that are at risk of reidentification.
- `convert_numerical_to_categorical(df, column_name, bin_size=None, categories_thresholds=None)` returns a copy of the dataframe with a new `<column>_categorical` column. `bin_size` is the **number** of equal-width bins, not their width; `categories_thresholds` gives the bin edges instead.
- `spread_categorical_missingness_to_numerical(deid_df, numerical_quasi_identifiers)` blanks the numerical value wherever its `<column>_categorical` version is missing after adding missingness, and removes the `<column>_categorical` columns.
