import matplotlib.pyplot as plt
import pandas as pd


def recognize_id_split(ids_train, ids_test):
    ids_train = set(ids_train)
    ids_test = set(ids_test)

    ids_test_only = ids_test - ids_train
    ids_joint = ids_train.intersection(ids_test)
    id_split = "closed-set"
    if len(ids_joint) == 0:
        id_split = "disjoint-set"
    elif len(ids_test_only) > 0:
        id_split = "open-set"
    return id_split


def recognize_time_split(df_train, df_test, col_label="identity"):
    if (
        df_train.empty
        or df_test.empty
        or "date" not in df_train
        or "date" not in df_test
        or df_train["date"].isnull().any()
        or df_test["date"].isnull().any()
    ):
        return "time-unaware"
    if max(df_train["date"]) <= min(df_test["date"]):
        return "time-cutoff"

    # A time-proportion split can have a different cutoff for each shared identity.
    latest_train = {}
    for identity, date in zip(df_train[col_label], df_train["date"]):
        if identity not in latest_train or date > latest_train[identity]:
            latest_train[identity] = date

    time_split = "time-unaware"
    for identity, date in zip(df_test[col_label], df_test["date"]):
        if identity in latest_train:
            # Missing identities don't match any rows in the original equality filter.
            if latest_train[identity] > date and pd.notna(identity):
                return "time-unaware"
            time_split = "time-proportion"
    return time_split


def _count_samples(labels, identities):
    if not identities:
        return 0
    if labels.hasnans:
        # Equality comparisons with nullable labels can propagate NA, unlike isin.
        return sum(sum(labels == identity) for identity in identities)
    return int(labels.isin(identities).sum())


def extract_data_split(df, idx_train, idx_test, col_label="identity"):
    df_train = df.loc[idx_train]
    df_test = df.loc[idx_test]

    ids = set(df[col_label])
    ids_train = set(df_train[col_label])
    ids_test = set(df_test[col_label])
    ids_train_only = ids_train - ids_test
    ids_test_only = ids_test - ids_train

    id_split = recognize_id_split(ids_train, ids_test)
    time_split = recognize_time_split(df_train, df_test, col_label=col_label)

    return {
        "id_split": id_split,
        "time_split": time_split,
        "n": len(df),
        "n_train": len(df_train),
        "n_test": len(df_test),
        "n_train_only": _count_samples(df_train[col_label], ids_train_only),
        "n_test_only": _count_samples(df_test[col_label], ids_test_only),
        "n_unassigned": len(df) - len(df_train) - len(df_test),
        "n_ids": len(ids),
        "n_ids_train": len(ids_train),
        "n_ids_test": len(ids_test),
        "n_ids_joint": len(ids_train.intersection(ids_test)),
        "n_ids_train_only": len(ids_train_only),
        "n_ids_test_only": len(ids_test_only),
        "n_ids_unassigned": len(ids) - len(ids_train) - len(ids_test) + len(ids_train.intersection(ids_test)),
    }


def analyze_split(df, idx_train, idx_test, col_label="identity"):
    data = extract_data_split(df, idx_train, idx_test, col_label=col_label)
    print(f"Split: {data['time_split']} {data['id_split']}")
    print(
        f"Samples: train/test/unassigned/total = {data['n_train']}/{data['n_test']}/{data['n_unassigned']}/{data['n']}"
    )
    print(
        f"Classes: train/test/unassigned/total = "
        f"{data['n_ids_train']}/{data['n_ids_test']}/{data['n_ids_unassigned']}/{data['n_ids']}"
    )

    print(f"Samples: train only/test only        = {data['n_train_only']}/{data['n_test_only']}")

    print(
        f"Classes: train only/test only/joint  = "
        f"{data['n_ids_train_only']}/{data['n_ids_test_only']}/{data['n_ids_joint']}"
    )
    print("")
    print("Fraction of train set     = %1.2f%%" % (100 * data["n_train"] / data["n"]))
    print("Fraction of test set only = %1.2f%%" % (100 * data["n_test_only"] / data["n"]))


def visualize_split(df_train, df_test, selection=None, ylabels=True, col_label="identity"):
    if selection is None:
        selection = pd.concat((df_train, df_test))[col_label].sort_values().unique()
    elif isinstance(selection, int):
        selection = pd.concat((df_train, df_test))[col_label].sort_values().unique()[:selection]
    for i, identity in enumerate(selection):
        date_train = df_train[df_train[col_label] == identity]["date"]
        plt.scatter(date_train, len(date_train) * [i], color="blue")
        date_test = df_test[df_test[col_label] == identity]["date"]
        plt.scatter(date_test, len(date_test) * [i], color="black", marker="*")
    if ylabels:
        plt.yticks(range(len(selection)), selection)
        plt.ylabel("Turtle name")
    plt.scatter([], [], color="blue", label="Training set")
    plt.scatter([], [], color="black", marker="*", label="Testing set")
    plt.legend()
