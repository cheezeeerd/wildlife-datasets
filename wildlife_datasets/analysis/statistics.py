import numpy as np
import pandas as pd


def display_statistics(
    df: pd.DataFrame,
    unknown_name: str = "unknown",
    col_label: str = "identity",
) -> None:
    """Prints statistics about the dataframe.

    Args:
        df (pd.DataFrame): A full dataframe of the data.
        unknown_name (str, optional): Name of the unknown class.
        col_label (str, optional): Column name containing individual animal names (labels).
    """

    # Count only identified animals, including only categories present in this subset.
    known = df[col_label].notna() & (df[col_label] != unknown_name)
    counts = df.loc[known, col_label].value_counts()
    counts = counts[counts > 0]
    counts.reset_index(drop=True).plot(xlabel="identities", ylabel="counts")
    n_identity = len(counts)
    n_one = (counts == 1).sum()
    n_unidentified = (~known).sum()

    # Print general statistics
    print(f"Number of identities             {n_identity}")
    print(f"Number of all animals            {len(df)}")
    print(f"Number of animals with one image {n_one}")
    print(f"Number of unidentified animals   {n_unidentified}")

    # Print statistics about video if present
    if "video" in df.columns:
        print(f"Number of videos                 {df['video'].nunique()}")

    # Print statistics about time span if present
    if "date" in df.columns:
        span_years = compute_span(df.loc[known], col_label=col_label) / (60 * 60 * 24 * 365.25)
        if pd.isna(span_years):
            return
        if span_years > 1:
            print(f"Images span                      {span_years:1.1f} years")
        elif span_years * 12 > 1:
            print(f"Images span                      {(span_years * 12):1.1f} months")
        else:
            print(f"Images span                      {(span_years * 365.25):1.0f} days")


def compute_span(df: pd.DataFrame, col_label: str = "identity") -> float:
    """Compute the time span of the dataset.

    The span is the longest interval between sightings of the same individual.

    Args:
        df (pd.DataFrame): A full dataframe of the data.
        col_label (str, optional): Column name containing individual animal names (labels).

    Returns:
        The span in seconds, or NaN if no individual has a dated sighting.
    """

    dates = pd.to_datetime(df["date"]).groupby(df[col_label], observed=True)
    return (dates.max() - dates.min()).max() / np.timedelta64(1, "s")
