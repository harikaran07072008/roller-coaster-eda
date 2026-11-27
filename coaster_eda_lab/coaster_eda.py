"""Exploratory Data Analysis on the Roller Coaster dataset (Rob Mulla tutorial)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "coaster_db.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_and_understand(path: Path) -> pd.DataFrame:
    """Load coaster_db.csv and print basic structural checks."""
    df = pd.read_csv(path)
    print("=== Step 1 & 2: Data Understanding ===")
    print(f"Raw shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head(5))
    print("\nSummary stats (numeric):")
    print(df.describe())
    return df


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Subset relevant columns, fix types, rename columns, and drop duplicates."""
    print("\n=== Step 3: Data Preparation ===")
    cols = [
        "coaster_name",
        "Location",
        "Status",
        "Manufacturer",
        "year_introduced",
        "latitude",
        "longitude",
        "Type_Main",
        "opening_date_clean",
        "speed_mph",
        "height_ft",
        "Inversions_clean",
        "Gforce_clean",
    ]
    cleaned = df[cols].copy()

    cleaned["opening_date_clean"] = pd.to_datetime(cleaned["opening_date_clean"])
    cleaned = cleaned.rename(
        columns={
            "coaster_name": "Coaster_Name",
            "year_introduced": "Year_Introduced",
            "opening_date_clean": "Opening_Date",
            "speed_mph": "Speed_mph",
            "height_ft": "Height_ft",
            "Inversions_clean": "Inversions",
            "Gforce_clean": "Gforce",
        }
    )

    print("Missing values per column:")
    print(cleaned.isna().sum())

    dup_count = cleaned.duplicated(
        subset=["Coaster_Name", "Location", "Opening_Date"]
    ).sum()
    print(f"\nDuplicate rows on (Coaster_Name, Location, Opening_Date): {dup_count}")

    cleaned = cleaned.loc[
        ~cleaned.duplicated(subset=["Coaster_Name", "Location", "Opening_Date"])
    ].reset_index(drop=True)
    print(f"Cleaned shape after deduplication: {cleaned.shape}")

    cleaned.to_csv(BASE_DIR / "coaster_db_cleaned.csv", index=False)
    return cleaned


def plot_univariate(df: pd.DataFrame) -> None:
    """Generate univariate bar, histogram, and KDE plots."""
    print("\n=== Step 4: Feature Understanding (Univariate) ===")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    top_years = df["Year_Introduced"].value_counts().head(10)
    top_years.plot(kind="bar", ax=axes[0], color="steelblue")
    axes[0].set_title("Top 10 Years Coasters Introduced")
    axes[0].set_xlabel("Year Introduced")
    axes[0].set_ylabel("Count")

    df["Speed_mph"].plot(kind="hist", bins=20, ax=axes[1], color="darkorange")
    axes[1].set_title("Coaster Speed (mph) - Histogram")
    axes[1].set_xlabel("Speed (mph)")

    df["Speed_mph"].plot(kind="kde", ax=axes[2], color="teal", lw=2)
    axes[2].set_title("Coaster Speed (mph) - Density (KDE)")
    axes[2].set_xlabel("Speed (mph)")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "univariate_plots.png", dpi=150)
    plt.close(fig)


def plot_relationships(df: pd.DataFrame) -> None:
    """Generate scatter, pairplot, and correlation heatmap."""
    print("\n=== Step 5: Feature Relationships (Multivariate) ===")

    # Scatter plot
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        x="Speed_mph",
        y="Height_ft",
        hue="Year_Introduced",
        data=df,
        ax=ax,
    )
    ax.set_title("Coaster Speed vs. Height")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "speed_vs_height.png", dpi=150)
    plt.close(fig)

    # Pairplot
    pair_vars = ["Year_Introduced", "Speed_mph", "Height_ft", "Inversions", "Gforce"]
    pair_grid = sns.pairplot(df, vars=pair_vars, hue="Type_Main", diag_kind="hist")
    pair_grid.figure.suptitle("Roller Coaster Feature Pairplot", y=1.02)
    pair_grid.savefig(OUTPUT_DIR / "pairplot.png", dpi=130)
    plt.close(pair_grid.figure)

    # Correlation heatmap
    corr = df[pair_vars].dropna().corr()
    print("\nCorrelation matrix:")
    print(corr.round(3))

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def answer_fastest_locations(df: pd.DataFrame) -> None:
    """Answer: Which locations have the fastest coasters (min 10 coasters)?"""
    print("\n=== Step 6: Fastest Locations (min 10 coasters) ===")
    summary = (
        df.query("Location != 'Other'")
        .groupby("Location")["Speed_mph"]
        .agg(["mean", "count"])
        .query("count >= 10")
        .sort_values("mean")
    )
    print(summary)

    fig, ax = plt.subplots(figsize=(10, 5))
    summary["mean"].plot(kind="barh", ax=ax, color="crimson")
    ax.set_title("Average Coaster Speed by Location (Min 10 Coasters)")
    ax.set_xlabel("Average Speed (mph)")
    ax.set_ylabel("Location")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fastest_locations.png", dpi=150)
    plt.close(fig)


def main() -> None:
    plt.style.use("ggplot")
    OUTPUT_DIR.mkdir(exist_ok=True)
    raw_df = load_and_understand(DATA_PATH)
    clean_df = prepare_data(raw_df)
    plot_univariate(clean_df)
    plot_relationships(clean_df)
    answer_fastest_locations(clean_df)
    print(f"\nSaved cleaned CSV and charts to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
