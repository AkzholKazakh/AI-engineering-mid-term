from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).parent
DATA.mkdir(exist_ok=True)
TEAL, ORANGE, RED, NAVY, GRAY = "#278071", "#E0843B", "#B0413E", "#13293E", "#8A94A0"
URL = "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-09-22/members.csv"
TARGET = "success"
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 140)


def load_csv(url, name="raw", **options):
    """Скачать CSV по ссылке один раз в папку project_data, дальше читать с диска."""
    path = DATA / f"{name}.csv"
    if not path.exists():
        urlretrieve(url, path)
    return pd.read_csv(path, **options)


def passport(table):
    """Паспорт данных: одна строка на столбец, тип, пропуски, разных значений, пример."""
    return pd.DataFrame({
        "тип": table.dtypes.astype(str),
        "пропусков": table.isna().sum(),
        "доля, %": (table.isna().mean() * 100).round(1),
        "разных": table.nunique(),
        "пример": table.apply(
            lambda col: col.dropna().iloc[0] if col.notna().any() else None
        ),
    })


journal = {}


def log(step, decision, rows):
    """Записать решение в журнал. Повторный запуск с тем же шагом перезаписывает запись."""
    journal[step] = {"решение": decision, "строк": rows}


def show_journal():
    """Журнал решений таблицей."""
    return pd.DataFrame(journal).T


def target_plot(table, groups, target, title, xlabel):
    """Цель по группам. Цель 0 и 1: доля единиц в процентах. Цель число: медиана."""
    is_class = set(table[target].dropna().unique()) <= {0, 1}
    stat = "mean" if is_class else "median"
    result = table.groupby(groups, observed=True)[target].agg([stat, "size"])
    values = result[stat] * 100 if is_class else result[stat]
    overall = table[target].mean() * 100 if is_class else table[target].median()
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    bars = ax.bar(result.index.astype(str), values, color=TEAL)
    ax.axhline(overall, color=ORANGE, ls="--", label="по всем данным")
    labels = ax.bar_label(bars, fmt="%.0f%%" if is_class else "%.1f", padding=2)
    for label in labels:
        label.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_ylim(0, max(values.max(), overall) * 1.4)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"доля {target} = 1, %" if is_class else f"медиана {target}")
    ax.legend(loc="best")
    if len(result) > 6 or max(len(str(i)) for i in result.index) > 12:
        plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.show()
    return result.round(3)


def selfcheck(raw_table, clean_table, target):
    """Самопроверка этапа 1: что готово, а что нет."""
    has_target = target in clean_table.columns
    checks = [
        ("цель есть в чистой таблице", has_target),
        ("цель без пропусков", has_target and bool(clean_table[target].notna().all())),
        ("цель числом: класс 0 и 1 или число", has_target and pd.api.types.is_numeric_dtype(clean_table[target])),
        ("в чистой таблице нет пропусков", int(clean_table.isna().sum().sum()) == 0),
        ("полных дублей нет (если есть, объясните в выводе)", not clean_table.duplicated().any()),
        ("осталось больше половины строк", len(clean_table) > len(raw_table) / 2),
        ("в журнале минимум 5 решений", len(journal) >= 5),
    ]
    for name, ok in checks:
        print(("OK   " if ok else "НЕТ  ") + name)
    print(f"строк: было {len(raw_table)}, стало {len(clean_table)}; столбцов: было {raw_table.shape[1]}, стало {clean_table.shape[1]}")


print("помощники готовы")

table = load_csv(URL)
df = pd.DataFrame(table)

print(passport(table))
print(table.shape)
print(table.head())
print(table[TARGET].value_counts())

print("Here is sum of duplicates")
print(table.duplicated().sum())
print(table.duplicated(subset=["expedition_id", "member_id"]).sum())
print(table[table.duplicated(subset=["expedition_id", "member_id"], keep = False)])

#############################################################################################

def clean(raw):
    df = raw.copy()
    df = df.drop_duplicates()
    log(0, "There is no duplicates", "")

    df["age"] = df["age"].mask(
        ~df["age"].between(1, 120)
    )

    df["year"] = df["year"].mask(
        ~df["year"].between(1905, 2019)
    )

    df["highpoint_metres"] = df["highpoint_metres"].mask(
        ~df["highpoint_metres"].between(1, 9000)
    )

    df = df.dropna(subset=["success"])

    miss = df.isna().sum()
    miss_percent = (df.isna().mean() * 100).round(1)
    miss = miss[miss > 0]

    for col in miss_percent.index:
        per = miss_percent[col]
        if per > 50:
            df = df.drop(columns=[col])

        elif col == TARGET:
            df = df.dropna(subset=[TARGET])

        elif df[col].dtype.kind in "if":
            df["age_missing"] = df[col].isna().astype(int)
            df[col] = df[col].fillna(df[col].median())

        elif col in ["death_cause", "injury_type"]:
            event = "died" if col =="death_cause" else "injured"

            df.loc[df[event]==False, col] = (
                df.loc[df[event]==False, col].fillna("not applicable")
            )

            df[col] = df[col].fillna("unknown")

        else:
            df[col] = df[col].fillna("unknown")

    df["success"] = df["success"].astype(int)

    df = df.reset_index(drop=True)

    return df

clean_df = clean(df)

print("Here start 3 task!")
print(table.describe())

def check_rules(d):
    return pd.DataFrame({
        "age_invalid": (
            d["age"].notna()
            & ~d["age"].between(1, 120)
        ),
        "year_invalid": (
            d["year"].notna()
            & ~d["year"].between(1905, 2026)
        ),
        "highpoint_invalid": (
            d["highpoint_metres"].notna()
            & ~d["highpoint_metres"].between(1, 9000)
        )
    })

print("Check rules here!")
flags = check_rules(table)
print(flags.sum())

print(df.groupby(df["age"].isna())["success"].mean()*100)

def missing_passport(t):
     return pd.DataFrame({
        "пропусков": t.isna().sum(),
        "доля, %": (t.isna().mean() * 100).round(1)
    })

print(missing_passport(df))

# for col in miss_percent.index:
#     per = miss_percent[col]
#     if per > 50:
#         df = df.drop(columns=[col])

#     elif col == TARGET:
#         df = df.dropna(subset=[TARGET])

#     elif df[col].dtype.kind in "if":
#         df["age_missing"] = df[col].isna().astype(int)
#         df[col] = df[col].fillna(df[col].median())

#     elif col in ["death_cause", "injury_type"]:
#         event = "died" if col =="death_cause" else "injured"

#         df.loc[df[event]==False, col] = (
#             df.loc[df[event]==False, col].fillna("not applicable")
#         )

#         df[col] = df[col].fillna("unknown")

#     else:
#         df[col] = df[col].fillna("unknown")
        
print(passport(df))

df["success"] = df["success"].astype(int)

def find_outliers (table, col):
    q1 = table[col].quantile(0.25)
    q3 = table[col].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5*iqr
    upper = q3 + 1.5*iqr

    mask = (table[col] < lower) | (table[col] > upper)

    return {
        "column": col,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "lower": lower,
        "upper": upper,
        "outliers": mask.sum(),
        "outliers_percent": round(mask.mean() * 100, 2),
        "skewness": round(table[col].skew(), 2)
    }

numeric_columns = [
    "age",
    "year",
    "highpoint_metres"
]
results = []

for col in numeric_columns:

    results.append(find_outliers(df, col))


outlier_report = pd.DataFrame(results)

print(outlier_report.to_string(index=False))

# for col in numeric_columns:
#     if col in df.columns:

#         plt.boxplot(df[col].dropna(), orientation="horizontal")
#         plt.title(f"Boxplot: {col}")
#         plt.ylabel(col)
#         plt.show()

#         plt.hist(df[col].dropna(), bins=30)
#         plt.title(f"Distribution: {col}")
#         plt.xlabel(col)
#         plt.ylabel("Count")
#         plt.show()

season_success = df.groupby("season")["success"].count()

print(season_success)


plt.figure(figsize=(10, 5))

plt.bar(season_success.index, season_success.values)

plt.title(f"Highest success count: {season_success.idxmax()}")
plt.xlabel("Season")
plt.ylabel("Success count")

plt.show()

age_group = pd.cut(
    df["age"],
    bins = [0, 20, 30, 40, 50, 60, 120],
    labels=["0-20", "20-30", "30-40",
            "40-50", "50-60", "60+"],
    right=False
)

print(type(age_group))

age_success = df.groupby(
    age_group, observed=False
)["success"].mean() * 100

plt.figure(figsize=(10, 5))

plt.bar(age_success.index.astype(str), age_success.values)

plt.title(f"Highest success rate: age {age_success.idxmax()}")
plt.xlabel("Age group (years)")
plt.ylabel("Success rate (%)")

plt.show()

hired_success = df.groupby("hired")["success"].mean() * 100

plt.figure(figsize=(7, 5))

plt.bar(
    hired_success.index.astype(str),
    hired_success.values
)

plt.title(f"Highest success rate: hired={hired_success.idxmax()}")
plt.xlabel("Hired member")
plt.ylabel("Success rate (%)")

plt.show()

decade = (df["year"] // 10) * 10

decade_success = df.groupby(decade)["success"].mean() * 100

plt.figure(figsize=(12, 5))

plt.plot(
    decade_success.index,
    decade_success.values,
    marker="o"
)

plt.title(f"Highest success rate: {decade_success.idxmax()}s")
plt.xlabel("Decade")
plt.ylabel("Success rate (%)")
plt.grid(alpha=0.3)

plt.show()

top_peaks = df["peak_name"].value_counts().head(10).index

peak_data = df[df["peak_name"].isin(top_peaks)]

peak_success = (
    peak_data.groupby("peak_name")["success"]
    .mean() * 100
).sort_values()

plt.figure(figsize=(10, 6))

plt.barh(peak_success.index, peak_success.values)

plt.title(f"Highest success rate: {peak_success.idxmax()}")
plt.xlabel("Success rate (%)")
plt.ylabel("Peak")

plt.show()

print(
    df.groupby("peak_name")["success"]
    .agg(["count", "sum", "mean"])
    .sort_values("count", ascending=False)
    .head(10)
)

print(selfcheck(df, clean_df, TARGET))