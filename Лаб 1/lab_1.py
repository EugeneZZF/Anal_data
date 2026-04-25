import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

k = 1



B_budget = 25000 + 120 * k + 5000
# C_max = 0.08 + (k % 5) * 0.01
C_max = 100
R_max = 0.03 + (k % 4) * 0.005
# D_max = 2.2 + (k % 4) * 0.2
D_max = 10
M = 3 + (k % 2)

A_cancel = 400 + 6 * k
A_return = 650 + 4 * k
A_delay = 200 + 3 * k
A_stockout = 150 + 2 * k


def print_header():
    print("=" * 60)
    print(f"Параметры варианта для k = {k}")
    print("=" * 60)
    print(f"Бюджет на продвижение (B_budget): {B_budget}")
    print(f"Максимальная доля отмен (C_max): {C_max:.3f}")
    print(f"Максимальная доля возвратов (R_max): {R_max:.3f}")
    print(f"Максимальный срок доставки (D_max): {D_max:.1f}")
    print(f"Минимум уникальных категорий (M): {M}")
    print()
    print(f"Штраф за отмены (A_cancel): {A_cancel}")
    print(f"Штраф за возвраты (A_return): {A_return}")
    print(f"Штраф за задержку (A_delay): {A_delay}")
    print(f"Штраф за дефицит (A_stockout): {A_stockout}")
    print("=" * 60)


def load_data():
    dataset_path = Path(__file__).with_name("dataset.csv")
    df = pd.read_csv(dataset_path, sep=";")

    numeric_cols = [
        "price",
        "cogs",
        "orders_week",
        "cancels_week",
        "returns_week",
        "avg_delivery_days",
        "stock",
        "ad_cost_per_order",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"\nФайл {dataset_path.name} успешно загружен.")
    print(f"Размер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")

    # print("\nПропуски в данных:")
    # print(df.isnull().sum())

    df["cancels_week"] = df.apply(
        lambda row: min(row["cancels_week"], row["orders_week"]), axis=1
    )
    df["returns_week"] = df.apply(
        lambda row: min(
            row["returns_week"], max(0, row["orders_week"] - row["cancels_week"])
        ),
        axis=1,
    )

    # print("\nПервые 5 строк:")
    # print(df.head())

    # print("\nИнформация о данных:")
    # df.info()

    # print("\nОписательная статистика:")
    # print(df.describe())

    print(f"\nУникальные категории: {df['category'].unique()}")

    return df


def prepare_metrics(df):
    df = df.copy()

    df["net_orders"] = np.maximum(
        0, df["orders_week"] - df["cancels_week"] - df["returns_week"]
    )
    df["unit_margin"] = df["price"] - df["cogs"] - df["ad_cost_per_order"]
    df["profit_week"] = df["net_orders"] * df["unit_margin"]

    df["cancel_rate"] = np.where(
        df["orders_week"] > 0, df["cancels_week"] / df["orders_week"], 0
    )
    df["return_rate"] = np.where(
        df["orders_week"] > 0, df["returns_week"] / df["orders_week"], 0
    )
    df["stockout_flag"] = (df["stock"] < df["orders_week"]).astype(int)
    df["ad_budget"] = df["orders_week"] * df["ad_cost_per_order"]
    df["service_risk"] = (
        df["cancel_rate"] + 2 * df["return_rate"] + 0.05 * df["stockout_flag"]
    )

    df["delay_penalty_component"] = (
        A_delay * np.maximum(0, df["avg_delivery_days"] - 3.0) * df["orders_week"]
    )
    df["stockout_penalty_component"] = (
        A_stockout * df["stockout_flag"] * df["orders_week"]
    )

    # print("\n" + "=" * 60)
    # print("Расчет ключевых показателей")
    # print("=" * 60)
    display_cols = [
        "sku_id",
        "category",
        "profit_week",
        "cancel_rate",
        "return_rate",
        "ad_budget",
        "avg_delivery_days",
        "stockout_flag",
        "service_risk",
    ]
    # print(df[display_cols].to_string(index=False))

    return df


def check_constraints(portfolio_df):
    if portfolio_df["ad_budget"].sum() > B_budget:
        return False, "превышен бюджет"

    if (portfolio_df["avg_delivery_days"] > D_max).any():
        return False, "превышен срок доставки"

    if (portfolio_df["cancel_rate"] > C_max).any():
        return False, "слишком высокая доля отмен"

    if (portfolio_df["return_rate"] > R_max).any():
        return False, "слишком высокая доля возвратов"

    if portfolio_df["category"].nunique() < M:
        return False, "недостаточно категорий"

    return True, "OK"


def calculate_profit_adj(portfolio_df):
    risk_penalty_sum = (
        A_cancel * portfolio_df["cancels_week"]
        + A_return * portfolio_df["returns_week"]
        + A_delay
        * np.maximum(0, portfolio_df["avg_delivery_days"] - 2.0)
        * portfolio_df["orders_week"]
        + A_stockout * portfolio_df["stockout_flag"] * portfolio_df["orders_week"]
    ).sum()

    return portfolio_df["profit_week"].sum() - risk_penalty_sum


def find_best_portfolio(df):
    all_indices = df.index.tolist()

    best_portfolio = None
    best_profit_adj = -np.inf
    total_combinations = 0
    valid_combinations = 0

    rejection_reasons = {
        "превышен бюджет": 0,
        "превышен срок доставки": 0,
        "слишком высокая доля отмен": 0,
        "слишком высокая доля возвратов": 0,
        "недостаточно категорий": 0,
    }

    print("\n" + "=" * 60)
    print("Полный перебор комбинаций")
    print("=" * 60)
    print(f"Количество сочетаний из 20 по 5: {len(list(combinations(all_indices, 5)))}")

    for combo_indices in combinations(all_indices, 5):
        total_combinations += 1
        portfolio_df = df.loc[list(combo_indices)]

        is_valid, reason = check_constraints(portfolio_df)
        
        print(reason, end="; ")

        if is_valid:
            valid_combinations += 1
            profit_adj = calculate_profit_adj(portfolio_df)

            if profit_adj > best_profit_adj:
                best_profit_adj = profit_adj
                best_portfolio = portfolio_df.copy()
        else:
            rejection_reasons[reason] += 1

    print("\nПоиск завершен.")
    print(f"Всего комбинаций: {total_combinations}")
    print(f"Допустимых комбинаций: {valid_combinations}")
    print(f"Отклоненных комбинаций: {total_combinations - valid_combinations}")

    return best_portfolio, best_profit_adj, total_combinations, rejection_reasons


def run_scenario(df_original, scenario_name, modification_func, base_portfolio, base_profit):
    print("\n" + "=" * 60)
    print(f"Сценарий: {scenario_name}")
    print("=" * 60)

    df_scenario = modification_func(df_original.copy(deep=True))

    best_profit_scenario = -np.inf
    best_portfolio_scenario = None

    for combo_indices in combinations(df_scenario.index.tolist(), 5):
        portfolio_df = df_scenario.loc[list(combo_indices)]
        is_valid, _ = check_constraints(portfolio_df)

        if is_valid:
            profit_adj = calculate_profit_adj(portfolio_df)
            if profit_adj > best_profit_scenario:
                best_profit_scenario = profit_adj
                best_portfolio_scenario = portfolio_df.copy()

    if best_portfolio_scenario is None:
        print("Допустимый портфель не найден.")
        return None

    skus_scenario = sorted(best_portfolio_scenario["sku_id"].tolist())
    skus_base = sorted(base_portfolio["sku_id"].tolist())

    common_skus = set(skus_scenario) & set(skus_base)
    new_skus = set(skus_scenario) - set(skus_base)
    removed_skus = set(skus_base) - set(skus_scenario)

    print(f"Лучший SKU-набор: {skus_scenario}")
    print(f"Скорректированная прибыль: {best_profit_scenario:,.2f}")

    return {
        "scenario": scenario_name,
        "skus": skus_scenario,
        "profit_adj": best_profit_scenario,
        "common": len(common_skus),
        "new": sorted(new_skus),
        "removed": sorted(removed_skus),
        "profit_change_pct": ((best_profit_scenario - base_profit) / base_profit) * 100,
    }


def s1_modification(df):
    df["orders_week"] = np.round(df["orders_week"] * 1.10).astype(int)
    df["net_orders"] = np.maximum(
        0, df["orders_week"] - df["cancels_week"] - df["returns_week"]
    )
    df["profit_week"] = df["net_orders"] * df["unit_margin"]
    df["cancel_rate"] = np.where(
        df["orders_week"] > 0, df["cancels_week"] / df["orders_week"], 0
    )
    df["return_rate"] = np.where(
        df["orders_week"] > 0, df["returns_week"] / df["orders_week"], 0
    )
    df["ad_budget"] = df["orders_week"] * df["ad_cost_per_order"]
    df["stockout_flag"] = (df["stock"] < df["orders_week"]).astype(int)
    return df


def s2_modification(df):
    df["cancels_week"] = np.round(df["cancels_week"] * 1.15).astype(int)
    df["returns_week"] = np.round(df["returns_week"] * 1.10).astype(int)

    df["cancels_week"] = df.apply(
        lambda row: min(row["cancels_week"], row["orders_week"]), axis=1
    )
    df["returns_week"] = df.apply(
        lambda row: min(
            row["returns_week"], max(0, row["orders_week"] - row["cancels_week"])
        ),
        axis=1,
    )

    df["net_orders"] = np.maximum(
        0, df["orders_week"] - df["cancels_week"] - df["returns_week"]
    )
    df["profit_week"] = df["net_orders"] * df["unit_margin"]
    df["cancel_rate"] = np.where(
        df["orders_week"] > 0, df["cancels_week"] / df["orders_week"], 0
    )
    df["return_rate"] = np.where(
        df["orders_week"] > 0, df["returns_week"] / df["orders_week"], 0
    )
    df["stockout_flag"] = (df["stock"] < df["orders_week"]).astype(int)
    return df


def s3_modification(df):
    multiplier = 1.10 + (k % 3) * 0.05
    df["ad_cost_per_order"] = np.round(df["ad_cost_per_order"] * multiplier)
    df["unit_margin"] = df["price"] - df["cogs"] - df["ad_cost_per_order"]
    df["profit_week"] = df["net_orders"] * df["unit_margin"]
    df["ad_budget"] = df["orders_week"] * df["ad_cost_per_order"]
    return df


def print_results(best_portfolio, best_profit_adj, total_combinations, rejection_reasons):
    print("\n" + "=" * 60)
    print("Лучший найденный портфель")
    print("=" * 60)

    if best_portfolio is None:
        print("Допустимый портфель не найден.")
        return

    print(f"SKU в портфеле: {sorted(best_portfolio['sku_id'].tolist())}")
    print(f"Категории: {best_portfolio['category'].tolist()}")
    print(f"Скорректированная прибыль: {best_profit_adj:,.2f}")

    display_cols = [
        "sku_id",
        "category",
        "profit_week",
        "cancel_rate",
        "return_rate",
        "avg_delivery_days",
        "ad_budget",
        "stockout_flag",
    ]
    print("\nДетали по выбранным товарам:")
    print(best_portfolio[display_cols].to_string(index=False))

    print("\nПроверка ограничений:")
    print(f"Суммарный бюджет: {best_portfolio['ad_budget'].sum():.2f} <= {B_budget}")
    print(
        f"Макс. срок доставки: {best_portfolio['avg_delivery_days'].max():.2f} <= {D_max}"
    )
    print(f"Макс. доля отмен: {best_portfolio['cancel_rate'].max():.3f} <= {C_max:.3f}")
    print(f"Макс. доля возвратов: {best_portfolio['return_rate'].max():.3f} <= {R_max:.3f}")
    print(f"Количество категорий: {best_portfolio['category'].nunique()} >= {M}")

    print("\nПричины отклонения комбинаций:")
    for reason, count in rejection_reasons.items():
        percent = (count / total_combinations) * 100
        print(f"{reason}: {count} ({percent:.1f}%)")


def main():
    print_header()
    df = load_data()
    df = prepare_metrics(df)

    best_portfolio, best_profit_adj, total_combinations, rejection_reasons = find_best_portfolio(df)
    print_results(best_portfolio, best_profit_adj, total_combinations, rejection_reasons)

    if best_portfolio is not None:
        print("\n" + "=" * 60)
        print("Сценарный анализ")
        print("=" * 60)

        scenario_results = []
        scenario_results.append(
            run_scenario(df, "S1: рост спроса на 10%", s1_modification, best_portfolio, best_profit_adj)
        )
        scenario_results.append(
            run_scenario(df, "S2: рост отмен и возвратов", s2_modification, best_portfolio, best_profit_adj)
        )
        scenario_results.append(
            run_scenario(df, "S3: рост стоимости рекламы", s3_modification, best_portfolio, best_profit_adj)
        )

        scenario_results = [r for r in scenario_results if r is not None]

        if scenario_results:
            print("\nИтоговая таблица по сценариям:")
            results_df = pd.DataFrame(
                [
                    {
                        "Сценарий": "Базовый",
                        "SKU": str(sorted(best_portfolio["sku_id"].tolist())),
                        "Прибыль": f"{best_profit_adj:,.0f}",
                        "Совпадение": "-",
                        "Изм. прибыли": "-",
                    }
                ]
                + [
                    {
                        "Сценарий": r["scenario"],
                        "SKU": str(r["skus"]),
                        "Прибыль": f"{r['profit_adj']:,.0f}",
                        "Совпадение": f"{r['common']}/5",
                        "Изм. прибыли": f"{r['profit_change_pct']:+.1f}%",
                    }
                    for r in scenario_results
                ]
            )
            print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
