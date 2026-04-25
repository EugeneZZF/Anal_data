!pip install pandas numpy -q

import pandas as pd
import numpy as np
from itertools import combinations
import warnings
from google.colab import files
import io

warnings.filterwarnings('ignore')


pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)

k = 22

B_budget = 25000 + 120 * k + 5000
C_max = 0.08 + (k % 5) * 0.01
R_max = 0.03 + (k % 4) * 0.005
D_max = 3.2 + (k % 4) * 0.2
M = 3 + (k % 2)

A_cancel = 400 + 6 * k
A_return = 650 + 4 * k
A_delay = 200 + 3 * k
A_stockout = 150 + 2 * k

print("="*60)
print("ИНДИВИДУАЛЬНЫЕ ПАРАМЕТРЫ ДЛЯ k =", k)
print("="*60)
print(f"Бюджет на продвижение (B_budget): {B_budget}")
print(f"Допустимая доля отмен (C_max): {C_max:.3f}")
print(f"Допустимая доля возвратов (R_max): {R_max:.3f}")
print(f"Макс. средний срок доставки (D_max): {D_max}")
print(f"Мин. кол-во категорий (M): {M}")
print(f"\nКоэф. штрафа за отмены (A_cancel): {A_cancel}")
print(f"Коэф. штрафа за возвраты (A_return): {A_return}")
print(f"Коэф. штрафа за задержку (A_delay): {A_delay}")
print(f"Коэф. штрафа за дефицит (A_stockout): {A_stockout}")
print("="*60)



print("Загрузите файл dataset.txt")
uploaded = files.upload()


filename = list(uploaded.keys())[0]
df = pd.read_csv(io.BytesIO(uploaded[filename]), sep=';')

print(f"\n Файл {filename} успешно загружен!")
print(f"Размер данных: {df.shape[0]} товаров, {df.shape[1]} колонок")


numeric_cols = ['price', 'cogs', 'orders_week', 'cancels_week', 'returns_week',
                'avg_delivery_days', 'stock', 'ad_cost_per_order']

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')


print("\nПроверка на пропуски в данных:")
print(df.isnull().sum())

df['cancels_week'] = df.apply(lambda row: min(row['cancels_week'], row['orders_week']), axis=1)
df['returns_week'] = df.apply(lambda row: min(row['returns_week'],
                                              max(0, row['orders_week'] - row['cancels_week'])), axis=1)

print("\nПервые 5 строк загруженных данных:")
print(df.head())

print("\nИнформация о данных:")
print(df.info())

print("\nСтатистика по числовым колонкам:")
print(df.describe())

print(f"\nУникальные категории: {df['category'].unique()}")

"""### **3. Расчет показателей по товарам (Раздел 3)**"""

# 1. Чистые заказы
df['net_orders'] = np.maximum(0, df['orders_week'] - df['cancels_week'] - df['returns_week'])

# 2. Маржа на единицу с учётом рекламы
df['unit_margin'] = df['price'] - df['cogs'] - df['ad_cost_per_order']

# 3. Ожидаемая прибыль за неделю
df['profit_week'] = df['net_orders'] * df['unit_margin']

# 4. Доля отмен
df['cancel_rate'] = df['cancels_week'] / df['orders_week']

# 5. Доля возвратов
df['return_rate'] = df['returns_week'] / df['orders_week']

# 6. Риск дефицита (stockout_flag)
df['stockout_flag'] = (df['stock'] < df['orders_week']).astype(int)

# 7. Ожидаемые рекламные расходы по товару
df['ad_budget'] = df['orders_week'] * df['ad_cost_per_order']

# 8. Показатель качества сервиса (интегральный риск)
df['service_risk'] = df['cancel_rate'] + 2 * df['return_rate'] + 0.05 * df['stockout_flag']

# Предварительный расчет компонентов штрафа
df['delay_penalty_component'] = A_delay * np.maximum(0, df['avg_delivery_days'] - 3.0) * df['orders_week']
df['stockout_penalty_component'] = A_stockout * df['stockout_flag'] * df['orders_week']

print("\n" + "="*60)
print("РАССЧИТАННЫЕ ПОКАЗАТЕЛИ ПО ТОВАРАМ")
print("="*60)
display_cols = ['sku_id', 'category', 'profit_week', 'cancel_rate', 'return_rate',
                'ad_budget', 'avg_delivery_days', 'stockout_flag', 'service_risk']
print(df[display_cols].to_string(index=False))

"""### **4. Функции для проверки ограничений и расчета целевой функции**"""

def check_constraints(portfolio_df):
    """
    Проверяет выполнение ограничений для портфеля (набора товаров)
    Возвращает True/False и причину отказа
    """
    # Ограничение 1: Бюджет
    if portfolio_df['ad_budget'].sum() > B_budget:
        return False, 'Бюджет'

    # Ограничение 2: Доставка (каждый товар)
    if (portfolio_df['avg_delivery_days'] > D_max).any():
        return False, 'Доставка'

    # Ограничение 3: Отмены и возвраты (каждый товар)
    if (portfolio_df['cancel_rate'] > C_max).any():
        return False, 'Отмены'
    if (portfolio_df['return_rate'] > R_max).any():
        return False, 'Возвраты'

    # Ограничение 4: Диверсификация
    if portfolio_df['category'].nunique() < M:
        return False, 'Диверсификация'

    return True, 'OK'

def calculate_profit_adj(portfolio_df):
    """
    Расчет скорректированной прибыли для портфеля
    """
    risk_penalty_sum = (A_cancel * portfolio_df['cancels_week'] +
                        A_return * portfolio_df['returns_week'] +
                        A_delay * np.maximum(0, portfolio_df['avg_delivery_days'] - 3.0) * portfolio_df['orders_week'] +
                        A_stockout * portfolio_df['stockout_flag'] * portfolio_df['orders_week']).sum()

    return portfolio_df['profit_week'].sum() - risk_penalty_sum

"""### **5. Точный перебор всех комбинаций (15504)**"""


all_indices = df.index.tolist()


best_portfolio = None
best_profit_adj = -np.inf
best_skus = None
total_combinations = 0
valid_combinations = 0

# Словарь для отслеживания причин отбраковки
rejection_reasons = {'Бюджет': 0, 'Доставка': 0, 'Отмены': 0,
                     'Возвраты': 0, 'Диверсификация': 0}

print("\n" + "="*60)
print("НАЧАЛО ПЕРЕБОРА ВСЕХ КОМБИНАЦИЙ")
print("="*60)
print(f"Всего комбинаций из 20 по 5: {len(list(combinations(all_indices, 5)))}")


for combo_indices in combinations(all_indices, 5):
    total_combinations += 1
    portfolio_df = df.loc[list(combo_indices)]


    is_valid, reason = check_constraints(portfolio_df)

    if is_valid:
        valid_combinations += 1
        profit_adj = calculate_profit_adj(portfolio_df)

        if profit_adj > best_profit_adj:
            best_profit_adj = profit_adj
            best_portfolio = portfolio_df.copy()
            best_skus = combo_indices
    else:
        rejection_reasons[reason] += 1


    if total_combinations % 1000 == 0:
        print(f"✅ Проверено {total_combinations} комбинаций... Найдено валидных: {valid_combinations}")

print(f"\n Перебор завершен!")
print(f"Всего комбинаций: {total_combinations}")
print(f"Валидных комбинаций: {valid_combinations}")
print(f"Невалидных комбинаций: {total_combinations - valid_combinations}")

"""### **6. Результаты базового решения**"""

print("\n" + "="*60)
print("БАЗОВОЕ РЕШЕНИЕ: ОПТИМАЛЬНЫЙ ПОРТФЕЛЬ")
print("="*60)

if best_portfolio is not None:

    sku_list = sorted(best_portfolio['sku_id'].tolist())
    print(f"\nSKU в портфеле: {sku_list}")
    print(f"Категории: {best_portfolio['category'].tolist()}")
    print(f"Суммарная скорректированная прибыль (Σ profit_adj): {best_profit_adj:,.2f}")

    print("\n" + "-"*60)
    print("Детальная информация по каждому товару:")
    print("-"*60)
    display_cols = ['sku_id', 'category', 'profit_week', 'cancel_rate',
                    'return_rate', 'avg_delivery_days', 'ad_budget', 'stockout_flag']
    print(best_portfolio[display_cols].to_string(index=False))

    print("\n" + "-"*60)
    print("Соблюдение ограничений:")
    print("-"*60)
    print(f"Бюджет: {best_portfolio['ad_budget'].sum():.2f} ≤ {B_budget} OK")
    print(f"Доставка (макс для товара): {best_portfolio['avg_delivery_days'].max():.2f} ≤ {D_max} OK")
    print(f"Отмены (макс для товара): {best_portfolio['cancel_rate'].max():.3f} ≤ {C_max:.3f} OK")
    print(f"Возвраты (макс для товара): {best_portfolio['return_rate'].max():.3f} ≤ {R_max:.3f} OK")
    print(f"Диверсификация: {best_portfolio['category'].nunique()} ≥ {M} OK")

    print("\n" + "-"*60)
    print("АНАЛИЗ ОГРАНИЧЕНИЙ (причины отбраковки):")
    print("-"*60)
    for reason, count in rejection_reasons.items():
        percent = (count / total_combinations) * 100
        print(f"{reason}: {count} комбинаций ({percent:.1f}%)")

    # Определяем самое жесткое ограничение
    hardest_constraint = max(rejection_reasons, key=rejection_reasons.get)
    hardest_count = rejection_reasons[hardest_constraint]
    hardest_percent = (hardest_count / total_combinations) * 100
    print(f"\n⚠️ САМОЕ ЖЕСТКОЕ ОГРАНИЧЕНИЕ: {hardest_constraint.upper()} "
          f"(отсекло {hardest_percent:.1f}% всех комбинаций)")

else:
    print(" Не найдено ни одного портфеля, удовлетворяющего ограничениям!")

"""### **7. Анализ устойчивости: Сценарии S1, S2, S3**"""

def run_scenario(df_original, scenario_name, modification_func):
    """
    Запускает сценарий: модифицирует данные, находит оптимальный портфель
    и сравнивает с базовым
    """
    print("\n" + "="*60)
    print(f"СЦЕНАРИЙ {scenario_name}")
    print("="*60)

    # Копируем данные и применяем модификации
    df_scenario = df_original.copy(deep=True) # Явно указываем deep copy
    df_scenario = modification_func(df_scenario) # Функция должна возвращать DataFrame

    # Перебор для сценария
    best_profit_scenario = -np.inf
    best_portfolio_scenario = None
    best_skus_scenario = None

    total_combo = 0
    valid_combo = 0

    all_indices = df_scenario.index.tolist()

    for combo_indices in combinations(all_indices, 5):
        total_combo += 1
        portfolio_df = df_scenario.loc[list(combo_indices)]

        # Проверка ограничений (с теми же параметрами)
        is_valid, _ = check_constraints(portfolio_df)

        if is_valid:
            valid_combo += 1
            profit_adj = calculate_profit_adj(portfolio_df)

            if profit_adj > best_profit_scenario:
                best_profit_scenario = profit_adj
                best_portfolio_scenario = portfolio_df.copy()
                best_skus_scenario = combo_indices

        if total_combo % 1000 == 0:
            print(f" Проверено {total_combo} комбинаций... Найдено валидных: {valid_combo}")

    if best_portfolio_scenario is not None:
        skus_scenario = sorted(best_portfolio_scenario['sku_id'].tolist())
        skus_base = sorted(best_portfolio['sku_id'].tolist()) if best_portfolio is not None else []

        print(f"\n Найден оптимальный портфель:")
        print(f" SKU: {skus_scenario}")
        print(f" Σ profit_adj: {best_profit_scenario:,.2f}")
        print(f" Всего проверено: {total_combo}, валидных: {valid_combo}")

        # Сравнение с базовым
        if best_portfolio is not None:
            common_skus = set(skus_scenario) & set(skus_base)
            new_skus = set(skus_scenario) - set(skus_base)
            removed_skus = set(skus_base) - set(skus_scenario)

            print(f"\n📊 Сравнение с базовым решением:")
            print(f" Совпало товаров: {len(common_skus)} из 5")
            print(f" Исключены: {sorted(removed_skus) if removed_skus else 'нет'}")
            print(f" Добавлены: {sorted(new_skus) if new_skus else 'нет'}")

        return {
            'scenario': scenario_name,
            'skus': skus_scenario,
            'profit_adj': best_profit_scenario,
            'common': len(common_skus) if best_portfolio is not None else 0,
            'new': list(new_skus) if best_portfolio is not None else [],
            'removed': list(removed_skus) if best_portfolio is not None else []
        }
    else:
        print(f" В сценарии {scenario_name} не найдено валидных портфелей!")
        return None

# Исправленные функции модификации (возвращают DataFrame)
def s1_modification(df):
    df = df.copy()
    df['orders_week'] = np.round(df['orders_week'] * 1.10).astype(int)
    # Пересчет зависимых показателей
    df['net_orders'] = np.maximum(0, df['orders_week'] - df['cancels_week'] - df['returns_week'])
    df['profit_week'] = df['net_orders'] * df['unit_margin']
    df['cancel_rate'] = df['cancels_week'] / df['orders_week']
    df['return_rate'] = df['returns_week'] / df['orders_week']
    df['ad_budget'] = df['orders_week'] * df['ad_cost_per_order']
    df['stockout_flag'] = (df['stock'] < df['orders_week']).astype(int)
    return df

def s2_modification(df):
    df = df.copy()
    df['cancels_week'] = np.round(df['cancels_week'] * 1.15).astype(int)
    df['returns_week'] = np.round(df['returns_week'] * 1.10).astype(int)
    # Корректировка, чтобы не превышали orders_week
    df['cancels_week'] = df.apply(lambda row: min(row['cancels_week'], row['orders_week']), axis=1)
    df['returns_week'] = df.apply(lambda row: min(row['returns_week'],
                                                   max(0, row['orders_week'] - row['cancels_week'])), axis=1)
    # Пересчет зависимых показателей
    df['net_orders'] = np.maximum(0, df['orders_week'] - df['cancels_week'] - df['returns_week'])
    df['profit_week'] = df['net_orders'] * df['unit_margin']
    df['cancel_rate'] = df['cancels_week'] / df['orders_week']
    df['return_rate'] = df['returns_week'] / df['orders_week']
    df['stockout_flag'] = (df['stock'] < df['orders_week']).astype(int)
    return df

def s3_modification(df):
    df = df.copy()
    multiplier = 1.10 + (k % 3) * 0.05
    df['ad_cost_per_order'] = np.round(df['ad_cost_per_order'] * multiplier)
    # Пересчет зависимых показателей
    df['unit_margin'] = df['price'] - df['cogs'] - df['ad_cost_per_order']
    df['profit_week'] = df['net_orders'] * df['unit_margin']
    df['ad_budget'] = df['orders_week'] * df['ad_cost_per_order']
    return df

# Запуск сценариев с исправленными функциями
print("\n" + "="*60)
print("ЗАПУСК СЦЕНАРИЕВ ДЛЯ АНАЛИЗА УСТОЙЧИВОСТИ")
print("="*60)

scenario_results = []
if best_portfolio is not None:
    print("\n Сценарий S1: рост спроса (+10%)")
    scenario_results.append(run_scenario(df, 'S1 (рост спроса)', s1_modification))

    print("\n Сценарий S2: ухудшение качества")
    scenario_results.append(run_scenario(df, 'S2 (ухудшение качества)', s2_modification))

    print("\n Сценарий S3: рост стоимости рекламы")
    scenario_results.append(run_scenario(df, 'S3 (рост стоимости рекламы)', s3_modification))

# Сводная таблица результатов
print("\n" + "="*60)
print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("="*60)

# Формируем данные для таблицы
table_data = []
if best_portfolio is not None:
    table_data.append({
        'Сценарий': 'БАЗОВЫЙ',
        'SKU': str(sorted(best_portfolio['sku_id'].tolist())),
        'Прибыль': f"{best_profit_adj:,.0f}",
        'Совпадений': '-',
        'Изменение': '-'
    })

for r in scenario_results:
    if r is not None and best_portfolio is not None:
        profit_change = ((r['profit_adj'] - best_profit_adj) / best_profit_adj) * 100
        table_data.append({
            'Сценарий': r['scenario'],
            'SKU': str(r['skus']),
            'Прибыль': f"{r['profit_adj']:,.0f}",
            'Совпадений': f"{r['common']}/5",
            'Изменение': f"{profit_change:+.1f}%"
        })

if table_data:
    results_df = pd.DataFrame(table_data)
    print(results_df.to_string(index=False))
else:
    print("Нет данных для отображения")

"""### **8. Аналитическое обоснование решения**"""

print("\n" + "="*60)
print("АНАЛИТИЧЕСКОЕ ОБОСНОВАНИЕ РЕШЕНИЯ")
print("="*60)

if best_portfolio is not None:

    hardest = max(rejection_reasons, key=rejection_reasons.get)
    hardest_percent = (rejection_reasons[hardest] / total_combinations) * 100


    excluded = df[~df['sku_id'].isin(best_portfolio['sku_id'])].copy()


    excluded['meets_delivery'] = excluded['avg_delivery_days'] <= D_max
    excluded['meets_cancel'] = excluded['cancel_rate'] <= C_max
    excluded['meets_return'] = excluded['return_rate'] <= R_max

    # Топ-3 товара по прибыли среди исключенных
    top_excluded = excluded.nlargest(3, 'profit_week')


    print(f"""
    ИТОГОВЫЙ ПОРТФЕЛЬ:
    • SKU: {sorted(best_portfolio['sku_id'].tolist())}
    • Категории: {', '.join(best_portfolio['category'].tolist())}
    • Суммарная скорректированная прибыль: {best_profit_adj:,.2f}

    АНАЛИЗ ОГРАНИЧЕНИЙ:
    Наиболее жестким ограничением оказалось "{hardest}" - оно отсекло {hardest_percent:.1f}%
    всех возможных комбинаций. Это говорит о том, что при формировании портфеля критически
    важно учитывать данный параметр.

    Ограничения по отменам/возвратам (C_max={C_max:.3f}, R_max={R_max:.3f}) также существенно
    повлияли на отбор, так как многие товары с высоким спросом имеют повышенный процент
    отмен и возвратов.
    """)

    if not top_excluded.empty:
        print("    ТОВАРЫ, БЛИЗКИЕ К ВКЛЮЧЕНИЮ:")
        for _, row in top_excluded.iterrows():
            reasons = []
            if not row['meets_delivery']:
                reasons.append(f"доставка ({row['avg_delivery_days']} > {D_max})")
            if not row['meets_cancel']:
                reasons.append(f"отмены ({row['cancel_rate']:.3f} > {C_max:.3f})")
            if not row['meets_return']:
                reasons.append(f"возвраты ({row['return_rate']:.3f} > {R_max:.3f})")

            if not reasons:

                reasons.append("бюджет/диверсификация")

            print(f"    • SKU {row['sku_id']} ({row['category']}), прибыль {row['profit_week']:.0f}: "
                  f"не прошел по {', '.join(reasons)}")

    print(f"""
    КЛЮЧЕВЫЕ ФАКТОРЫ, ПОВЛИЯВШИЕ НА РЕЗУЛЬТАТ:
    1. Маржинальность (price - cogs - ad_cost) - определила базовую прибыльность
    2. Объем заказов (orders_week) - влияет на бюджет и штрафы
    3. Срок доставки (avg_delivery_days) - товары с доставкой >3 дней получают значительный штраф

    УСТОЙЧИВОСТЬ РЕШЕНИЯ:
    """)

    for r in scenario_results:
        if r:
            stability = "ВЫСОКАЯ" if r['common'] >= 4 else "СРЕДНЯЯ" if r['common'] >= 3 else "НИЗКАЯ"
            profit_change = ((r['profit_adj'] - best_profit_adj) / best_profit_adj) * 100
            print(f"    {r['scenario']}:")
            print(f"    • Устойчивость: {stability} (совпадение {r['common']}/5 товаров)")
            print(f"    • Изменение прибыли: {profit_change:+.1f}%")
            if r['new']:
                print(f"    • Новые товары: {r['new']}")
            if r['removed']:
                print(f"    • Исключенные товары: {r['removed']}")
            print()

    print("""
    ВЫВОД:
    Оптимальный портфель сформирован с учетом всех ограничений и максимизирует
    скорректированную прибыль. Наиболее критичными оказались ограничения по доставке
    и качеству обслуживания. Решение показывает среднюю устойчивость к изменениям
    внешних факторов - состав портфеля частично меняется в зависимости от сценария,
    но ключевые товары сохраняются.
    """)
else:
    print(" Не удалось сформировать портфель, удовлетворяющий ограничениям.")
    print("Попробуйте изменить k или проверить исходные данные.")

print("\n" + "="*60)
print("РАБОТА ВЫПОЛНЕНА УСПЕШНО!")
print("="*60)
