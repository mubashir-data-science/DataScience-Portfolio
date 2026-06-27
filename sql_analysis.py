"""
╔══════════════════════════════════════════════════════════╗
║   Muhammad Mubashir - SQL & Database Analysis           ║
║   Advanced SQL Queries with Python SQLite               ║
╚══════════════════════════════════════════════════════════╝
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. DATABASE SETUP
# ─────────────────────────────────────────────
def create_database(conn):
    cursor = conn.cursor()

    cursor.executescript("""
    DROP TABLE IF EXISTS customers;
    DROP TABLE IF EXISTS orders;
    DROP TABLE IF EXISTS products;
    DROP TABLE IF EXISTS order_items;

    CREATE TABLE customers (
        customer_id   INTEGER PRIMARY KEY,
        name          TEXT NOT NULL,
        email         TEXT UNIQUE,
        country       TEXT,
        segment       TEXT,
        join_date     DATE,
        lifetime_value REAL
    );

    CREATE TABLE products (
        product_id    INTEGER PRIMARY KEY,
        name          TEXT NOT NULL,
        category      TEXT,
        price         REAL,
        cost          REAL
    );

    CREATE TABLE orders (
        order_id      INTEGER PRIMARY KEY,
        customer_id   INTEGER REFERENCES customers(customer_id),
        order_date    DATE,
        status        TEXT,
        total_amount  REAL
    );

    CREATE TABLE order_items (
        item_id       INTEGER PRIMARY KEY,
        order_id      INTEGER REFERENCES orders(order_id),
        product_id    INTEGER REFERENCES products(product_id),
        quantity      INTEGER,
        unit_price    REAL
    );
    """)

    # Insert data
    np.random.seed(42)
    n_customers = 500
    countries  = ['Pakistan', 'USA', 'UK', 'Canada', 'Australia', 'Germany', 'India']
    segments   = ['Premium', 'Standard', 'Basic']
    categories = ['Electronics', 'Clothing', 'Books', 'Sports', 'Home & Kitchen']

    customers = [(
        i+1,
        f"Customer_{i+1}",
        f"customer{i+1}@email.com",
        np.random.choice(countries, p=[0.3,0.2,0.15,0.1,0.1,0.08,0.07]),
        np.random.choice(segments, p=[0.2, 0.5, 0.3]),
        f"202{np.random.randint(1,4)}-{np.random.randint(1,13):02d}-{np.random.randint(1,29):02d}",
        round(np.random.uniform(100, 5000), 2)
    ) for i in range(n_customers)]
    cursor.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?)", customers)

    n_products = 50
    products = [(
        i+1,
        f"Product_{i+1}",
        np.random.choice(categories),
        round(np.random.uniform(10, 500), 2),
        round(np.random.uniform(5, 200), 2)
    ) for i in range(n_products)]
    cursor.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)

    n_orders = 2000
    statuses = ['Delivered', 'Shipped', 'Processing', 'Cancelled']
    orders = [(
        i+1,
        np.random.randint(1, n_customers+1),
        f"202{np.random.randint(2,5)}-{np.random.randint(1,13):02d}-{np.random.randint(1,29):02d}",
        np.random.choice(statuses, p=[0.6, 0.2, 0.15, 0.05]),
        round(np.random.uniform(20, 2000), 2)
    ) for i in range(n_orders)]
    cursor.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", orders)

    n_items = 5000
    items = [(
        i+1,
        np.random.randint(1, n_orders+1),
        np.random.randint(1, n_products+1),
        np.random.randint(1, 6),
        round(np.random.uniform(10, 500), 2)
    ) for i in range(n_items)]
    cursor.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", items)

    conn.commit()
    print("✅ Database created with:")
    print(f"   {n_customers} Customers | {n_products} Products | {n_orders} Orders | {n_items} Order Items")


# ─────────────────────────────────────────────
# 2. ADVANCED SQL QUERIES
# ─────────────────────────────────────────────
def run_queries(conn):
    queries = {

        "Top 10 Customers by Revenue": """
            SELECT
                c.name,
                c.country,
                c.segment,
                COUNT(o.order_id)            AS total_orders,
                ROUND(SUM(o.total_amount),2) AS total_revenue,
                ROUND(AVG(o.total_amount),2) AS avg_order_value
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            WHERE o.status = 'Delivered'
            GROUP BY c.customer_id
            ORDER BY total_revenue DESC
            LIMIT 10
        """,

        "Revenue by Product Category": """
            SELECT
                p.category,
                COUNT(oi.item_id)                          AS items_sold,
                ROUND(SUM(oi.quantity * oi.unit_price), 2) AS total_revenue,
                ROUND(AVG(oi.unit_price), 2)               AS avg_price
            FROM products p
            JOIN order_items oi ON p.product_id = oi.product_id
            JOIN orders o       ON oi.order_id  = o.order_id
            WHERE o.status != 'Cancelled'
            GROUP BY p.category
            ORDER BY total_revenue DESC
        """,

        "Monthly Revenue Trend": """
            SELECT
                SUBSTR(order_date, 1, 7)     AS month,
                COUNT(order_id)              AS num_orders,
                ROUND(SUM(total_amount), 2)  AS revenue,
                ROUND(AVG(total_amount), 2)  AS avg_order
            FROM orders
            WHERE status != 'Cancelled'
            GROUP BY month
            ORDER BY month
        """,

        "Customer Segmentation Analysis": """
            SELECT
                segment,
                country,
                COUNT(*)                          AS customers,
                ROUND(AVG(lifetime_value), 2)     AS avg_ltv,
                ROUND(SUM(lifetime_value), 2)     AS total_ltv
            FROM customers
            GROUP BY segment, country
            ORDER BY total_ltv DESC
            LIMIT 15
        """,

        "RFM Analysis (Recency, Frequency, Monetary)": """
            SELECT
                c.customer_id,
                c.name,
                c.segment,
                JULIANDAY('now') - JULIANDAY(MAX(o.order_date)) AS recency_days,
                COUNT(o.order_id)                               AS frequency,
                ROUND(SUM(o.total_amount), 2)                   AS monetary
            FROM customers c
            JOIN orders o ON c.customer_id = o.customer_id
            WHERE o.status = 'Delivered'
            GROUP BY c.customer_id
            HAVING frequency > 2
            ORDER BY monetary DESC
            LIMIT 20
        """,
    }

    results = {}
    for title, query in queries.items():
        df = pd.read_sql_query(query, conn)
        results[title] = df
        print(f"\n{'='*55}")
        print(f"📊 {title}")
        print('='*55)
        print(df.to_string(index=False))

    return results


# ─────────────────────────────────────────────
# 3. VISUALIZE SQL RESULTS
# ─────────────────────────────────────────────
def plot_sql_results(results):
    import os; os.makedirs('visualizations', exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Muhammad Mubashir — SQL Business Analysis',
                 fontsize=14, fontweight='bold')

    # Revenue by Category
    cat_df = results["Revenue by Product Category"]
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#9C27B0', '#F44336']
    bars = axes[0].bar(cat_df['category'], cat_df['total_revenue'],
                       color=colors, edgecolor='white', linewidth=1.2)
    for bar, val in zip(bars, cat_df['total_revenue']):
        axes[0].text(bar.get_x()+bar.get_width()/2,
                     bar.get_height()+1000,
                     f'${val:,.0f}', ha='center', fontsize=9, fontweight='bold')
    axes[0].set_title('Revenue by Product Category')
    axes[0].set_ylabel('Total Revenue ($)')
    axes[0].tick_params(axis='x', rotation=20)
    axes[0].grid(True, axis='y', alpha=0.3)

    # Monthly Trend
    monthly = results["Monthly Revenue Trend"].tail(12)
    axes[1].plot(monthly['month'], monthly['revenue'],
                 marker='o', color='#2196F3', linewidth=2.5, markersize=7)
    axes[1].fill_between(range(len(monthly)), monthly['revenue'],
                         alpha=0.15, color='#2196F3')
    axes[1].set_title('Monthly Revenue Trend')
    axes[1].set_ylabel('Revenue ($)')
    axes[1].set_xticks(range(len(monthly)))
    axes[1].set_xticklabels(monthly['month'], rotation=45, fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('visualizations/sql_analysis.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✅ SQL analysis plots saved → visualizations/sql_analysis.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Muhammad Mubashir — SQL & Database Analysis")
    print("=" * 60)

    conn = sqlite3.connect(':memory:')
    create_database(conn)
    results = run_queries(conn)
    plot_sql_results(results)
    conn.close()
    print("\n✅ SQL module complete!")


if __name__ == '__main__':
    main()
