"""
╔══════════════════════════════════════════════════════════╗
║   Muhammad Mubashir - Data Visualization Module         ║
║   Advanced Visualizations with Matplotlib & Seaborn     ║
╚══════════════════════════════════════════════════════════╝
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def plot_data_science_roadmap():
    """Visual roadmap of Data Science skills."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14); ax.set_ylim(0, 8)
    ax.axis('off')
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')

    skills = [
        (2,  6.5, 'Python\nProgramming',  '#2196F3', '🐍'),
        (7,  6.5, 'Statistics &\nMath',   '#4CAF50', '📐'),
        (12, 6.5, 'Data\nWrangling',      '#FF9800', '🔧'),
        (2,  3.5, 'Machine\nLearning',    '#9C27B0', '🤖'),
        (7,  3.5, 'Deep\nLearning',       '#F44336', '🧠'),
        (12, 3.5, 'Data\nVisualization',  '#00BCD4', '📊'),
        (4.5,1.0, 'NLP',                  '#E91E63', '💬'),
        (9.5,1.0, 'MLOps &\nDeployment',  '#795548', '🚀'),
    ]

    for x, y, label, color, icon in skills:
        circle = plt.Circle((x, y), 1.1, color=color, alpha=0.15, zorder=2)
        ax.add_patch(circle)
        circle2 = plt.Circle((x, y), 1.1, color=color, fill=False,
                             linewidth=2, zorder=3)
        ax.add_patch(circle2)
        ax.text(x, y+0.3, icon, ha='center', va='center', fontsize=18, zorder=4)
        ax.text(x, y-0.4, label, ha='center', va='center', fontsize=8,
                color='white', fontweight='bold', zorder=4)

    # Arrows
    arrow_pairs = [(2,6.5,7,6.5), (7,6.5,12,6.5),
                   (2,5.4,2,4.6), (7,5.4,7,4.6), (12,5.4,12,4.6),
                   (2,3.5,4.5,2.1), (12,3.5,9.5,2.1)]
    for x1,y1,x2,y2 in arrow_pairs:
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))

    ax.text(7, 7.6, 'Muhammad Mubashir — Data Science Roadmap',
            ha='center', va='center', fontsize=14, color='white',
            fontweight='bold')

    plt.tight_layout()
    plt.savefig('visualizations/ds_roadmap.png', dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()
    print("✅ DS Roadmap saved → visualizations/ds_roadmap.png")


def plot_skills_radar():
    """Radar chart of Muhammad Mubashir's skills."""
    categories = ['Python', 'Machine\nLearning', 'Deep\nLearning',
                  'SQL', 'Data Viz', 'NLP', 'Statistics', 'MLOps']
    scores = [90, 85, 75, 80, 88, 70, 82, 65]
    N = len(categories)

    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    scores_plot = scores + [scores[0]]
    angles     += [angles[0]]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#161b22')

    ax.plot(angles, scores_plot, color='#2196F3', linewidth=2.5)
    ax.fill(angles, scores_plot, color='#2196F3', alpha=0.25)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=11, color='white')
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], color='gray', size=8)
    ax.grid(color='#30363d', linewidth=0.8)
    ax.spines['polar'].set_color('#30363d')

    ax.set_title('Muhammad Mubashir — Skills Radar',
                 size=14, color='white', fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig('visualizations/skills_radar.png', dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()
    print("✅ Skills radar saved → visualizations/skills_radar.png")


def plot_learning_timeline():
    """Timeline of Muhammad Mubashir's learning journey."""
    events = [
        (2022, 1, 'Started Python\nProgramming',    '#2196F3'),
        (2022, 5, 'Learned Statistics\n& Math',     '#4CAF50'),
        (2022, 9, 'Data Wrangling\nPandas & NumPy', '#FF9800'),
        (2023, 1, 'Machine Learning\nScikit-learn', '#9C27B0'),
        (2023, 6, 'Data Visualization\nMatplotlib', '#00BCD4'),
        (2023,10, 'SQL &\nDatabases',               '#F44336'),
        (2024, 2, 'Deep Learning\nTensorFlow',      '#E91E63'),
        (2024, 7, 'NLP &\nTransformers',            '#795548'),
        (2025, 1, 'MLOps &\nDeployment',            '#FF5722'),
        (2025, 6, 'Advanced Projects\n& Portfolio', '#2196F3'),
    ]

    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor('#0d1117')
    ax.set_facecolor('#0d1117')

    times = [e[0] + (e[1]-1)/12 for e in events]
    ax.axhline(y=0.5, color='#30363d', linewidth=2, zorder=1)

    for i, (t, (year, month, label, color)) in enumerate(zip(times, events)):
        y_pos = 0.8 if i % 2 == 0 else 0.2
        ax.plot([t, t], [0.5, y_pos], color=color, linewidth=1.5, zorder=2)
        ax.scatter(t, 0.5, color=color, s=100, zorder=3, edgecolors='white', linewidth=1)
        ax.text(t, y_pos + (0.07 if i%2==0 else -0.07),
                label, ha='center',
                va='bottom' if i%2==0 else 'top',
                fontsize=8, color='white', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=color,
                          alpha=0.2, edgecolor=color))

    ax.set_xlim(2021.8, 2025.8)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Year', color='white', fontsize=11)
    ax.set_xticks([2022, 2023, 2024, 2025])
    ax.set_xticklabels(['2022', '2023', '2024', '2025'], color='white')
    ax.set_yticks([])
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.spines['bottom'].set_color('#30363d')
    ax.tick_params(colors='white')

    ax.set_title('Muhammad Mubashir — Data Science Learning Journey',
                 color='white', fontsize=14, fontweight='bold', pad=15)

    plt.tight_layout()
    plt.savefig('visualizations/learning_timeline.png', dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()
    print("✅ Timeline saved → visualizations/learning_timeline.png")


def main():
    import os; os.makedirs('visualizations', exist_ok=True)
    print("=" * 60)
    print("  Muhammad Mubashir — Advanced Visualizations")
    print("=" * 60)
    plot_data_science_roadmap()
    plot_skills_radar()
    plot_learning_timeline()
    print("\n✅ All visualizations complete!")


if __name__ == '__main__':
    main()
