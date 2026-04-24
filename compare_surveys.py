# compare_surveys.py (WITH VISUALIZATION)
import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from pathlib import Path

print("="*60)
print("TASK 4: BEFORE vs AFTER RLHF - HUMAN SURVEY COMPARISON")
print("="*60)

# Load Before RLHF survey (Task 1 samples)
before_df = pd.read_excel('data/survey_responses.xlsx')
print(f"\n📊 Before RLHF Survey:")
print(f"   File: survey_responses.xlsx")
print(f"   Shape: {before_df.shape}")

# Load After RLHF survey (Task 4 samples)
after_df = pd.read_excel('data/2nd_survey_response.xlsx')
print(f"\n📊 After RLHF Survey:")
print(f"   File: 2nd_survey_response.xlsx")
print(f"   Shape: {after_df.shape}")

# Extract ratings (Sample1 to Sample10)
before_ratings = []
after_ratings = []

for i in range(len(before_df)):
    before_row = before_df.iloc[i]
    after_row = after_df.iloc[i]
    
    before_samples = [before_row[f'Sample{j}'] for j in range(1, 11)]
    after_samples = [after_row[f'Sample{j}'] for j in range(1, 11)]
    
    before_avg = np.mean(before_samples)
    after_avg = np.mean(after_samples)
    
    before_ratings.append(before_avg)
    after_ratings.append(after_avg)

# Calculate statistics
before_mean = np.mean(before_ratings)
after_mean = np.mean(after_ratings)
before_std = np.std(before_ratings)
after_std = np.std(after_ratings)
before_std_err = before_std / np.sqrt(len(before_ratings))
after_std_err = after_std / np.sqrt(len(after_ratings))

# Paired t-test
t_stat, p_value = stats.ttest_rel(before_ratings, after_ratings)

print("\n" + "="*60)
print("RESULTS")
print("="*60)

print(f"\n📊 Before RLHF (Task 1):")
print(f"   Average rating: {before_mean:.2f} ± {before_std:.2f}")
print(f"   Min rating: {min(before_ratings):.2f}")
print(f"   Max rating: {max(before_ratings):.2f}")

print(f"\n📊 After RLHF (Task 4):")
print(f"   Average rating: {after_mean:.2f} ± {after_std:.2f}")
print(f"   Min rating: {min(after_ratings):.2f}")
print(f"   Max rating: {max(after_ratings):.2f}")

print(f"\n📈 Improvement:")
print(f"   Absolute: {after_mean - before_mean:+.2f}")
print(f"   Percentage: {((after_mean - before_mean) / before_mean) * 100:+.1f}%")

print(f"\n📊 Statistical Test (Paired t-test):")
print(f"   t-statistic: {t_stat:.4f}")
print(f"   p-value: {p_value:.4f}")

if p_value < 0.05:
    print(f"    Statistically significant (p < 0.05)")
else:
    print(f"    Not statistically significant (p >= 0.05)")

# Create summary table
print("\n" + "="*60)
print("SUMMARY TABLE FOR REPORT")
print("="*60)

print(f"\n{'Metric':<20} {'Before RLHF':<15} {'After RLHF':<15} {'Change':<10}")
print("-"*60)
print(f"{'Average Rating':<20} {before_mean:<15.2f} {after_mean:<15.2f} {after_mean - before_mean:+.2f}")
print(f"{'Std Deviation':<20} {before_std:<15.2f} {after_std:<15.2f} {after_std - before_std:+.2f}")
print(f"{'Min Rating':<20} {min(before_ratings):<15.2f} {min(after_ratings):<15.2f}")
print(f"{'Max Rating':<20} {max(before_ratings):<15.2f} {max(after_ratings):<15.2f}")
print(f"{'Participants':<20} {len(before_ratings):<15} {len(after_ratings):<15}")

# ============================================================
# CREATE COMPARISON PLOT
# ============================================================
print("\n📊 Creating comparison plot...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Bar chart with error bars
x_pos = [0, 1]
means = [before_mean, after_mean]
errors = [before_std_err, after_std_err]
colors = ['blue', 'green']
labels = ['Before RLHF\n(Task 1)', 'After RLHF\n(Task 4)']

bars = axes[0].bar(x_pos, means, yerr=errors, capsize=10, 
                    color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
axes[0].set_ylabel('Average Rating (1-5)', fontsize=12)
axes[0].set_title('RLHF Human Survey Results', fontsize=14, fontweight='bold')
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(labels, fontsize=11)
axes[0].set_ylim(0, 5)
axes[0].grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar, val in zip(bars, means):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

# Add significance annotation
if p_value < 0.05:
    axes[0].text(0.5, 4.5, f'p = {p_value:.4f} (significant)', 
                ha='center', fontsize=11, color='green', fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
else:
    axes[0].text(0.5, 4.5, f'p = {p_value:.4f} (not significant)', 
                ha='center', fontsize=11, color='red')

# Plot 2: Distribution histogram
axes[1].hist(before_ratings, alpha=0.5, label='Before RLHF', color='blue', bins=8, edgecolor='black')
axes[1].hist(after_ratings, alpha=0.5, label='After RLHF', color='green', bins=8, edgecolor='black')
axes[1].set_xlabel('Rating Score (1-5)', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title('Rating Distribution Comparison', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(axis='y', alpha=0.3)

# Add vertical lines for means
axes[1].axvline(before_mean, color='blue', linestyle='--', linewidth=2, label=f'Before Mean: {before_mean:.2f}')
axes[1].axvline(after_mean, color='green', linestyle='--', linewidth=2, label=f'After Mean: {after_mean:.2f}')
axes[1].legend(fontsize=10)

plt.tight_layout()

# Save plot
plot_path = Path('outputs/plots/rlhf_human_comparison.png')
plot_path.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
plt.show()

print(f"✓ Comparison plot saved to {plot_path}")

# ============================================================
# CREATE INDIVIDUAL PARTICIPANT COMPARISON PLOT
# ============================================================
print("\n📊 Creating individual participant comparison plot...")

fig2, ax2 = plt.subplots(figsize=(12, 6))

participants = [f'P{i+1}' for i in range(len(before_ratings))]
x = np.arange(len(participants))
width = 0.35

bars1 = ax2.bar(x - width/2, before_ratings, width, label='Before RLHF', color='blue', alpha=0.7, edgecolor='black')
bars2 = ax2.bar(x + width/2, after_ratings, width, label='After RLHF', color='green', alpha=0.7, edgecolor='black')

ax2.set_xlabel('Participant', fontsize=12)
ax2.set_ylabel('Average Rating (1-5)', fontsize=12)
ax2.set_title('Individual Participant Ratings: Before vs After RLHF', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(participants, rotation=45)
ax2.set_ylim(0, 5)
ax2.legend(fontsize=11)
ax2.grid(axis='y', alpha=0.3)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, height + 0.05, f'{height:.1f}', 
            ha='center', va='bottom', fontsize=8)

for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, height + 0.05, f'{height:.1f}', 
            ha='center', va='bottom', fontsize=8)

plt.tight_layout()

# Save second plot
plot_path2 = Path('outputs/plots/rlhf_individual_comparison.png')
plt.savefig(plot_path2, dpi=150, bbox_inches='tight')
plt.show()

print(f" Individual comparison plot saved to {plot_path2}")

print("\n" + "="*60)

print("="*60)