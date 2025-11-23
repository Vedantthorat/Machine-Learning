import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("health.csv")
df.columns = df.columns.str.strip()

# Plot Spending vs Life Expectancy
plt.figure(figsize=(6,4))
plt.plot(df['Spending_USD'], df['Life_Expectancy'], marker='o')
plt.title('Spending vs Life Expectancy')
plt.xlabel('Spending (USD)')
plt.ylabel('Life Expectancy (years)')
plt.grid(True)
plt.show()

# Scatter plot
plt.figure(figsize=(10,6))
plt.scatter(df['Spending_USD'], df['Life_Expectancy'], color='green', s=100, alpha=0.7)
plt.title('Spending vs Life Expectancy', fontsize=16)
plt.xlabel('Spending (USD)', fontsize=14)
plt.ylabel('Life Expectancy (years)', fontsize=14)
plt.grid(True)
plt.show()
