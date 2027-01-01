import matplotlib.pyplot as plt
import csv
configs = []
col1 = []
col2 = []
col3 = []
col4 = []
with open("performance_log.csv",mode = 'r',newline='') as file:
    reader = csv.reader(file)
    next(reader)
    for row in reader:
        if not row:
            continue
        configs.append(row[0])
        col1.append(float(row[1]))
        col2.append(float(row[2]))
        col3.append(float(row[3]))
        col4.append(float(row[4]))
fig,axes = plt.subplots(2,2,figsize=(10,8),sharex = True)

axes[0,0].bar(configs,col1)
axes[0,0].set_ylabel("Worst-Case Latency")

axes[0,1].bar(configs,col2)
axes[0,1].set_ylabel("Latency")

axes[1,0].bar(configs,col3)
axes[1,0].set_ylabel("Tokens per second (TPS)")

axes[1,1].bar(configs,col4)
axes[1,1].set_ylabel("Cached mb")

for ax in axes.flat:
    ax.grid(True,linestyle='--',alpha = 0.5)

axes[1,0].tick_params(axis='x',rotation = 30)
axes[1,1].tick_params(axis='x',rotation = 30)
plt.tight_layout()
plt.savefig('Performance_plot.png',dpi = 300,bbox_inches='tight')
plt.show()
