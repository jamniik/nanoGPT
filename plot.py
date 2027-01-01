import matplotlib.pyplot as plt
import csv
labels = []
column1 = []
column2 = []
column3 = []
with open("quality_log.csv",mode = 'r',newline='') as file:
    reader = csv.reader(file)
    for row in reader:
        if not row:
            continue
        labels.append(row[0])
        column1.append(float(row[1]))
        column2.append(float(row[2]))
        column3.append(float(row[3]))
fig ,(ax1,ax2) = plt.subplots(2,1,figsize=(10,8),sharex=True)
ax1.bar(labels,column1,label = "MSE")
ax1.set_yscale('symlog',linthresh = 1e-5)
ax1.set_ylabel('MSE (Log scale)')
ax1.legend()
ax1.grid(True,linestyle='--',alpha=0.5)


ax2.bar(labels,column2,width = -0.35,align = 'edge',label = 'Top1')
ax2.bar(labels,column3,width = 0.35,align = 'edge',label = 'Cosine similarity')
ax2.set_ylim(0,1.1)
ax2.tick_params(axis='x',rotation = 30)
ax2.legend()
ax2.grid(True,linestyle='--',alpha=0.5)
plt.tight_layout()

plt.savefig('KV_cache_plot.png',dpi = 300,bbox_inches='tight')
plt.show()
