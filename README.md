This is my little project that consists of doing experiments with kv-caching and various ways of kv-cache compression done on Andrej Karpathy's nanoGPT.
Benchmark.py contains testing functions and different configurations of an gpt2 model.

Implemented Functions:
Porownaj:
Calculates:
Average Tokens per second (TPS)

Porownaj_Jakosc:
Calculates an MSE,cosine similarity and Top1-agreement between 2 models on a fixed length prompt


Tested Configurations :
baseline - gpt2 model without kv-caching and quantization
KV cache on BF16\FP32
KV cache with quantization on int8\int16
KV cache with an sliding window (Without eviction)


Quality Results that i have achieved I used Porownaj_jakosc on a 
prompt containing only enc.eot_token and number of generated tokens = 60

| Configuration | Top-1 Agreement | Cosine Similarity | MSE |
|:--------------|----------------:|------------------:|----:|
| Baseline      | 100%            | 1.0000            | 0.0000 |
| FP32 Cache    | 100%            | 1.0000            | 9.51e-10 |
| BF16 Cache    | 100%            | 1.0000            | 0.0076 |
| INT8 Cache    | 100%            | 1.0000            | 0.1784 |
| INT16 Cache   | 100%            | 1.0000            | 2.97e-6 |
| Window = 20   | 20%             | 0.8344            | 5986.54 |
| Window = 40   | 71.67%          | 0.9297            | 3160.99 |

#TODO Dodaj wiecej Benchmarkow 
![KV cache quality benchmark](KV_cache_plot.png)
![KV_cache performance benchmark](Performance_plot.png)
