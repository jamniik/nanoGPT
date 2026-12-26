import time

model.eval()

with torch.inference.mode():
    start = time.perf_counter()
    y = model.generate(
        x,
        max_new_tokens = 1000,
        temperature = 1.0,
        top_k = 200
    )
    elapsed = time.perf_counter() - start
    generated = y.shape[1] - x.shape[1]
    printf("Czas: ",elapsed)
    printf("Ilosc:",generated)