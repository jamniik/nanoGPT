def kompresja(val,val_max,val_min,type):
    q_max = torch.iinfo(type).max
    q_min = torch.iinfo(type).min
    S = (val_max - val_min) / (q_max - q_min)
    if S == 0:
        S = 1
    wart = q_min + torch.round((val - val_min) / S)
    wart = torch.clamp(wart,q_min,q_max)
    return wart.to(dtype=type)

def przywroc(val,val_max,val_min):
    q_max = torch.iinfo(val.dtype).max
    q_min = torch.iinfo(val.dtype).min
    S = (val_max - val_min) / (q_max - q_min)
    wart = val_min + val.to(val_max.dtype) * S - q_min * S
    return wart
