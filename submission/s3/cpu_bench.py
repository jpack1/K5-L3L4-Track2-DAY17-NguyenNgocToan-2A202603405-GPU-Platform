import time, torch, torchvision
m = torchvision.models.resnet18(num_classes=10).eval()
for th in (1, 2, 6):
    torch.set_num_threads(th)
    for b in (8, 32):
        x = torch.randn(b, 3, 64, 64)
        with torch.inference_mode():
            for _ in range(5): m(x)
            n, t0 = 0, time.perf_counter()
            while time.perf_counter() - t0 < 3: m(x); n += b
        dt = time.perf_counter() - t0
        print(f"threads={th} batch={b} img/s={n/dt:.0f} ms/batch={dt/(n/b)*1000:.1f}")
