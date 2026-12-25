"""Test the glucose forecast on people the model never saw in training.

Put this file in the ml/ folder of azt1d-dashboard, then run from the project folder:
    python ml/forecast_holdout_test.py

It holds out two simulated people at a time, trains ml/forecast_lstm.py's model on the
other four, and compares its error with a baseline that assumes glucose stays the same.
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import forecast_lstm as f


def run(df, held_out, seed, epochs):
    torch.manual_seed(seed)
    test = df.subject_id.isin(held_out)
    X, Y = f.make_sequences(df[~test])
    Xt, Yt = f.make_sequences(df[test])
    mu, sd = X.mean((0, 1)), X.std((0, 1)) + 1e-6
    model = f.GlucoseLSTM()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()
    data = DataLoader(TensorDataset(torch.tensor((X - mu) / sd), torch.tensor(Y)),
                      batch_size=128, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in data:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor((Xt - mu) / sd)).numpy()
    return np.abs(pred - Yt).mean(), np.abs(Xt[:, -1, 0:1] - Yt).mean()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sample_data/CGM Records")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    df = f.load_all(a.data)
    people = sorted(df.subject_id.unique())
    groups = [people[i:i + 2] for i in range(0, len(people), 2)]
    model_err, base_err = [], []
    for g in groups:
        for seed in range(a.seeds):
            m, b = run(df, g, seed, a.epochs)
            model_err.append(m); base_err.append(b)
            print(f"held out {[int(x) for x in g]}, seed {seed}: model {m:.2f}, baseline {b:.2f} mg/dL, {100*(1-m/b):.0f}% less error", flush=True)
    m, b = np.mean(model_err), np.mean(base_err)
    print(f"Average: model {m:.2f}, baseline {b:.2f} mg/dL, {100*(1-m/b):.0f}% less error")
