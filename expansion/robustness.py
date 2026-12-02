# -*- coding: utf-8 -*-
"""穩健性實驗（回應模擬審查）：只跑 RAW、SCALED、SHAPED 三種獎勵，87 個資產-年度 × 4 個種子 = 1044 個 agent。
變體（環境變數 VARIANT，可用逗號串多個依序跑）：
  cost0   交易成本 κ = 0（崩潰是否由交易成本造成）
  long    每 episode 梯度步數 10 → 40，ε 衰減改為每步 0.998^(1/4)，讓 ε 依 episode 的時程不變
  lr1e4   Adam 學習率 1e-3 → 1e-4
  gamma99 折現因子 γ 0.95 → 0.99（較長的規劃期）
其餘設定與主實驗完全相同；結果存 results_robustness/<variant>.pkl，格式同 run_grid.py 的 batch 檔。"""
import os, sys, time, pickle
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E, folds as Fd

OUT = os.path.join(HERE, "results_robustness")
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "robustness.log")
SCALE_K = 4.3
MODES = [E.RAW, E.RAW_SCALED, E.SHAPED]
SEEDS = 4
EPISODES = 500


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def train_variant(agents, env, n_replay):
    """與 engine.train_hybrid 相同，只把每 episode 的 replay 次數改成參數。"""
    A, dev = agents.A, agents.dev
    L = env.T - 1 - E.START
    S = np.zeros((A, L, 10), np.float32); S2 = np.zeros_like(S)
    Acts = np.zeros((A, L), np.int64); R = np.zeros((A, L), np.float32)
    D = np.zeros((A, L), bool); V = np.zeros((A, L), bool)
    for ep in range(EPISODES):
        s = env.reset()
        V[:] = False
        for t in range(L):
            a = agents.act(torch.from_numpy(s).to(dev), explore=True).cpu().numpy()
            alive = env.alive.copy()
            s2, r, d, _ = env.step(a)
            S[:, t], Acts[:, t], R[:, t], S2[:, t], D[:, t], V[:, t] = s, a, r, s2, d, alive
            env.alive = alive & ~d
            s = s2
        E._bulk_remember(agents, S, Acts, R, S2, D, V)
        for _ in range(n_replay):
            agents.replay()
        agents.loss_hist = []
        if (ep + 1) % 50 == 0:
            agents.tq.copy_from(agents.q)
            log(f"  episode {ep+1}/{EPISODES}  eps={agents.eps:.3f}")


def run(variant):
    fn = os.path.join(OUT, f"{variant}.pkl")
    if os.path.exists(fn):
        log(f"{variant} 已存在，跳過")
        return
    # 每個變體從預設值開始
    E.KAPPA, E.GAMMA = 0.001, 0.95
    n_replay, lr, eps_decay = 10, 1e-3, 0.998
    if variant == "cost0":
        E.KAPPA = 0.0
    elif variant == "long":
        n_replay, eps_decay = 40, 0.998 ** 0.25
    elif variant == "lr1e4":
        lr = 1e-4
    elif variant == "gamma99":
        E.GAMMA = 0.99
    else:
        raise ValueError(variant)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cpu":
        raise RuntimeError("預期要用 GPU 卻取到 CPU")
    folds = Fd.make_folds()
    feats_tr, feats_te = pickle.load(open(os.path.join(HERE, "data", "features_cache.pkl"), "rb"))
    combos = [(fi, m, s) for s in range(SEEDS) for fi in range(len(folds)) for m in MODES]
    A = len(combos)
    fi_arr = np.array([c[0] for c in combos])
    mode_arr = np.array([c[1] for c in combos])
    log(f"variant={variant} KAPPA={E.KAPPA} GAMMA={E.GAMMA} n_replay={n_replay} lr={lr} "
        f"eps_decay={eps_decay:.6f} agents={A}")
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    P = np.stack([folds[i]["train"] for i in fi_arr]).astype(np.float64)
    F = np.stack([feats_tr[i] for i in fi_arr])
    env = E.NumpyEnv(P, F, mode_arr, scale_k=SCALE_K)
    agents = E.BatchedAgents(A, dev, seed={"cost0": 5001, "long": 5002, "lr1e4": 5003, "gamma99": 5004}[variant])
    for g in agents.opt.param_groups:
        g["lr"] = lr
    agents.eps_decay = eps_decay
    train_variant(agents, env, n_replay)
    del P, F, env

    rows = []
    for fi in range(len(folds)):
        idx = np.where(fi_arr == fi)[0]
        Pt = np.repeat(folds[fi]["test"][None], len(idx), 0).astype(np.float64)
        Ft = np.repeat(feats_te[fi][None], len(idx), 0)
        H, acts, trades, L = E.evaluate_hybrid(agents, Pt, Ft, idx)
        for j, a in enumerate(idx):
            rows.append(dict(variant=variant, agent=int(a), fold=fi, ticker=folds[fi]["ticker"],
                             year=folds[fi]["year"], mode=E.MODE_NAMES[mode_arr[a]], seed=int(combos[a][2]),
                             history=H[j, :L[j]].astype(np.float64), actions=acts[j].astype(np.int8),
                             trades=int(trades[j])))
    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**20
    pickle.dump(dict(rows=rows, variant=variant, kappa=E.KAPPA, gamma=E.GAMMA, n_replay=n_replay, lr=lr,
                     eps_decay=eps_decay, secs=secs, peak_mib=peak), open(fn, "wb"))
    log(f"{variant} 完成：{secs/60:.1f} 分，峰值 VRAM {peak:.0f} MiB")
    del agents
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for v in os.environ.get("VARIANT", "cost0,long,lr1e4,gamma99").split(","):
        run(v.strip())
    log("全部完成")
