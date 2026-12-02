# -*- coding: utf-8 -*-
"""Unit 5 [R0] Seven reward functions; Unit 6 [Q1] DQN and batched training."""
from parts._helpers import bi, code, unit

F_BASE = r"$r^{\mathrm{RAW}}_{t+1} = 100 \cdot g_{t+1}$"
F_G = r"$g_{t+1} = (V_{t+1} - V_t)/V_t$"
F_SHAPED = r"$r^{\mathrm{SHAPED}} = r^{\mathrm{RAW}} + b_t - d_t$"
F_DD = r"$d_t = 20 \cdot D_{t+1} \cdot \mathbf{1}[D_{t+1} > 0.1]$"
F_DDDEF = r"$D_{t+1} = (\max_{s \le t+1} V_s - V_{t+1}) / \max_{s \le t+1} V_s$"
F_PBRS = r"$r^{\mathrm{PBRS}} = r^{\mathrm{RAW}} + \gamma \Phi(s_{t+1}) - \Phi(s_t)$"
F_PHI = r"$\Phi(s_t) = 50 \cdot w_t \cdot M_{10}(t)$"
F_DSR = r"$D_t = (B_{t-1} \Delta A_t - \tfrac{1}{2} A_{t-1} \Delta B_t) / (B_{t-1} - A_{t-1}^2)^{3/2}$"
F_DSR2 = r"$\Delta A_t = g_t - A_{t-1}$, $\Delta B_t = g_t^2 - B_{t-1}$, $A_t = A_{t-1} + \eta \Delta A_t$"
F_TD = r"$L(\theta) = \frac{1}{32} \sum_j (Q_\theta(s_j, a_j) - y_j)^2$"
F_Y = r"$y_j = r_j + \gamma (1 - d_j) \max_{a'} Q_{\bar\theta}(s'_j, a')$"
F_BMM = r"$H^{(i)} = X^{(i)} W^{(i)} + b^{(i)}$"

CELLS = [
    unit(5, "R0", "七種獎勵函數", "Seven reward functions", "`engine.NumpyEnv.step` (reward table), `calibrate_scale.py`",
         "Ng, Harada and Russell (1999); Moody and Saffell (2001)", "S2", "S2"),
    bi(
        "## 原理\n\n"
        "S2 的環境已能算出每一步的投資組合報酬，但沒有說代理人該把什麼當成「好」。獎勵函數就是這個定義。"
        "稿件比較七種：原始報酬（RAW）、原始報酬乘上常數 $k$ 的尺度對照組（SCALED）、"
        "原始報酬加動能紅利（MOM）、原始報酬減回撤懲罰（DD）、兩者都加的動能塑形（SHAPED）、"
        "以位能函數塑形（PBRS）以及差分夏普比率（DSR）。"
        "SCALED 的用途是分開「獎勵的大小」與「獎勵的內容」：塑形獎勵的逐步變異比原始報酬大，"
        "若塑形的效果只是來自獎勵變大，SCALED 應該也有同樣效果。\n\n"
        "## 公式\n\n"
        f"{F_BASE}，其中 {F_G}。動能紅利 $b_t$ 依動作與 $m = M_{{10}}(t+1)$ 而定："
        "買入時 $m > 0.02$ 得 $50m$、否則 $-2$；賣出且 $m < -0.02$ 得 $50 \\lvert m \\rvert$；"
        "持有部位且不動作時，$m > 0$ 得 $20 \\lvert m \\rvert$、否則 $-10 \\lvert m \\rvert$。"
        f"回撤懲罰 {F_DD}，{F_DDDEF}。{F_SHAPED}；MOM 只加 $b_t$；DD 只減 $d_t$；SCALED 為 $k \\cdot r^{{\\mathrm{{RAW}}}}$。"
        f"{F_PBRS}，{F_PHI}（$w_t$ 為持股比例），終止狀態的位能為 0。"
        f"DSR 為 $100 D_t$，{F_DSR}，{F_DSR2}，$B_t$ 同理，$\\eta = 0.01$。\n\n"
        "## 演算法\n\n"
        "1. 寫一個單一代理人、逐步計算七種獎勵的版本（下一格），與 `NumpyEnv` 一次算七種的獎勵表比對。\n"
        "2. 尺度因子 $k$：在 87 個訓練窗口上各跑一回合隨機策略，計算 SHAPED 與 RAW 逐步獎勵的標準差比，取中位數。\n\n"
        "## 程式設計邏輯\n\n"
        "`NumpyEnv` 每一步把七種獎勵都算出來疊成一張表，再依每個代理人的 `modes` 取一欄，"
        "所以同一批裡不同獎勵的代理人可以共用一個環境。值得注意的細節是紅利用的是 $M_{10}(t+1)$，"
        "也就是做完決定之後那一天的動能；狀態只含到 $t$ 為止的資訊。紅利因此獎勵的是「與下一天動能同向」，"
        "代理人在決策時看不到它，只能從 $M_{10}(t)$ 去預測。",
        "## Principle\n\n"
        "The S2 environment computes the portfolio return of every step, but it does not say what the agent "
        "should count as good. The reward function is that definition. The manuscript compares seven: raw "
        "return (RAW); raw return times a constant $k$ as a scale control (SCALED); raw return plus a momentum "
        "bonus (MOM); raw return minus a drawdown penalty (DD); momentum shaping with both (SHAPED); "
        "potential-based shaping (PBRS); and the differential Sharpe ratio (DSR). SCALED separates the size of "
        "the reward from its content: the shaped reward varies more from step to step than raw return, and if "
        "shaping worked only because the reward is larger, SCALED would work as well.\n\n"
        "## Formulas\n\n"
        f"{F_BASE}, with {F_G}. The momentum bonus $b_t$ depends on the action and on $m = M_{{10}}(t+1)$: a buy "
        "earns $50m$ if $m > 0.02$ and $-2$ otherwise; a sell with $m < -0.02$ earns $50 \\lvert m \\rvert$; "
        "holding a position without acting earns $20 \\lvert m \\rvert$ if $m > 0$ and $-10 \\lvert m \\rvert$ "
        f"otherwise. The drawdown penalty is {F_DD}, {F_DDDEF}. {F_SHAPED}; MOM adds only $b_t$; DD subtracts only "
        f"$d_t$; SCALED is $k \\cdot r^{{\\mathrm{{RAW}}}}$. {F_PBRS}, {F_PHI} ($w_t$ the share held in the asset), "
        f"with zero potential at termination. DSR is $100 D_t$, {F_DSR}, {F_DSR2}, $B_t$ likewise, "
        "$\\eta = 0.01$.\n\n"
        "## Algorithm\n\n"
        "1. Write a single-agent version that computes the seven rewards step by step (next cell) and compare it "
        "with the reward table `NumpyEnv` builds for all seven at once.\n"
        "2. Scale factor $k$: run one random-policy episode on each of the 87 training windows, compute the "
        "ratio of the step-by-step standard deviations of SHAPED and RAW, and take the median.\n\n"
        "## Program logic\n\n"
        "At every step `NumpyEnv` computes all seven rewards, stacks them into a table and picks one column per "
        "agent according to `modes`, so agents with different rewards share one environment in the same batch. "
        "One detail matters: the bonus uses $M_{10}(t+1)$, the momentum of the day after the decision, while the "
        "state holds information only up to $t$. The bonus therefore rewards being on the same side as "
        "tomorrow's momentum, which the agent cannot see when it decides and has to predict from $M_{10}(t)$."
    ),
    code(
        r'''
        def rewards_scratch(prices, feats, actions, k=4.3, gamma=E.GAMMA, kappa=E.KAPPA, eta=0.01, init=E.INIT):
            """All seven rewards for one agent, one plain loop per step. Columns follow E.MODE_NAMES."""
            cash, pos, maxv, A_, B_ = init, 0.0, init, 0.0, 0.0
            out = []
            for t in range(E.START, len(prices) - 1):
                a, p = actions[t - E.START], prices[t]
                prev = cash + pos * p
                w_before = pos * p / prev if prev > 0 else 0.0
                if a == 0 and pos > 0:                       # sell everything
                    cash, pos = cash + pos * p * (1 - kappa), 0.0
                elif a == 2 and pos == 0 and cash > 0:       # buy with half the cash
                    inv = 0.5 * cash
                    pos, cash = inv * (1 - kappa) / p, cash - inv
                new = cash + pos * prices[t + 1]
                g = (new - prev) / prev
                maxv = max(maxv, new)
                m = feats[t + 1, 2]                          # M10(t+1): the day after the decision
                if a == 2:
                    bonus = 50 * m if m > 0.02 else -2.0
                elif a == 0:
                    bonus = 50 * abs(m) if m < -0.02 else 0.0
                elif pos > 0:
                    bonus = 20 * abs(m) if m > 0 else -10 * abs(m)
                else:
                    bonus = 0.0
                dd = (maxv - new) / maxv
                pen = 20 * dd if dd > 0.1 else 0.0
                done = (t + 1 >= len(prices) - 1) or new <= 0.5 * init
                w_after = pos * prices[t + 1] / new if new > 0 else 0.0
                phi, phi2 = 50 * w_before * feats[t, 2], (0.0 if done else 50 * w_after * m)
                var = B_ - A_ ** 2
                dsr = (B_ * (g - A_) - 0.5 * A_ * (g ** 2 - B_)) / var ** 1.5 if var > 1e-8 else 0.0
                A_, B_ = A_ + eta * (g - A_), B_ + eta * (g ** 2 - B_)
                base = 100 * g
                out.append([base, base + bonus - pen, k * base, base + bonus, base - pen,
                            base + gamma * phi2 - phi, 100 * dsr])
                if done:
                    break
            return np.array(out)


        # the same random policy for one agent of each reward type, on the first asset-year's test series
        P0, F0 = f0["test"].astype(float), fte[0]
        acts0 = np.random.default_rng(1).integers(0, 3, len(P0))
        scratch = rewards_scratch(P0, F0, acts0)
        env7 = E.NumpyEnv(np.repeat(P0[None], 7, 0), np.repeat(F0[None], 7, 0), np.arange(7), scale_k=4.3)
        env7.reset()
        table = []
        for t in range(len(scratch)):
            _, r, d, _ = env7.step(np.full(7, acts0[t]))
            env7.alive &= ~d
            table.append(r)
        table = np.array(table)
        print("steps:", len(scratch))
        print(pd.Series(np.abs(scratch - table).max(0), index=[SHORT[m] for m in MODES]).rename("max |scratch - engine|"))
        '''
    ),
    bi(
        "七欄都在 $10^{-12}$ 以內（浮點運算順序不同）。下一格確認紅利用的是 $M_{10}(t+1)$："
        "把從頭實作裡的 `feats[t + 1, 2]` 換成 `feats[t, 2]`，結果就與研究程式不同。",
        "All seven columns agree within $10^{-12}$ (floating-point order). The next cell confirms that the bonus "
        "uses $M_{10}(t+1)$: replacing `feats[t + 1, 2]` with `feats[t, 2]` in the scratch version makes it "
        "disagree with the research code."
    ),
    code(
        r'''
        src = inspect.getsource(rewards_scratch).replace("m = feats[t + 1, 2]", "m = feats[t, 2]")
        ns = {"np": np, "E": E}
        exec(src.replace("def rewards_scratch", "def rewards_lagged"), ns)
        lagged = ns["rewards_lagged"](P0, F0, acts0)
        gap_future = np.abs(scratch[:, 1] - table[:, 1]).max()
        gap_lagged = np.abs(lagged[:, 1] - table[:, 1]).max()
        print(f"SHAPED reward, max gap to engine: bonus with M10(t+1) {gap_future:.1e} | bonus with M10(t) {gap_lagged:.2f}")
        reg.check_text("M_bonus_future", gap_future < 1e-9 and gap_lagged > 1e-3,
                       detail=f"gap with M10(t+1) {gap_future:.1e}, with M10(t) {gap_lagged:.2f}")
        reg.check_count("A_n_rewards", len(MODES))
        reg.check("M_dsr_eta", inspect.signature(E.NumpyEnv).parameters["dsr_eta"].default)
        '''
    ),
    bi(
        "接著重做尺度因子的校準。研究程式 `calibrate_scale.py` 用 torch 版環境 `BatchedEnv` 在 CPU 上跑，"
        "隨機動作來自 `torch.manual_seed(0)` 之後的 `torch.randint`；這裡用同樣的呼叫順序，所以抽到的動作完全相同。",
        "Next, the scale-factor calibration is redone. The research script `calibrate_scale.py` runs the torch "
        "environment `BatchedEnv` on the CPU, with random actions from `torch.randint` after "
        "`torch.manual_seed(0)`; the same calls in the same order are used here, so the draws are identical."
    ),
    code(
        r'''
        torch.manual_seed(0)
        Ptr = torch.tensor(np.stack([f["train"] for f in folds]), dtype=torch.float64)
        Ftr = torch.tensor(np.stack(ftr))
        step_sd = {}
        for mode in (E.RAW, E.SHAPED, E.PBRS):
            env = E.BatchedEnv(Ptr, Ftr, torch.full((len(folds),), mode))
            env.reset(); rs = []
            while True:
                a = torch.randint(0, 3, (len(folds),))
                alive = env.alive.clone()
                _, r, d, _ = env.step(a)
                rs.append(torch.where(alive, r, torch.full_like(r, float("nan"))))
                env.alive = alive & ~d
                if env.cs >= env.T - 1:
                    break
            step_sd[mode] = np.nanstd(torch.stack(rs, 1).numpy(), axis=1)
        ratio = step_sd[E.SHAPED] / step_sd[E.RAW]
        print(f"SHAPED / RAW per-step std over 87 training windows: median {np.median(ratio):.3f}, "
              f"IQR {np.percentile(ratio, 25):.3f}-{np.percentile(ratio, 75):.3f}")
        reg.check("M_k_median", np.median(ratio))
        reg.check("M_k_iqr_lo", np.percentile(ratio, 25))
        reg.check("M_k_iqr_hi", np.percentile(ratio, 75))
        run_grid_src = (EXP / "run_grid.py").read_text(encoding="utf-8")
        k_used = float(run_grid_src.split("SCALE_K = ")[1].split()[0])
        reg.check("M_k", k_used)
        '''
    ),
    # ------------------------------------------------------------------ Q1
    unit(6, "Q1", "深度 Q 網路與批次訓練", "Deep Q-network and batched training",
         "`engine.BatchedQNet`, `BatchedAgents`, `train_hybrid`, `run_grid.py`, `validate_replication.py`",
         "Mnih et al. (2015)", "R0", "R0"),
    bi(
        "## 原理\n\n"
        "R0 定義了每一步的獎勵，但代理人要的是長期累積的獎勵，而且狀態是連續的，不能列表。"
        "深度 Q 網路（deep Q-network, DQN）用一個神經網路近似動作價值函數 $Q(s, a)$，"
        "以經驗回放（experience replay）打散樣本的時間相關，以目標網路（target network）穩定學習目標。\n\n"
        "稿件要訓練 6,090 個代理人。逐一訓練要好幾天，所以研究程式把同一批的所有代理人疊成一個批次："
        "每個代理人仍有自己的參數、Adam 狀態、回放緩衝區與梯度裁剪，只是放在同一個張量的不同層。\n\n"
        "## 公式\n\n"
        f"TD 損失 {F_TD}，目標 {F_Y}，$\\bar\\theta$ 為目標網路參數，$\\gamma = 0.95$。"
        f"批次矩陣乘法：第 $i$ 個代理人的隱藏層 {F_BMM}，以 `torch.baddbmm` 對所有 $i$ 一次計算。\n\n"
        "## 演算法（稿件演算法 1）\n\n"
        "1. 每個 episode：所有代理人以 $\\varepsilon$-greedy 走完整個訓練窗口，轉移寫入各自的回放緩衝區。\n"
        "2. episode 結束後做 10 次回放更新：各抽 32 筆（不放回）、算各自的 TD 損失、各自裁剪梯度範數到 1、Adam 一步、$\\varepsilon$ 乘 0.998。\n"
        "3. 每 50 個 episode 把線上網路複製到目標網路。共 500 個 episode。\n\n"
        "## 程式設計邏輯\n\n"
        "因為網路權重在一個 episode 內不變（回放只在 episode 結束後），整個 episode 的轉移可以先收集再一次寫入緩衝區，"
        "與逐步寫入結果相同。環境放在 CPU（numpy），網路與回放放在 GPU：環境每步是約 70 個很小的運算，"
        "在 GPU 上每個都要付 kernel 啟動成本，在 CPU 上反而快。各代理人的損失直接相加後反向傳播，"
        "因為參數互不重疊，加總的梯度對每個代理人來說就是它自己的梯度。",
        "## Principle\n\n"
        "R0 defines the reward of each step, but the agent wants the long-run cumulative reward, and the state is "
        "continuous, so it cannot be tabulated. A deep Q-network (DQN) approximates the action-value function "
        "$Q(s, a)$ with a neural network, breaks the time correlation of the samples with experience replay, and "
        "stabilizes the learning target with a target network.\n\n"
        "The manuscript trains 6,090 agents. Training them one at a time would take days, so the research code "
        "stacks all agents of a batch: each agent keeps its own parameters, Adam state, replay buffer and "
        "gradient clipping, but they sit in different slices of the same tensors.\n\n"
        "## Formulas\n\n"
        f"TD loss {F_TD}, target {F_Y}, with target-network parameters $\\bar\\theta$ and $\\gamma = 0.95$. "
        f"Batched matrix multiplication: the hidden layer of agent $i$ is {F_BMM}, computed for every $i$ at once "
        "with `torch.baddbmm`.\n\n"
        "## Algorithm (manuscript Algorithm 1)\n\n"
        "1. Each episode: every agent runs through the training window with $\\varepsilon$-greedy actions, and the "
        "transitions go into its own replay buffer.\n"
        "2. After the episode, ten replay updates: each agent samples 32 transitions without replacement, computes "
        "its own TD loss, clips its own gradient norm to 1, takes an Adam step, and multiplies $\\varepsilon$ by "
        "0.998.\n"
        "3. Every 50 episodes the online network is copied to the target network. 500 episodes in all.\n\n"
        "## Program logic\n\n"
        "Because the network weights do not change within an episode (replay happens only after it), the whole "
        "episode's transitions can be collected first and written to the buffer in one operation, with the same "
        "result as writing them step by step. The environment runs on the CPU (numpy) and the networks and replay "
        "on the GPU: each environment step is about 70 tiny operations, and on the GPU each one pays a kernel "
        "launch. The agents' losses are summed and back-propagated together; since their parameters do not "
        "overlap, the gradient of the sum is, for each agent, its own gradient."
    ),
    code(
        r'''
        # hyperparameters as the research code sets them, against Sec. 4.3
        ag_demo = E.BatchedAgents(2, device, seed=0)
        hp = {"hidden units": ag_demo.q.W1.shape[2], "replay buffer": ag_demo.mem, "minibatch": ag_demo.batch,
              "learning rate": ag_demo.opt.param_groups[0]["lr"], "gamma": E.GAMMA,
              "epsilon start": ag_demo.eps, "epsilon decay": ag_demo.eps_decay, "epsilon floor": ag_demo.eps_min}
        fwd = inspect.getsource(E.BatchedQNet.forward)
        rep = inspect.getsource(E.BatchedAgents.replay)
        trn = inspect.getsource(E.train_hybrid)
        hp["dropout keep prob"] = float(fwd.split("< ")[1].split(")")[0])
        hp["grad-norm clip"] = "clamp(max=1.0)" in rep
        hp["replays per episode"] = int(trn.split("for _ in range(")[1].split(")")[0])
        hp["target copy every"] = int(trn.split("(ep + 1) % ")[1].split(" ")[0])
        hp["episodes (run_grid)"] = int(run_grid_src.split('"EPISODES", ')[1].split(")")[0])
        stated = {"hidden units": 128, "replay buffer": 10000, "minibatch": 32, "learning rate": 1e-3, "gamma": 0.95,
                  "epsilon start": 1.0, "epsilon decay": 0.998, "epsilon floor": 0.01, "dropout keep prob": 0.8,
                  "grad-norm clip": True, "replays per episode": 10, "target copy every": 50, "episodes (run_grid)": 500}
        hp_tab = pd.DataFrame({"engine": hp, "Sec. 4.3": stated})
        hp_tab["same"] = [hp[k] == stated[k] for k in hp_tab.index]
        print(hp_tab)
        # the floor: the code multiplies while eps > 0.01, so the last value lies just below 0.01
        n_dec = int(np.ceil(np.log(0.01) / np.log(0.998)))
        print(f"epsilon after {n_dec} gradient steps: {0.998 ** n_dec:.6f} -- just below 0.01, as Sec. 4.3 says")
        step_src = inspect.getsource(E.BatchedAgents)
        reg.check_text("Q_hparams", hp_tab["same"].all() and "if self.eps > self.eps_min:" in step_src
                       and 0.0099 < 0.998 ** n_dec < 0.01,
                       detail=f"decay applied while eps > 0.01; final eps {0.998 ** n_dec:.5f}")
        '''
    ),
    bi(
        "下一格驗證批次網路與一般寫法等價：把批次網路中第 $i$ 個代理人的參數抄進一個標準的 `nn.Sequential`"
        "（線性層、批次正規化、ReLU、dropout），在推論模式下比對輸出；再對訓練模式（批次統計量、不含 dropout）比對梯度。",
        "The next cell checks that the batched network is equivalent to the usual way of writing it: copy agent "
        "$i$'s parameters out of the batched network into a standard `nn.Sequential` (linear, batch "
        "normalization, ReLU, dropout), compare outputs in inference mode, then compare gradients in training "
        "mode (batch statistics, no dropout)."
    ),
    code(
        r'''
        import torch.nn as nn

        A_chk = 5
        bq = E.BatchedQNet(A_chk, device, torch.Generator(device=device).manual_seed(3))
        with torch.no_grad():                               # make running statistics non-trivial
            for buf in bq.buffers():
                buf.uniform_(0.5, 1.5)
        x = torch.randn(A_chk, 32, 10, device=device)


        def as_sequential(q, i):
            net = nn.Sequential(nn.Linear(10, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                                nn.Linear(128, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                                nn.Linear(128, 3)).to(device)
            with torch.no_grad():
                for lin, W, b in ((net[0], q.W1, q.b1), (net[4], q.W2, q.b2), (net[8], q.W3, q.b3)):
                    lin.weight.copy_(W[i].T); lin.bias.copy_(b[i])
                for bn, g, be, rm, rv in ((net[1], q.g1, q.be1, q.rm1, q.rv1), (net[5], q.g2, q.be2, q.rm2, q.rv2)):
                    bn.weight.copy_(g[i]); bn.bias.copy_(be[i]); bn.running_mean.copy_(rm[i]); bn.running_var.copy_(rv[i])
            return net


        with torch.no_grad():
            out_b = bq.forward(x, train=False)
        gap_eval = max((out_b[i] - as_sequential(bq, i).eval()(x[i])).abs().max().item() for i in range(A_chk))

        # training mode, dropout off on both sides: gradient of agent i's loss
        nets = [as_sequential(bq, i).train() for i in range(A_chk)]
        for n_ in nets:
            n_[3].p = n_[7].p = 0.0
        h = torch.baddbmm(bq.b1.unsqueeze(1), x, bq.W1)
        h = torch.relu(bq._bn(h, bq.g1, bq.be1, bq.rm1, bq.rv1, True, False))
        h = torch.relu(bq._bn(torch.baddbmm(bq.b2.unsqueeze(1), h, bq.W2), bq.g2, bq.be2, bq.rm2, bq.rv2, True, False))
        out_t = torch.baddbmm(bq.b3.unsqueeze(1), h, bq.W3)
        out_t.pow(2).mean((1, 2)).sum().backward()
        gap_grad = 0.0
        for i, n_ in enumerate(nets):
            n_(x[i]).pow(2).mean().backward()
            gap_grad = max(gap_grad, (bq.W1.grad[i] - n_[0].weight.grad.T).abs().max().item(),
                           (bq.W3.grad[i] - n_[8].weight.grad.T).abs().max().item())
        print(f"inference outputs, max gap: {gap_eval:.1e} | training-mode gradients, max gap: {gap_grad:.1e}")
        reg.check_text("Q_batched_equiv", gap_eval < 1e-4 and gap_grad < 1e-4,
                       detail=f"output gap {gap_eval:.1e}, gradient gap {gap_grad:.1e} (float32)")
        '''
    ),
    bi(
        "### 實際訓練一小批\n\n"
        "主實驗是 5 批、每批 1,218 個代理人（87 個資產-年度 × 7 種獎勵 × 2 個種子）、500 個 episode。"
        "下一格只示範一個資產-年度、7 種獎勵 × 4 個種子、60 個 episode，看訓練迴圈實際怎麼跑，"
        "以及各獎勵的回合累積獎勵如何隨訓練變化。這只是示範，episode 數遠少於主實驗，數字不拿來比較。",
        "### Training a small batch for real\n\n"
        "The main experiment is five batches of 1,218 agents (87 asset-years x 7 rewards x 2 seeds) for 500 "
        "episodes. The next cell trains only one asset-year, 7 rewards x 4 seeds, for 60 episodes, to show the "
        "training loop running and how each reward's episode total moves during training. It is a "
        "demonstration: with far fewer episodes than the main experiment, its numbers are not for comparison."
    ),
    code(
        r'''
        demo_fold, n_seed, n_ep = 0, 4, 60
        modes_demo = np.repeat(np.arange(7), n_seed)
        Pd = np.repeat(folds[demo_fold]["train"][None].astype(float), len(modes_demo), 0)
        Fdm = np.repeat(ftr[demo_fold][None], len(modes_demo), 0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        agents_demo = E.BatchedAgents(len(modes_demo), device, seed=7)
        env_demo = E.NumpyEnv(Pd, Fdm, modes_demo, scale_k=4.3)
        ep_r, _ = E.train_hybrid(agents_demo, env_demo, episodes=n_ep)
        demo_secs = time.time() - t0
        demo_peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else float("nan")
        print(f"{len(modes_demo)} agents x {n_ep} episodes on {device}: {demo_secs:.0f} s, peak memory {demo_peak:.0f} MiB")

        fig, ax = plt.subplots(figsize=(7, 3))
        for m in range(7):
            ax.plot(ep_r[:, modes_demo == m].mean(1), label=SHORT[MODES[m]])
        ax.set_xlabel("episode"); ax.set_ylabel("episode reward (mean of 4 seeds)")
        ax.set_title(f"Demo: {folds[demo_fold]['ticker']} {folds[demo_fold]['year']} training window")
        ax.legend(ncol=4, fontsize=7); plt.tight_layout(); plt.show()
        del agents_demo
        if device.type == "cuda":
            torch.cuda.empty_cache()
        '''
    ),
    bi(
        "不同獎勵的尺度差很多，所以曲線的高低不能互相比較；要看的是同一條曲線隨 $\\varepsilon$ 下降的走勢。\n\n"
        "### 主實驗的規模與耗時\n\n"
        "下一格從研究程式寫的訓練紀錄 `results/run_grid.log` 讀出每批耗時與峰值 GPU 記憶體，"
        "並由儲存的動作檔數出代理人數。",
        "The rewards have very different scales, so the levels of the curves cannot be compared with each other; "
        "what matters is how each curve moves as $\\varepsilon$ falls.\n\n"
        "### Size and run time of the main experiment\n\n"
        "The next cell reads each batch's run time and peak GPU memory from the training log the research code "
        "wrote, `results/run_grid.log`, and counts the agents in the stored action file."
    ),
    code(
        r'''
        import re
        logtxt = (EXP / "results" / "run_grid.log").read_text(encoding="utf-8")
        batches = [(float(m_), int(p_)) for m_, p_ in re.findall(r"batch \d+ \S+?(\d+\.\d+) \S+ VRAM (\d+) MiB", logtxt)]
        print("per batch (minutes, peak MiB):", batches)

        npz = np.load(EXP / "results" / "agent_actions.npz")
        meta = pd.DataFrame(npz["meta"])
        for c in ("ticker", "mode"):
            meta[c] = meta[c].astype(str)
        ACTS = npz["actions"]
        cells_n = meta.groupby(["fold", "mode"]).size()
        print("agents", len(meta), "| cells", len(cells_n), "| seeds per cell", cells_n.min(), "-", cells_n.max(),
              "| agents per batch", meta.groupby("batch").size().unique())
        reg.check_count("Q_cells", len(cells_n))
        reg.check_count("Q_agents", len(meta))
        reg.check_count("A_agents", len(meta))
        reg.check_count("Cn_agents", len(meta))
        reg.check_count("A_seeds", cells_n.min() if cells_n.min() == cells_n.max() else -1)
        reg.check_count("Q_batch_size", meta.groupby("batch").size().iloc[0])
        reg.check_text("Q_batch_minutes", all(25 <= m_ <= 35 for m_, _ in batches),
                       detail="batches: " + ", ".join(f"{m_:.1f}" for m_, _ in batches) + " min")
        reg.check("Q_total_minutes", sum(m_ for m_, _ in batches))
        reg.check_count("Q_peak_mib", max(p_ for _, p_ in batches))
        '''
    ),
    bi(
        "### 與原始單一窗口研究的複製比對（4.4 節）\n\n"
        "原始研究在 0050.TW 單一窗口上，用逐一訓練的原始程式各跑了 10 個 RAW 與 10 個 SHAPED 代理人。"
        "新的批次程式在同一窗口上各跑 30 個。`results/validation_runs.csv` 存了兩邊每個代理人的指標。"
        "原始程式的結果檔沒有交易次數，所以那一邊的「崩潰」以總報酬恰為 0 判定（零交易時投資組合價值不變）；"
        "新程式這一邊用交易次數為 0 判定。",
        "### Replication against the original single-window study (Sec. 4.4)\n\n"
        "The original study ran 10 RAW and 10 SHAPED agents with the original one-at-a-time code on a single "
        "0050.TW window. The new batched code ran 30 of each on the same window. `results/validation_runs.csv` "
        "holds every agent's metrics from both. The original result file has no trade counts, so collapse on that "
        "side is a total return of exactly 0 (with no trades the portfolio value never changes); on the new side "
        "it is a trade count of 0."
    ),
    code(
        r'''
        val = pd.read_csv(EXP / "results" / "validation_runs.csv")
        new = val[val.source == "batched_engine"]; old = val[val.source == "original_notebook"]
        sh_new = new[new["mode"] == "momentum_shaped"].total_return * 100
        sh_old = old[old["mode"] == "momentum_shaped"].total_return * 100
        mwu_p = stats.mannwhitneyu(sh_new, sh_old, alternative="two-sided").pvalue
        raw_new = new[new["mode"] == "raw_return"]; raw_old = old[old["mode"] == "raw_return"]
        c_new, c_old = int((raw_new.trades == 0).sum()), int((raw_old.total_return == 0).sum())
        fisher_p = stats.fisher_exact([[c_new, len(raw_new) - c_new], [c_old, len(raw_old) - c_old]])[1]
        print(f"SHAPED total return: new {sh_new.mean():.2f} +- {sh_new.std():.2f} (n={len(sh_new)}), "
              f"original {sh_old.mean():.2f} +- {sh_old.std():.2f} (n={len(sh_old)}); Mann-Whitney p = {mwu_p:.3f}")
        print(f"RAW collapsed: new {c_new}/{len(raw_new)}, original {c_old}/{len(raw_old)}; Fisher exact p = {fisher_p:.3f}")
        reg.check("Q_rep_shaped_new", sh_new.mean()); reg.check("Q_rep_shaped_new_sd", sh_new.std())
        reg.check("Q_rep_shaped_orig", sh_old.mean()); reg.check("Q_rep_shaped_orig_sd", sh_old.std())
        reg.check("Q_rep_mwu_p", mwu_p)
        reg.check_count("Q_rep_raw_new", c_new); reg.check_count("Q_rep_raw_orig", c_old)
        reg.check("Q_rep_fisher_p", fisher_p, note="the manuscript prints p ~ 0.15")
        '''
    ),
]
