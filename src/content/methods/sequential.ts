import type { Method } from "../types";
import { code } from "../text";

export const sequentialMethods: Method[] = [
  {
    id: "dqn",
    name: "DQN",
    nameEn: "Deep Q-Network",
    summary: "用神经网络近似动作价值，靠时序差分、经验回放和目标网络学习离散动作。",
    family: "强化学习",
    tasks: ["rl"],
    libraries: ["PyTorch"],
    aliases: ["DQN", "Q-learning", "深度 Q 网络"],
    principle: [
      {
        title: "先写成马尔可夫决策过程",
        paragraphs: [
          "状态 s、动作 a、转移、奖励 r、折扣 γ。回报是从当前起折扣后的奖励之和。动作价值 Q(s, a) 是在 s 执行 a、之后按最优策略行动的期望回报。最优 Q 满足贝尔曼方程：它等于即时奖励加上下一状态最优动作价值的折扣。动作离散且不多时，策略就是对 Q 取 argmax。",
          "状态若漏了做决定所需的历史（例如只给当前像素的一帧，速度却是必要的），没有任何 Q 网络能补回这个信息。先检查马尔可夫性，再加网络。",
        ],
        formula: {
          tex: String.raw`Q(s,a)=\mathbb{E}\big[r+\gamma\max_{a'}Q(s',a')\big]`,
          caption: "终止状态没有未来项。γ 接近 1 则更看重远期奖励，学习也更慢。",
        },
      },
      {
        title: "函数近似带来的两处不稳定",
        paragraphs: [
          "用网络 Q_θ 代替表格后，回归目标里也含着同一个网络：目标是 r + γ max_a′ Q_θ(s′, a′)。每次更新都在移动目标，而且相邻样本高度相关（下一步就是上一步的结果），梯度方差大，还会把局部误差放大到整个状态空间。",
          "DQN 用两件事稳住它。经验回放把转移 (s, a, r, s′, done) 存进缓冲区，训练时随机抽样，打断时间相关，也让一条经验被用多次。目标网络 θ⁻ 每隔固定步数才从 θ 复制过去，回归目标在这段时间里不变。损失是当前网络的 Q(s, a) 与这个冻结目标的平方误差。",
        ],
        steps: [
          "用 ε-贪心选动作：以 ε 随机探索，否则选 Q 最大的动作。",
          "执行动作，把转移存入回放。",
          "抽样一小批，用目标网络计算贝尔曼目标，更新在线网络。",
          "定期把在线网络复制到目标网络，并逐渐减小 ε。",
        ],
      },
      {
        title: "高估与动作空间",
        paragraphs: [
          "max 会挑选被噪声抬高的动作，Q 值系统性偏大。Double DQN 用在线网络选下一动作，用目标网络给这个动作打分，减轻高估。这是应默认知道的修正，不是另一个完全不同的算法。",
          "DQN 要求对动作取最大，所以动作必须是离散且可以枚举的。连续动作用策略梯度（例如 PPO）或演员-评论员。示例是一条一维走廊：状态 0 到 6，目标在 6，动作是向左或向右。它小到可以看清 Q 网络是否学会「向右」。",
        ],
      },
    ],
    pros: [
      "离散动作上的算法结构清楚，和表格 Q-learning 一一对应。",
      "经验回放提高样本利用率，适合模拟器可以反复重置的问题。",
      "Double DQN 只改目标里的 argmax，实现成本低。",
    ],
    cons: [
      "不能直接处理连续动作。",
      "样本效率仍然低，奖励稀疏时探索靠 ε 很盲目。",
      "Q 的数值尺度依赖奖励，不裁剪、不归一化时损失会炸。",
    ],
    pitfalls: [
      {
        title: "终止状态仍加上未来 Q",
        detail: "done 为真时目标就是 r。把 γ max Q(s′) 加在终点上，等于在终点后面虚构了一个状态。",
      },
      {
        title: "评估时仍然 ε-贪心",
        detail: "训练要探索，报分数时应几乎贪心，并说明 ε。否则成绩混进了随机动作。",
      },
    ],
    knobs: [
      { name: "γ", hint: "折扣。走廊这种短回合可以 0.97；太小会只看见眼前一步。" },
      { name: "ε 衰减", hint: "从 1 降到 0.05 左右。降太快等于没探索。" },
      { name: "目标网络更新间隔", hint: "太频繁则目标跟着抖，太慢则目标过时。" },
    ],
    python: [
      {
        filename: "dqn_chain.py",
        caption: "状态用独热向量。缓冲区够长之后才开始更新。打印每个状态贪心选择的动作，靠近起点也应趋向 1（向右）。",
        requires: "PyTorch",
        code: code(`
          import random
          import torch
          from torch import nn
          import torch.nn.functional as F

          S, GOAL = 7, 6
          rng = random.Random(0)
          torch.manual_seed(0)

          def env_step(s, a):
              nxt = int(min(GOAL, max(0, s + (1 if a == 1 else -1))))
              done = nxt == GOAL
              return nxt, (1.0 if done else 0.0), done

          def oh(batch):
              x = torch.zeros(len(batch), S)
              idx = torch.tensor(batch, dtype=torch.long)
              x[torch.arange(len(batch)), idx] = 1.0
              return x

          class QNet(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.net = nn.Sequential(nn.Linear(S, 32), nn.ReLU(), nn.Linear(32, 2))

              def forward(self, x):
                  return self.net(x)

          online, target = QNet(), QNet()
          target.load_state_dict(online.state_dict())
          opt = torch.optim.Adam(online.parameters(), lr=1e-3)
          buf, gamma, eps, s = [], 0.97, 1.0, 0

          for step in range(800):
              if rng.random() < eps:
                  a = rng.randrange(2)
              else:
                  with torch.no_grad():
                      a = int(online(oh([s])).argmax(dim=1).item())
              s2, r, done = env_step(s, a)
              buf.append((s, a, r, s2, float(done)))
              s = 0 if done else s2
              eps = max(0.05, eps * 0.995)
              if len(buf) < 64:
                  continue
              batch = rng.sample(buf, 64)
              bs, ba, br, bs2, bd = zip(*batch)
              q = online(oh(bs)).gather(1, torch.tensor(ba).view(-1, 1)).squeeze(1)
              with torch.no_grad():
                  nxt_q = target(oh(bs2)).max(dim=1).values
                  y = torch.tensor(br, dtype=torch.float32) + gamma * nxt_q * (1.0 - torch.tensor(bd, dtype=torch.float32))
              loss = F.mse_loss(q, y)
              opt.zero_grad()
              loss.backward()
              opt.step()
              if step % 40 == 0:
                  target.load_state_dict(online.state_dict())

          with torch.no_grad():
              for st in range(S):
                  action = int(online(oh([st])).argmax(dim=1).item())
                  print(st, "greedy action", action)
        `),
      },
    ],
    related: ["ppo", "mlp"],
    sources: ["Mnih 等, Human-level control through deep reinforcement learning, Nature, 2015。"],
  },
  {
    id: "ppo",
    name: "PPO",
    nameEn: "Proximal Policy Optimization",
    summary: "用裁剪过的策略比率限制每次更新的步长，在同一批轨迹上多走几步仍保持稳定。",
    family: "强化学习",
    tasks: ["rl"],
    libraries: ["PyTorch"],
    aliases: ["PPO", "近端策略优化", "策略梯度"],
    principle: [
      {
        title: "直接优化策略",
        paragraphs: [
          "策略 π_θ(a | s) 是在状态下动作的分布。策略梯度的方向是：让带来更高优势的动作概率变大。优势 Â 是「这个动作比该状态的平均水平好多少」，常用回报减去价值函数。价值函数是评论员，只用于减方差，不直接选动作。",
          "朴素策略梯度每批数据只能更新一次，因为更新之后那批轨迹不再来自当前策略。重要性采样把旧策略下的样本加权，比率 r_t(θ) = π_θ(a|s) / π_old(a|s)。比率离 1 很远时，估计方差极大，一步就能把策略毁掉。",
        ],
        formula: {
          tex: String.raw`L^{\mathrm{CLIP}}=\mathbb{E}_t\big[\min\big(r_t(\theta)\hat{A}_t,\ \mathrm{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat{A}_t\big)\big]`,
          caption: "ε 常取 0.1 到 0.2。优势为正时，比率被限制在 1+ε 以内；为负时，限制在 1−ε 以外不再更用力地惩罚。",
        },
      },
      {
        title: "裁剪在做什么",
        paragraphs: [
          "目标取未裁剪项和裁剪项的较小值，所以策略不会因为某一条样本的比率很大就获得额外收益。这是一个悲观的下界式约束：鼓励改进，但改进超过 ε 就不再计入目标。于是同一批轨迹可以做多个 epoch 的小步更新，提高样本利用率，同时避开 TRPO 那种共轭梯度和 KL 硬约束的实现成本。",
          "优势用 GAE 估计：多步回报减去价值基线，再用 λ 在偏差和方差之间折中。示例为了让裁剪本身看得见，用整段折扣回报减价值，相当于一条轨迹上的简单基线，不是完整 GAE。",
        ],
      },
      {
        title: "和 DQN 的分工",
        paragraphs: [
          "PPO 是同策略的：数据由当前策略（或刚刚的旧策略）产生，换了策略就不能无限使用旧数据。DQN 是离策略的，回放区里可以放很久以前的转移。PPO 能输出连续动作（高斯分布的均值和方差），也能输出离散动作的 softmax。它仍需要大量与环境的交互，奖励稀疏时同样困难。",
          "示例沿用 DQN 那条走廊。策略网络和价值网络共享躯干。训练后，每个状态上向右的概率应明显高于向左。",
        ],
      },
    ],
    pros: [
      "更新步长有明确的裁剪，工程上比 TRPO 简单，比朴素策略梯度稳。",
      "离散和连续动作都能表示。",
      "同一批数据上多步更新，样本利用率好于单步策略梯度。",
    ],
    cons: [
      "同策略，不能随意复用任意旧数据。",
      "仍需要大量交互，对奖励尺度和优势归一化敏感。",
      "裁剪是启发式，不是每一步的单调改进保证。",
    ],
    pitfalls: [
      {
        title: "优势不归一化、奖励尺度随意",
        detail: "比率的更新被优势的数值放大。在一个批内把优势标准化，是实用的默认做法，同时不要让奖励偶然大一百倍。",
      },
      {
        title: "价值损失权重过大盖过策略",
        detail: "总损失是策略项加价值项（再减熵）。价值拟合得很好但策略不涨，先检查两项的相对大小。",
      },
    ],
    knobs: [
      { name: "clip ε", hint: "0.2 是常见起点。更小则更新更保守。" },
      { name: "每批的 epoch 数", hint: "3 到 10。太多会把裁剪的保护用完，比率贴在边界上。", },
      { name: "熵奖励", hint: "鼓励探索。示例省略了，稀疏奖励时通常要加回去。" },
    ],
    python: [
      {
        filename: "ppo_chain.py",
        caption: "走廊世界。优势在批内标准化，旧对数概率在内层循环之外算好。裁剪目标取两项的较小值再取负号来最小化。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn
          import torch.nn.functional as F

          S, GOAL = 7, 6
          torch.manual_seed(0)

          def env_step(s, a):
              nxt = int(min(GOAL, max(0, s + (1 if a == 1 else -1))))
              done = nxt == GOAL
              return nxt, (1.0 if done else 0.0), done

          def oh(states):
              x = torch.zeros(len(states), S)
              idx = torch.tensor(states, dtype=torch.long)
              x[torch.arange(len(states)), idx] = 1.0
              return x

          class ActorCritic(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.trunk = nn.Sequential(nn.Linear(S, 32), nn.Tanh())
                  self.pi = nn.Linear(32, 2)
                  self.v = nn.Linear(32, 1)

              def forward(self, x):
                  h = self.trunk(x)
                  return self.pi(h), self.v(h).squeeze(-1)

          net = ActorCritic()
          opt = torch.optim.Adam(net.parameters(), lr=3e-3)
          gamma, clip_eps = 0.97, 0.2

          for _update in range(40):
              states, actions, rewards, dones, logps = [], [], [], [], []
              s = 0
              for _ in range(64):
                  with torch.no_grad():
                      logits, _ = net(oh([s]))
                      dist = F.log_softmax(logits, dim=-1)
                      a = int(torch.multinomial(dist.exp(), 1).item())
                      logp = dist[0, a]
                  s2, r, done = env_step(s, a)
                  states.append(s)
                  actions.append(a)
                  rewards.append(r)
                  dones.append(float(done))
                  logps.append(logp)
                  s = 0 if done else s2
              returns, g = [], 0.0
              for r, done in zip(reversed(rewards), reversed(dones)):
                  g = r + gamma * g * (1.0 - done)
                  returns.append(g)
              returns.reverse()
              ret = torch.tensor(returns, dtype=torch.float32)
              old_logp = torch.stack(logps).detach()
              act = torch.tensor(actions)
              st = oh(states)
              with torch.no_grad():
                  _, v0 = net(st)
                  adv = ret - v0
                  adv = (adv - adv.mean()) / (adv.std() + 1e-6)
              for _ in range(4):
                  logits, v = net(st)
                  logp = F.log_softmax(logits, dim=-1).gather(1, act.view(-1, 1)).squeeze(1)
                  ratio = torch.exp(logp - old_logp)
                  unclipped = ratio * adv
                  clipped = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv
                  loss = -torch.min(unclipped, clipped).mean() + 0.5 * F.mse_loss(v, ret)
                  opt.zero_grad()
                  loss.backward()
                  opt.step()

          with torch.no_grad():
              for s in range(S):
                  logits, _ = net(oh([s]))
                  p_right = torch.softmax(logits, dim=-1)[0, 1].item()
                  print(s, "P(right)", round(p_right, 2))
        `),
      },
    ],
    related: ["dqn", "mlp"],
    sources: ["Schulman 等, Proximal policy optimization algorithms, 2017。"],
  },
  {
    id: "matrix-factorization",
    name: "协同过滤与矩阵分解",
    nameEn: "Matrix Factorization",
    summary: "用低秩的用户向量和物品向量解释交互矩阵，只在观测到的格子上计算误差。",
    family: "推荐",
    tasks: ["ranking"],
    libraries: ["NumPy"],
    aliases: ["矩阵分解", "协同过滤", "MF", "ALS"],
    principle: [
      {
        title: "近邻是直觉，低秩是模型",
        paragraphs: [
          "协同过滤假设：过去行为相似的用户，未来也会相似；被相似用户喜欢的物品，可以互相推荐。近邻方法直接算用户之间或物品之间的相似度（余弦、皮尔逊），再加权平均他们的评分。它不需要训练迭代，但相似度在稀疏矩阵上很吵，可扩展性也差。",
          "矩阵分解把每个用户写成 k 维向量 u_i，每个物品写成 v_j，预测评分是内积。整个评分矩阵近似为 UVᵀ，秩不超过 k。k 远小于用户数和物品数，所以这是强的共享：没见过的用户-物品对，只要双方的向量已经被其他交互约束过，就有一个预测。",
        ],
        formula: {
          tex: String.raw`\min_{U,V}\sum_{(i,j)\in\Omega}(r_{ij}-u_i^\top v_j)^2+\lambda(\|U\|_F^2+\|V\|_F^2)`,
          caption: "Ω 只含观测到的格子。把未观测当成 0 会把模型推向「大家都讨厌没看过的东西」。",
        },
      },
      {
        title: "SGD 或交替最小二乘",
        paragraphs: [
          "对一个观测 (i, j, r)，误差是 r − uᵢᵀvⱼ。随机梯度同时沿误差更新两个向量，并带 L2。更新时要用旧的 uᵢ 去更新 vⱼ，不要用已经改过的 uᵢ，否则这一步不是梯度。交替最小二乘固定一边、另一边就是岭回归，适合并行。两边都在动，目标非凸，但实践里对推荐足够好用。",
          "显式评分还可以加用户偏置和物品偏置，把「这个人习惯打高分」「这部片子人人分高」从内积里分离出去。隐式反馈没有可靠的负样本：没点击多半是没曝光。常见处理是置信度加权，点击次数越多越确信，未点击的权重低而不是当成确切的 0。",
        ],
      },
      {
        title: "冷启动和切分",
        paragraphs: [
          "新用户没有行，新物品没有列，分解给不出向量。这时要用内容特征（类别、文本、图像）或在线探索，而不是把 k 加大。评估按用户或按时间留出交互。随机挖掉格子会让同一用户的近期行为同时出现在训练和测试里，命中率虚高。",
          "内积分数适合召回相似物品。若要优化一次请求内的 NDCG，把这个分数当作特征送给学习排序，而不是指望平方误差自动对齐顶部顺序。",
        ],
      },
    ],
    pros: [
      "参数量是 (用户 + 物品) × k，预测是一次内积。",
      "能在稀疏矩阵上共享统计强度。",
      "偏置项和隐式反馈有成熟的改法，不必换一套系统。",
    ],
    cons: [
      "冷启动是结构问题，低秩填不满全新的行。",
      "目标非凸，可解释性限于「这几维不知道是什么」。",
      "平方误差不等于排序质量。",
    ],
    pitfalls: [
      {
        title: "把缺失填 0 再做完整矩阵的 SVD",
        detail: "那是在拟合「未曝光 = 不喜欢」，热门物品会被压低或抬高，取决于你怎么填。只在 Ω 上训练。",
      },
      {
        title: "随机切分格子",
        detail: "按用户留出最后若干次交互，或按全局时间切。否则离线指标不能代表上线。",
      },
    ],
    knobs: [
      { name: "k", hint: "秩。太小欠拟合，太大记住稀疏噪声。用留出的交互选。" },
      { name: "λ", hint: "两边向量的 L2。稀疏用户更需要它。" },
      { name: "学习率", hint: "SGD 对学习率敏感。发散时先减小，而不是加大 k。" },
    ],
    python: [
      {
        filename: "matrix_factorization.py",
        caption: "用真实的低秩矩阵生成观测，再只在这些格子上做 SGD。更新 v 时使用旧的 u。训练集上的 MSE 应明显低于初始值。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          n_users, n_items, k = 30, 20, 4
          U_true = rng.normal(size=(n_users, k))
          V_true = rng.normal(size=(n_items, k))
          obs = []
          for i in range(n_users):
              for j in rng.choice(n_items, size=8, replace=False):
                  r = float(U_true[i] @ V_true[j] + rng.normal(scale=0.1))
                  obs.append((i, int(j), r))

          U = rng.normal(scale=0.1, size=(n_users, k))
          V = rng.normal(scale=0.1, size=(n_items, k))
          lr, reg = 0.05, 0.02
          for _ in range(15):
              order = rng.permutation(len(obs))
              for t in order:
                  i, j, r = obs[int(t)]
                  ui = U[i].copy()
                  vj = V[j].copy()
                  err = r - float(ui @ vj)
                  U[i] = ui + lr * (err * vj - reg * ui)
                  V[j] = vj + lr * (err * ui - reg * vj)

          mse = np.mean([(r - float(U[i] @ V[j])) ** 2 for i, j, r in obs])
          print("train MSE", round(float(mse), 4), "observations", len(obs))
        `),
      },
    ],
    related: ["lambdamart", "pca", "knn"],
    sources: ["Koren、Bell、Volinsky, Matrix factorization techniques for recommender systems, Computer, 2009。"],
  },
  {
    id: "arima",
    name: "ARIMA",
    nameEn: "ARIMA",
    summary: "差分把非平稳序列变稳，再用自回归和移动平均描述剩余的线性相关。",
    family: "时间序列",
    tasks: ["timeseries"],
    libraries: ["statsmodels"],
    aliases: ["ARIMA", "自回归", "移动平均", "Box-Jenkins"],
    principle: [
      {
        title: "平稳之后才谈自相关",
        paragraphs: [
          "弱平稳指均值、方差不随时间变，协方差只依赖间隔。有趋势或单位根的序列不满足这一点，直接拟合自回归，系数和预测区间都会失真。差分 ∇y_t = y_t − y_{t-1} 能去掉一次多项式趋势；季节差分去掉固定周期的水平变化。差分阶数 d 做到序列看起来平稳、自相关衰减为止，不要无限差分，过度差分会引入不必要的移动平均结构。",
          "ARIMA(p, d, q) 是对差分后的序列做 ARMA。自回归 AR(p) 用过去 p 个值的线性组合；移动平均 MA(q) 用过去 q 个冲击的线性组合。两者都能产生衰减的自相关，只看相关图不容易区分，所以实践中用信息准则在小网格上选 p 和 q，再用残差检验。",
        ],
        formula: {
          tex: String.raw`\phi(B)\,(1-B)^d y_t=\theta(B)\,\epsilon_t`,
          caption: "B 是后移算子，By_t = y_{t-1}。φ 是 AR 多项式，θ 是 MA 多项式，ε 是白噪声。",
        },
      },
      {
        title: "识阶的经验与它的限度",
        paragraphs: [
          "经典经验：纯 AR 的偏自相关在 p 之后截断，纯 MA 的自相关在 q 之后截断。混合时两者都拖尾，经验就不够用。对候选 (p, q) 用 AIC 或 BIC，再检查残差是否还剩显著自相关（Ljung-Box）。残差还有相关，就是模型没提完；残差方差随水平变化，则先做对数或其他变换。",
          "季节性序列用 SARIMA，在季节间隔上再加一组 AR、差分和 MA。周期必须事先知道，例如 12 个月或 7 天。",
        ],
      },
      {
        title: "它是基线，而且外生变量要另写",
        paragraphs: [
          "ARIMA 只用序列自己的过去。促销、气温、价格要放进模型，就是带回归量的 ARIMAX，那些列在预测时必须可得，不能用未来才知道的值。多条相关序列、强非线性、或要直接输出概率预测的深度模型，见深度时序预测。即使最后用了神经网络，ARIMA 的误差也值得留着当参照。",
          "评估永远按时间切：用前一段拟合，在后一段滚动预测。随机打乱或用整个序列的标准化统计量，都会把未来漏进去。",
        ],
      },
    ],
    pros: [
      "线性和差分的假设说得清，系数和残差都可检验。",
      "单序列、数据量中等时是应先跑的预测基线。",
      "预测区间来自噪声假设，比只给一个点更完整（在模型正确时）。",
    ],
    cons: [
      "表达不了强非线性和突然的机制变化。",
      "多序列和长周期的季节要扩展模型，参数选择变繁。",
      "差分阶选错时，预测会漂移或过度平滑。",
    ],
    pitfalls: [
      {
        title: "不看残差只看 AIC",
        detail: "信息准则在候选集合内部比较。集合里全是错的，它也会选出一个。残差相关图是必要的。",
      },
      {
        title: "用未来的外生变量做回测",
        detail: "回测时如果填进了当时未知的气温真值，那是 oracle，不是可部署的预测。",
      },
    ],
    knobs: [
      { name: "d", hint: "差分阶。先看图和单位根，通常 0、1 或 2。" },
      { name: "p 与 q", hint: "在小网格上用 AIC/BIC，再查残差。不必从很大的阶开始。" },
      { name: "季节周期", hint: "SARIMA 的 s。周期未知时不要猜一个很大的 s。" },
    ],
    python: [
      {
        filename: "arima.py",
        caption: "数据由 AR(1) 系数 0.6 生成。order=(1, 0, 0) 应把 AR 系数估到 0.6 附近。真实问题里阶数要选，而不是已知。",
        requires: "statsmodels",
        code: code(`
          import numpy as np
          from statsmodels.tsa.arima.model import ARIMA

          rng = np.random.default_rng(0)
          n = 300
          y = np.zeros(n)
          eps = rng.normal(scale=1.0, size=n)
          for t in range(1, n):
              y[t] = 0.6 * y[t - 1] + eps[t]

          fit = ARIMA(y, order=(1, 0, 0)).fit()
          print(fit.params)
          print("forecast", [round(float(v), 3) for v in fit.forecast(steps=3)])
        `),
      },
    ],
    related: ["prophet", "deep-forecast", "hmm"],
    sources: ["Box、Jenkins、Reinsel, Time Series Analysis: Forecasting and Control。"],
  },
  {
    id: "prophet",
    name: "Prophet",
    nameEn: "Prophet",
    summary: "把时间序列拆成趋势、已知周期和节假日三项相加，用稳健的回归估计变点和季节。",
    family: "时间序列",
    tasks: ["timeseries"],
    libraries: ["prophet"],
    aliases: ["Prophet", "可加模型", "业务预测"],
    principle: [
      {
        title: "三项相加",
        paragraphs: [
          "Prophet 把预测写成趋势 g(t)、季节 s(t)、节假日 h(t) 与噪声之和。趋势默认是分段线性：在若干变点允许斜率改变，变点的变化量有拉普拉斯先验，所以大多数变点不会乱动，只有数据支持时才转折。也可以换成饱和增长（逻辑函数）描述有上限的渗透。",
          "季节用傅里叶级数。周期已知，例如 7 天或 365.25 天，阶数决定允许多弯。节假日是事先列出的日期窗口上的回归量，窗口里的效应是一个待估的常数。这三部分都是在时间上可解释的曲线，不是黑箱外推。",
        ],
        formula: {
          tex: String.raw`y(t)=g(t)+s(t)+h(t)+\epsilon_t`,
          caption: "g 含变点，s 是周期的傅里叶项，h 是节假日指示。噪声默认高斯，对离群用稳健估计减轻影响。",
        },
      },
      {
        title: "它擅长和不擅长的",
        paragraphs: [
          "缺失日期、离群点、节假日不规则时，这个分解比手工差分一个 SARIMA 省事，也容易向业务解释「这一截是年季节、这一截是春节」。它不是每次都更准。短序列、周期并不存在、或者预测必须非常校准的概率区间时，傅里叶项和默认的不确定性估计可能过于平滑或过于自信。",
          "区间来自趋势变点的不确定性和观测噪声的假设，不是深度模型那种从似然里采样的预测分布。把区间宽度直接当成库存政策之前，用历史回测看覆盖率。",
        ],
      },
      {
        title: "使用习惯",
        paragraphs: [
          "数据框必须有列 ds 和 y，ds 是时间戳。额外的已知未来回归量（例如已经排好的促销）用 add_regressor，并且未来数据框里也要有这些列。不要把只有事后才知道的量加进去。",
          "和 ARIMA 一样按时间回测：拟合到某一天，预测之后的水平，再向前滚动。用默认参数生成一张好看的图，不等于模型已经校验过。",
        ],
      },
    ],
    pros: [
      "趋势、周季节、年季节和节假日分开，便于解释和人工修正。",
      "对缺失和离群相对稳健，适合业务时间序列的第一版。",
      "不要求用户手写差分和季节阶。",
    ],
    cons: [
      "周期要事先指定，没有周期结构时优势消失。",
      "不确定性估计偏启发式，覆盖率需要回测。",
      "强非线性、多序列共享信息时不是最合适的模型。",
    ],
    pitfalls: [
      {
        title: "把泄漏的回归量放进未来数据框",
        detail: "预测日当天不可知的指标，不能出现在 future 里。否则回测是作弊。",
      },
      {
        title: "年季节配上过短的历史",
        detail: "不到两个完整周期时，年傅里叶项会把趋势吃进季节。先关掉 yearly_seasonality。",
      },
    ],
    knobs: [
      { name: "changepoint_prior_scale", hint: "变点灵活性。越大趋势越贴历史转折，也越容易把噪声当转折。" },
      { name: "seasonality_mode", hint: "加法或乘法。季节幅度随水平变大时用乘法。" },
      { name: "傅里叶阶数", hint: "阶越高，季节曲线越弯，也越容易拟合个别周的异常。" },
    ],
    python: [
      {
        filename: "prophet_weekly.py",
        caption: "线性趋势加 7 日季节。关闭年季节，因为我们没有放年周期。ds、y 是库要求的列名。",
        requires: "prophet",
        code: code(`
          import numpy as np
          import pandas as pd
          from prophet import Prophet

          rng = np.random.default_rng(0)
          n = 365 * 2
          ds = pd.date_range("2022-01-01", periods=n, freq="D")
          t = np.arange(n)
          weekly = 3.0 * np.sin(2 * np.pi * t / 7)
          y = 20.0 + 0.02 * t + weekly + rng.normal(0, 0.5, n)
          df = pd.DataFrame({"ds": ds, "y": y})

          model = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
          model.fit(df)
          future = model.make_future_dataframe(periods=14)
          forecast = model.predict(future)
          print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(2).to_string(index=False))
        `),
      },
    ],
    related: ["arima", "deep-forecast", "gaussian-process"],
    sources: ["Taylor 与 Letham, Forecasting at scale, The American Statistician, 2018。"],
  },
  {
    id: "deep-forecast",
    name: "深度时序预测",
    nameEn: "Deep Forecasting",
    summary: "用窗口化的神经网络预测未来，DeepAR 输出概率，N-BEATS 用可解释的基函数堆叠。",
    family: "时间序列",
    tasks: ["timeseries"],
    libraries: ["PyTorch"],
    aliases: ["DeepAR", "N-BEATS", "LSTM 预测", "深度预测"],
    principle: [
      {
        title: "窗口化仍然是监督学习",
        paragraphs: [
          "取过去 L 步作为输入，预测下一步或未来 H 步。这和表格回归的差别只有一条：行与行重叠，且必须按时间切分。用最后一段时间做测试，标准化的均值和方差只来自测试段之前。随机打乱窗口会让输入里含有测试期附近的信息。",
          "单步模型若要预测多步，可以把预测值接回输入再滚下去（递归），误差会累积；也可以让网络一次输出 H 步（直接多步），各步之间的一致性没有递归那样的约束。选哪一个看 H 有多长、误差累积是否可接受。",
        ],
      },
      {
        title: "DeepAR：自回归且输出分布",
        paragraphs: [
          "DeepAR 用共享的循环网络读取多条序列。每一步不输出一个数，而输出分布的参数，例如高斯的均值和标准差，用负对数似然训练。采样时从该分布抽取，再作为下一步的输入。于是预测自带区间，多序列共享季节和尺度的统计强度。它仍然是自回归，暴露偏差（用自己的样本当条件）还在。",
          "训练时通常用教师强制：条件用真实历史而不是自己的预测。这和生成文本相同，评估时要改成用模型自己的输出滚动，否则区间会过于乐观。",
        ],
      },
      {
        title: "N-BEATS：用基函数把预测加起来",
        paragraphs: [
          "N-BEATS 不使用循环。每个块是全连接网络，输出两组系数：一组展开成对未来的预测，一组展开成对输入窗口的回看。块与块之间用双重残差：下一块看的是「输入减去回看」，最终预测是各块预测之和。把基限制成多项式或周期函数，趋势和季节就可以分开看；不限制基，就是普通的可学习形状。",
          "它适合一批长度对齐的序列，作为和 DeepAR 对照的另一极：没有隐状态，靠残差堆叠。两者都取代不了先画图、做时间切分和留一个 ARIMA 或 Prophet 基线。示例用 LSTM 做单步预测，是 DeepAR 去掉「输出分布和多序列」之后的骨架。",
        ],
      },
    ],
    pros: [
      "能表达 ARIMA 写不进线性公式的非线性，多序列可以共享参数。",
      "DeepAR 一类模型直接优化预测分布，而不是事后加一个固定宽度的区间。",
      "N-BEATS 的基函数版本可以把趋势和季节分开。",
    ],
    cons: [
      "数据少、序列短时很容易输给差分和季节基线。",
      "递归多步会累积误差，直接多步则各步可能不一致。",
      "切分错误时，神经网络比线性模型更能利用泄露，成绩更虚。",
    ],
    pitfalls: [
      {
        title: "随机划分窗口",
        detail: "重叠窗口把 t+1 分进训练、t 分进测试时，几乎是在背答案。按时间切，最好再留出一段调网络宽度。",
      },
      {
        title: "用包含测试段的均值做标准化",
        detail: "全局标准化会泄漏测试段的水平。统计量只在训练时间范围上计算。",
      },
    ],
    knobs: [
      { name: "窗口长度 L", hint: "至少盖住一个你在意的周期。过长则样本数变少、早期历史噪声变多。" },
      { name: "预测步长 H", hint: "先把单步做对，再决定递归还是直接多步。" },
      { name: "隐藏宽度", hint: "序列短时宁可小。用最后一段验证，不要用训练损失。" },
    ],
    python: [
      {
        filename: "lstm_forecast.py",
        caption: "正弦加噪声，窗口 24，预测下一步。前 280 个点估计均值和方差，测试窗口全部落在这之后。",
        requires: "PyTorch",
        code: code(`
          import numpy as np
          import torch
          from torch import nn

          torch.manual_seed(0)
          rng = np.random.default_rng(0)
          n, L = 400, 24
          t = np.arange(n)
          y = np.sin(2 * np.pi * t / 24) + 0.1 * rng.normal(size=n)
          mu, sigma = y[:280].mean(), y[:280].std()
          ys = (y - mu) / sigma

          xs, target = [], []
          for i in range(n - L):
              xs.append(ys[i : i + L])
              target.append(ys[i + L])
          X = torch.tensor(np.array(xs)[:, :, None], dtype=torch.float32)
          Y = torch.tensor(target, dtype=torch.float32)
          # 窗口终点不超过训练段
          train_end = 280 - L
          X_train, Y_train = X[:train_end], Y[:train_end]
          X_test, Y_test = X[train_end:], Y[train_end:]

          class Forecaster(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.lstm = nn.LSTM(1, 16, batch_first=True)
                  self.fc = nn.Linear(16, 1)

              def forward(self, x):
                  _, (h, _) = self.lstm(x)
                  return self.fc(h[-1]).squeeze(-1)

          model = Forecaster()
          opt = torch.optim.Adam(model.parameters(), lr=1e-2)
          for _ in range(80):
              pred = model(X_train)
              loss = nn.functional.mse_loss(pred, Y_train)
              opt.zero_grad()
              loss.backward()
              opt.step()
          with torch.no_grad():
              err = (model(X_test) - Y_test).pow(2).mean()
          print("train", round(float(loss.detach()), 4), "test", round(float(err), 4))
        `),
      },
    ],
    related: ["arima", "rnn", "prophet"],
    sources: [
      "Salinas 等, DeepAR: Probabilistic forecasting with autoregressive recurrent networks, International Journal of Forecasting, 2020。",
      "Oreshkin 等, N-BEATS, ICLR, 2020。",
    ],
  },
  {
    id: "hmm",
    name: "隐马尔可夫模型",
    nameEn: "Hidden Markov Model",
    summary: "观测由一串看不见的离散状态产生，状态自身是马尔可夫链，解码用维特比。",
    family: "概率图模型",
    tasks: ["probabilistic", "timeseries", "nlp"],
    libraries: ["NumPy"],
    aliases: ["HMM", "隐马尔可夫", "维特比", "Baum-Welch"],
    principle: [
      {
        title: "两个条件独立",
        paragraphs: [
          "隐状态 z_t 只依赖 z_{t-1}，转移矩阵 A 的每一行是一个分布。观测 x_t 只依赖当前状态，由发射分布 B 描述：离散观测就是一张状态到符号的概率表，连续观测可以是每个状态一个高斯。初始分布 π 给出 z_1。整条序列的联合概率因此可以沿时间分解，不需要一张随长度膨胀的大表。",
          "这比循环神经网络严格得多：状态是少数几个离散值，转移显式，发射通常也很简单。换来的是可解释（哪一段处于哪个状态）和可计算的精确推断。表达不了的长期模式，不要指望靠增加一点状态数就追上 LSTM。",
        ],
        formula: {
          tex: String.raw`P(x,z)=P(z_1)\prod_t P(z_t\mid z_{t-1})\prod_t P(x_t\mid z_t)`,
          caption: "三个参数：π、A、B。缺一不可。",
        },
      },
      {
        title: "三个经典问题",
        paragraphs: [
          "评估：给定参数，一条观测的概率是多少。前向算法把所有可能的状态路径加起来，在对数域用 log-sum-exp，避免下溢。解码：最可能的一条状态路径是什么。维特比和前向类似，只是把求和换成取最大，并记下指针，最后回溯。学习：参数未知时用 Baum-Welch，也就是 EM。E 步用前向-后向计算状态占用和转移的期望，M 步更新 π、A、B。和混合高斯一样，EM 到局部最优。",
          "语音和词性标注是经典应用。今天的序列标注更多用条件随机场或神经网络，因为发射分布不再是一张小表。HMM 仍然是理解「隐状态 + 转移 + 精确解码」的标准模型，也适合状态数很少、需要概率解释的传感器数据。",
        ],
        steps: [
          "前向：α_t(j) 累加所有走到状态 j 且解释了前 t 个观测的概率。",
          "维特比：δ_t(j) 只保留走到 j 的最可能路径，并记录前驱。",
          "回溯前驱指针，得到状态序列。",
          "参数未知时，用前向-后向的期望更新 A 和 B，重复直到似然平稳。",
        ],
      },
      {
        title: "对数域是实现的一部分",
        paragraphs: [
          "概率连乘几十步就会变成 0。前向、维特比都在对数里做：乘法变加法，多个路径相加时用 log-sum-exp。维特比只比大小，对数不改变 argmax。示例给定 π、A、B，计算最可能的状态路径和序列的对数概率，不估计参数。",
        ],
      },
    ],
    pros: [
      "生成过程、似然和解码都有精确算法。",
      "状态序列可以直接给人解释。",
      "小状态空间时，比神经网络省数据。",
    ],
    cons: [
      "马尔可夫和离散状态的假设强，长距离依赖表达力不足。",
      "Baum-Welch 是局部最优，对初值敏感。",
      "观测很复杂时，发射分布本身需要另一个模型。",
    ],
    pitfalls: [
      {
        title: "在概率域实现前向",
        detail: "序列稍长就会下溢成 0，路径看起来一样不可能。用对数和 log-sum-exp。",
      },
      {
        title: "状态数按聚类的感觉乱加",
        detail: "状态多时转移矩阵的平方项很难估准。用留出序列的似然选状态数，而不是看路径好不好讲故事。",
      },
    ],
    knobs: [
      { name: "状态数", hint: "用验证序列的似然比较。多于数据能支撑的状态会被发射分布浪费掉。" },
      { name: "发射形式", hint: "离散用多项分布；连续常用对角高斯。形式错了，转移矩阵救不回来。" },
      { name: "初始化", hint: "Baum-Welch 应多次重启。解码示例在参数已知时没有这个问题。" },
    ],
    python: [
      {
        filename: "hmm_viterbi.py",
        caption: "状态 0 晴、1 雨；观测 0 散步、1 购物、2 打扫。参数是给定的。输出最可能的状态路径和这条观测的对数概率。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          pi = np.array([0.6, 0.4])
          A = np.array([[0.7, 0.3], [0.4, 0.6]])
          B = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
          obs = np.array([0, 0, 2, 1, 2])

          logA, logB, logpi = np.log(A), np.log(B), np.log(pi)

          def logsumexp(a, axis):
              m = np.max(a, axis=axis, keepdims=True)
              return np.squeeze(m, axis=axis) + np.log(np.sum(np.exp(a - m), axis=axis))

          T, N = len(obs), len(pi)
          delta = np.empty((T, N))
          psi = np.zeros((T, N), dtype=int)
          delta[0] = logpi + logB[:, obs[0]]
          for t in range(1, T):
              scores = delta[t - 1][:, None] + logA
              psi[t] = np.argmax(scores, axis=0)
              delta[t] = scores.max(axis=0) + logB[:, obs[t]]
          path = np.empty(T, dtype=int)
          path[-1] = int(np.argmax(delta[-1]))
          for t in range(T - 2, -1, -1):
              path[t] = psi[t + 1, path[t + 1]]

          alpha = logpi + logB[:, obs[0]]
          for t in range(1, T):
              alpha = logsumexp(alpha[:, None] + logA, axis=0) + logB[:, obs[t]]
          print("path", path.tolist(), "loglik", round(float(logsumexp(alpha, axis=0)), 3))
        `),
      },
    ],
    related: ["rnn", "naive-bayes", "gmm"],
    sources: ["Rabiner, A tutorial on hidden Markov models, Proceedings of the IEEE, 1989。"],
  },
];
