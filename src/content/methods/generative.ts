import type { Method } from "../types";
import { code } from "../text";

export const generativeMethods: Method[] = [
  {
    id: "autoencoder",
    name: "自编码器",
    nameEn: "Autoencoder",
    summary: "用瓶颈把输入压成低维编码再重构，损失是重构误差，编码可当作表示或异常分数。",
    family: "表示学习",
    tasks: ["dimensionality", "anomaly", "representation"],
    libraries: ["PyTorch"],
    aliases: ["自编码器", "AE", "autoencoder"],
    principle: [
      {
        title: "瓶颈迫使丢掉信息",
        paragraphs: [
          "编码器 f 把 x 变成低维 z，解码器 g 把 z 映回 x 的形状，最小化 ‖x − g(f(x))‖²。若 z 的维度不小于 x，又没有别的约束，网络可以学成恒等映射，重构完美但编码没有意义。欠完备自编码器把维度压低，能重构的信息才留得下来。",
          "去噪自编码器即使宽度不小也有用：输入是被破坏的 x̃，目标仍是干净的 x。模型必须利用结构把噪声和内容分开。稀疏惩罚、收缩惩罚是同一想法的其他写法：限制编码的用法，而不是只限制维度。",
        ],
        formula: {
          tex: String.raw`\min_{f,g}\ \mathbb{E}\|x-g(f(x))\|_2^2`,
          caption: "平方损失对应高斯噪声下的重构。二值输入更常用伯努利似然，也就是逐维的交叉熵。",
        },
      },
      {
        title: "编码不是概率变量",
        paragraphs: [
          "z 是一个确定的向量。在两个编码之间做线性插值，解码结果不一定沿数据流形走，因为训练从未要求 z 的邻域也能解码成合理样本。要采样和光滑的隐空间，用变分自编码器，它把 z 的分布拉向一个先验。",
          "作为降维，自编码器的重构误差可以低于同样维度的 PCA，因为它的映射非线性。代价是没有正交成分、没有解释方差，新模型要重新训练，局部最小也存在。",
        ],
      },
      {
        title: "用重构误差做异常",
        paragraphs: [
          "只在正常数据上训练，正常点的重构误差应较小。误差大说明瓶颈表示没见过这种结构。阈值取正常验证集误差的高分位数，例如 99%。不要用同一份含异常的测试集既选阈值又报检出率。",
          "这种方法抓的是「重构不好」，不是「密度低」。一个离中心很远、但落在解码器能够生成的方向上的点，误差可以很小。相反，正常但位于训练没覆盖到的角落的点会被误报。",
        ],
      },
    ],
    pros: [
      "非线性压缩，重构目标明确。",
      "不需要标签就能训练表示。",
      "重构误差是现成的异常分数。",
    ],
    cons: [
      "隐空间没有概率结构，插值和采样没有保证。",
      "容量过大又没有噪声或正则时，会学成接近恒等的复制。",
      "异常分数依赖你以为的「正常」是否真的覆盖了部署数据。",
    ],
    pitfalls: [
      {
        title: "验证阈值和测试分数用同一批异常",
        detail: "阈值会被这批异常调到刚好能抓住它们。阈值来自正常验证集，检出率来自另一批数据。",
      },
      {
        title: "把像素级误差直接比大小不同的输入",
        detail: "亮度和尺寸会改变平方误差的量级。先做和训练一致的归一化，再比较误差。",
      },
    ],
    knobs: [
      { name: "瓶颈维度", hint: "越小越被迫丢信息，也越可能重构不好正常样本。看验证重构，而不是越小越好。" },
      { name: "是否去噪", hint: "给输入加噪声、目标仍用干净样本，可以在较宽的网上避免复制。" },
      { name: "误差分位数", hint: "异常阈值。由能接受的正常样本误报率决定。" },
    ],
    python: [
      {
        filename: "autoencoder.py",
        caption: "正常样本由固定的 4 维子空间生成，瓶颈宽度也是 4。离群点是各向同性高斯。阈值取正常点误差的 0.99 分位数，不要用离群点来调这个数。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)

          class AE(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.encoder = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 4))
                  self.decoder = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 32))

              def forward(self, x):
                  z = self.encoder(x)
                  return self.decoder(z), z

          basis = torch.randn(4, 32)

          def normal_batch(n=128):
              return torch.randn(n, 4) @ basis

          model = AE()
          opt = torch.optim.Adam(model.parameters(), lr=1e-3)
          for _ in range(400):
              x = normal_batch()
              recon, _ = model(x)
              loss = nn.functional.mse_loss(recon, x)
              opt.zero_grad()
              loss.backward()
              opt.step()

          with torch.no_grad():
              x_ok = normal_batch(256)
              err_ok = (model(x_ok)[0] - x_ok).pow(2).mean(dim=1)
              threshold = torch.quantile(err_ok, 0.99)
              x_bad = torch.randn(32, 32) * 3
              err_bad = (model(x_bad)[0] - x_bad).pow(2).mean(dim=1)
          print("threshold", round(float(threshold), 3))
          print("flagged bad", int((err_bad > threshold).sum()), "of", err_bad.numel())
        `),
      },
    ],
    related: ["vae", "pca", "simclr"],
    sources: ["瓶颈自编码器见 Kramer, Nonlinear principal component analysis using autoassociative neural networks, AIChE Journal, 1991。深度重构的复兴见 Hinton 与 Salakhutdinov, Science, 2006。"],
  },
  {
    id: "vae",
    name: "变分自编码器",
    nameEn: "Variational Autoencoder",
    summary: "用可采样的隐变量解释数据，以证据下界训练编码器和解码器，而不是只做确定的压缩。",
    family: "生成模型",
    tasks: ["generative", "probabilistic", "anomaly"],
    libraries: ["PyTorch"],
    aliases: ["VAE", "变分自编码器", "ELBO"],
    principle: [
      {
        title: "想要的是边缘似然",
        paragraphs: [
          "生成故事是：z 来自先验 p(z)，通常是标准正态；x 来自解码器 p(x | z)。边缘似然 p(x) = ∫ p(x | z) p(z) dz 没有闭式，后验 p(z | x) 也没有。VAE 引入编码器 q(z | x)，用它近似后验，并优化一个总能写成「重构减去 KL」的下界。",
          "下界越紧，q 越接近真实后验。第一项要求解码器能从采样到的 z 还原 x；第二项把 q 拉向先验，使从先验采样的 z 落在解码器见过的区域。自编码器只有第一项的确定性版本，没有第二项，所以不能从先验采样。",
        ],
        formula: {
          tex: String.raw`\log p(x)\ge \mathbb{E}_{q(z\mid x)}[\log p(x\mid z)]-\mathrm{KL}(q(z\mid x)\,\|\,p(z))`,
          caption: "证据下界 ELBO。高斯先验、对角高斯后验时，KL 有闭式。",
        },
      },
      {
        title: "重参数化",
        paragraphs: [
          "若直接从 q 采样，采样这个操作不可导，编码器收不到梯度。重参数化把随机性挪到一个与参数无关的噪声上：z = μ(x) + σ(x) ⊙ ε，ε ~ N(0, I)。μ 和 σ 由网络输出，ε 是输入，于是重构损失对 μ、σ 可导。实现里网络通常输出 log σ²，再用 exp(0.5 log σ²) 得到 σ，避免负数标准差。",
          "解码器若假设 x 的每一维是独立高斯，重构项就是平方误差（再加与方差有关的常数）。二值数据用伯努利似然，重构项是二元交叉熵。示例用平方误差，是为了短，并对应连续向量。",
        ],
      },
      {
        title: "后验坍缩与 β",
        paragraphs: [
          "KL 项可以容易地变成零：编码器不管 x，输出先验，解码器只靠自己的偏置重构平均样本。这叫后验坍缩，在解码器很强时尤其常见。β-VAE 给 KL 乘一个权重。权重大于 1 时更强调与先验对齐、表示更解耦，重构变差；小于 1 时更像普通自编码器。",
          "异常检测可以用重构项，也可以用 ELBO。ELBO 低表示「在这个生成模型下说不通」。和自编码器一样，阈值来自正常验证集。VAE 的优势是隐空间可以采样和插值；生成图像的锐度通常不如 GAN 和扩散模型，因为它优化的是似然型目标，会倾向平均掉不确定的细节。",
        ],
      },
    ],
    pros: [
      "隐变量有明确的先验和近似后验，可以从先验采样。",
      "ELBO 是似然的下界，训练目标比 GAN 的博弈容易监控。",
      "KL 闭式存在时，不需要额外的判别器。",
    ],
    cons: [
      "下界不是似然本身，模型比较要小心。",
      "容易后验坍缩，或生成过于模糊。",
      "独立维的解码假设很强，像素之间的依赖主要靠 z 来承担。",
    ],
    pitfalls: [
      {
        title: "忘记重参数化，对采样张量直接反传",
        detail: "没有 ε 这条路径时，μ 和 log σ² 只有 KL 的梯度，重构不会塑造编码器。",
      },
      {
        title: "KL 很快变成 0 却不检查重构",
        detail: "损失看起来稳定，是因为两项都小或 KL 被关掉了。分别记录两项。",
      },
    ],
    knobs: [
      { name: "隐变量维度", hint: "大于数据的内在维度时，多余维度会被 KL 关掉。这不一定是错误。" },
      { name: "β", hint: "KL 的权重。坍缩就暂时减小，表示不连续就增大。" },
      { name: "解码分布", hint: "连续用高斯（平方误差），二值用伯努利（交叉熵）。混用会让尺度不可比。" },
    ],
    python: [
      {
        filename: "vae.py",
        caption: "对角高斯后验对标准正态的 KL 用闭式。重构是高斯似然下的平方误差。数据由低维高斯经一个随机矩阵生成。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)

          class VAE(nn.Module):
              def __init__(self, d_in=20, d_h=64, d_z=4):
                  super().__init__()
                  self.enc = nn.Sequential(nn.Linear(d_in, d_h), nn.ReLU())
                  self.mu = nn.Linear(d_h, d_z)
                  self.logvar = nn.Linear(d_h, d_z)
                  self.dec = nn.Sequential(nn.Linear(d_z, d_h), nn.ReLU(), nn.Linear(d_h, d_in))

              def forward(self, x):
                  h = self.enc(x)
                  mu, logvar = self.mu(h), self.logvar(h)
                  std = torch.exp(0.5 * logvar)
                  z = mu + std * torch.randn_like(std)
                  return self.dec(z), mu, logvar

          def elbo_terms(x, recon, mu, logvar):
              recon_loss = nn.functional.mse_loss(recon, x, reduction="none").sum(1).mean()
              kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
              return recon_loss, kl

          w = torch.randn(4, 20)
          def batch(n=128):
              return torch.randn(n, 4) @ w

          model = VAE()
          opt = torch.optim.Adam(model.parameters(), lr=1e-3)
          for _ in range(200):
              x = batch()
              recon, mu, logvar = model(x)
              recon_loss, kl = elbo_terms(x, recon, mu, logvar)
              loss = recon_loss + kl
              opt.zero_grad()
              loss.backward()
              opt.step()
          print("recon", round(float(recon_loss.detach()), 3), "kl", round(float(kl.detach()), 3))
        `),
      },
    ],
    related: ["autoencoder", "gan", "gmm"],
    sources: ["Kingma 与 Welling, Auto-encoding variational Bayes, ICLR, 2014。"],
  },
  {
    id: "gan",
    name: "生成对抗网络",
    nameEn: "Generative Adversarial Network",
    summary: "生成器造样本，判别器分辨真伪，两者交替训练，直到生成样本分不清来源。",
    family: "生成模型",
    tasks: ["generative", "vision"],
    libraries: ["PyTorch"],
    aliases: ["GAN", "对抗生成"],
    principle: [
      {
        title: "一场零和博弈",
        paragraphs: [
          "生成器 G 把噪声 z（通常是标准正态）映射成样本。判别器 D 输出「这是真实数据」的分数。经典目标是：D 最大化正确分类真样本和假样本的对数概率，G 最大化让 D 把假样本当成真的概率。在 D 达到最优时，这个博弈等价于最小化真实分布和生成分布之间的 JS 散度。实际训练中 D 不会在每一步都达到最优，所以这只是一个参照，不是你在日志里直接看到的量。",
          "GAN 不写出似然，也不提供隐变量的后验。它提供的是采样：一次前向就得到一个样本。这和 VAE、扩散的多步或下界目标都不同。",
        ],
        formula: {
          tex: String.raw`\min_G\max_D\ \mathbb{E}_{x}[\log D(x)]+\mathbb{E}_{z}[\log(1-D(G(z)))]`,
          caption: "D 的输出在 (0,1)。实现时用 logits 和带 logits 的二元交叉熵，不要先 sigmoid 再取对数。",
        },
      },
      {
        title: "饱和与模式坍缩",
        paragraphs: [
          "若 G 还很差，D 能轻松拒绝假样本，log(1 − D(G(z))) 在 D 接近 0 时梯度也接近 0，G 学不动。这叫饱和。非饱和损失改成让 G 最大化 log D(G(z))，也就是最小化 −log D(G(z))。早期梯度大得多，是现在的默认。",
          "模式坍缩是 G 只产生少数几种样本，仍然能骗过当前的 D。D 一旦转向，G 又跳到另一种。表现为样本种类突然变少，而某个损失数字可能看起来正常。缓解包括让 D 不要在一步里强太多、用梯度惩罚的 Wasserstein GAN、或在任务里加入重建和多样性约束。没有一种方法保证不坍缩。",
        ],
      },
      {
        title: "怎么判断训练是否健康",
        paragraphs: [
          "两个损失都不是质量的单调指标。D 损失接近 0 通常说明 G 太弱；两者长期稳定在一个平台，也不等于覆盖了所有模式。应直接看样本，并在有真值分布的低维问题上比较均值、方差和模式个数。图像上还要看是否记住了训练集。",
          "示例在二维上混合两个高斯，生成器要覆盖两个团。这比图像小得多，但已经能暴露「只生成其中一个团」的失败。",
        ],
      },
    ],
    pros: [
      "采样是单次前向，不需要似然的归一化常数。",
      "不假设像素独立的解码分布，可以生成锐利样本。",
      "对抗目标可以和其他损失拼在一起做条件生成。",
    ],
    cons: [
      "训练是博弈，不稳定，没有 ELBO 那种单调的界。",
      "模式坍缩时损失不能可靠地报警。",
      "没有现成的密度，异常检测和似然比较都不直接。",
    ],
    pitfalls: [
      {
        title: "先 sigmoid 再 BCE",
        detail: "概率接近 0 或 1 时对数下溢。用 BCEWithLogitsLoss，让判别器输出未归一化的分数。",
      },
      {
        title: "更新生成器时没有挡住判别器的一步",
        detail: "更新 D 时要对 G 的输出 detach，否则一次反传会同时改两边，步子的含义不清。更新 G 时不要 detach。",
      },
    ],
    knobs: [
      { name: "两边的学习率", hint: "D 学得太快就降低它的步长或减少它的更新次数。" },
      { name: "z 的维度", hint: "太小会限制多样性，太大则更难训练。二维玩具用 8 已经够。" },
      { name: "损失形式", hint: "默认用不饱和损失。Wasserstein 距离是另一套目标，不要和 sigmoid BCE 混用。" },
    ],
    python: [
      {
        filename: "gan_2d.py",
        caption: "真实数据是两个高斯团，生成器损失用非饱和形式。更新判别器时假样本要 detach。以这个种子训练 400 步，样本通常倒向一侧：损失仍在 1 附近，不能据此认为两个团都被覆盖。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)

          def real_batch(n):
              centers = torch.tensor([[-1.5, 0.0], [1.5, 0.0]])
              which = torch.randint(0, 2, (n,))
              return centers[which] + 0.15 * torch.randn(n, 2)

          class MLP(nn.Module):
              def __init__(self, d_in, d_out):
                  super().__init__()
                  self.net = nn.Sequential(
                      nn.Linear(d_in, 64), nn.ReLU(),
                      nn.Linear(64, 64), nn.ReLU(),
                      nn.Linear(64, d_out),
                  )

              def forward(self, x):
                  return self.net(x)

          G, D = MLP(8, 2), MLP(2, 1)
          opt_g = torch.optim.Adam(G.parameters(), lr=2e-4)
          opt_d = torch.optim.Adam(D.parameters(), lr=2e-4)
          bce = nn.BCEWithLogitsLoss()

          for step in range(400):
              x = real_batch(128)
              z = torch.randn(128, 8)
              fake = G(z).detach()
              loss_d = bce(D(x), torch.ones(128, 1)) + bce(D(fake), torch.zeros(128, 1))
              opt_d.zero_grad()
              loss_d.backward()
              opt_d.step()

              z = torch.randn(128, 8)
              loss_g = bce(D(G(z)), torch.ones(128, 1))
              opt_g.zero_grad()
              loss_g.backward()
              opt_g.step()

          with torch.no_grad():
              samples = G(torch.randn(256, 8))
          left = int((samples[:, 0] < 0).sum())
          print("loss_d", round(float(loss_d.detach()), 3), "loss_g", round(float(loss_g.detach()), 3))
          print("left", left, "right", int(samples.shape[0] - left))
        `),
      },
    ],
    related: ["diffusion", "vae", "cnn"],
    sources: ["Goodfellow 等, Generative adversarial nets, NeurIPS, 2014。"],
  },
  {
    id: "diffusion",
    name: "扩散模型",
    nameEn: "Diffusion Model",
    summary: "前向逐步加噪直到变成高斯，训练一个网络预测噪声，再沿反过程从噪声采样。",
    family: "生成模型",
    tasks: ["generative", "vision"],
    libraries: ["PyTorch"],
    aliases: ["DDPM", "扩散", "去噪扩散"],
    principle: [
      {
        title: "前向没有可学习参数",
        paragraphs: [
          "选定一组方差 β_t。前向过程把 x_{t-1} 变成更吵的 x_t，均值收缩一点、方差加上 β_t。因为高斯的和仍是高斯，可以直接从 x_0 跳到任意 t：x_t = sqrt(ᾱ_t) x_0 + sqrt(1 − ᾱ_t) ε，其中 α_t = 1 − β_t，ᾱ_t 是 α 的累乘，ε 是标准正态。t 接近 T 时 ᾱ 接近 0，x_T 接近纯噪声。",
          "生成是这条链的反向。真实反向也是高斯，均值依赖于未知的数据分数。DDPM 改为训练网络 ε_θ(x_t, t) 去预测加入的那个噪声。预测准了，反向均值就能写成 x_t 和 ε_θ 的函数。",
        ],
        formula: {
          tex: String.raw`x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \mathcal{L}=\|\epsilon-\epsilon_\theta(x_t,t)\|^2`,
          caption: "训练时随机抽 t 和 ε。这个损失等于在多个噪声尺度上做得分匹配的一个加权形式。",
        },
      },
      {
        title: "采样要走很多步",
        paragraphs: [
          "从 x_T ~ N(0, I) 开始，对 t = T … 1，用 ε_θ 算出反向均值，再加上下一步的噪声（最后一步不加）。步数通常是几百到几千，所以采样比 GAN 的一次前向慢。后面的工作用确定性的 DDIM 或更少的步数做折中，那是采样器的改变，训练目标可以保持不变。",
          "条件生成把类别、文本向量或其他条件拼进 ε_θ。网络仍然预测噪声，条件只是额外输入。指导采样（classifier-free guidance）在有条件和无条件预测之间做差，用来加强条件，不在这页展开公式。",
        ],
        steps: [
          "抽 t 和噪声 ε，按闭式得到 x_t。",
          "网络根据 x_t 和 t 预测 ε，用平方误差训练。",
          "采样时从纯噪声出发，按预测的噪声迭代去噪。",
        ],
      },
      {
        title: "和 GAN、VAE 的取舍",
        paragraphs: [
          "扩散模型覆盖模式通常比 GAN 稳，似然和样本质量也可以分开讨论；代价是采样步数。VAE 有显式隐变量和 ELBO，扩散模型的「隐变量」是整条噪声轨迹，插值方式不同。图像上的具体网络是 U-Net，时间步用嵌入送进各层。示例在一维上把网络做成小 MLP，只保留损失和采样公式。",
        ],
      },
    ],
    pros: [
      "训练目标是稳定的回归，没有对抗博弈。",
      "模式覆盖通常好于早期 GAN。",
      "条件信息可以作为网络输入加进去。",
    ],
    cons: [
      "采样需要多步网络评估，延迟高。",
      "β 的日程和步数影响质量，不是完全免调。",
      "一维例子看不出图像 U-Net 的结构成本。",
    ],
    pitfalls: [
      {
        title: "训练和采样的 β 日程不一致",
        detail: "ᾱ_t 必须和训练时相同。差一个索引，预测的噪声对应错误的噪声水平。",
      },
      {
        title: "忘记把 t 输入网络",
        detail: "同一个 x 在不同噪声尺度上的目标不同。不给 t，网络只能学一个折中。",
      },
    ],
    knobs: [
      { name: "步数 T 与 β", hint: "线性从 1e-4 到 0.02、T = 1000 是 DDPM 的经典日程。玩具例子可以短得多。" },
      { name: "时间嵌入", hint: "不要只把 t/T 拼在输入末尾就以为足够；图像模型用正弦嵌入加到各层。" },
      { name: "采样步数", hint: "少于训练步数时要换采样器（如 DDIM），不能简单隔点跳却仍用 DDPM 方差。" },
    ],
    python: [
      {
        filename: "ddpm_1d.py",
        caption: "一维两团数据上的去噪网络。采样方差用 β_t，最后一步不加噪声。这是教学用的短日程，不是图像模型的默认配置。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          T = 40
          beta = torch.linspace(1e-4, 0.02, T)
          alpha = 1.0 - beta
          alpha_bar = torch.cumprod(alpha, dim=0)

          def q_sample(x0, t, eps):
              ab = alpha_bar[t].unsqueeze(1)
              return ab.sqrt() * x0 + (1.0 - ab).sqrt() * eps

          class Denoiser(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

              def forward(self, x_t, t):
                  inp = torch.cat([x_t, t.float().unsqueeze(1) / T], dim=1)
                  return self.net(inp)

          def real_batch(n):
              sign = torch.randint(0, 2, (n, 1)).float() * 2 - 1
              return sign + 0.1 * torch.randn(n, 1)

          model = Denoiser()
          opt = torch.optim.Adam(model.parameters(), lr=1e-3)
          for _ in range(300):
              x0 = real_batch(128)
              t = torch.randint(0, T, (128,))
              eps = torch.randn_like(x0)
              pred = model(q_sample(x0, t, eps), t)
              loss = nn.functional.mse_loss(pred, eps)
              opt.zero_grad()
              loss.backward()
              opt.step()

          @torch.no_grad()
          def sample(n=256):
              x = torch.randn(n, 1)
              for t_int in reversed(range(T)):
                  tt = torch.full((n,), t_int)
                  eps_hat = model(x, tt)
                  ab, a, b = alpha_bar[t_int], alpha[t_int], beta[t_int]
                  mean = (1.0 / a.sqrt()) * (x - b / (1.0 - ab).sqrt() * eps_hat)
                  x = mean if t_int == 0 else mean + b.sqrt() * torch.randn_like(x)
              return x

          samples = sample()
          print("loss", round(float(loss.detach()), 3), "frac positive", round(float((samples > 0).float().mean()), 3))
        `),
      },
    ],
    related: ["gan", "vae", "gpt"],
    sources: [
      "Ho、Jain、Abbeel, Denoising diffusion probabilistic models, NeurIPS, 2020。",
      "更早的扩散概率模型见 Sohl-Dickstein 等, ICML, 2015。",
    ],
  },
  {
    id: "simclr",
    name: "对比学习 SimCLR",
    nameEn: "Contrastive Learning (SimCLR)",
    summary: "把同一样本的两种增强当成正对，用批内其他样本当负对，让表示不依赖增强所破坏的因素。",
    family: "表示学习",
    tasks: ["representation", "vision"],
    libraries: ["PyTorch"],
    aliases: ["SimCLR", "对比学习", "NT-Xent", "自监督"],
    principle: [
      {
        title: "代理任务来自增强",
        paragraphs: [
          "没有类别标签时，需要一个自己能构造的目标。SimCLR 对同一张图做两次随机增强，得到两个视图。编码器 f 后面接一个投影头 g（通常是小的 MLP）。对比损失做在 z = g(f(x)) 上，而不是直接做在 f 的输出上。下游使用时丢掉 g，只用 f。投影头让对比任务可以丢掉一些信息，同时编码器仍保留它们——这是论文里的经验，不是定理。",
          "增强定义了「什么应当被忽略」。颜色抖动强，表示就少依赖颜色；若下游任务恰恰是判断颜色，这种增强是有害的。裁剪则鼓励对局部位置不敏感。先写下游真正需要的不变性，再选增强。",
        ],
      },
      {
        title: "NT-Xent",
        paragraphs: [
          "一批 N 张图产生 2N 个视图。把它们的投影向量 L2 归一化，相似度是点积除以温度 τ。对视图 i，正样本是它的另一个视图，其余 2N − 2 个是负样本。损失是一个 (2N − 1) 类的交叉熵：分子是正对的 exp(sim / τ)，分母是除自己以外所有视图。温度越低，分布越集中在最难的负样本上。",
          "负样本来自同一批。批越小，负样本越少，任务越容易靠浅层捷径完成。SimCLR 因此使用很大的批。MoCo 用队列保存过去的表示来提供负样本，不必一批里放几万张图。两者的损失思想相同，工程不同。",
        ],
        formula: {
          tex: String.raw`\ell_{i,j}=-\log\frac{\exp(\mathrm{sim}(z_i,z_j)/\tau)}{\sum_{k\neq i}\exp(\mathrm{sim}(z_i,z_k)/\tau)}`,
          caption: "sim 是归一化向量的点积。(i, j) 是同一图像的两个视图。",
        },
      },
      {
        title: "线性探测",
        paragraphs: [
          "训练结束后冻住编码器，在表示上只训练一个线性分类器，用标注数据。这衡量的是表示是否已经线性可分，避免微调所有参数把评估和「又学了一遍标签」混在一起。微调通常精度更高，但不能单独用来比较表示。",
          "示例不读图像。它把同一个低维信号加上两种噪声当成两个视图，投影头是线性层，损失是 NT-Xent。图像上你要替换的是视图的来源（裁剪、颜色、模糊），不是这个损失。",
        ],
      },
    ],
    pros: [
      "不需要类别标签就能利用大量图像。",
      "损失是标准交叉熵，实现短，温度的作用明确。",
      "线性探测把表示质量和下游分类器分开。",
    ],
    cons: [
      "负样本依赖大批量或记忆队列，显存和工程成本高。",
      "增强与下游冲突时，表示会主动丢掉有用信息。",
      "对比损失不重建输入，不能当成生成模型。",
    ],
    pitfalls: [
      {
        title: "把正对也排除出分母",
        detail: "分母包含正对，只排除自己。排除正对后，交叉熵的含义就变了。",
      },
      {
        title: "忘记归一化或把温度设成 1 却不调",
        detail: "不归一化时点积的尺度和向量长度绑在一起，温度失去作用。τ 常在 0.1 到 0.5。",
      },
      {
        title: "下游用投影头而不是编码器",
        detail: "SimCLR 的经验是 g(f(x)) 比 f(x) 更不适合线性探测。先确认你导出的是哪一个张量。",
      },
    ],
    knobs: [
      { name: "温度 τ", hint: "越低越关注困难负样本，也越容易数值上过尖。" },
      { name: "批量大小", hint: "负样本的来源。变小时应考虑队列或更强的增强，而不是只加学习率。" },
      { name: "增强组合", hint: "和下游任务对齐。这是模型定义的一部分。" },
    ],
    python: [
      {
        filename: "nt_xent.py",
        caption: "两个视图是同一信号加不同噪声。损失应低于随机配对的水平（大约 log(2N-1)）。图像实验要把 make_views 换成增强。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn
          import torch.nn.functional as F

          torch.manual_seed(0)

          def nt_xent(z1, z2, tau=0.2):
              z1 = F.normalize(z1, dim=1)
              z2 = F.normalize(z2, dim=1)
              n = z1.size(0)
              z = torch.cat([z1, z2], dim=0)
              logits = z @ z.T / tau
              logits = logits.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), -1e9)
              target = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
              return F.cross_entropy(logits, target)

          signal = torch.randn(64, 16)
          view1 = signal + 0.05 * torch.randn_like(signal)
          view2 = signal + 0.05 * torch.randn_like(signal)
          head = nn.Linear(16, 8)
          opt = torch.optim.Adam(head.parameters(), lr=1e-2)
          for _ in range(100):
              loss = nt_xent(head(view1), head(view2))
              opt.zero_grad()
              loss.backward()
              opt.step()
          with torch.no_grad():
              z1 = F.normalize(head(view1), dim=1)
              z2 = F.normalize(head(view2), dim=1)
              pos = (z1 * z2).sum(1).mean()
          print("loss", round(float(loss.detach()), 3), "mean positive cosine", round(float(pos), 3))
        `),
      },
    ],
    related: ["autoencoder", "bert", "cnn"],
    sources: ["Chen 等, A simple framework for contrastive learning of visual representations (SimCLR), ICML, 2020。"],
  },
];
