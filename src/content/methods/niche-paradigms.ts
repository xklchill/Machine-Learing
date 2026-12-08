import type { Method } from "../types";
import { code } from "../text";

export const paradigmMethods: Method[] = [
  {
    id: "distillation",
    name: "知识蒸馏",
    nameEn: "Knowledge Distillation",
    summary: "让小模型去拟合大模型的软概率，而不只是拟合硬标签，从而把暗知识传下去。",
    family: "模型压缩",
    tasks: ["classification", "representation"],
    libraries: ["PyTorch"],
    aliases: ["蒸馏", "distillation", "教师学生"],
    principle: [
      {
        title: "软标签比硬标签信息多",
        paragraphs: [
          "硬标签只说正确答案是哪一类。教师模型的 softmax 还说「第二像哪一类」。这些相对概率是暗知识。学生的损失是两部分：对硬标签的交叉熵，以及对教师软概率的交叉熵。温度 T 先把教师和学生的 logits 除以 T 再 softmax，分布变软，类别之间的细差别不会被峰值淹没。对学生的软损失要乘上 T 的平方，否则温度一高梯度就消失。",
          "教师必须比学生强，或者至少错误方式和学生不同。教师自己很差时，蒸馏只是在复制错误。学生架构可以完全不同，重要的是它容量更小、部署更便宜。",
        ],
        formula: {
          tex: String.raw`L=(1-\lambda)L_{\mathrm{hard}}+\lambda T^2\,\mathrm{KL}(p_T^{\mathrm{teacher}}\|p_T^{\mathrm{student}})`,
          caption: "p_T 是温度 T 下的 softmax。T² 补偿软化之后梯度变小。",
        },
      },
      {
        title: "数据可以没有标签",
        paragraphs: [
          "软目标来自教师，所以无标签数据也能蒸馏，只要教师能在这些输入上给出分布。这和伪标签相近，但目标是整份分布而不是一个硬类别。若学生只在教师已经非常自信的样本上学习，软标签又变回硬标签，蒸馏的收益消失。",
          "中间层蒸馏还要求学生的某一层对齐教师的特征，通常加一个线性映射对齐维度。特征对齐有时比软标签更有效，也更容易对齐错层。",
        ],
      },
      {
        title: "评估看的是学生",
        paragraphs: [
          "报告学生在真实标签上的准确率或对数损失，不要报告它和教师的一致率。一致率高可能只是师生一起错。温度和软硬损失的权重用验证集选。推理时把温度设回 1，否则概率过软，阈值和校准都会变。",
        ],
      },
    ],
    pros: ["小模型能学到类间关系，而不只是 one-hot。", "可以利用无标签数据上的教师输出。", "部署成本由学生决定，教师只在训练时出现。"],
    cons: ["教师差则学生跟着差。", "温度和损失权重要调。", "学生容量太小时代价是拟合不了软目标。"],
    pitfalls: [
      { title: "软损失忘记乘 T 的平方", detail: "温度升高时梯度变小，学生几乎只受硬标签影响，蒸馏没有发生。" },
      { title: "推理时仍使用训练温度", detail: "分布过软，决策阈值和校准都变了。推理用温度 1。" },
    ],
    knobs: [
      { name: "温度", hint: "常用 2 到 20。过高则所有类接近均匀。" },
      { name: "lambda", hint: "软硬损失的比例。标签噪声大时可以更相信教师。" },
    ],
    python: [
      {
        filename: "distill.py",
        caption: "教师是固定的软分布，学生用温度 4 去拟合，并加上硬标签损失。推理时不再除以温度。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          student = nn.Linear(6, 3)
          opt = torch.optim.Adam(student.parameters(), lr=0.05)
          x = torch.randn(32, 6)
          y = torch.randint(0, 3, (32,))
          with torch.no_grad():
              teacher_logits = torch.randn(32, 3)
          T = 4.0
          for _ in range(30):
              logits = student(x)
              hard = nn.functional.cross_entropy(logits, y)
              soft = nn.functional.kl_div(
                  nn.functional.log_softmax(logits / T, dim=1),
                  nn.functional.softmax(teacher_logits / T, dim=1),
                  reduction="batchmean",
              )
              loss = 0.5 * hard + 0.5 * (T * T) * soft
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["mlp", "self-training", "maml"],
    sources: ["Hinton、Vinyals、Dean, Distilling the knowledge in a neural network, 2015。"],
  },
  {
    id: "maml",
    name: "模型无关元学习",
    nameEn: "MAML",
    summary: "寻找一组初始参数，使它在新任务上只做几步梯度更新就能拟合。",
    family: "元学习",
    tasks: ["representation", "regression"],
    libraries: ["PyTorch"],
    aliases: ["MAML", "元学习", "meta-learning"],
    principle: [
      {
        title: "初始化本身是被优化的对象",
        paragraphs: [
          "普通训练找的是在一个任务上损失低的参数。元学习面对的是一分布的任务：每个任务只有很少的样本。MAML 的内循环在某个任务的支持集上走几步梯度，得到适应后的参数；外循环看这些适应后的参数在该任务的查询集上损失高不高，并把梯度传回初始参数。于是初始值处于「往哪边都能快速走」的位置。",
          "外循环要穿过内循环的梯度，也就是二阶导。一阶近似（FOMAML）在外循环里把适应后的参数当成常数对内循环的雅可比，省算力，也丢掉一部分曲率信息。步数很少时两者常常接近。",
        ],
      },
      {
        title: "任务分布决定能迁移什么",
        paragraphs: [
          "若元训练的任务都是正弦波回归，初始值会变得容易拟合新的正弦，不会因此学会图像分类。任务必须在你关心的变化维度上多样：新的振幅和相位，而不是同一个函数的重复抽样。支持集和查询集要分开，否则元学习只是在背支持集。",
          "内循环学习率是敏感超参。太大，几步就离开好的初始化；太小，适应没有发生，外循环退化为多任务学习。",
        ],
      },
      {
        title: "和微调、多任务的差别",
        paragraphs: [
          "多任务学习同时降低所有任务的损失，得到的参数在这些任务上直接好用，但不保证对新任务一步就能好。微调从一个已经训完的模型开始，不优化「能多快适应」。MAML 贵在二阶梯度和大量任务。数据若只是一个任务的不同子集，用不上这套结构。",
        ],
      },
    ],
    pros: ["明确优化少样本适应速度。", "不绑定具体模型，只要损失可导。", "一阶近似能显著降低成本。"],
    cons: ["二阶梯度贵，内存随内循环步数增长。", "任务分布设计错了就迁移错能力。", "内循环学习率敏感。"],
    pitfalls: [
      { title: "支持集和查询集是同一批点", detail: "外循环奖励的是记住支持集，不是快速泛化。必须划分开。" },
      { title: "元测试任务超出元训练的分布", detail: "在正弦上元训练、在不连续函数上元测试，快速适应不会出现。" },
    ],
    knobs: [
      { name: "内循环步数与学习率", hint: "一步到五步。学习率通常比外循环大。" },
      { name: "任务批量", hint: "每步元更新包含的任务数。太少则外循环梯度方差大。" },
    ],
    python: [
      {
        filename: "maml_sine.py",
        caption: "每个任务是不同振幅和相位的正弦。内循环在支持集上走一步，外循环用查询集。演示二阶梯度能回传到初始参数。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          net = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
          meta_opt = torch.optim.Adam(net.parameters(), lr=1e-3)
          inner_lr = 0.02

          def batch(amp, phase, n=10):
              x = torch.empty(n, 1).uniform_(-3, 3)
              y = amp * torch.sin(x + phase)
              return x, y

          for _ in range(20):
              meta_opt.zero_grad()
              loss_q = 0.0
              for _task in range(4):
                  amp = 0.5 + torch.rand(())
                  phase = torch.rand(()) * 3
                  x_s, y_s = batch(amp, phase)
                  pred_s = net(x_s)
                  loss_s = (pred_s - y_s).pow(2).mean()
                  grads = torch.autograd.grad(loss_s, list(net.parameters()), create_graph=True)
                  adapted = [p - inner_lr * g for p, g in zip(net.parameters(), grads)]
                  x_q, y_q = batch(amp, phase)
                  h = torch.tanh(x_q @ adapted[0].T + adapted[1])
                  pred_q = h @ adapted[2].T + adapted[3]
                  loss_q = loss_q + (pred_q - y_q).pow(2).mean()
              (loss_q / 4).backward()
              meta_opt.step()
          print(round(float(loss_q.detach() / 4), 3))
        `),
      },
    ],
    related: ["multitask", "mlp", "distillation"],
    sources: ["Finn、Abbeel、Levine, Model-agnostic meta-learning for fast adaptation of deep networks, ICML, 2017。"],
  },
  {
    id: "multitask",
    name: "多任务学习",
    nameEn: "Multi-Task Learning",
    summary: "多个相关任务共享表示、各自保留输出头，用任务之间的共性当归纳偏置。",
    family: "学习范式",
    tasks: ["representation", "classification", "regression"],
    libraries: ["PyTorch"],
    aliases: ["多任务", "multi-task", "共享底层"],
    principle: [
      {
        title: "共享什么、分开什么",
        paragraphs: [
          "硬共享是底层网络共用，每个任务一个头。任务相关时，共享层看到更多样本，表示更稳；任务互相打架时，共享层会被拉向妥协，两个任务都变差，这叫负迁移。软共享给每个任务自己的网络，再用正则让参数或表示接近，冲突时可以分开。",
          "损失尺度不同不能直接相加。回归的均方误差和分类的交叉熵数值差几个数量级时，大的那个占满梯度。要按不确定性加权、按梯度大小归一化，或先分别标准化损失。权重是超参，要用各任务的验证指标一起看，不是把训练损失加总降到最低。",
        ],
      },
      {
        title: "采样决定谁被学到",
        paragraphs: [
          "若一个批里 99% 是任务 A，任务 B 的头几乎没有梯度。按任务均衡采样，或按损失下降的慢快调整采样率。标签缺失也常见：一个样本只有其中一个任务的标签，损失只加有标签的头，不要把缺失标签当成零。",
          "评估每个任务单独报告。平均准确率会被容易的任务抬高。和单任务基线比，才能看出共享是帮助还是伤害。",
        ],
      },
      {
        title: "和元学习的边界",
        paragraphs: [
          "多任务学习假设这些任务在训练时都在，目标是它们一起变好。对新任务的快速适应不是它的目标。若新任务不断到来且每个只有几个样本，看元学习；若就是固定的几个输出，多任务够用。",
        ],
      },
    ],
    pros: ["相关任务共享样本，减轻过拟合。", "一次前向得到多个预测，部署便宜。", "辅助任务有时能把主任务带起来。"],
    cons: ["负迁移时不如分开训练。", "损失尺度和采样比结构更常决定结果。", "一个头的标签噪声会污染共享层。"],
    pitfalls: [
      { title: "把不同量纲的损失直接相加", detail: "先看各损失的数值和梯度范数。差一个数量级时，小的任务等于没训练。" },
      { title: "缺失标签填零仍参与损失", detail: "零会被当成真实目标。用掩码丢掉没有标签的头。" },
    ],
    knobs: [
      { name: "损失权重", hint: "从让各任务梯度同量级开始，再用验证集微调。" },
      { name: "共享到哪一层", hint: "任务差异大时只共享底层。差异小可以共享到倒数第二层。" },
    ],
    python: [
      {
        filename: "multitask.py",
        caption: "共享躯干，一个分类头、一个回归头。回归标签缺失时不要把对应损失加上。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          trunk = nn.Sequential(nn.Linear(5, 16), nn.ReLU())
          clf = nn.Linear(16, 2)
          reg = nn.Linear(16, 1)
          opt = torch.optim.Adam(list(trunk.parameters()) + list(clf.parameters()) + list(reg.parameters()), lr=1e-2)
          x = torch.randn(32, 5)
          y_cls = torch.randint(0, 2, (32,))
          y_reg = torch.randn(32, 1)
          for _ in range(30):
              h = trunk(x)
              loss = nn.functional.cross_entropy(clf(h), y_cls) + 0.1 * (reg(h) - y_reg).pow(2).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["maml", "mlp", "distillation"],
    sources: ["Caruana, Multitask learning, Machine Learning, 1997。"],
  },
  {
    id: "ewc",
    name: "弹性权重巩固",
    nameEn: "Elastic Weight Consolidation",
    summary: "用费舍尔信息衡量旧任务依赖哪些参数，并惩罚这些参数在新任务上被改动。",
    family: "持续学习",
    tasks: ["representation", "classification"],
    libraries: ["PyTorch"],
    aliases: ["EWC", "持续学习", "灾难性遗忘", "continual learning"],
    principle: [
      {
        title: "遗忘来自同一组参数被覆盖",
        paragraphs: [
          "神经网络按顺序学任务时，后一个任务的梯度会把前一个任务用到的权重改掉，旧任务准确率崩掉，这叫灾难性遗忘。弹性权重巩固在旧任务结束时估计每个参数对旧损失的重要程度，用费舍尔信息的对角近似。新任务的损失加上一项：重要的参数离旧值越远，罚得越重。不重要的参数仍可以大幅修改，用来容纳新任务。",
          "费舍尔对角是梯度平方的期望，在旧任务的数据上估计。它不是损失曲面的全部曲率，只是一个可计算的代理。多个旧任务时，可以把各自的费舍尔和锚点累加起来。",
        ],
        formula: {
          tex: String.raw`L=L_{\mathrm{new}}+\frac{\lambda}{2}\sum_i F_i(\theta_i-\theta_i^{\mathrm{old}})^2`,
          caption: "F_i 大的参数被钉在旧任务结束时的值附近。λ 是旧与新的权衡。",
        },
      },
      {
        title: "它保不住没有写进惩罚的东西",
        paragraphs: [
          "若费舍尔在错误的数据上估计，重要的参数看起来不重要，惩罚形同虚设。若 λ 太大，新任务学不会；太小则和普通微调一样遗忘。EWC 也不增加容量：两个任务若需要同一参数朝相反方向走，惩罚只能折中，两个都变差。",
          "回放旧样本是另一条路线，通常更强，也需要存储。EWC 的价值是不能存旧数据时，仍有一个只依赖参数统计的约束。",
        ],
      },
      {
        title: "评估要回到旧任务",
        paragraphs: [
          "只报新任务准确率会掩盖遗忘。每个任务结束时，都回到之前所有任务的测试集上再测一次。平均准确率和遗忘量（旧任务掉了多少）一起看。估计费舍尔信息的数据必须来自旧任务的训练集，不能用任何测试集。",
        ],
      },
    ],
    pros: ["不需要保存旧数据，只保存参数锚点和费舍尔对角。", "重要参数和可塑参数被区分开。", "实现是损失上的一个二次项。"],
    cons: ["对角近似很粗，任务差异大时不够。", "λ 敏感。", "不增加模型容量，根本冲突的任务无法同时完美。"],
    pitfalls: [
      { title: "在新任务数据上估计旧任务的费舍尔", detail: "重要度必须来自旧任务的损失梯度。用新数据会保护错参数。" },
      { title: "只监控新任务损失", detail: "新损失下降的同时旧任务可能已经忘光。每个阶段都回测旧任务。" },
    ],
    knobs: [
      { name: "lambda", hint: "惩罚强度。从很小加到旧任务准确率不再掉、新任务还能学。" },
      { name: "估计费舍尔的样本数", hint: "太少则对角噪声大。用旧任务的一个子集即可，不必全量。" },
    ],
    python: [
      {
        filename: "ewc.py",
        caption: "先在任务 A 上训练并记下参数与梯度平方，再在任务 B 的损失上加上二次惩罚。费舍尔这里用一个批次近似。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          model = nn.Linear(4, 2)
          opt = torch.optim.SGD(model.parameters(), lr=0.05)
          x_a, y_a = torch.randn(40, 4), torch.randint(0, 2, (40,))
          for _ in range(20):
              loss = nn.functional.cross_entropy(model(x_a), y_a)
              opt.zero_grad()
              loss.backward()
              opt.step()
          anchor = [p.detach().clone() for p in model.parameters()]
          opt.zero_grad()
          loss_a = nn.functional.cross_entropy(model(x_a), y_a)
          loss_a.backward()
          fisher = [p.grad.detach() ** 2 for p in model.parameters()]
          x_b, y_b = torch.randn(40, 4), torch.randint(0, 2, (40,))
          opt = torch.optim.SGD(model.parameters(), lr=0.05)
          for _ in range(20):
              loss_b = nn.functional.cross_entropy(model(x_b), y_b)
              penalty = sum((f * (p - a).pow(2)).sum() for p, a, f in zip(model.parameters(), anchor, fisher))
              loss = loss_b + 10.0 * penalty
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["multitask", "mlp", "distillation"],
    sources: ["Kirkpatrick 等, Overcoming catastrophic forgetting in neural networks, PNAS, 2017。"],
  },
  {
    id: "causal-inference",
    name: "因果推断",
    nameEn: "Causal Inference",
    summary: "区分观察下的相关和干预后的效应，用图或潜在结果把混淆从效应里分开。",
    family: "因果",
    tasks: ["probabilistic", "regression"],
    libraries: ["NumPy"],
    aliases: ["因果", "do-calculus", "潜在结果", "uplift", "DoWhy"],
    principle: [
      {
        title: "条件概率不是干预",
        paragraphs: [
          "P(康复 | 吃药) 把「会主动吃药的人」和药的作用混在一起。干预 P(康复 | do(吃药)) 问的是强迫吃药后康复率变成多少。在因果图里，do 把指向「吃药」的箭头砍掉，再设它的值。后门准则说：若一组变量 Z 挡住了所有从处理指向结果、且含有一条指向处理的箭头的路径，同时 Z 不含处理的后代，则可以用 Z 做调整，从观测数据算出干预效应。",
          "潜在结果用 Y(1)、Y(0) 表示同一个人吃药和不吃药的结果，个体效应是两者之差，但一个人只能被观测到其中一个。平均处理效应是这个差的期望。随机试验使处理与潜在结果独立，两组均值之差就是效应。没有随机时，要靠可忽略性：在观察到的混淆变量条件下，处理像随机的。",
        ],
        formula: {
          tex: String.raw`P(y\mid\mathrm{do}(x))=\sum_z P(y\mid x,z)\,P(z)`,
          caption: "后门调整。Z 必须满足后门准则，不是把所有变量都放进回归。",
        },
      },
      {
        title: "调整集选错就会更偏",
        paragraphs: [
          "把处理的后代（中介或对撞）放进回归，会挡住一部分真实效应，或打开对撞偏倚。只控制混淆。图不知道时，没有任何回归软件能自动保证这一点。DoWhy 一类工具把「假设的图、识别、估计、反驳」拆开，强迫你写出假设，而不是只吐一个系数。",
          "提升模型（uplift）估计的是「被干预相对于不被干预，这个人的结果差多少」，用于决定对谁做动作。它仍依赖处理分配的假设，不是一个普通的二分类器。把「是否转化」当标签直接训练，学到的是谁本来就会转化。",
        ],
      },
      {
        title: "估计之后要反驳",
        paragraphs: [
          "换一个调整集、加一个安慰剂处理、把数据随机打乱处理标签，效应若几乎不变或安慰剂也显著，识别就站不住。这些检查不能证明因果，但能推翻明显错误的估计。下面的例子用已知的图做后门调整，对照不调整时的混杂偏差。",
        ],
      },
    ],
    pros: ["把干预和观察写成不同的量，避免把相关当成效。", "后门和前门给出可计算的识别公式。", "反驳检验能发现一批错误估计。"],
    cons: ["识别依赖你画对的图或可忽略性，数据本身证明不了。", "调整集会选错，错了比不调整更偏。", "个体效应在原则上不可同时观测。"],
    pitfalls: [
      { title: "把所有变量放进回归叫控制混淆", detail: "中介和对撞不该控制。先写谁影响处理、谁影响结果、谁是结果之后才发生的。" },
      { title: "用预测模型的特征重要度谈因果", detail: "预测强的变量可能是对撞或共同结果。重要度不是效应。" },
    ],
    knobs: [
      { name: "调整集", hint: "按后门准则选，尽量小，且不含处理的后代。" },
      { name: "估计器", hint: "结果回归、逆概率加权或双稳健。双稳健允许其中一个模型轻度错。" },
    ],
    python: [
      {
        filename: "backdoor.py",
        caption: "Z 同时影响处理和结果。朴素的组间均值差是混杂后的相关；按 Z 分层再按 P(Z) 加权才是干预效应。pip install dowhy 可把同一假设写成图。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          n = 4000
          z = rng.integers(0, 2, size=n)
          p_treat = np.where(z == 1, 0.8, 0.2)
          t = rng.random(n) < p_treat
          y = 0.5 * t + 1.5 * z + rng.normal(scale=0.1, size=n)
          naive = y[t].mean() - y[~t].mean()
          adjusted = 0.0
          for value, prob in ((0, 1 - z.mean()), (1, z.mean())):
              mask = z == value
              adjusted += prob * (y[mask & t].mean() - y[mask & ~t].mean())
          print("naive", round(float(naive), 3), "adjusted", round(float(adjusted), 3))
        `),
      },
    ],
    related: ["bayesian-network", "linear-regression", "logistic-regression"],
    sources: ["Pearl, Causality, 2009。潜在结果见 Imbens 与 Rubin, Causal Inference for Statistics, Social, and Biomedical Sciences, 2015。"],
  },
  {
    id: "pinn",
    name: "物理信息神经网络",
    nameEn: "Physics-Informed Neural Network",
    summary: "把微分方程残差和数据误差一起放进损失，用自动微分计算对输入坐标的导数。",
    family: "科学机器学习",
    tasks: ["regression"],
    libraries: ["PyTorch"],
    aliases: ["PINN", "物理信息", "Neural ODE"],
    principle: [
      {
        title: "网络的输入是坐标",
        paragraphs: [
          "普通网络学的是样本到标签。物理信息网络的输入是时间或空间坐标 t，输出是解 u(t)。数据损失让 u 贴近测到的点。物理损失在一批配点上计算微分方程残差，例如 du/dt + u 应为 0。导数由自动微分对输入 t 求得，不是对参数的那种反向传播导数混用。两部分加权相加。",
          "神经常微分方程把隐藏状态的变化率写成网络，用 ODE 求解器积分。它适合连续深度和不规则时间点，计算成本在求解器里。PINN 不调用求解器，而是惩罚残差，更直接，也更依赖损失权重和配点分布。",
        ],
        formula: {
          tex: String.raw`L=L_{\mathrm{data}}+\lambda\,\mathbb{E}_t\big[\mathcal{N}(u_\theta)(t)\big]^2`,
          caption: "N 是微分算子。边界和初值条件是附加的数据项或单独的损失。",
        },
      },
      {
        title: "刚度和配点",
        paragraphs: [
          "残差在定义域上不是均匀难。配点若只落在平滑区，激波或边界层处的方程可以完全不成立而损失仍然小。要在残差大的地方加密配点，或用自适应采样。λ 太大，网络会忽略稀疏的观测；太小，解只是插值，离开数据点就违反方程。",
          "多尺度和高频解有训练上的谱偏差：网络先拟合低频。对输入做傅里叶特征，或课程式地先学简单区间，是常见对策。",
        ],
      },
      {
        title: "它不替代数值求解器的地方",
        paragraphs: [
          "网格求解器有收敛阶和误差估计。PINN 在低维、反问题（方程里有未知参数要和场一起估）上很方便，因为参数就是网络的一部分。高维复杂几何、需要严格误差界时，不要用一个没有残差证书的网络替换求解器。先看配点上的残差分布，而不是只看训练损失。",
        ],
      },
    ],
    pros: ["方程和数据放在同一个优化里，适合反问题。", "不需要网格，配点可以不规则。", "自动微分给出精确的图导数，而不是差分。"],
    cons: ["损失权重和配点分布决定解是否真的满足方程。", "高频和刚性方程难训练。", "没有传统求解器那种一般的误差界。"],
    pitfalls: [
      { title: "对参数求导却当成对时间求导", detail: "create_graph=True 的自动微分要作用在输入坐标上。对参数的 grad 不是 du/dt。" },
      { title: "只在训练配点上报告残差", detail: "在没参与优化的配点上再算一遍残差，否则只是拟合了采样位置。" },
    ],
    knobs: [
      { name: "lambda", hint: "物理项权重。数据很少时可以大于 1，但要看数据拟合是否被牺牲。" },
      { name: "配点个数与分布", hint: "覆盖边界和变化快的区域。训练中按残差重采样。" },
    ],
    python: [
      {
        filename: "pinn_ode.py",
        caption: "学习 u(t) = exp(-t)，方程是 du/dt + u = 0，并锚住 u(0) = 1。导数对输入 t 计算。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          net = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))
          opt = torch.optim.Adam(net.parameters(), lr=1e-3)
          for _ in range(200):
              t = torch.rand(64, 1, requires_grad=True)
              u = net(t)
              du = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
              residual = (du + u).pow(2).mean()
              u0 = net(torch.zeros(1, 1))
              loss = residual + (u0 - 1).pow(2).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 4), "u(0)", round(float(u0.detach()), 3))
        `),
      },
    ],
    related: ["mlp", "symbolic-regression"],
    sources: ["Raissi、Perdikaris、Karniadakis, Physics-informed neural networks, Journal of Computational Physics, 2019。Neural ODE：Chen 等, NeurIPS, 2018。"],
  },
  {
    id: "elm",
    name: "极限学习机",
    nameEn: "Extreme Learning Machine",
    summary: "隐藏层权重随机固定，只对输出层做一次最小二乘，从而避免迭代反向传播。",
    family: "前馈网络",
    tasks: ["classification", "regression"],
    libraries: ["NumPy"],
    aliases: ["ELM", "极限学习机"],
    principle: [
      {
        title: "只训练最后一层",
        paragraphs: [
          "单隐层网络若隐藏权重也用梯度学习，就是普通的反向传播。极限学习机把输入到隐藏层的权重和偏置随机抽好后冻结，隐藏层输出 H 是固定的非线性特征。输出权重用最小二乘一次解出：β = H⁺ Y。隐藏单元用 tanh 或 sigmoid，单元数通常远大于特征数，最小二乘要带正则，否则会把噪声也拟合进 β。",
          "随机特征能逼近一类函数，这是理论和实践都讨论过的：随机傅里叶特征、随机厨房水槽和 ELM 是近亲。它的速度来自没有迭代。它没有隐藏层的表示学习，特征好不好全看随机抽得是否覆盖了需要的频率。",
        ],
        formula: {
          tex: String.raw`H=\tanh(XW+b),\qquad \beta=\arg\min\|H\beta-Y\|^2+\lambda\|\beta\|^2`,
          caption: "W 和 b 随机且固定。岭回归形式的输出层避免 H 病态。",
        },
      },
      {
        title: "宽度代替深度和优化",
        paragraphs: [
          "单元越多，随机特征越可能碰上有用方向，也越容易过拟合，正则必须跟着加。多次抽随机权重，验证误差会有方差，报告时应平均几次或固定种子。它不适合需要层次特征的图像，原始像素上的随机投影远不如卷积。",
          "分类可以把类别做成 ±1 或多列指示，再用最大输出当类别。这不是概率。要概率还得另做校准。",
        ],
      },
      {
        title: "什么时候用得上",
        paragraphs: [
          "表格、宽度可以很大、又希望训练可复现地在一次线性代数里结束时，ELM 是一个基线。若梯度提升或岭回归已经够好，ELM 不会因为名字里有「极限」就更强。它赢在实现短和训练快，不赢在自动特征。",
        ],
      },
    ],
    pros: ["没有迭代优化，训练是一次线性求解。", "随机非线性特征能拟合非线性回归。", "实现短，便于做基线。"],
    cons: ["隐藏层不学习，宽度要很大才稳。", "对随机种子敏感。", "图像和序列上不如有结构的网络。"],
    pitfalls: [
      { title: "隐藏层不加正则", detail: "单元数大于样本数时最小二乘完美拟合训练噪声。用岭回归求解 β。" },
      { title: "输入不缩放就抽标准正态权重", detail: "特征数值很大时，tanh 全部饱和，H 变成常数。先标准化。" },
    ],
    knobs: [
      { name: "隐藏单元数", hint: "从几十试到几百，和正则一起用验证误差选。" },
      { name: "lambda", hint: "输出层的岭惩罚。单元越多越需要它。" },
    ],
    python: [
      {
        filename: "elm.py",
        caption: "随机隐藏层加岭回归输出。分类可把 y 换成 ±1 的指示矩阵。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          X = rng.normal(size=(200, 3))
          y = np.sin(X[:, 0]) + 0.3 * X[:, 1]
          W = rng.normal(size=(3, 50))
          b = rng.normal(size=(50,))
          H = np.tanh(X @ W + b)
          lam = 1e-2
          beta = np.linalg.solve(H.T @ H + lam * np.eye(50), H.T @ y)
          pred = H @ beta
          print("train MSE", round(float(np.mean((pred - y) ** 2)), 4))
        `),
      },
    ],
    related: ["mlp", "ridge", "echo-state"],
    sources: ["Huang、Zhu、Siew, Extreme learning machine: theory and applications, Neurocomputing, 2006。"],
  },
  {
    id: "echo-state",
    name: "回声状态网络",
    nameEn: "Echo State Network",
    summary: "用一个随机、固定的循环水库把历史搅成高维状态，只训练读出层。",
    family: "储备计算",
    tasks: ["timeseries", "regression"],
    libraries: ["NumPy"],
    aliases: ["ESN", "回声状态", "水库计算", "reservoir computing"],
    principle: [
      {
        title: "动力系统当固定的特征",
        paragraphs: [
          "水库是一个大的循环层，权重随机生成后不再训练。输入每一步把状态推进去：s_t = tanh(W_res s_{t-1} + W_in x_t)。谱半径把 W_res 缩放，使状态既能记住一段时间、又不至于发散，这就是回声状态性质的实用控制。读出层是从 s_t 到目标的线性回归，通常带岭惩罚。",
          "和训练循环网络相比，这里没有沿时间的反向传播。能记住多久由水库的谱半径和输入缩放决定，不是由梯度学出来的。谱半径接近 1 记忆更长，也更接近不稳定。",
        ],
        formula: {
          tex: String.raw`s_t=\tanh(W_{\mathrm{res}}s_{t-1}+W_{\mathrm{in}}x_t),\quad y_t=W_{\mathrm{out}}s_t`,
          caption: "只有 W_out 用最小二乘训练。W_res 的谱半径要先缩放到目标值。",
        },
      },
      {
        title: "洗入期和泄漏",
        paragraphs: [
          "状态从零开始的前若干步受初始条件支配，不应用于拟合，这段叫洗入。泄漏率 α 把更新改成 s ← (1 − α) s + α tanh(…)，α 小则状态变化慢，相当于更长的记忆平滑。",
          "它适合中小规模的动力系统预测和非线性时间序列基线。输入维很高、又需要学习哪些历史重要时，训练出来的循环网络或 Transformer 更合适。水库不会自己丢掉无关通道。",
        ],
      },
      {
        title: "和极限学习机的关系",
        paragraphs: [
          "两者都是随机特征加线性读出。ELM 没有时间。回声状态网络的随机性在动力系统里，特征是历史的函数。评估时按时间切分，洗入只用训练段的开头，不要把测试段的过去状态泄漏进训练读出。",
        ],
      },
    ],
    pros: ["没有 BPTT，训练是一次回归。", "谱半径给记忆尺度一个可调的旋钮。", "非线性动力系统上常常是强基线。"],
    cons: ["水库不学习，容量靠把状态维开得很大。", "谱半径和输入缩放要试。", "高维输入下随机投影很浪费。"],
    pitfalls: [
      { title: "不丢弃洗入期", detail: "开头的状态主要反映零初始，读出会被这段带偏。" },
      { title: "谱半径远大于 1", detail: "状态饱和或发散，tanh 输出变成方波，读出失去时间结构。" },
    ],
    knobs: [
      { name: "谱半径", hint: "常用 0.8 到 1.0。需要更长记忆就靠近 1，同时看是否发散。" },
      { name: "状态维", hint: "越大越能拟合，岭惩罚也要加大。" },
    ],
    python: [
      {
        filename: "echo_state.py",
        caption: "用水库预测一个正弦的下一步。谱半径缩放到 0.9。前 20 步洗入不参与读出。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          t = np.arange(300)
          x = np.sin(2 * np.pi * t / 30)
          n = 40
          W_in = rng.normal(scale=0.2, size=(n, 1))
          W = rng.normal(size=(n, n))
          W *= 0.9 / np.max(np.abs(np.linalg.eigvals(W)))
          s = np.zeros(n)
          states = []
          for value in x:
              s = np.tanh(W @ s + W_in[:, 0] * value)
              states.append(s.copy())
          S = np.array(states)
          wash = 20
          H = S[wash:-1]
          y = x[wash + 1 :]
          lam = 1e-3
          w_out = np.linalg.solve(H.T @ H + lam * np.eye(n), H.T @ y)
          pred = H @ w_out
          print("MSE", round(float(np.mean((pred - y) ** 2)), 4))
        `),
      },
    ],
    related: ["elm", "rnn", "arima"],
    sources: ["Jaeger, The echo state approach to analysing and training recurrent neural networks, GMD Report, 2001。"],
  },
  {
    id: "capsule",
    name: "胶囊网络",
    nameEn: "Capsule Network",
    summary: "用向量而不是标量表示一个实体，向量的方向编码属性，长度编码是否存在。",
    family: "视觉",
    tasks: ["vision", "representation"],
    libraries: ["NumPy"],
    aliases: ["Capsule", "胶囊", "动态路由"],
    principle: [
      {
        title: "标量激活丢掉了姿态",
        paragraphs: [
          "普通卷积的一个通道是标量，激活强只表示「有这个模式」，旋转、位置等姿态要靠别的通道间接表达。胶囊用一小段向量代表一个实体：向量长度表示存在的概率，方向表示姿态。下层胶囊通过一个变换矩阵预测上层胶囊应有的向量。预测和上层实际输出一致的下层，会被提高耦合系数。",
          "动态路由用几轮迭代更新耦合：先用当前权重把预测向量加总并压到一个长度不超过 1 的球内（squash），再按每个下层预测与这个输出的点积增加对应的路由 logit。一致的预测越来越主导父胶囊。",
        ],
      },
      {
        title: "间隔损失和重构",
        paragraphs: [
          "分类胶囊的长度应在正确类上接近 1、其余接近 0，用一个间隔损失而不是交叉熵。原论文还让正确类的胶囊去重构输入，重构误差作为正则，迫使向量里保留足以画回图像的信息。路由轮数通常只有 3 次左右，更多轮不一定更稳。",
          "计算比同等卷积贵，路由在大空间尺寸上尤其重。后来的工作有的用注意力代替路由。它没有成为视觉的默认骨干，但「用向量表示实体的存在和姿态」仍是清楚的归纳偏置。",
        ],
      },
      {
        title: "什么问题上这个偏置有用",
        paragraphs: [
          "对象有明确部件、部件和整体的几何关系稳定时，胶囊的预测变换有东西可学。纹理分类、大数据预训练已经把几何变体看过无数次时，卷积或 ViT 更简单。不要把胶囊当成精度更高的默认真相，它是一种表示假设。",
        ],
      },
    ],
    pros: ["长度和方向分工，存在与姿态分开。", "路由让部件和整体的一致性可以被迭代加强。", "对重叠物体的解释比全局池化更结构化。"],
    cons: ["路由贵，难以扩展到大分辨率。", "训练技巧多，复现敏感。", "在大规模分类上没有取代卷积。"],
    pitfalls: [
      { title: "忘记 squash，向量长度任意增长", detail: "长度要被压到 (0, 1) 才能当存在概率。不压缩时路由的点积被范数主导。" },
      { title: "路由轮数设得很大", detail: "过多迭代会让耦合变成独热，梯度变差。三轮是常用起点。" },
    ],
    knobs: [
      { name: "路由轮数", hint: "1 到 5。观察耦合是不是过早变成独热。" },
      { name: "胶囊维度", hint: "方向需要足够维数来装姿态，过大则路由更慢。" },
    ],
    python: [
      {
        filename: "capsule_routing.py",
        caption: "两个下层胶囊预测两个上层胶囊，做三轮路由。squash 把加权和的长度压进单位球。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          u = rng.normal(size=(2, 2, 4))

          def squash(v):
              n2 = np.sum(v ** 2, axis=-1, keepdims=True)
              return n2 / (1 + n2) * v / np.sqrt(n2 + 1e-8)

          b = np.zeros((2, 2))
          for _ in range(3):
              c = np.exp(b) / np.exp(b).sum(axis=1, keepdims=True)
              s = np.sum(c[:, :, None] * u, axis=0)
              v = squash(s)
              b += np.sum(u * v[None, :, :], axis=-1)
          print(np.round(np.linalg.norm(v, axis=-1), 3))
        `),
      },
    ],
    related: ["cnn", "transformer", "autoencoder"],
    sources: ["Sabour、Frosst、Hinton, Dynamic routing between capsules, NeurIPS, 2017。"],
  },
  {
    id: "hopfield",
    name: "霍普菲尔德网络",
    nameEn: "Hopfield Network",
    summary: "用对称权重的能量函数存储模式，从残缺输入出发下降能量，从而把模式回想出来。",
    family: "联想记忆",
    tasks: ["representation", "generative"],
    libraries: ["NumPy"],
    aliases: ["Hopfield", "霍普菲尔德", "联想记忆"],
    principle: [
      {
        title: "能量下降就是回想",
        paragraphs: [
          "经典霍普菲尔德网络的单元取 ±1，权重对称且对角线为零。能量 E = −½ sᵀ W s。异步把某个单元更新成与局部场同号时，能量不上升。存储的模式被写成能量的局部极小。给一个被翻转了若干位的模式，反复更新会落到最近的极小，也就是回想。",
          "赫布规则 W = (1/N) Σ_μ x^μ (x^μ)ᵀ，再把对角线清零。模式若彼此正交，容量大约是 0.14 倍单元数。再多，极小点不再对应存储的模式，回想失败。相关的模式会互相干扰，产生伪记忆。",
        ],
        formula: {
          tex: String.raw`E(s)=-\frac12 s^\top W s,\qquad W=\frac{1}{N}\sum_{\mu}x^{\mu}(x^{\mu})^\top`,
          caption: "对角线置零，避免单元只强化自己。更新 s_i ← sign(Σ_j W_ij s_j)。",
        },
      },
      {
        title: "现代连续版本",
        paragraphs: [
          "现代霍普菲尔德网络把能量改成与 transformer 注意力相近的形式，容量可以随模式数指数增长，更新对应注意力的一步。它解释了为什么注意力层像在做联想记忆，但训练方式已经不是赫布规则。经典网络仍然是理解能量、吸引子和容量的最短例子。",
          "更新顺序会影响落到哪个吸引子。同步更新可能振荡，异步或按随机顺序更符合能量下降的论证。",
        ],
      },
      {
        title: "它不是通用存储器",
        paragraphs: [
          "容量有限，模式太像就合并。它不做地址式读写，而是内容寻址：输入本身是残缺的内容。需要精确键值存储时，用普通的表或注意力的外部存储器，不要指望能量极小点不发生碰撞。",
        ],
      },
    ],
    pros: ["能量函数保证异步更新不会发散。", "内容寻址，残缺输入可以回想整条模式。", "和现代注意力的联系使这个老模型仍然有解释价值。"],
    cons: ["经典容量只有约 0.14N。", "相关模式产生伪吸引子。", "同步更新可能振荡。"],
    pitfalls: [
      { title: "不去掉对角线", detail: "自连接让单元倾向保持当前符号，残缺位不容易被纠正。" },
      { title: "存入超过容量仍期望完美回想", detail: "先算模式数是否远小于 0.14 倍维度。超过后要换现代形式或减少模式。" },
    ],
    knobs: [
      { name: "模式个数", hint: "相对维度保持在容量以下。越相关，可用的个数越少。" },
      { name: "更新方式", hint: "随机异步更新更符合能量下降。同步更新要检查是否周期振荡。" },
    ],
    python: [
      {
        filename: "hopfield.py",
        caption: "一条模式用赫布规则写入并对角线清零。翻转第一位后同步更新，应回到原模式。模式过多或彼此相关时会出现伪吸引子。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          pattern = np.array([1, -1, 1, -1, 1, 1], dtype=float)
          w = np.outer(pattern, pattern) / len(pattern)
          np.fill_diagonal(w, 0.0)
          s = pattern.copy()
          s[0] *= -1
          for _ in range(6):
              s = np.where(w @ s >= 0, 1.0, -1.0)
          print(s.astype(int).tolist())
        `),
      },
    ],
    related: ["rbm", "energy-based", "transformer"],
    sources: ["Hopfield, Neural networks and physical systems with emergent collective computational abilities, PNAS, 1982。"],
  },
  {
    id: "symbolic-regression",
    name: "符号回归",
    nameEn: "Symbolic Regression",
    summary: "在公式空间里搜索能拟合数据的表达式，而不是只拟合一组系数。",
    family: "符号学习",
    tasks: ["regression"],
    libraries: ["NumPy"],
    aliases: ["符号回归", "遗传编程", "SINDy"],
    principle: [
      {
        title: "搜索的是表达式，不是权重",
        paragraphs: [
          "普通回归先选定 f 的形式再估参数。符号回归把形式也当成未知：允许的运算符和叶子（变量、常数）组成一个空间，用遗传编程或稀疏回归去找短的、拟合好的表达式。短是归纳偏置的一部分，否则可以写出过拟合数据的巨大公式。",
          "遗传编程用突变和交叉改表达式树，用验证误差加长度惩罚做适应度。SINDy 换一条路：先建一个候选函数库（x、x²、sin x），再做稀疏线性回归，大部分系数为零，剩下的项就是方程。它假设真方程是库中项的稀疏线性组合。库里没有的项永远不会出现。",
        ],
      },
      {
        title: "等价公式和噪声",
        paragraphs: [
          "x 和 (x³+x)/(x²+1) 在某些区间上接近，搜索会返回任何一种。比较时要化简或在新区间上测试，而不是比较字符串。噪声会让高阶项获得小系数，稀疏阈值或信息准则负责把它们删掉。阈值太低，公式变成插值；太高，真项被删。",
          "下面用候选库上的最小二乘演示 SINDy 的前半，不展开遗传编程的种群。遗传编程的常用库是 gplearn，pip install gplearn，接口和 sklearn 的回归器类似。",
        ],
      },
      {
        title: "它不保证找到真实定律",
        paragraphs: [
          "数据若只覆盖一个狭窄区间，很多公式同样拟合。外推到区间外是检验，不是训练损失的延伸。有物理量纲时，还要检查表达式的量纲是否一致。符号回归给出的是候选公式，因果和机理仍要别的证据。",
        ],
      },
    ],
    pros: ["结果是可读的公式，而不只是黑箱预测。", "稀疏库方法在库正确时能恢复方程结构。", "长度惩罚提供明确的简单性偏好。"],
    cons: ["搜索空间组合爆炸，遗传编程不稳定。", "库里没有的项找不到。", "噪声下短公式和真公式可能对不上。"],
    pitfalls: [
      { title: "在训练区间里选公式，不看外推", detail: "许多式子在小区间上不可区分。留出一段 x 的范围做外推检验。" },
      { title: "不惩罚长度", detail: "搜索会返回几乎插值每个点的长公式，解释价值消失。" },
    ],
    knobs: [
      { name: "函数库", hint: "只放机理上可能的项。库越大，越需要更强的稀疏。" },
      { name: "稀疏阈值", hint: "系数绝对值低于阈值的项删掉再重估。阈值用外推误差选。" },
    ],
    python: [
      {
        filename: "sindy_library.py",
        caption: "真实关系是 0.5 x + sin(x)。候选库含 x、sin(x)、x²。系数应接近 0.5、1、0。遗传编程可用 gplearn。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          x = rng.uniform(-2, 2, size=80)
          y = 0.5 * x + np.sin(x) + rng.normal(scale=0.05, size=80)
          library = np.column_stack([x, np.sin(x), x ** 2])
          coef, *_ = np.linalg.lstsq(library, y, rcond=None)
          print(np.round(coef, 3))
        `),
      },
    ],
    related: ["linear-regression", "elm", "pinn"],
    sources: ["Schmidt 与 Lipson, Distilling free-form natural laws from experimental data, Science, 2009。SINDy：Brunton、Proctor、Kutz, 2016。"],
  },
  {
    id: "smote",
    name: "SMOTE",
    nameEn: "SMOTE",
    summary: "在少数类样本和它的近邻之间插值，造出新的少数类点，用来减轻类别不平衡。",
    family: "不平衡学习",
    tasks: ["classification"],
    libraries: ["NumPy"],
    aliases: ["SMOTE", "过采样", "不平衡"],
    principle: [
      {
        title: "复制样本不如沿线段插值",
        paragraphs: [
          "类别不平衡时，损失会被多数类主导。随机过采样把少数类复制多份，模型可以记住这些点。SMOTE 对每个少数类点找 k 个少数类近邻，随机选一个，在两点的线段上随机取一点作为新样本。新点仍在少数类所张成的局部区域里，又不是原样复制。",
          "插值假设少数类在特征空间里是凸的、连成片的。若少数类其实是若干分开的小团，线段可能穿过多数类区域，合成点落在错误的一侧。边界上的少数类点还会把线段伸进多数类。变体 ADASYN 给更难分类的点更多合成样本，Borderline-SMOTE 只用边界点。",
        ],
      },
      {
        title: "只能在训练集上做",
        paragraphs: [
          "合成必须发生在训练折内部。先在全部数据上 SMOTE 再切分，测试集里会有由测试点插值出来的样本，分数虚高。距离依赖尺度，要先只在训练折上拟合标准化，再 SMOTE。类别特征的线性插值没有意义，应先编码或改用能处理混合类型的变体。",
          "过采样不是唯一手段。类权重、阈值移动、欠采样多数类，常常同样有效甚至更稳。比较时用 PR 曲线或召回，不要用准确率：不平衡下准确率几乎不动。",
        ],
      },
      {
        title: "它不增加信息",
        paragraphs: [
          "合成点是旧点的组合。若少数类样本本身很少且噪声大，SMOTE 会把噪声连成一条假的流形。先清洗标签，再决定是否合成。imbalanced-learn 提供 SMOTE 及与清洗结合的流水线，pip install imbalanced-learn。下面用 NumPy 写最基本的版本。",
        ],
      },
    ],
    pros: ["比简单复制更不容易让模型记住单点。", "实现只依赖少数类的近邻。", "可以和类权重一起用，但要避免重复补偿。"],
    cons: ["线段可能穿过多数类。", "对尺度和类别特征敏感。", "不创造新的真实多样性。"],
    pitfalls: [
      { title: "在切分之前过采样", detail: "测试点参与了合成。每折内部单独做 SMOTE。" },
      { title: "不缩放就找近邻", detail: "近邻被大量纲特征定义，插值方向是错的。" },
    ],
    knobs: [
      { name: "k", hint: "少数类近邻数。小样本上 k 不能超过少数类个数减一。" },
      { name: "目标比例", hint: "不必合成到 1:1。合成越多，穿过多数类的风险越大。" },
    ],
    python: [
      {
        filename: "smote.py",
        caption: "只对标签为 1 的点，在它和一个随机近邻之间插值。多数类原样保留。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          majority = rng.normal(size=(80, 2))
          minority = rng.normal(loc=2.0, scale=0.3, size=(8, 2))
          k = 3
          synthetic = []
          for point in minority:
              dist = np.linalg.norm(minority - point, axis=1)
              nn = np.argsort(dist)[1 : k + 1]
              other = minority[int(rng.choice(nn))]
              gap = rng.random()
              synthetic.append(point + gap * (other - point))
          X = np.vstack([majority, minority, np.array(synthetic)])
          y = np.array([0] * len(majority) + [1] * len(minority) + [1] * len(synthetic))
          print(X.shape, int(y.sum()))
        `),
      },
    ],
    related: ["knn", "logistic-regression", "feature-selection"],
    sources: ["Chawla、Bowyer、Hall、Kegelmeyer, SMOTE: synthetic minority over-sampling technique, JAIR, 2002。"],
  },
  {
    id: "feature-selection",
    name: "特征选择",
    nameEn: "Feature Selection",
    summary: "用过滤、递归消除或嵌入式惩罚丢掉无用特征，而不是把所有列都交给模型。",
    family: "特征",
    tasks: ["classification", "regression", "dimensionality"],
    libraries: ["scikit-learn"],
    aliases: ["RFE", "互信息", "特征选择"],
    principle: [
      {
        title: "三种时机",
        paragraphs: [
          "过滤式不看具体模型：方差阈值、相关、互信息。它便宜，也忽略了特征和模型的交互。包裹式用模型的验证分数搜索子集，递归特征消除（RFE）是其中实用的一种：训练模型，丢掉最不重要的一批特征，再训练，直到剩下指定个数。嵌入式把选择写进训练，例如 L1 惩罚把系数收到零。",
          "互信息能看到非线性的单变量关系，仍然看不到「两个特征单独都没用、合在一起有用」。这种交互只有包裹式或树模型的分裂才碰得到。所以过滤做预筛，不能当最终结论。",
        ],
      },
      {
        title: "选择本身会过拟合",
        paragraphs: [
          "在全部数据上做 RFE，再在同一份数据上交叉验证分类器，验证折里的特征已经看过验证标签，分数偏高。正确的做法是把选择放进每一折：训练折上做 RFE，验证折上只变换。sklearn 的 Pipeline 包住 RFE 和分类器，再交给交叉验证，就是这个顺序。",
          "重要度来自系数或树的不纯度时，带有这些指标自身的偏差：没缩放的线性系数、高基数特征的不纯度。RFE 用的排序和模型要匹配，线性模型先缩放。",
        ],
      },
      {
        title: "少特征的目标是什么",
        paragraphs: [
          "为了预测，删到验证误差刚要上升的位置。为了解释或测量成本，可以删得更狠，并接受预测变差。不要把被删掉理解成「没有因果作用」。没被选中可能只是因为它和被选中的特征相关，模型只需要其中一个。",
        ],
      },
    ],
    pros: ["降低测量成本和过拟合。", "RFE 考虑了模型实际使用特征的方式。", "互信息预筛能去掉显然无关的列。"],
    cons: ["包裹式要反复训练。", "选择步骤容易泄漏。", "相关特征之间删谁不稳定。"],
    pitfalls: [
      { title: "先选择再交叉验证", detail: "选择必须在训练折内。用 Pipeline 把 RFE 和模型绑在一起。" },
      { title: "用未缩放的系数排序", detail: "数值大的特征系数未必更重要。线性 RFE 前先标准化。" },
    ],
    knobs: [
      { name: "n_features_to_select", hint: "最终留下的个数。用验证曲线选，而不是一次删到只剩一个。" },
      { name: "step", hint: "每轮删掉多少。一次删太多可能跳过好的子集。" },
    ],
    python: [
      {
        filename: "rfe.py",
        caption: "只有前三列进入标签。先标准化再做 RFE，留下的下标应是 0、1、2。交叉验证时缩放和选择都要放进每一折，避免泄漏。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.feature_selection import RFE, mutual_info_classif
          from sklearn.linear_model import LogisticRegression
          from sklearn.preprocessing import StandardScaler

          rng = np.random.default_rng(0)
          X = rng.normal(size=(240, 8))
          logits = 1.8 * X[:, 0] - 1.4 * X[:, 1] + 1.1 * X[:, 2]
          y = (logits + rng.normal(scale=0.4, size=240) > 0).astype(int)
          mi = mutual_info_classif(X, y, random_state=0)
          # RFE 需要估计器暴露 coef_。Pipeline 包在外面时，正式交叉验证仍要把缩放放进每一折。
          Xs = StandardScaler().fit_transform(X)
          rfe = RFE(LogisticRegression(max_iter=400), n_features_to_select=3, step=1)
          rfe.fit(Xs, y)
          print("mi", np.round(mi, 3))
          print("kept", np.flatnonzero(rfe.support_).tolist())
        `),
      },
    ],
    related: ["lasso", "logistic-regression", "pca"],
    sources: ["Guyon、Weston、Barnhill、Vapnik, Gene selection for cancer classification using support vector machines, Machine Learning, 2002，RFE。"],
  },
  {
    id: "online-learning",
    name: "在线学习",
    nameEn: "Online Learning",
    summary: "数据以流的方式到来，模型每次用一小批更新，不完全存下历史。",
    family: "在线学习",
    tasks: ["classification", "regression"],
    libraries: ["scikit-learn"],
    aliases: ["在线学习", "partial_fit", "流式", "SGD"],
    principle: [
      {
        title: "一次更新只用当前样本",
        paragraphs: [
          "批量学习假设数据可以反复扫描。在线学习每来一个或一小批样本就更新参数，然后可以丢掉原始数据。线性模型的随机梯度、感知机、被动攻击都是这个形式。sklearn 里实现了 partial_fit 的估计器可以接着下一批继续训，不必从头 fit。",
          "损失仍然是交叉熵或合页损失。正则在每一步按当前参数惩罚。学习率要随时间下降，否则参数在噪声上永远跳动；下降太快则会停在早期样本决定的位置，后面的分布变化跟不上。",
        ],
      },
      {
        title: "概念漂移",
        paragraphs: [
          "若数据分布随时间变，把学习率收到零等于拒绝适应。可以用固定的小学习率，或检测漂移后重置。评估不能随机打乱后交叉验证，那会把未来样本混进过去。用沿时间向前的预热，再在后面的窗口上报误差。",
          "类别集合在 partial_fit 里要事先声明全部 classes，否则后出现的类别没有输出单元。特征维度也必须稳定。新出现的类别特征需要哈希技巧或预留维度，不能每来一个新取值就扩大权重向量却不说明旧权重如何对齐。",
        ],
      },
      {
        title: "和批量求解的差别",
        paragraphs: [
          "同一份静态数据上，L-BFGS 的逻辑回归通常比多轮 SGD 更稳。在线算法的优势是数据存不下或永远来不完。若你能把数据放进内存并反复扫描，把它当成在线问题是自讨方差。SGDClassifier 的多轮训练要自己打乱每一轮。",
        ],
      },
    ],
    pros: ["内存不随历史样本增长。", "能跟上缓慢的分布变化。", "partial_fit 可以暂停和恢复。"],
    cons: ["方差比批量二阶方法大。", "学习率日程敏感。", "特征空间变化时没有自动对齐。"],
    pitfalls: [
      { title: "第一批 partial_fit 没声明全部 classes", detail: "后来的类别会被拒绝或被当成错误形状。第一批就传入完整的 classes。" },
      { title: "用打乱的交叉验证评估流式模型", detail: "时间顺序是问题的一部分。按时间切，先暖机再测试。" },
    ],
    knobs: [
      { name: "learning_rate", hint: "常数学习率用于漂移；inverse scaling 用于静态分布上的收敛。" },
      { name: "alpha", hint: "正则强度。流式场景下它始终作用在当前参数上。" },
    ],
    python: [
      {
        filename: "online_sgd.py",
        caption: "两批数据依次 partial_fit。classes 在第一批就声明完整。静态数据上这不是比 L-BFGS 更准的办法。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.linear_model import SGDClassifier

          rng = np.random.default_rng(0)
          X1 = rng.normal(size=(80, 4))
          y1 = (X1[:, 0] + X1[:, 1] > 0).astype(int)
          X2 = rng.normal(size=(80, 4))
          y2 = (X2[:, 0] + X2[:, 1] > 0).astype(int)
          clf = SGDClassifier(loss="log_loss", random_state=0)
          clf.partial_fit(X1, y1, classes=np.array([0, 1]))
          clf.partial_fit(X2, y2)
          print(clf.predict(X2[:4]).tolist())
        `),
      },
    ],
    related: ["perceptron", "logistic-regression", "ewc"],
    sources: ["在线凸优化的综述见 Shalev-Shwartz, Online learning and online convex optimization, Foundations and Trends in Machine Learning, 2011。"],
  },
  {
    id: "cca",
    name: "典型相关分析",
    nameEn: "Canonical Correlation Analysis",
    summary: "为两组变量各找投影，使投影之后的相关性最大，用来看两组测量是否共享潜在因素。",
    family: "多视图",
    tasks: ["dimensionality", "representation"],
    libraries: ["scikit-learn"],
    aliases: ["CCA", "典型相关", "PLS 多视图"],
    principle: [
      {
        title: "两组变量，而不是一组对一个标签",
        paragraphs: [
          "同一批样本有两种测量，例如音频和画面、问卷的两套量表。CCA 找 a 和 b，使 aᵀX 和 bᵀY 的相关系数最大。随后的典型变量在与前面的方向不相关的约束下继续找。它不要求某一组是「目标」，两侧是对称的。",
          "普通 CCA 在维数高于样本数时会完美相关但没有泛化，因为投影可以记住噪声。正则化 CCA、或先 PCA 再 CCA，是必要的。sklearn 的 CCA 基于 PLS，分量个数不能超过两组维数的较小者和样本数。",
        ],
        formula: {
          tex: String.raw`\max_{a,b}\mathrm{corr}(Xa,\,Yb)`,
          caption: "后续成分在已找到的典型变量上不相关。正则化时分母加上对 a、b 的惩罚。",
        },
      },
      {
        title: "相关不是预测，也不是因果",
        paragraphs: [
          "典型相关高只说明两侧共享线性因素。用一侧预测另一侧要看留出样本上的相关，训练相关可以接近 1 而测试相关接近 0。共享因素可能是采集设备的批次效应，两边一起被污染，相关很高但没有你想要的内容。",
          "和 PLS 回归的差别是：PLS 让投影协方差服务于预测 Y，CCA 让两侧的投影彼此相关，Y 不是唯一的监督信号。只有一侧是低维标签时，用回归更直接。",
        ],
      },
      {
        title: "使用前的缩放",
        paragraphs: [
          "相关对各自的尺度不敏感，但数值稳定性在意。两侧分别标准化是常规操作。非线性关系需要核 CCA 或深度 CCA，线性 CCA 会报告相关很低，即使存在明显的非线性耦合。",
        ],
      },
    ],
    pros: ["对称地处理两组测量。", "典型变量按相关排序，便于看共享了几维。", "正则或先降维后，可以用于高维。"],
    cons: ["训练相关在高维上过度乐观。", "只看线性相关。", "共享的可能是干扰因素。"],
    pitfalls: [
      { title: "用训练相关当结果", detail: "维数一高就会接近 1。报告测试样本上投影的相关。" },
      { title: "不检查批次效应", detail: "两侧若含有同一个批次指示，CCA 会第一个找到它。先看典型变量和批次的关系。" },
    ],
    knobs: [
      { name: "n_components", hint: "典型变量个数。用测试相关的下降决定留几对。" },
      { name: "正则", hint: "样本少于特征时必须有。sklearn 的 CCA 可通过 PLS 的正则变体或先 PCA。" },
    ],
    python: [
      {
        filename: "cca.py",
        caption: "两侧由同一个潜变量线性生成。第一对典型变量在训练集上的相关应较高。特征多于样本时先降维。",
        requires: "scikit-learn",
        code: code(`
          import numpy as np
          from sklearn.cross_decomposition import CCA

          rng = np.random.default_rng(0)
          z = rng.normal(size=(100, 1))
          X = z @ rng.normal(size=(1, 4)) + rng.normal(scale=0.1, size=(100, 4))
          Y = z @ rng.normal(size=(1, 3)) + rng.normal(scale=0.1, size=(100, 3))
          xy = CCA(n_components=1).fit(X, Y)
          xs, ys = xy.transform(X, Y)
          print("corr", round(float(np.corrcoef(xs[:, 0], ys[:, 0])[0, 1]), 3))
        `),
      },
    ],
    related: ["pls", "pca", "factor-analysis"],
    sources: ["Hotelling, Relations between two sets of variates, Biometrika, 1936。"],
  },
  {
    id: "copod",
    name: "COPOD",
    nameEn: "Copula-Based Outlier Detection",
    summary: "用经验 copula 看每个点在各维尾部有多极端，再把各维的尾概率合成异常分数。",
    family: "异常检测",
    tasks: ["anomaly"],
    libraries: ["NumPy"],
    aliases: ["COPOD", "copula 异常"],
    principle: [
      {
        title: "先变成秩，再看尾部",
        paragraphs: [
          "马氏距离假设椭圆。COPOD 不估计协方差。它把每一维换成经验累积分布的秩，得到 (0, 1) 上的坐标，这是经验 copula 的样本。在这个尺度上，靠近 0 或靠近 1 都是该维的尾部。对每个点，把各维左尾或右尾的概率取对数再相加，越极端分数越大。",
          "完整算法还会看每一维的偏度，决定这一维更应使用左尾还是右尾，并和两侧都算的分数取最大。下面的代码计算左右尾的和并取较大者，省去偏度校正，用来说明分数来自秩而不是距离。工程实现可用 PyOD，pip install pyod。",
        ],
      },
      {
        title: "为什么用 copula",
        paragraphs: [
          "各维边际分布可以完全不同，秩变换把它们都变成均匀尺度，异常的「联合极端」才好相加。它仍然假设把各维尾部加起来是合理的，维与维的精细相依只通过秩间接进入。维数很高时，每一维的秩估计变吵，分数需要更多样本。",
          "它是无监督的，训练集里的异常会把经验分布的尾部撑宽，使同类异常不再极端。污染严重时先用一个稳健的子集估计秩，或接受分数被稀释。",
        ],
      },
      {
        title: "和 LOF、椭圆包络的位置",
        paragraphs: [
          "COPOD 不需要近邻，也不拟合协方差，适合作为高维表格上的快速基线。局部密度异常更适合 LOF。明显的椭圆团适合马氏距离。三个分数的尺度不同，集成时要各自排名再平均，不要把原始分数相加。",
        ],
      },
    ],
    pros: ["没有协方差和近邻，参数很少。", "对单调变换不敏感，因为用的是秩。", "左右尾都能表示极端。"],
    cons: ["简化后的相加忽略部分相依结构。", "训练集污染会改变经验分布。", "维数很高、样本很少时秩不稳定。"],
    pitfalls: [
      { title: "把原始数值当 copula 坐标", detail: "必须先变成经验累积概率。不同单位的原始值相加没有尾部含义。" },
      { title: "经验分布在端点取 0 或 1 导致对数无穷", detail: "秩要裁剪到 (0, 1) 内部，例如用 (r)/(n+1)。" },
    ],
    knobs: [
      { name: "尾部选择", hint: "完整 COPOD 用偏度决定左右。两侧都算再取最大是稳妥的默认。" },
      { name: "污染下的估计", hint: "分数的分位数阈值要用干净验证集，不要用被污染的训练集极值。" },
    ],
    python: [
      {
        filename: "copod.py",
        caption: "经验 copula 的左右尾分数，取较大者。最后三个点是故意放在尾部的异常。完整偏度校正见 PyOD。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          X = rng.normal(size=(200, 3))
          X = np.vstack([X, np.array([[5.0, 5.0, 5.0], [-5.0, 4.0, 0.0], [0.0, -4.0, 4.0]])])
          n = len(X)

          def ecdf(col):
              order = np.argsort(col)
              ranks = np.empty(n, dtype=float)
              ranks[order] = (np.arange(1, n + 1)) / (n + 1)
              return ranks

          U = np.column_stack([ecdf(X[:, j]) for j in range(X.shape[1])])
          left = -np.sum(np.log(U), axis=1)
          right = -np.sum(np.log(1 - U), axis=1)
          score = np.maximum(left, right)
          print(np.round(score[-3:], 3))
        `),
      },
    ],
    related: ["elliptic-envelope", "lof", "kde"],
    sources: ["Li、Zhao、Botta、Ionescu、Hu, COPOD: copula-based outlier detection, ICDM, 2020。"],
  },
  {
    id: "energy-based",
    name: "基于能量的模型",
    nameEn: "Energy-Based Model",
    summary: "用一个能量函数定义没归一化的概率，训练时用噪声对比或短程采样避开配分函数。",
    family: "生成模型",
    tasks: ["generative", "probabilistic"],
    libraries: ["PyTorch"],
    aliases: ["EBM", "能量模型", "NCE"],
    principle: [
      {
        title: "能量低的地方概率高",
        paragraphs: [
          "模型写 p(x) 正比于 exp(−E_θ(x))。任意网络都可以当能量，表达力不受可逆或自回归的限制。代价是配分函数 Z = ∫ exp(−E) 在高维上算不出，似然梯度里的「模型期望」也就不能直接算。",
          "噪声对比估计不估计 Z，而训练一个分类器区分数据和一个已知噪声分布。在一定参数化下，这个分类等价于能量模型的估计。对比散度则从数据出发做几步朗之万采样，用短链上的样本近似模型期望。步数太少，估计有偏，能量会在没被采样到的地方任意低，生成时掉进这些洞。",
        ],
        formula: {
          tex: String.raw`p_\theta(x)=\frac{\exp(-E_\theta(x))}{Z_\theta}`,
          caption: "Z 依赖 θ。比较两个能量模型的似然时不能只比 E，除非 Z 被估计出来。",
        },
      },
      {
        title: "采样是推理的一部分",
        paragraphs: [
          "从能量模型采样通常用朗之万动力：沿能量下降的方向走，加上高斯噪声。步长太大不稳定，太小则混合很慢。这也是它比归一化流难用的地方：流的采样是一次可逆网络，能量模型的采样是一条马尔可夫链。",
          "下面用噪声对比：数据对噪声的逻辑回归，能量出现在 logit 里。它不是完整的朗之万训练，但把「不计算 Z 也能学能量差」写清楚。",
        ],
      },
      {
        title: "和 RBM、分类器的关系",
        paragraphs: [
          "RBM 是能量模型的一个可条件采样的特例。把类别当变量的联合能量模型，也可以做判别：给定 x 比较各类的能量。只做判别时，能量差的训练和 softmax 分类器是同一件事。生成才需要对付配分函数。",
        ],
      },
    ],
    pros: ["能量函数几乎不受结构限制。", "噪声对比避开显式的 Z。", "和物理里的能量语言一致，便于加约束。"],
    cons: ["配分函数使似然和采样都困难。", "短程马尔可夫链有偏。", "能量可以在没有数据的地方塌成深井。"],
    pitfalls: [
      { title: "用能量数值比较不同检查点的似然", detail: "Z 变了，E 的绝对大小不能比。要比就估计 Z 或只比同一 Z 下的后验。" },
      { title: "朗之万步长不调就生成", detail: "链没有混合时，样本只是数据附近的噪声，不代表模型分布。" },
    ],
    knobs: [
      { name: "噪声分布", hint: "NCE 的噪声要和数据有重叠又容易采样。差太远则分类任务没有信息。" },
      { name: "朗之万步数与步长", hint: "训练和采样可以不同。步长使接受率或能量稳定，而不是越大越快。" },
    ],
    python: [
      {
        filename: "energy_nce.py",
        caption: "用逻辑回归区分数据点和各向同性噪声，logit 是能量差。这是噪声对比，不是朗之万采样。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          energy = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 1))
          opt = torch.optim.Adam(energy.parameters(), lr=1e-2)
          for _ in range(40):
              data = torch.randn(64, 2) * 0.3 + torch.tensor([1.0, 0.0])
              noise = torch.randn(64, 2)
              logit = energy(noise) - energy(data)
              loss = torch.nn.functional.softplus(logit).mean() + torch.nn.functional.softplus(-logit).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["rbm", "normalizing-flow", "gan"],
    sources: ["LeCun 等, A tutorial on energy-based learning, 2006。NCE：Gutmann 与 Hyvärinen, 2010。"],
  },
  {
    id: "federated",
    name: "联邦学习",
    nameEn: "Federated Learning",
    summary: "数据留在各方，只把模型更新传给服务器做加权平均，从而不集中原始样本。",
    family: "分布式学习",
    tasks: ["classification", "representation"],
    libraries: ["NumPy"],
    aliases: ["联邦学习", "FedAvg", "federated"],
    principle: [
      {
        title: "传的是参数，不是样本",
        paragraphs: [
          "联邦平均（FedAvg）每一轮抽样若干客户端，各自在本地数据上做若干步梯度下降，把新参数上传。服务器按客户端样本数加权平均参数，作为下一轮的起点。若每个客户端的数据同分布、本地只走很小一步，它接近把数据合在一起的随机梯度。本地步数多，通信更省，但客户端之间的更新会发散。",
          "非独立同分布是常态：医院的病种不同、手机的输入习惯不同。简单平均会被数据多或走得更偏的客户端拉走。FedProx 等在本地损失里加上与全局参数的距离，限制这种漂移。",
        ],
      },
      {
        title: "它不自动等于隐私",
        paragraphs: [
          "参数和梯度可以泄漏训练样本的信息。不集中原始数据只是减少了一种暴露，不是差分隐私。要隐私保证，需要在更新上加校准过的噪声并限制参与次数，同时接受精度下降。安全聚合能让服务器只看见总和、看不见单个客户端，但仍要单独分析总和是否泄漏。",
          "掉线、慢客户端和不平衡的数据量是系统问题，也是统计问题。只平均成功上传的客户端，等于改变了抽样分布。",
        ],
      },
      {
        title: "评估",
        paragraphs: [
          "全局测试集若和某个大客户端同分布，平均精度会掩盖小客户端上的失败。应报告客户端上的精度分布，而不只是加权平均。个性化联邦学习允许每个客户端在全局模型上再适应，和元学习的目标接近。",
        ],
      },
    ],
    pros: ["原始样本不必离开本地。", "通信的是固定大小的参数，不随样本数增长。", "FedAvg 实现就是加权平均。"],
    cons: ["数据非独立同分布时平均会伤部分客户端。", "更新本身可能泄漏信息。", "本地步数多了会发散。"],
    pitfalls: [
      { title: "把不上传样本说成差分隐私", detail: "梯度可以记住样本。隐私要有噪声和预算，不是架构名字。" },
      { title: "只在最大的客户端上报告精度", detail: "全局模型可能牺牲小客户端。报告分位数，不只报均值。" },
    ],
    knobs: [
      { name: "本地 epoch", hint: "越多越省通信，也越容易漂移。非独立同分布时宁可少。" },
      { name: "每轮客户端比例", hint: "太少则平均方差大。掉线要在协议里定义，而不是忽略。" },
    ],
    python: [
      {
        filename: "fedavg.py",
        caption: "两个客户端各自做一步梯度，服务器按样本数平均参数。这是 FedAvg 的一轮。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)

          def client_update(w, x, y, lr=0.2):
              pred = x @ w
              grad = x.T @ (pred - y) / len(y)
              return w - lr * grad

          X0 = rng.normal(size=(30, 2))
          y0 = X0 @ np.array([1.0, -0.5])
          X1 = rng.normal(size=(10, 2))
          y1 = X1 @ np.array([1.0, -0.5])
          w = np.zeros(2)
          w0 = client_update(w, X0, y0)
          w1 = client_update(w, X1, y1)
          w = (len(y0) * w0 + len(y1) * w1) / (len(y0) + len(y1))
          print(np.round(w, 3))
        `),
      },
    ],
    related: ["online-learning", "maml", "distillation"],
    sources: ["McMahan 等, Communication-efficient learning of deep networks from decentralized data, AISTATS, 2017。"],
  },
  {
    id: "nas",
    name: "神经结构搜索",
    nameEn: "Neural Architecture Search",
    summary: "把网络的深度、宽度和连接当成搜索对象，用验证性能而不是手工来选择结构。",
    family: "自动机器学习",
    tasks: ["classification", "representation"],
    libraries: ["PyTorch"],
    aliases: ["NAS", "结构搜索", "DARTS"],
    principle: [
      {
        title: "结构是超参，但空间是组合的",
        paragraphs: [
          "层数、通道数、核大小、要不要跳跃，都会改变验证误差。网格搜索在这个组合空间里太贵，因为每个候选都要训练。神经结构搜索把候选的选择交给搜索算法：随机搜索、强化学习、进化，或可微的连续松弛。随机搜索在许多基准上已经很强，复杂控制器不一定更好。",
          "搜索若直接用测试集分数挑选结构，测试集就被用成了验证集，最终数字偏乐观。要有单独的搜索验证集，选出结构后在训练数据上重训，再在从未参与搜索的测试集上报告一次。",
        ],
      },
      {
        title: "权重共享降低成本，也带来偏差",
        paragraphs: [
          "可微结构搜索（DARTS）让所有候选操作同时存在，用 softmax 的架构参数混合它们，训练结束取最大的操作。这样不必每个结构从头训练。混合时的排序和「单独训练这个结构」的排序可能不一致，搜索会偏好某些在共享权重下好看、独立训练并不好的单元。",
          "搜索空间本身是人设计的。空间里如果没有卷积，搜索不会发明卷积。报告结果时要说明空间、搜索预算和重训协议，只说「NAS 达到某精度」没有信息。",
        ],
      },
      {
        title: "什么时候值得搜",
        paragraphs: [
          "已有强基线、计算预算明确、而且延迟或参数量是硬约束时，搜索才比「用 ResNet」有意义。小数据集上搜索方差很大，随机初始化的影响可以盖过结构差异。先把训练配方固定，再搜结构，否则搜到的是一套偶然的学习率。",
        ],
      },
    ],
    pros: ["能在延迟和精度之间系统地挑结构。", "随机搜索简单且常常够用。", "可微松弛把离散选择变成可以梯度下降的参数。"],
    cons: ["计算贵，评估协议容易泄漏测试集。", "权重共享的排序有偏差。", "搜索空间决定上限，空间本身仍是手工的。"],
    pitfalls: [
      { title: "用测试集做结构选择", detail: "选出的结构在这份测试集上过拟合。划分搜索验证集，测试集只用一次。" },
      { title: "不重训就报告共享权重的精度", detail: "混合架构的精度不是最终离散结构的精度。必须单独重训选中的结构。" },
    ],
    knobs: [
      { name: "搜索空间", hint: "先写清楚允许哪些操作和深度范围。空间比算法更能决定结果。" },
      { name: "每个候选的训练预算", hint: "太短则排序充满噪声。随机搜索时宁可少搜几个、每个训充分。" },
    ],
    python: [
      {
        filename: "random_nas.py",
        caption: "在两个宽度里随机搜索，用一份验证集选择，再在验证损失更低的宽度上说明选择结果。这不是可微 NAS。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          x_train, y_train = torch.randn(64, 4), torch.randint(0, 2, (64,))
          x_val, y_val = torch.randn(32, 4), torch.randint(0, 2, (32,))

          def train_width(width):
              model = nn.Sequential(nn.Linear(4, width), nn.ReLU(), nn.Linear(width, 2))
              opt = torch.optim.Adam(model.parameters(), lr=0.05)
              for _ in range(15):
                  loss = nn.functional.cross_entropy(model(x_train), y_train)
                  opt.zero_grad()
                  loss.backward()
                  opt.step()
              with torch.no_grad():
                  val = nn.functional.cross_entropy(model(x_val), y_val)
              return float(val)

          scores = {w: train_width(w) for w in (8, 32)}
          best = min(scores, key=scores.get)
          print(best, {k: round(v, 3) for k, v in scores.items()})
        `),
      },
    ],
    related: ["mlp", "resnet", "maml"],
    sources: ["Zoph 与 Le, Neural architecture search with reinforcement learning, ICLR, 2017。DARTS：Liu、Simonyan、Yang, ICLR, 2019。"],
  },
];
