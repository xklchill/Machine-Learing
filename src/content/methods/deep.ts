import type { Method } from "../types";
import { code } from "../text";

export const deepMethods: Method[] = [
  {
    id: "mlp",
    name: "多层感知机",
    nameEn: "Multilayer Perceptron",
    summary: "把多层仿射变换和逐元素非线性叠起来，用反向传播最小化监督损失。",
    family: "前馈网络",
    tasks: ["classification", "regression"],
    libraries: ["scikit-learn", "PyTorch"],
    aliases: ["MLP", "全连接网络", "神经网络", "反向传播"],
    principle: [
      {
        title: "没有非线性就退回线性模型",
        paragraphs: [
          "一层是 z = Wx + b，再逐坐标套上激活 φ。ReLU（负数变 0，正数原样）是默认选择。两层线性中间不放激活，可以乘成一个矩阵，表达能力和单层线性模型相同。深度之所以有用，是因为非线性把空间折叠，后面的层才能表示前面层的组合。",
          "分类在最后一层加 softmax 或 sigmoid，损失用交叉熵；回归直接输出实数，损失用平方或绝对误差。通用逼近定理说足够宽的单隐层可以逼近连续函数，它不告诉你需要多少数据、优化能不能找到那组权重。实践里的限制是优化和泛化，不是这个存在性定理。",
        ],
      },
      {
        title: "反向传播是链式法则",
        paragraphs: [
          "损失对某一层权重的梯度，等于损失对该层输出的梯度乘上该层对权重的局部导数，再往前传。框架把这个过程做成自动微分。你要保证的是计算图表达了真正的损失：阈值、采样、argmax 这类不可导操作若出现在训练路径上，梯度会断。",
          "梯度会随深度连乘。激活的导数长期小于 1 时梯度消失，长期大于 1 时爆炸。ReLU 的导数是 0 或 1，缓解了饱和，但负半轴死掉的单元梯度恒为 0。学习率、初始化和归一化决定这些乘积稳不稳。",
        ],
      },
      {
        title: "表格数据上的位置",
        paragraphs: [
          "多层感知机对特征尺度敏感，必须标准化；它对单调变换没有树那样的不变性，类别特征也要编码。样本只有几千、特征是表格时，梯度提升树通常更稳、更好调。网络的优势出现在输入本身有结构（图像、序列、图）因而可以换上卷积或注意力，或者数据大到可以学习表示的时候。",
          "sklearn 的 MLPClassifier 适合作为最小可运行例子。要控制初始化、正则和设备时用 PyTorch。早停、L2（sklearn 里叫 alpha）和宽度是首先要看的三个旋钮。",
        ],
      },
    ],
    pros: [
      "能表示线性模型表达不了的交互，只要优化成功。",
      "同一套反向传播可以换损失和输出头。",
      "预测是一次矩阵乘法，没有树的按层遍历。",
    ],
    cons: [
      "非凸，结果依赖初始化、学习率和标准化。",
      "表格小数据上常常不如梯度提升，又更难解释。",
      "需要较多超参才能不欠拟合也不发散。",
    ],
    pitfalls: [
      {
        title: "不标准化",
        detail: "第一层的权重更新被大尺度特征主导，学习率无法同时适合所有列。",
      },
      {
        title: "用训练损失挑选网络宽度",
        detail: "宽度足够时训练损失可以很低。用验证损失，并配合早停或 L2。",
      },
    ],
    knobs: [
      { name: "hidden_layer_sizes", hint: "先窄后宽地试。一层不够再加第二层，不要一开始就堆很深。" },
      { name: "alpha", hint: "sklearn 的 L2 强度。越大权重越缩向零。" },
      { name: "learning_rate_init", hint: "损失发散就减小。Adam 一类自适应方法对默认步长通常更宽容。" },
    ],
    python: [
      {
        filename: "mlp.py",
        caption: "标准化放进 Pipeline。回归把 MLPClassifier 换成 MLPRegressor，损失变为平方误差。若提示未收敛，再增大 max_iter 或减小学习率。",
        requires: "scikit-learn",
        code: code(`
          from sklearn.datasets import make_classification
          from sklearn.metrics import accuracy_score, log_loss
          from sklearn.model_selection import train_test_split
          from sklearn.neural_network import MLPClassifier
          from sklearn.pipeline import make_pipeline
          from sklearn.preprocessing import StandardScaler

          X, y = make_classification(
              n_samples=600,
              n_features=12,
              n_informative=6,
              n_redundant=0,
              random_state=0,
          )
          X_train, X_test, y_train, y_test = train_test_split(
              X, y, test_size=0.25, random_state=0, stratify=y
          )
          clf = make_pipeline(
              StandardScaler(),
              MLPClassifier(
                  hidden_layer_sizes=(64, 32),
                  activation="relu",
                  alpha=1e-4,
                  learning_rate_init=1e-3,
                  max_iter=800,
                  random_state=0,
              ),
          )
          clf.fit(X_train, y_train)
          proba = clf.predict_proba(X_test)
          print("acc", round(float(accuracy_score(y_test, proba.argmax(1))), 3))
          print("logloss", round(float(log_loss(y_test, proba)), 3))
        `),
      },
    ],
    related: ["cnn", "logistic-regression", "transformer"],
    sources: ["Rumelhart、Hinton、Williams, Learning representations by back-propagating errors, Nature, 1986。"],
  },
  {
    id: "cnn",
    name: "卷积神经网络",
    nameEn: "Convolutional Neural Network",
    summary: "用局部连接和权值共享的卷积提取网格数据上的平移等变特征。",
    family: "卷积网络",
    tasks: ["vision", "classification"],
    libraries: ["PyTorch"],
    aliases: ["CNN", "卷积", "ConvNet"],
    principle: [
      {
        title: "局部性与权值共享",
        paragraphs: [
          "把图像的每个像素当成独立特征，多层感知机要学习的权重数是「像素 × 通道 × 隐层」，而且左上角的边缘检测器和右下角完全无关。卷积只在一个小窗口（例如 3×3）里做加权和，并且同一组权重滑过整张图。一个输出通道就是一种滤波器。参数量与图像大小无关，与核大小、输入通道、输出通道有关。",
          "步幅大于 1 时输出更小；填充用来控制边界。池化在一个小窗口里取最大或平均，进一步降采样。今天很多网络用步幅卷积代替池化，效果类似：扩大后面层的感受野并减少计算。感受野是输出上一个点能看到的输入区域，随深度增大。",
        ],
      },
      {
        title: "等变，不是任意不变",
        paragraphs: [
          "把输入平移几个像素，卷积特征图会做同样的平移，这叫平移等变。分类头若对特征图做全局池化，输出对小平移可以变得不敏感。旋转、缩放、遮挡、光照变化没有被写进卷积里，除非数据增强或专门的结构提供它们。说「CNN 对变形鲁棒」超过了归纳偏置本身。",
          "堆叠之后，浅层滤波器常常响应边缘和颜色对比，深层的感受野盖住物体的一部分。这是常见现象，不是每一层都有一个可以命名的语义保证。",
        ],
      },
      {
        title: "训练时和表格模型的差别",
        paragraphs: [
          "输入要按通道归一化，归一化统计量来自训练集。批量归一化在卷积网里很常见，它依赖批内均值方差，批太小（例如 2）时估计很吵，应换组归一化。损失仍然多是交叉熵。优化器用带动量的 SGD 或 Adam 都可以，卷积网的经典配方是 SGD 加动量加学习率衰减。",
          "下面的例子用合成的 16×16 图像：左半边亮或右半边亮。它只验证张量形状和损失下降，不是图像分类的性能说明。真实任务还要处理数据增强、类别平衡和不要用测试集调结构。",
        ],
      },
    ],
    pros: [
      "参数共享大幅减少权重，并把平移结构写进模型。",
      "同一骨干可以换分类、检测、分割的头。",
      "归纳偏置在中小图像数据上比纯全连接更容易泛化。",
    ],
    cons: [
      "对没有网格局部性的表格特征没有帮助。",
      "旋转等其他变换要靠数据或额外结构。",
      "深层网络的显存和感受野需要设计，不是把层数加倍就行。",
    ],
    pitfalls: [
      {
        title: "通道顺序和归一化用错数据集的均值",
        detail: "预训练骨干假设输入已经按它的训练集均值方差处理过。跳过这一步，第一层卷积看到的分布完全不同。",
      },
      {
        title: "用全连接直接吃原始分辨率",
        detail: "先把空间尺寸用卷积和降采样减小，最后再接线性层。一开始就把 224×224 拉直，参数和过拟合都会失控。",
      },
    ],
    knobs: [
      { name: "核大小与层数", hint: "3×3 堆叠的感受野相当于更大的核，参数更少。" },
      { name: "通道数", hint: "每层滤波器个数。加通道比盲目加深更常是第一步。" },
      { name: "数据增强", hint: "翻转、裁剪属于模型的有效复杂度，和权重衰减一起看验证集。" },
    ],
    python: [
      {
        filename: "small_cnn.py",
        caption: "两类合成图：标签 0 左侧更亮，标签 1 右侧更亮。两次 2×2 池化后空间尺寸是 4×4。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)

          class SmallCNN(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.features = nn.Sequential(
                      nn.Conv2d(1, 8, kernel_size=3, padding=1),
                      nn.ReLU(),
                      nn.MaxPool2d(2),
                      nn.Conv2d(8, 16, kernel_size=3, padding=1),
                      nn.ReLU(),
                      nn.MaxPool2d(2),
                  )
                  self.head = nn.Linear(16 * 4 * 4, 2)

              def forward(self, x):
                  h = self.features(x)
                  return self.head(h.flatten(1))

          def make_batch(n=64):
              y = torch.randint(0, 2, (n,))
              x = torch.rand(n, 1, 16, 16) * 0.2
              cols = torch.arange(16)
              left = (cols < 8).float().view(1, 1, 1, 16)
              right = 1.0 - left
              mask = torch.where(y.view(n, 1, 1, 1) == 0, left, right)
              return x + mask, y

          model = SmallCNN()
          opt = torch.optim.Adam(model.parameters(), lr=1e-3)
          loss_fn = nn.CrossEntropyLoss()
          for step in range(30):
              x, y = make_batch()
              loss = loss_fn(model(x), y)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print("loss", round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["resnet", "mlp", "yolo"],
    sources: ["LeCun、Bottou、Bengio、Haffner, Gradient-based learning applied to document recognition, Proc. IEEE, 1998。"],
  },
  {
    id: "rnn",
    name: "循环网络 LSTM 与 GRU",
    nameEn: "RNN / LSTM / GRU",
    summary: "沿时间共享同一组权重，用隐藏状态压缩过去；LSTM 和 GRU 用门控减轻梯度消失。",
    family: "序列模型",
    tasks: ["timeseries", "nlp"],
    libraries: ["PyTorch"],
    aliases: ["RNN", "LSTM", "GRU", "循环神经网络"],
    principle: [
      {
        title: "沿时间展开的同一函数",
        paragraphs: [
          "朴素循环层计算 h_t = tanh(W x_t + U h_{t-1} + b)。W 和 U 在所有时刻相同，所以序列变长不会增加参数，代价是计算必须按时间顺序进行。把同一损失对 U 的梯度沿时间乘回去，就是通过时间的反向传播（BPTT）。这个乘积是矩阵的连乘：谱半径小于 1 时梯度指数变小，大于 1 时爆炸。爆炸可以用梯度裁剪压住，消失则让很多步之前的输入几乎得不到更新。",
          "因此朴素 RNN 能记住的依赖通常很短。把激活换成 ReLU 或仔细初始化只能缓解，不能从结构上保住「可选的长期记忆」。",
        ],
      },
      {
        title: "LSTM 把记忆和输出分开",
        paragraphs: [
          "LSTM 有一条细胞状态 c_t，它的更新是加法而不是每次都乘一个小的 tanh 导数。三个门都是 sigmoid，输出在 0 和 1 之间。遗忘门决定旧状态保留多少，输入门决定新的候选写入多少，输出门决定细胞状态的多少暴露给隐藏输出 h_t。梯度可以沿细胞状态的加法路径走很远，除非遗忘门长期接近 0。",
          "GRU 把细胞状态和隐藏状态合并，只用更新门和重置门：更新门在「保持旧状态」和「写入新候选」之间插值，重置门控制候选状态看多少历史。参数比 LSTM 少，很多任务上精度接近。选哪一个用验证集，不要凭名称。",
        ],
        formula: {
          tex: String.raw`c_t=f_t\odot c_{t-1}+i_t\odot \tilde{c}_t,\quad h_t=o_t\odot \tanh(c_t)`,
          caption: "LSTM。f、i、o 是遗忘门、输入门、输出门，tilde c 是候选细胞。GRU 没有单独的 c。",
        },
      },
      {
        title: "今天还用在哪里",
        paragraphs: [
          "长文本、可以用整段并行计算时，Transformer 通常更好，因为它没有按时间的串行链，远程依赖走注意力而不是细胞状态。循环网络仍然适合：序列不长、必须流式地在每个新时刻更新、设备上要省注意力的二次内存。时间序列预测里它也是深度模型的基线，但切分必须按时间。",
          "双向 RNN 同时看左右，只能用于整段都已经到达的编码，不能用于自回归生成。多层时，上一层的整个序列是下一层的输入。",
        ],
      },
    ],
    pros: [
      "参数量不随序列长度增长，流式推理只保留一个状态。",
      "LSTM/GRU 能学习比朴素 RNN 长得多的依赖。",
      "结构相对透明，适合作为序列任务的第一神经网络基线。",
    ],
    cons: [
      "训练不能在时间维上并行，长序列慢。",
      "极长依赖仍困难，实践里常被注意力取代。",
      "对时间泄露和错误切分没有保护，模型越大越会利用未来信息。",
    ],
    pitfalls: [
      {
        title: "用双向编码做下一个时刻的预测",
        detail: "反向层看见了未来。预测、交易、在线检测必须单向。",
      },
      {
        title: "不裁剪梯度",
        detail: "即使是 LSTM，错误的学习率仍会让门前的线性层爆炸。全局梯度范数裁剪是默认保险。",
      },
    ],
    knobs: [
      { name: "hidden_size 与层数", hint: "先单层、中等宽度。层数增加时打开 dropout。" },
      { name: "截断长度", hint: "BPTT 不必展开整段历史。截断太短就学不会跨过这个长度的依赖。" },
      { name: "单向或双向", hint: "生成和在线预测用单向。" },
    ],
    python: [
      {
        filename: "lstm_sequence.py",
        caption: "标签是序列和的符号。batch_first 把张量定成 (批, 时间, 特征)。只训练几十步，用来看损失和形状。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)

          class SeqClassifier(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.lstm = nn.LSTM(input_size=1, hidden_size=16, batch_first=True)
                  self.fc = nn.Linear(16, 1)

              def forward(self, x):
                  _, (h, _) = self.lstm(x)
                  return self.fc(h[-1]).squeeze(-1)

          def make_batch(n=64, length=12):
              x = torch.randn(n, length, 1)
              y = (x.sum(dim=(1, 2)) > 0).float()
              return x, y

          model = SeqClassifier()
          opt = torch.optim.Adam(model.parameters(), lr=1e-2)
          loss_fn = nn.BCEWithLogitsLoss()
          for _ in range(40):
              x, y = make_batch()
              loss = loss_fn(model(x), y)
              opt.zero_grad()
              loss.backward()
              nn.utils.clip_grad_norm_(model.parameters(), 1.0)
              opt.step()
          print("loss", round(float(loss.detach()), 3), "logits", tuple(model(x[:2]).detach().round(decimals=2)))
        `),
      },
    ],
    related: ["transformer", "deep-forecast", "hmm"],
    sources: [
      "Hochreiter 与 Schmidhuber, Long short-term memory, Neural Computation, 1997。",
      "Cho 等, Learning phrase representations using RNN encoder-decoder (GRU), EMNLP, 2014。",
    ],
  },
  {
    id: "transformer",
    name: "Transformer",
    nameEn: "Transformer",
    summary: "用自注意力在序列的任意两点之间直接传递信息，并用位置编码补回顺序。",
    family: "注意力",
    tasks: ["nlp", "timeseries"],
    libraries: ["PyTorch"],
    aliases: ["transformer", "自注意力", "self-attention"],
    principle: [
      {
        title: "缩放点积注意力",
        paragraphs: [
          "每个位置产生查询 q、键 k 和值 v，都是该位置向量的线性变换。位置 i 对位置 j 的注意力权重，来自 qᵢ 和 kⱼ 的点积。点积的方差随维度 d 增大，softmax 会变得极尖，梯度变差，所以除以 sqrt(d)。权重对所有被允许看到的位置归一化，再对 v 加权求和。输出是「按相关性混合其他位置的值」。",
          "多头把这个过程做 h 次，每次用较小的维度，再拼接起来线性变换。不同的头可以关注不同的偏移或不同的特征子空间。这是容量，不是可解释性的保证：单个头的权重图有时能看出结构，有时不能。",
        ],
        formula: {
          tex: String.raw`\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V`,
          caption: "掩码把不允许的位置在 softmax 之前设为负无穷，使其权重为 0。",
        },
      },
      {
        title: "顺序、残差和三种用法",
        paragraphs: [
          "注意力本身对位置置换是等变的：不放位置信息，模型不知道谁在谁前面。原论文用正弦位置编码，后来也用可学习的绝对位置或旋转位置编码（RoPE）。位置方案会影响能外推到多长的序列。",
          "每一层是注意力加前馈网络，两边都有残差和层归一化，否则几十层堆不起来。编码器双向看全句，适合理解和分类。解码器加上因果掩码，位置 t 只能看 ≤ t，适合自回归生成。编码器–解码器用交叉注意力让解码端查询编码端，适合机器翻译这类「读入再写出」。时间序列可以把每个时间步当成一个 token，但要遵守因果掩码，不能让预测看见未来。",
        ],
      },
      {
        title: "代价",
        paragraphs: [
          "自注意力的时间和内存是序列长度的平方。长度到几千以上要稀疏注意力、滑动窗口或线性近似，那些是后续工作，不是这页的基本公式。和 RNN 相反，训练时所有位置可以并行；推理生成时解码器仍然要一步步长，因为下一步依赖刚写出的 token。",
          "Transformer 没有卷积的局部偏置，小数据上容易比 CNN 或 RNN 更依赖正则、预训练和数据量。它不是任何表格问题的默认升级。",
        ],
      },
    ],
    pros: [
      "任意两点的路径长度是常数，不靠隐藏状态慢慢传递。",
      "训练可在序列维并行。",
      "同一块注意力换上不同的掩码和嵌入，就能做编码、生成或跨模态条件。",
    ],
    cons: [
      "长度二次方的开销。",
      "必须另加位置信息，外推长度依赖位置方案。",
      "小数据上归纳偏置弱于卷积和循环网络。",
    ],
    pitfalls: [
      {
        title: "分类任务误用因果掩码，或预测任务忘了掩码",
        detail: "双向编码会泄露未来。时间序列和生成必须确认位置 t 的注意力行在 j > t 处是负无穷。",
      },
      {
        title: "布尔掩码的约定随框架版本变化",
        detail: "有的实现 True 表示「挡住」，有的表示「保留」。示例用加性的负无穷掩码，少依赖布尔约定。",
      },
    ],
    knobs: [
      { name: "d_model 与头数", hint: "d_model 必须能被头数整除。头数多而每头维度过小，单头的表达会变差。" },
      { name: "层数与 dropout", hint: "小数据上 2 到 4 层加上 dropout 和权重衰减，比 12 层更容易训练。" },
      { name: "序列长度", hint: "二次内存。先确定你真的需要全长注意力，还是窗口就够。" },
    ],
    python: [
      {
        filename: "tiny_encoder.py",
        caption: "双向编码器做分类：标签是「token 3 是否出现」。结构是 Transformer，任务故意很简单，用来看清形状而不是语言能力。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)

          class EncoderClassifier(nn.Module):
              def __init__(self, vocab=40, d_model=32, nhead=4, layers=2, maxlen=16):
                  super().__init__()
                  self.emb = nn.Embedding(vocab, d_model)
                  self.pos = nn.Embedding(maxlen, d_model)
                  layer = nn.TransformerEncoderLayer(
                      d_model=d_model,
                      nhead=nhead,
                      dim_feedforward=64,
                      dropout=0.0,
                      batch_first=True,
                  )
                  self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
                  self.fc = nn.Linear(d_model, 2)
                  self.maxlen = maxlen

              def forward(self, tokens):
                  b, length = tokens.shape
                  pos = torch.arange(length, device=tokens.device).unsqueeze(0).expand(b, length)
                  h = self.emb(tokens) + self.pos(pos)
                  h = self.encoder(h)
                  return self.fc(h.mean(dim=1))

          def make_batch(n=64, length=16, vocab=40):
              tokens = torch.randint(0, vocab, (n, length))
              y = (tokens == 3).any(dim=1).long()
              return tokens, y

          model = EncoderClassifier()
          opt = torch.optim.Adam(model.parameters(), lr=1e-3)
          loss_fn = nn.CrossEntropyLoss()
          for _ in range(40):
              tokens, y = make_batch()
              loss = loss_fn(model(tokens), y)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print("loss", round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["bert", "gpt", "rnn"],
    sources: ["Vaswani 等, Attention Is All You Need, NeurIPS, 2017。"],
  },
  {
    id: "bert",
    name: "BERT 式编码器",
    nameEn: "BERT-style Encoder",
    summary: "用掩码语言建模预训练双向 Transformer，再把整句表示微调到分类或抽取。",
    family: "预训练语言模型",
    tasks: ["nlp", "representation", "classification"],
    libraries: ["transformers", "PyTorch"],
    aliases: ["BERT", "掩码语言建模", "MLM", "编码器"],
    principle: [
      {
        title: "双向，所以不能用来逐词生成",
        paragraphs: [
          "BERT 是 Transformer 编码器：每一层都能看见整段的左右上下文。预训练的主要任务是掩码语言建模。输入里大约 15% 的 token 被选中，模型要根据其余位置恢复原词。因为看见了右侧，它学到的是「填空」，不是「给定左边写下一个」。直接拿它自回归续写是错的用法。",
          "被选中的位置并不总换成 [MASK]：原论文里约 80% 换成特殊符号，10% 换成随机词，10% 保持原词。这样微调时即使没有 [MASK]，表示也不会完全陌生。下一个句子预测（NSP）是同时期的第二任务，RoBERTa 等后续工作去掉它仍然更好。不要把 NSP 当成编码器预训练的必要部分。",
        ],
      },
      {
        title: "怎么接到下游",
        paragraphs: [
          "句级分类通常取第一个位置 [CLS] 的向量，或对所有 token 做掩码平均池化，再加一个线性层。词级任务（命名实体）用每个位置自己的向量。微调时预训练权重是初始化，学习率应比从头训练小，以免几步之内把语言表示冲掉。",
          "中文 BERT 常常是字级词表。输入要经过和预训练完全相同的分词器，包括最大长度、截断和填充。换一个分词器，嵌入矩阵对不上。",
        ],
      },
      {
        title: "它学到的是语料里的统计",
        paragraphs: [
          "掩码任务迫使表示利用双向上下文，所以句法和一定的指代会出现在探测实验里。这不等于模型「理解」了事实，也不保证校准的概率。领域差很远时（医学、法律、古汉语），继续在域内做掩码预训练或换域内模型，通常比直接微调通用 BERT 好。标签很少时，先用线性探测看 [CLS] 是否已经线性可分，再决定是否全参数微调。",
        ],
      },
    ],
    pros: [
      "双向上下文适合分类、抽取和句对判断。",
      "预训练把大语料上的统计带到小标注集上。",
      "接口稳定：分词器、模型、池化、线性头。",
    ],
    cons: [
      "不能按概率分解逐词生成。",
      "预训练和微调的计算和显存都不小，短文本小数据未必打得过词袋线性模型。",
      "对分词、最大长度和领域偏移敏感。",
    ],
    pitfalls: [
      {
        title: "池化时把填充位置算进去",
        detail: "平均池化必须乘 attention mask，否则短句的向量被 [PAD] 稀释，长短不同的句子不可比。",
      },
      {
        title: "学习率沿用预训练或从头训练的大小",
        detail: "微调常用更小的学习率，并只训几个 epoch。过大时训练损失下降，验证很快变差。",
      },
    ],
    knobs: [
      { name: "池化", hint: "[CLS] 或掩码平均。用验证集比，不要同时换十个别的因素。" },
      { name: "最大长度", hint: "截断会扔信息，加长则平方增加注意力内存。" },
      { name: "微调学习率", hint: "常用 1e-5 到 5e-5 这一档，具体看模型和批量。" },
    ],
    python: [
      {
        filename: "bert_features.py",
        caption: "取出 bert-base-chinese 的 [CLS] 向量。首次运行要下载权重。分类还需另接线性层，在你的标签上微调；这里只展示编码接口。",
        requires: "transformers、PyTorch",
        code: code(`
          import torch
          from transformers import AutoModel, AutoTokenizer

          name = "bert-base-chinese"
          tokenizer = AutoTokenizer.from_pretrained(name)
          model = AutoModel.from_pretrained(name)
          model.eval()

          texts = ["这部电影很好看", "情节拖沓，不推荐"]
          batch = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
          with torch.no_grad():
              out = model(**batch)
          cls = out.last_hidden_state[:, 0]
          # 掩码平均，避免把 PAD 算进句子向量
          mask = batch["attention_mask"].unsqueeze(-1).float()
          pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)
          print("cls", tuple(cls.shape), "pooled", tuple(pooled.shape))
        `),
      },
    ],
    related: ["gpt", "transformer", "simclr"],
    sources: ["Devlin 等, BERT: Pre-training of deep bidirectional transformers, NAACL, 2019。"],
  },
  {
    id: "gpt",
    name: "GPT 式解码器",
    nameEn: "GPT-style Decoder",
    summary: "用因果掩码的 Transformer 预测下一个 token，把联合分布写成从左到右的条件概率连乘。",
    family: "预训练语言模型",
    tasks: ["nlp", "generative", "representation"],
    libraries: ["PyTorch"],
    aliases: ["GPT", "因果语言模型", "自回归", "decoder-only"],
    principle: [
      {
        title: "联合分布的链式分解",
        paragraphs: [
          "一段 token 的概率写成 P(x) = Π_t P(x_t | x_<t)。每一项由同一个网络输出：在位置 t，因果掩码保证注意力只能看见 t 及更早的位置，网络给出词表上的 logits，softmax 后是下一个 token 的分布。训练损失是这些位置上的交叉熵，也就是负对数似然。因为目标就是输入自己向右错一位，不需要额外的标注。",
          "这和 BERT 的差别是掩码方向和训练目标，不是「解码器更高级」。编码器擅长填空和双向判断；因果解码器擅长按这个分解去生成。用解码器做分类是可以的（取最后一个位置的向量），但那不是它的预训练目标本身。",
        ],
        formula: {
          tex: String.raw`\log P(x)=\sum_t \log P(x_t\mid x_{<t})`,
          caption: "训练时所有位置的条件概率一次前向就能算完；生成时要逐个采样再送回去。",
        },
      },
      {
        title: "生成是一个循环",
        paragraphs: [
          "给定前缀，取出最后一个位置的分布，采样或取最大，把新 token 接到末尾，再前向一次。贪心取最大会重复、平淡。温度把 logits 除以 T：T < 1 分布更尖，T > 1 更平。top-p 在累积概率达到 p 的最小词集合里重新归一化再采样，砍掉长尾。这些都是解码策略，不改变已经训练好的模型，但会明显改变样本。",
          "停止符、最大长度和重复惩罚属于解码，不属于网络结构。不设停止条件，模型会一直写到你规定的步数。",
        ],
        steps: [
          "把前缀编码成 token id。",
          "前向，只读最后一个位置的 logits。",
          "按温度和 top-p 采样下一个 id。",
          "追加到序列，直到停止符或长度上限。",
        ],
      },
      {
        title: "能力从哪里来，以及不来自哪里",
        paragraphs: [
          "预训练在大规模文本上最小化下一个词的损失。流畅、一定的知识和格式跟随，是这个目标加上数据、参数量的结果，不是架构名字带来的。它会把语料里的错误统计和虚构一起学进去。把生成文本当事实用之前，需要外部约束：检索、引用、或让系统只在给定材料上抽取。",
          "微调（包括指令微调和偏好优化）改变的是条件分布朝哪种回答倾斜，不保证事实正确。示例下面用一个字符级小模型演示掩码和生成循环；它不会写出通顺的中文。真正的 GPT 权重大几个数量级，接口仍是「logits → 采样 → 追加」。",
        ],
      },
    ],
    pros: [
      "似然定义清楚，训练目标和下一个 token 的使用方式一致。",
      "同一模型可以续写、在提示下完成格式，也可以取隐藏状态做表示。",
      "生成质量可以通过解码策略调节，而不必重新训练。",
    ],
    cons: [
      "生成是串行的，长文本成本高。",
      "暴露偏差：训练时条件是真实前缀，生成时条件是自己的输出，错误会累积。",
      "流利不等于正确，概率也未经过事实校准。",
    ],
    pitfalls: [
      {
        title: "评估时把测试文本也算进提示再报困惑度",
        detail: "困惑度的条件只能是模型在该位置被允许看见的前缀。把答案写进提示再评分，测的是复制。",
      },
      {
        title: "温度和 top-p 不写入实验记录",
        detail: "同一权重、不同解码，样本完全不同。比较模型时固定解码。",
      },
    ],
    knobs: [
      { name: "温度", hint: "小于 1 更保守。接近 0 时近似贪心。" },
      { name: "top-p", hint: "0.9 左右常作为起点。越小候选越少。" },
      { name: "上下文长度", hint: "超过训练长度的位置编码可能失效，先确认模型的最大位置。" },
    ],
    python: [
      {
        filename: "tiny_causal_lm.py",
        caption: "字符级因果模型，只在一个固定句子上过拟合，用来看掩码和生成循环。负无穷掩码挡住未来位置。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          text = "abababcabababc"
          chars = sorted(set(text))
          stoi = {c: i for i, c in enumerate(chars)}
          data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
          vocab = len(chars)

          class CausalLM(nn.Module):
              def __init__(self, d_model=32):
                  super().__init__()
                  self.emb = nn.Embedding(vocab, d_model)
                  self.pos = nn.Embedding(64, d_model)
                  layer = nn.TransformerEncoderLayer(
                      d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.0, batch_first=True
                  )
                  self.encoder = nn.TransformerEncoder(layer, num_layers=2)
                  self.fc = nn.Linear(d_model, vocab)

              def forward(self, tokens):
                  b, length = tokens.shape
                  pos = torch.arange(length, device=tokens.device).unsqueeze(0)
                  h = self.emb(tokens) + self.pos(pos)
                  causal = torch.triu(torch.full((length, length), float("-inf"), device=tokens.device), diagonal=1)
                  h = self.encoder(h, mask=causal)
                  return self.fc(h)

          model = CausalLM()
          opt = torch.optim.Adam(model.parameters(), lr=3e-3)
          x = data[:-1].unsqueeze(0)
          y = data[1:].unsqueeze(0)
          for _ in range(80):
              logits = model(x)
              loss = nn.functional.cross_entropy(logits.view(-1, vocab), y.view(-1))
              opt.zero_grad()
              loss.backward()
              opt.step()

          @torch.no_grad()
          def generate(prefix, steps, temperature=0.8):
              ids = prefix.clone()
              for _ in range(steps):
                  logits = model(ids[:, -64:])[:, -1] / temperature
                  probs = torch.softmax(logits, dim=-1)
                  nxt = torch.multinomial(probs, num_samples=1)
                  ids = torch.cat([ids, nxt], dim=1)
              return ids

          out = generate(data[:4].view(1, -1), steps=12)
          print("loss", round(float(loss.detach()), 3))
          print("".join(chars[i] for i in out[0].tolist()))
        `),
      },
    ],
    related: ["bert", "transformer", "diffusion"],
    sources: ["Radford 等, Improving language understanding by generative pre-training, 2018。因果分解是语言模型的标准写法。"],
  },
  {
    id: "resnet",
    name: "残差网络",
    nameEn: "ResNet",
    summary: "让每一层学习相对输入的残差，并用恒等捷径把梯度送到很深的卷积网络。",
    family: "卷积网络",
    tasks: ["vision", "classification"],
    libraries: ["PyTorch"],
    aliases: ["ResNet", "残差", "shortcut"],
    principle: [
      {
        title: "退化问题不是过拟合",
        paragraphs: [
          "He 等人观察到：把网络单纯加深，训练误差会先降后升。更深的模型包含浅模型作为特例（多出来的层若学成恒等映射，训练误差至少不应更差），优化却找不到这个解。这是优化上的退化，不是验证集才变差的那种过拟合。",
          "残差块改成学习 F(x)，输出 y = F(x) + x。若最优接近恒等，F 只要接近 0，比直接让若干层乘起来等于恒等容易。捷径上没有可学习的变换时，梯度至少有一条不经过 F 的通路回到前面的层。",
        ],
        formula: {
          tex: String.raw`y=F(x,\{W_i\})+x`,
          caption: "通道数或步幅改变时，捷径改为 1×1 卷积加批量归一化，使两边形状一致：y = F(x) + W_s x。",
        },
      },
      {
        title: "块里有什么",
        paragraphs: [
          "基本块是两个 3×3 卷积，各自后面有批量归一化，相加之后再 ReLU。瓶颈块是 1×1 降通道、3×3、1×1 升通道，用在更深的 ResNet-50 及以上，把 3×3 的计算放在较瘦的通道上。下采样发生在某个块的第一个卷积（步幅 2）和捷径的 1×1 上。",
          "批量归一化在残差网络里几乎是标配，它稳住每层输入的尺度，使较大学习率还能训。推理时用训练过程中累积的均值和方差，不要再用当前小批的统计量。",
        ],
      },
      {
        title: "它是骨干，不是整个任务",
        paragraphs: [
          "ImageNet 上的分类头是全局池化加线性层。检测和分割把分类头换成自己的头，骨干仍提供多尺度特征图。预训练骨干迁移时，小数据集常常冻住前几层，只微调后面的阶段和头；学习率过大仍会把预训练滤波器冲掉。",
          "残差解决的是深度优化，不自动解决数据不够、标签噪声和分布偏移。深度从 18 加到 152 若验证不涨，应查数据和正则，而不是继续加。",
        ],
      },
    ],
    pros: [
      "可以稳定训练几十到上百层的卷积网络。",
      "残差块成为视觉骨干的默认构件，预训练权重易得。",
      "恒等捷径不增加推理时必须的矩阵形状难题（形状不变时）。",
    ],
    cons: [
      "显存随分辨率和深度增长，捷径也要保存激活以供反传。",
      "批量归一化依赖足够大的批。",
      "对非图像的表格数据没有特别好处。",
    ],
    pitfalls: [
      {
        title: "相加的两边形状不一致",
        detail: "通道或空间尺寸不同时必须走投影捷径。直接相加会在运行时失败，或者若误用插值，语义也不再是论文里的捷径。",
      },
      {
        title: "推理时仍用训练模式的批量归一化",
        detail: "model.eval() 会切换到累积统计量。漏掉它，小批推理的结果随批内其他样本变化。",
      },
    ],
    knobs: [
      { name: "深度与瓶颈", hint: "小图像用基本块的浅 ResNet；大任务再用瓶颈块。" },
      { name: "步幅放在哪里", hint: "下采样决定了后面特征图的分辨率和感受野。" },
      { name: "冻结哪几段", hint: "数据少时冻住靠近输入的阶段，只训练高层和分类头。" },
    ],
    python: [
      {
        filename: "residual_block.py",
        caption: "形状不变的残差块。步幅或通道变化时，捷径要换成 1×1 卷积，使残差和捷径可以相加。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          class ResidualBlock(nn.Module):
              def __init__(self, channels):
                  super().__init__()
                  self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                  self.bn1 = nn.BatchNorm2d(channels)
                  self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
                  self.bn2 = nn.BatchNorm2d(channels)

              def forward(self, x):
                  h = torch.relu(self.bn1(self.conv1(x)))
                  h = self.bn2(self.conv2(h))
                  return torch.relu(h + x)

          torch.manual_seed(0)
          block = ResidualBlock(8)
          block.train()
          x = torch.randn(4, 8, 16, 16)
          y = block(x)
          loss = y.pow(2).mean()
          loss.backward()
          print(tuple(y.shape), "loss", round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["cnn", "yolo", "mlp"],
    sources: ["He、Zhang、Ren、Sun, Deep residual learning for image recognition, CVPR, 2016。"],
  },
  {
    id: "yolo",
    name: "YOLO 式检测",
    nameEn: "YOLO-style Detection",
    summary: "把检测当成一次前向回归：网格上的每个位置直接预测框、物体性和类别，再用非极大值抑制去重。",
    family: "检测",
    tasks: ["vision"],
    libraries: ["NumPy"],
    aliases: ["YOLO", "单阶段检测", "目标检测", "NMS"],
    principle: [
      {
        title: "一次前向，而不是先提案再分类",
        paragraphs: [
          "两阶段检测先产生候选框，再对每个候选做分类和框回归。YOLO 一族把整张图划成网格，每个格子（或每个锚点、每个查询）直接预测：框的中心、宽高、是否有物体、以及类别。网络只跑一次。后续版本去掉了手工锚框、改了标签分配和损失函数，但「单阶段、密集预测、再做去重」这个骨架还在。",
          "一个物体在训练时只应由少数位置负责，否则所有格子都去预测它。早期 YOLO 用格子中心落在谁那里谁负责；后来用锚框的交并比或最优传输来分配正样本。负样本远多于正样本，分类损失若不做平衡或用 focal loss 一类的重加权，模型会倾向全猜背景。",
        ],
      },
      {
        title: "输出张量里有什么",
        paragraphs: [
          "简化后，每个空间位置的向量是 (c_x, c_y, w, h, objectness, 类别分数)。中心可以相对格子再加偏移，宽高可以相对锚框取指数；这些编码各版本不同。推理时先把编码还原成图像坐标上的左上角和右下角，再用物体性乘类别分数得到置信度，丢掉低于阈值的框。",
          "相邻格子常常对同一物体给出重叠框。非极大值抑制（NMS）按置信度排序，保留当前框，删掉与它交并比过高且类别相同的其余框。阈值低则重复框多，阈值高则挨得很近的两个真物体会被并掉。NMS 是后处理，一般不参与反传。",
        ],
        steps: [
          "前向得到每个位置的框和分数。",
          "按训练时的编码还原到图像坐标。",
          "丢掉置信度低于阈值的框。",
          "按类别做 NMS，输出剩余框。",
        ],
      },
      {
        title: "这页不覆盖哪一个版本的全部细节",
        paragraphs: [
          "YOLOv1 到最新的单阶段检测器在赋值策略、是否使用锚框、分类损失和数据增强上都不相同。把某一版的默认超参当成「YOLO 的定义」会错。评估用数据集上的 mAP：在若干交并比阈值上计算精确率和召回率。只看肉眼挑出的几张图不能代表漏检和误检。",
          "训练一个可用的检测器需要标注框、大量增强和完整的赋值实现。下面的代码只演示解码和 NMS，输入是手工填的预测张量，用来看清后处理，而不是训练。",
        ],
      },
    ],
    pros: [
      "单次前向，延迟适合实时。",
      "全局看图，不会只在局部提案里打转。",
      "后处理（阈值和 NMS）与网络分开，便于单独调试。",
    ],
    cons: [
      "小物体和极密集物体仍然困难，网格太粗时尤其如此。",
      "正负样本不平衡，标签分配是精度的关键，也是版本差异所在。",
      "NMS 对重叠的同类物体不友好。",
    ],
    pitfalls: [
      {
        title: "训练编码和推理解码不一致",
        detail: "中心是相对格子还是绝对坐标、宽高是否取过对数，必须和训练代码成对。差一个 sigmoid，框会飞到图像外。",
      },
      {
        title: "用分类准确率评价检测",
        detail: "检测的单位是框。应报在固定交并比下的精确率、召回率和 mAP，并看小、中、大物体各自的数字。",
      },
    ],
    knobs: [
      { name: "置信度阈值", hint: "精确率和召回率的直接开关。按验证集的 PR 曲线选。" },
      { name: "NMS 的 IoU 阈值", hint: "物体经常重叠时调高，否则两个真框会被合成一个。" },
      { name: "输入分辨率", hint: "提高分辨率比加深网络更直接地帮助小物体，代价是算力。" },
    ],
    python: [
      {
        filename: "yolo_decode.py",
        caption: "一个 2×2 网格、2 个类别的假预测。第 (0,0) 格有一个高分框，第 (0,1) 格有一个同类的重叠框，NMS 应留下分高的那个。真实模型的坐标编码比这里多一步还原。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          def iou(a, b):
              x1, y1 = max(a[0], b[0]), max(a[1], b[1])
              x2, y2 = min(a[2], b[2]), min(a[3], b[3])
              inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
              area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
              area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
              return inter / (area_a + area_b - inter + 1e-9)

          def nms(boxes, thr):
              order = sorted(boxes, key=lambda b: -b[4])
              keep = []
              while order:
                  cur = order.pop(0)
                  keep.append(cur)
                  order = [b for b in order if b[5] != cur[5] or iou(cur, b) < thr]
              return keep

          def decode(pred, conf_thres=0.25):
              # pred: H, W, 5 + C = cx, cy, w, h, objectness, class probs
              boxes = []
              height, width, channels = pred.shape
              classes = channels - 5
              for i in range(height):
                  for j in range(width):
                      obj = pred[i, j, 4]
                      cls = pred[i, j, 5:]
                      k = int(cls.argmax())
                      score = float(obj * cls[k])
                      if score < conf_thres:
                          continue
                      cx, cy, w, h = pred[i, j, :4]
                      boxes.append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, score, k))
              return nms(boxes, thr=0.5)

          pred = np.zeros((2, 2, 7), dtype=float)
          pred[0, 0, :] = [0.30, 0.30, 0.40, 0.40, 0.90, 0.80, 0.20]
          pred[0, 1, :] = [0.34, 0.32, 0.40, 0.40, 0.50, 0.70, 0.30]
          for box in decode(pred):
              x1, y1, x2, y2, score, cls = box
              print([round(float(x1), 3), round(float(y1), 3), round(float(x2), 3), round(float(y2), 3), round(float(score), 3), cls])
        `),
      },
    ],
    related: ["cnn", "resnet", "mlp"],
    sources: ["Redmon、Divvala、Girshick、Farhadi, You Only Look Once, CVPR, 2016。后续版本的赋值和损失已有变化，这页只保留单阶段检测的共同结构。"],
  },
];
