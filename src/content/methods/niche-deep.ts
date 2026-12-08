import type { Method } from "../types";
import { code } from "../text";

export const deepExtraMethods: Method[] = [
  {
    id: "vit",
    name: "视觉 Transformer",
    nameEn: "Vision Transformer",
    summary: "把图像切成小块当作词，加上位置编码后用标准 Transformer 编码器做分类。",
    family: "视觉",
    tasks: ["vision", "classification"],
    libraries: ["PyTorch"],
    aliases: ["ViT", "视觉Transformer"],
    principle: [
      {
        title: "图像块就是 token",
        paragraphs: [
          "卷积的归纳偏置是局部性和平移。ViT 几乎不用这些：把图像分成不重叠的 P×P 小块，每块拉直后线性映射成向量，再加上可学习的位置编码和一个分类 token，送进普通的 Transformer 编码器。分类读分类 token 的输出。块与块之间从第一层就能互相看见，没有卷积那种逐层扩大的感受野。",
          "没有卷积偏置的代价是数据。在 ImageNet 这种规模上从头训练，ViT 常常不如同样算力的卷积网；在更大的数据集上预训练之后，它能超过卷积网。位置编码决定了它能不能用到训练时没见过的分辨率。",
        ],
      },
      {
        title: "块大小是分辨率和成本的交换",
        paragraphs: [
          "块越大，token 越少，注意力的平方成本越低，细节越少。16×16 是常见起点。小物体任务若块太大，物体会掉进一个块里和其他纹理平均掉。混合模型（卷积提取局部、Transformer 做全局）是在把偏置加回来。",
          "下面的例子用 8×8 的假图像、块大小 4，只检查张量形状和损失能下降。它不是一张能迁移的预训练权重。",
        ],
      },
      {
        title: "和 CNN 怎么选",
        paragraphs: [
          "数据量中等、分辨率高、局部纹理重要，先用卷积或 ResNet。数据是大规模预训练加上全局关系（检测里的长距离、多模态对齐），再考虑 ViT 或它的分层变体。不要把「用了 Transformer」本身当成精度提升的原因。",
        ],
      },
    ],
    pros: ["全局关系在第一层就存在，不靠堆感受野。", "和文本 Transformer 共享实现。", "大规模预训练后迁移表现强。"],
    cons: ["缺少局部偏置，小数据上容易输给卷积。", "注意力随块数平方增长。", "位置编码限制分辨率外推。"],
    pitfalls: [
      { title: "小数据集从头训练 ViT 并和预训练卷积比", detail: "比较不公平。要么都从头训练，要么都用预训练。" },
      { title: "块大小和标注框的尺度不匹配", detail: "物体小于一个块时，分类 token 很难看见它。先算块的像素尺寸。" },
    ],
    knobs: [
      { name: "块大小", hint: "越小越贵、越能看细节。从 16 开始，小图用 8 或 4。" },
      { name: "深度与头数", hint: "小数据用浅网络加大 dropout，不要直接套 ViT-Large。" },
    ],
    python: [
      {
        filename: "vit_toy.py",
        caption: "8×8 单通道图，块大小 4，得到 4 个块再加一个分类 token。任务是整图两类，数据是合成的。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)

          class TinyViT(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.patch = nn.Linear(16, 32)
                  self.cls = nn.Parameter(torch.zeros(1, 1, 32))
                  self.pos = nn.Parameter(torch.zeros(1, 5, 32))
                  layer = nn.TransformerEncoderLayer(32, nhead=4, dim_feedforward=64, batch_first=True, dropout=0.0)
                  self.enc = nn.TransformerEncoder(layer, num_layers=2)
                  self.head = nn.Linear(32, 2)

              def forward(self, x):
                  b = x.shape[0]
                  patches = x.unfold(2, 4, 4).unfold(3, 4, 4)
                  patches = patches.contiguous().view(b, 4, 16)
                  tok = self.patch(patches)
                  cls = self.cls.expand(b, -1, -1)
                  h = self.enc(torch.cat([cls, tok], 1) + self.pos)
                  return self.head(h[:, 0])

          model = TinyViT()
          opt = torch.optim.Adam(model.parameters(), lr=1e-3)
          images = torch.rand(16, 1, 8, 8)
          labels = torch.randint(0, 2, (16,))
          for _ in range(20):
              loss = nn.functional.cross_entropy(model(images), labels)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["transformer", "cnn", "resnet"],
    sources: ["Dosovitskiy 等, An image is worth 16x16 words: Transformers for image recognition at scale, ICLR, 2021。"],
  },
  {
    id: "unet",
    name: "U-Net",
    nameEn: "U-Net",
    summary: "编码器逐级降采样，解码器逐级升采样，并用跳跃连接把同分辨率的细节接回去。",
    family: "视觉",
    tasks: ["vision"],
    libraries: ["PyTorch"],
    aliases: ["U-Net", "语义分割"],
    principle: [
      {
        title: "分类要丢掉位置，分割要留住",
        paragraphs: [
          "语义分割要对每个像素预测类别。若只把图像卷到一个向量再展开，边界会糊。U-Net 做成 U 形：左侧编码器用卷积和降采样提取上下文，右侧解码器把特征图升采样回原分辨率。每一级把编码器里同分辨率的特征图和升采样结果拼接，再卷积。拼接保留了精确定位所需的细节，深层特征提供这是什么。",
          "它最初用于生物医学图像，标注很少，所以大量使用弹性变形等增强，让有限的标注产生多种形变。跳跃连接是结构的核心，不是可有可无的残差。去掉跳跃，边界明显变差。",
        ],
      },
      {
        title: "损失在像素上极不平衡",
        paragraphs: [
          "背景像素远多于病灶。逐像素交叉熵会被背景主导。加权交叉熵或 Dice 损失直接优化重叠，常和交叉熵相加。评估看的是各类的 IoU 或 Dice，不是像素准确率。",
          "升采样可以用转置卷积或插值加卷积。转置卷积若核和步幅不匹配，会产生棋盘格伪影。插值再卷积更稳，表达力靠后面的卷积补。",
        ],
      },
      {
        title: "它后来成为扩散模型的骨干",
        paragraphs: [
          "去噪网络需要既看局部纹理又看全局结构，U-Net 的多尺度正好合适，时间步和条件用嵌入加进各层。那是生成模型里的用法，监督目标变成预测噪声，不是像素类别。分割任务本身的 U-Net 仍然是本页的定义。",
        ],
      },
    ],
    pros: ["跳跃连接同时保留细节和上下文。", "小数据集上配合增强仍然能训练。", "多尺度结构后来被许多密集预测任务借用。"],
    cons: ["显存随分辨率和特征图拷贝增长。", "像素损失容易被背景主导。", "转置卷积可能引入棋盘格。"],
    pitfalls: [
      { title: "用像素准确率报告分割", detail: "背景占 99% 时准确率没有信息。报告前景的 Dice 或 IoU。" },
      { title: "拼接时空间尺寸差一像素", detail: "奇数尺寸的降采样再升采样会对不齐。裁剪或填充到相同大小再拼接。" },
    ],
    knobs: [
      { name: "深度与通道数", hint: "每下一层通道加倍是经典设置。显存不够先减通道，不要先删跳跃。" },
      { name: "损失", hint: "前景稀少时用 Dice 或加权交叉熵，权重按类频率的倒数。" },
    ],
    python: [
      {
        filename: "unet_toy.py",
        caption: "一层下采样和一层上采样，跳跃是同分辨率特征的拼接。输入 16×16，输出每个像素两类。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          class TinyUNet(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.down = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
                  self.mid = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.ReLU())
                  self.up = nn.ConvTranspose2d(16, 8, 2, stride=2)
                  self.out = nn.Conv2d(16, 2, 3, padding=1)

              def forward(self, x):
                  skip = nn.functional.relu(nn.Conv2d(1, 8, 3, padding=1).to(x.device)(x)) if False else x
                  d = self.down(x)
                  m = self.mid(d)
                  u = self.up(m)
                  return self.out(torch.cat([u, d.repeat_interleave(2, 2).repeat_interleave(2, 3)[:, :, : u.shape[2], : u.shape[3]]], 1))

          torch.manual_seed(0)
          model = TinyUNet()
          opt = torch.optim.Adam(model.parameters(), lr=1e-3)
          images = torch.rand(4, 1, 16, 16)
          target = torch.randint(0, 2, (4, 16, 16))
          for _ in range(5):
              logits = model(images)
              loss = nn.functional.cross_entropy(logits, target)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(tuple(logits.shape), round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["cnn", "resnet", "diffusion"],
    sources: ["Ronneberger、Fischer、Brox, U-Net: convolutional networks for biomedical image segmentation, MICCAI, 2015。"],
  },
  {
    id: "word2vec",
    name: "Word2Vec 与 FastText",
    nameEn: "Word2Vec and FastText",
    summary: "用预测上下文或中心词训练词向量，使经常一起出现的词在向量空间里靠近。",
    family: "表示学习",
    tasks: ["nlp", "representation"],
    libraries: ["PyTorch"],
    aliases: ["Word2Vec", "Skip-gram", "CBOW", "FastText", "词向量"],
    principle: [
      {
        title: "预测上下文就是表示",
        paragraphs: [
          "分布假说说，出现在相似上下文里的词意义相近。Skip-gram 用中心词预测周围的词，CBOW 用周围的词预测中心词。词表很大时不用完整 softmax，而用负采样：真实上下文是正样本，从词频分布里抽若干词当负样本，损失是逻辑回归。抽负样本的分布通常是词频的 3/4 次方，以免高频词垄断。",
          "训好的是嵌入矩阵。相似度用余弦。向量可以做类比的加减，这是经验现象，不是模型被优化的目标。方向取决于语料里的共现，偏见也会在向量里。",
        ],
      },
      {
        title: "FastText 把词拆成字符 n-gram",
        paragraphs: [
          "Word2Vec 里没见过的词没有向量。FastText 让词的向量等于它的字符 n-gram 向量之和，未登录词只要字符片段见过就能组合出来。形态丰富的语言上这很重要。英语里它也能处理拼写变体。代价是存储 n-gram 表，纯查找比 Word2Vec 重。",
          "两者都是静态向量：同一个词在任何句子里向量相同，不处理一词多义。需要语境时用 BERT 一类的上下文表示。静态向量仍然是强基线，也适合作为模型的初始化。",
        ],
      },
      {
        title: "窗口和词频是定义",
        paragraphs: [
          "窗口大，向量更反映主题；窗口小，更反映句法和搭配。极高频词可以下采样，否则「的」和谁都共现，梯度被它占据。评估可以用词相似度数据集，但和你的下游任务可能不一致。最终仍要看检索或分类是否变好。",
        ],
      },
    ],
    pros: ["无标注语料就能训练。", "负采样使大词表可行。", "FastText 能给未登录词一个向量。"],
    cons: ["静态向量，不随上下文变化。", "类比运算不可靠，不能当推理。", "语料偏见会直接进入最近邻。"],
    pitfalls: [
      { title: "不控制词频就解释最近邻", detail: "高频词会和所有人接近。先做下采样或看去中心化之后的邻居。" },
      { title: "把跳字模型的负采样当成完整 softmax 的似然", detail: "负采样优化的是分类真假上下文，不是词表上的归一化概率。" },
    ],
    knobs: [
      { name: "窗口", hint: "2 到 5 偏句法，10 以上偏主题。" },
      { name: "负样本数", hint: "常用 5 到 20。语料越大可以越少。" },
    ],
    python: [
      {
        filename: "skipgram.py",
        caption: "一个极小词表上的 skip-gram 负采样。真实训练用 gensim 或 fastText 官方实现，pip install gensim。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          vocab, dim = 12, 8
          center = nn.Embedding(vocab, dim)
          context = nn.Embedding(vocab, dim)
          opt = torch.optim.Adam(list(center.parameters()) + list(context.parameters()), lr=0.05)
          pair = torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
          for _ in range(40):
              c = pair[:, 0]
              pos = pair[:, 1]
              neg = torch.randint(0, vocab, (len(pair), 3))
              v = center(c)
              pos_score = (v * context(pos)).sum(1)
              neg_score = torch.bmm(context(neg), v.unsqueeze(2)).squeeze(2)
              loss = -torch.nn.functional.logsigmoid(pos_score).mean() - torch.nn.functional.logsigmoid(-neg_score).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["bert", "mlp", "truncated-svd"],
    sources: ["Mikolov 等, Distributed representations of words and phrases, NeurIPS, 2013。FastText：Bojanowski 等, 2017。"],
  },
  {
    id: "seq2seq",
    name: "序列到序列与注意力",
    nameEn: "Seq2Seq with Attention",
    summary: "编码器把输入压成状态，解码器逐步生成输出，注意力让每一步直接看输入的各个位置。",
    family: "序列模型",
    tasks: ["nlp", "timeseries"],
    libraries: ["PyTorch"],
    aliases: ["Seq2Seq", "序列到序列", "Bahdanau", "注意力"],
    principle: [
      {
        title: "没有注意力时，整句只有一个向量",
        paragraphs: [
          "早期序列到序列用循环编码器读完整句，最后一个隐状态交给解码器，解码器再一个词一个词地写。句子一长，最前面的信息被压没。Bahdanau 注意力在解码的每一步用当前隐状态对编码器每个位置打分，加权求和得到上下文向量，再去预测下一个词。梯度可以直接回到相关的输入位置。",
          "这是 Transformer 自注意力的前身，但还留着循环：编码器和解码器仍按时间步进，注意力只连接解码步和编码位置。Luong 提出了几种打分和「先预测还是先看上下文」的变体。概念相同。",
        ],
        formula: {
          tex: String.raw`c_t=\sum_i\alpha_{ti}h_i,\quad \alpha_{ti}=\mathrm{softmax}_i(e_{ti})`,
          caption: "e_ti 是解码状态与编码状态 h_i 的打分。α 在输入长度上归一化。",
        },
      },
      {
        title: "训练用教师强制，推理要自己喂自己",
        paragraphs: [
          "训练时解码器的输入通常是真实的上一个词，这叫教师强制，收敛快，但和推理不一致：推理时上一个词是模型自己采样的，错误会累积。计划采样按概率混入模型自己的输出，用来缩小这个差距。",
          "输出长度和输入长度可以不同，所以需要开始符和结束符。没有结束符，解码会写到最大长度。波束搜索在每一步保留若干候选整句，通常比贪心更好，也更慢。",
        ],
      },
      {
        title: "今天的位置",
        paragraphs: [
          "机器翻译的默认模型已经是 Transformer。序列到序列加注意力仍然值得学：它把「编码、逐步解码、对齐」拆开，注意力权重可以画成对齐图。短序列、流式、或者必须用循环保持常数内存时，它仍是合理结构。不要用它去和预训练大模型比翻译质量，那比的是数据和规模。",
        ],
      },
    ],
    pros: ["输入输出长度可以不同。", "注意力缓解固定向量的瓶颈，并对齐可视。", "是理解 Transformer 之前序列模型的必要一环。"],
    cons: ["编码器和解码器仍然串行。", "教师强制和推理不一致。", "长距离上仍不如自注意力稳。"],
    pitfalls: [
      { title: "推理时仍喂真实前一个词", detail: "那是教师强制，不是生成。评估生成必须用模型自己的输出或波束。" },
      { title: "忘记结束符，损失却按固定长度算", detail: "模型会在句尾继续产生垃圾。损失应掩掉填充，并教会结束符。" },
    ],
    knobs: [
      { name: "注意力打分", hint: "加性（Bahdanau）或点积（Luong）。点积更快，维数大时要缩放。" },
      { name: "教师强制比例", hint: "从 1 降到较小的值，让模型适应自己的错误。" },
    ],
    python: [
      {
        filename: "seq2seq_attention.py",
        caption: "编码器是 LSTM，解码一步用点积注意力读编码器全部位置。例子只做一步，损失是词表上的交叉熵。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          vocab, dim = 20, 16
          embed = nn.Embedding(vocab, dim)
          encoder = nn.LSTM(dim, dim, batch_first=True)
          dec_cell = nn.LSTMCell(dim, dim)
          out = nn.Linear(dim * 2, vocab)
          opt = torch.optim.Adam(list(embed.parameters()) + list(encoder.parameters()) + list(dec_cell.parameters()) + list(out.parameters()), lr=1e-2)
          src = torch.randint(1, vocab, (8, 5))
          tgt = torch.randint(1, vocab, (8,))
          for _ in range(20):
              enc, (h, c) = encoder(embed(src))
              h_t, _ = dec_cell(embed(tgt), (h[-1], c[-1]))
              score = torch.bmm(enc, h_t.unsqueeze(2)).squeeze(2)
              alpha = torch.softmax(score, dim=1)
              ctx = torch.bmm(alpha.unsqueeze(1), enc).squeeze(1)
              logits = out(torch.cat([h_t, ctx], dim=1))
              loss = nn.functional.cross_entropy(logits, tgt)
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3), tuple(alpha.shape))
        `),
      },
    ],
    related: ["rnn", "transformer", "word2vec"],
    sources: ["Sutskever、Vinyals、Le, Sequence to sequence learning with neural networks, NeurIPS, 2014。Bahdanau、Cho、Bengio, ICLR, 2015。"],
  },
  {
    id: "normalizing-flow",
    name: "归一化流",
    nameEn: "Normalizing Flow",
    summary: "用一串可逆变换把简单分布变成数据分布，并靠雅可比行列式精确计算似然。",
    family: "生成模型",
    tasks: ["generative", "probabilistic"],
    libraries: ["PyTorch"],
    aliases: ["归一化流", "RealNVP", "Glow", "flow"],
    principle: [
      {
        title: "可逆才有精确密度",
        paragraphs: [
          "从标准正态 z 出发，x = f(z)，若 f 可逆且可微，x 的对数密度等于 z 的对数密度减去 log|det ∂f/∂z|。VAE 只能优化似然的下界，GAN 没有似然，流模型把似然写精确。代价是 f 的雅可比行列式必须好算，所以不能用任意网络。",
          "RealNVP 的耦合层把坐标分成两半：一半原样通过，另一半加上由第一半算出来的缩放和平移。这个变换可逆，雅可比是三角的，行列式就是缩放项的和。多层堆叠并在层间交换两半，所有坐标都会被变换。Glow 用 1×1 卷积代替固定交换，使通道混合可学习。",
        ],
        formula: {
          tex: String.raw`\log p(x)=\log p(z)-\sum_i\log\left|\det\frac{\partial f_i}{\partial z_{i-1}}\right|`,
          caption: "z = f⁻¹(x)。训练最大化数据的对数密度。",
        },
      },
      {
        title: "表达力和体积",
        paragraphs: [
          "耦合层是体积跟踪的，不是任意微分同胚。层数不够时，模型表达不了复杂流形，似然会靠把质量铺开而不是贴着数据。层数多、缩放接近零时，数值上行列式会下溢，要实现在对数域。",
          "采样是正向通过所有层，一次得到一个样本，比扩散的多步去噪快，比自回归的逐维采样也快。密度估计是它相对 GAN 的优势；图像质量在同样时期常常不如 GAN，后来的流模型缩小了差距，但结构约束还在。",
        ],
      },
      {
        title: "和自回归模型的关系",
        paragraphs: [
          "自回归模型是一种特别的流：每个坐标只依赖前面的坐标，雅可比也是三角的。它的似然同样精确，采样必须按顺序。耦合流牺牲一点结构自由度，换来并行。两者都要求你真的写出行列式，不能只训练一个重构。",
        ],
      },
    ],
    pros: ["似然精确，可以比较密度和检测低概率点。", "采样是一次可逆前向。", "耦合层的雅可比是三角的，行列式便宜。"],
    cons: ["变换必须可逆，网络结构受限制。", "高维图像上要很多层才够表达。", "数值稳定依赖对数行列式的实现。"],
    pitfalls: [
      { title: "忘记加上对数行列式", detail: "只让 z 靠近数据的重构，学到的不是归一化密度，概率不会积分到 1。" },
      { title: "缩放用 exp 但不裁剪", detail: "对数尺度很大时训练发散。对缩放的对数做 tanh 压缩是常见稳定手段。" },
    ],
    knobs: [
      { name: "耦合层数", hint: "太少表达不了弯曲。观察验证集似然，不只看样本好不好看。" },
      { name: "缩放的截断", hint: "限制 log s 的范围，避免行列式数值爆炸。" },
    ],
    python: [
      {
        filename: "realnvp_2d.py",
        caption: "二维上的一层仿射耦合。损失是标准正态的对数密度减去 log|det|。多层要把两半坐标交换后再叠。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          net = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 2))
          opt = torch.optim.Adam(net.parameters(), lr=1e-3)
          data = torch.randn(256, 2) + torch.tensor([1.5, -0.5])
          for _ in range(50):
              x1, x2 = data[:, :1], data[:, 1:]
              log_s, t = net(x1).chunk(2, dim=1)
              log_s = torch.tanh(log_s)
              z2 = (x2 - t) * torch.exp(-log_s)
              z = torch.cat([x1, z2], dim=1)
              log_pz = -0.5 * (z.pow(2) + torch.log(torch.tensor(2 * torch.pi))).sum(1)
              log_det = log_s.sum(1)
              loss = -(log_pz + log_det).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["vae", "pixelcnn", "energy-based"],
    sources: ["Dinh、Sohl-Dickstein、Bengio, Density estimation using Real NVP, ICLR, 2017。Glow：Kingma 与 Dhariwal, 2018。"],
  },
  {
    id: "vqvae",
    name: "向量量化变分自编码器",
    nameEn: "VQ-VAE",
    summary: "把连续编码量化到一本码本上的离散符号，再用这些符号重建或生成。",
    family: "生成模型",
    tasks: ["generative", "representation"],
    libraries: ["PyTorch"],
    aliases: ["VQ-VAE", "向量量化", "码本"],
    principle: [
      {
        title: "离散隐变量，仍然能反传",
        paragraphs: [
          "普通 VAE 的隐变量是连续高斯。离散符号更好和语言模型衔接，但 argmax 不可导。VQ-VAE 的编码器输出连续向量 z，把它替换成码本里最近的向量 e_k，解码器只看见 e_k。反传时用直通估计：把 z 到 e_k 的差在反向时当成恒等，也就是前向用 e_k，反向梯度直接流进 z。",
          "只靠重构，码本可能不被使用，因为编码器可以无视量化。训练加上码本损失和承诺损失：码本向量走向编码器的输出，编码器的输出也被拉向选中的码字，避免编码空间无限长、码本追不上。",
        ],
        formula: {
          tex: String.raw`k=\arg\min_j\|z_e(x)-e_j\|_2`,
          caption: "直通估计下，解码重建损失对 z_e 的梯度照常回传。另有两项把 z_e 和 e_k 互相拉近。",
        },
      },
      {
        title: "码本崩溃",
        paragraphs: [
          "常见失败是只有少数码字被选中，其余向量永远赢不了最近邻，叫码本崩溃。承诺损失的系数、码本初始化和把编码归一化到球面上，都是对策。使用率（有多少码字在一个批里被用到）要比重构误差先监控。",
          "生成时，先把图像变成离散码的网格，再训练一个先验（自回归或扩散）去生成这些码，最后用解码器变回图像。VQ-VAE 本身若从均匀随机码解码，图片没有意义。先验是生成质量的另一半。",
        ],
      },
      {
        title: "和普通 VAE 的取舍",
        paragraphs: [
          "连续 VAE 有 ELBO 和重参数，适合平滑隐空间。VQ-VAE 的离散码适合和符号模型拼接，重建往往更锐利，因为解码器不必对高斯噪声取平均。它没有标准的每维 KL 把后验拉向标准正态，承诺损失扮演的是另一种正则。",
        ],
      },
    ],
    pros: ["离散码可以直接交给语言模型。", "直通估计让量化可以放进端到端训练。", "重建通常比高斯 VAE 更锐利。"],
    cons: ["码本容易崩溃，大部分码字死亡。", "最近邻在码本很大时变贵。", "随机码没有先验时不能当生成模型。"],
    pitfalls: [
      { title: "只看重构，不看码字使用率", detail: "重构好可能只是编码器绕过了量化，或只用了两三个码字。" },
      { title: "承诺损失权重过大", detail: "编码器被钉死在初始码本附近，码本和数据对不上。" },
    ],
    knobs: [
      { name: "码本大小", hint: "太大更容易崩溃。先用较小的本，确认使用率，再增大。" },
      { name: "承诺系数", hint: "常用 0.25 这一量级。它拉编码器，不更新码本本身。" },
    ],
    python: [
      {
        filename: "vqvae_quantize.py",
        caption: "最近码字和直通估计。损失含重构、码本项和承诺项。完整模型还要卷积编码器。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          codebook = nn.Embedding(16, 4)
          encoder = nn.Linear(8, 4)
          decoder = nn.Linear(4, 8)
          opt = torch.optim.Adam(list(codebook.parameters()) + list(encoder.parameters()) + list(decoder.parameters()), lr=1e-2)
          x = torch.randn(32, 8)
          beta = 0.25
          for _ in range(30):
              z = encoder(x)
              dist = (z.unsqueeze(1) - codebook.weight.unsqueeze(0)).pow(2).sum(-1)
              idx = dist.argmin(1)
              quantized = codebook(idx)
              straight = z + (quantized - z).detach()
              recon = decoder(straight)
              loss_rec = (recon - x).pow(2).mean()
              loss_code = (quantized - z.detach()).pow(2).mean()
              loss_commit = (quantized.detach() - z).pow(2).mean()
              loss = loss_rec + loss_code + beta * loss_commit
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3), "codes", int(idx.unique().numel()))
        `),
      },
    ],
    related: ["vae", "pixelcnn", "autoencoder"],
    sources: ["van den Oord、Vinyals、Kavukcuoglu, Neural discrete representation learning, NeurIPS, 2017。"],
  },
  {
    id: "pixelcnn",
    name: "自回归图像模型",
    nameEn: "PixelCNN",
    summary: "把图像按光栅顺序分解成条件概率的乘积，用掩码卷积保证看不到未来像素。",
    family: "生成模型",
    tasks: ["generative", "vision"],
    libraries: ["PyTorch"],
    aliases: ["PixelCNN", "自回归图像", "PixelRNN"],
    principle: [
      {
        title: "每个像素条件于它之前的像素",
        paragraphs: [
          "联合分布可以写成光栅顺序上的连乘：左上角第一个像素的边缘，然后每个像素条件于它左边和上边已经生成的像素。这样似然精确，和语言模型相同。PixelRNN 用循环实现这个条件，PixelCNN 用卷积，但卷积核必须掩码：预测当前位置时，核里对应「未来」的权重强制为零。",
          "彩色图像还要把通道拆开，例如先生成 R，再条件于 R 生成 G，再生成 B。掩码因此分两种：一种连当前像素的已生成通道都不能看，用于第一个通道；另一种可以看当前像素已经生成的通道。掩码做错，似然是泄漏未来的假数字。",
        ],
        formula: {
          tex: String.raw`p(x)=\prod_i p(x_i\mid x_{<i})`,
          caption: "顺序是事先固定的光栅序。模型用掩码保证条件里真的只有 x_<i。",
        },
      },
      {
        title: "采样慢，似然强",
        paragraphs: [
          "训练时所有位置的条件可以并行，因为真值图像全部已知。采样必须一个像素一个像素地写，高分辨率非常慢。这是它后来被流模型和扩散模型在速度上超过的原因。似然上，自回归模型长期是强基线。",
          "下面用一维因果卷积模拟「只能看左侧」。二维掩码是把核的右下角置零，原理相同，实现更易写错。完整 PixelCNN 要用二维掩码而不是先把图像拉成序列。",
        ],
      },
      {
        title: "和 VQ-VAE 先验的关系",
        paragraphs: [
          "直接在像素上自回归很慢。先用 VQ-VAE 把图像变成低分辨率的离散码，再对码做自回归，采样次数从像素数降到码的个数。PixelCNN 在这里充当先验。评估时不要把码的似然说成像素似然，除非把解码器的确定性映射算进去。",
        ],
      },
    ],
    pros: ["似然精确，训练目标清楚。", "训练可以并行。", "掩码是归纳偏置，不是事后约束。"],
    cons: ["采样按像素串行，分辨率一大就慢。", "掩码实现容易泄漏。", "光栅顺序是人为的，没有旋转对称。"],
    pitfalls: [
      { title: "掩码忘了挡住当前像素", detail: "模型看见自己要预测的值，损失立刻完美，采样却是噪声。用一个位置被遮住的探针检查。" },
      { title: "把训练的并行前向当成采样速度", detail: "训练看得到整张真值图。采样没有未来像素，不能并行同一层的所有位置。" },
    ],
    knobs: [
      { name: "掩码类型", hint: "第一层用不能看当前像素的掩码，后面的层才允许看已生成通道。" },
      { name: "感受野", hint: "堆层或扩大核，使条件不至于只看见左边一两个像素。" },
    ],
    python: [
      {
        filename: "causal_pixels.py",
        caption: "把一行像素当序列，用因果卷积预测下一个值。二维 PixelCNN 还需把核的未来位置置零。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          conv = nn.Conv1d(1, 8, kernel_size=3, padding=2)
          head = nn.Conv1d(8, 1, kernel_size=1)
          opt = torch.optim.Adam(list(conv.parameters()) + list(head.parameters()), lr=1e-2)
          row = torch.randn(16, 1, 20)
          for _ in range(20):
              h = torch.relu(conv(row))[:, :, :-2]
              pred = head(h)
              loss = (pred[:, :, :-1] - row[:, :, 1:]).pow(2).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(tuple(pred.shape), round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["gpt", "normalizing-flow", "vqvae"],
    sources: ["van den Oord 等, Pixel recurrent neural networks, ICML, 2016。Conditional image generation with PixelCNN decoders, NeurIPS, 2016。"],
  },
  {
    id: "q-learning",
    name: "表格 Q 学习",
    nameEn: "Tabular Q-Learning",
    summary: "在离散状态和动作上用贝尔曼更新维护一张动作价值表，是 DQN 去掉函数逼近之后的算法。",
    family: "强化学习",
    tasks: ["rl"],
    libraries: ["NumPy"],
    aliases: ["Q-learning", "Q学习", "表格型"],
    principle: [
      {
        title: "一张表就够表达 Q",
        paragraphs: [
          "状态和动作都是有限集合时，Q(s, a) 可以是一张表，不需要神经网络。每次转移到 s'、得到奖励 r，就把表中这一格往目标 r + γ max_a' Q(s', a') 挪近一步，步长是学习率 α。这个目标用的是下一状态的最大动作，而不是实际执行的下一个动作，所以是离策略的：探索可以用 ε-贪心，更新仍然朝最优策略的价值靠。",
          "表格设置下，只要每个状态动作被无限次访问、学习率满足随机逼近的条件，Q 学习收敛到最优价值。DQN 把表换成网络后，这些条件不再成立，才会需要经验回放和目标网络。先在表格上把更新看懂，再去看那些稳定化技巧。",
        ],
        formula: {
          tex: String.raw`Q(s,a)\leftarrow Q(s,a)+\alpha\big(r+\gamma\max_{a'}Q(s',a')-Q(s,a)\big)`,
          caption: "终止状态没有 max 项。α 太大则振荡，太小则慢。",
        },
      },
      {
        title: "探索是表能被填满的前提",
        paragraphs: [
          "没访问过的格子保持初始值。若初始值是零而奖励都是负的，乐观的未访问动作会被优先尝试，这是一种探索；若奖励为正，零初始化会让智能体不愿尝试新动作。ε-贪心不依赖这个细节，实现简单。ε 要衰减，否则评估时的随机动作会掩盖已经学到的策略。",
          "状态必须是马尔可夫的。把需要记忆的历史压成不够的特征，表再大也只是在错误的状态空间里收敛。",
        ],
      },
      {
        title: "和 SARSA 的差别",
        paragraphs: [
          "SARSA 的目标用实际采取的下一个动作，而不是 max。它在策略上学习，会把探索时的随机性算进价值，通常更保守。悬崖边上，Q 学习学到的最优路径可能贴着悬崖，因为它假设以后不再随机；SARSA 会离悬崖远一点。要哪一种取决于执行时还探不探索。",
        ],
      },
    ],
    pros: ["离散小问题上收敛性质清楚。", "实现就是一张表，方便核对贝尔曼目标。", "离策略，探索行为不必等于目标策略。"],
    cons: ["状态或动作一多，表不可行，这才需要 DQN。", "没有泛化，相邻状态不共享经验。", "ε 不衰减时策略看起来没学好。"],
    pitfalls: [
      { title: "终止状态仍加上未来最大 Q", detail: "目标应等于这一步的奖励。多加一项会在终点外虚构价值。" },
      { title: "用训练时的 ε 报分数", detail: "报分时用贪心，并单独说明探索率。否则随机游走混在成绩里。" },
    ],
    knobs: [
      { name: "alpha", hint: "学习率。表格里 0.1 左右常见。非平稳环境不要把 α 收到零。" },
      { name: "epsilon", hint: "探索率。从较高值衰减到接近零，评估用零。" },
    ],
    python: [
      {
        filename: "q_learning.py",
        caption: "和 DQN 示例相同的一维走廊：状态 0 到 6，目标在 6，动作 0 向左、1 向右。这里用表，不用网络。",
        requires: "NumPy",
        code: code(`
          import numpy as np

          rng = np.random.default_rng(0)
          n_states, goal = 7, 6
          Q = np.zeros((n_states, 2))
          alpha, gamma, eps = 0.5, 0.95, 1.0
          for episode in range(400):
              s = 0
              for _ in range(40):
                  a = int(rng.integers(0, 2)) if rng.random() < eps else int(np.argmax(Q[s]))
                  s2 = min(goal, max(0, s + (1 if a == 1 else -1)))
                  r = 1.0 if s2 == goal else 0.0
                  target = r if s2 == goal else r + gamma * np.max(Q[s2])
                  Q[s, a] += alpha * (target - Q[s, a])
                  if s2 == goal:
                      break
                  s = s2
              eps = max(0.05, eps * 0.99)
          # 终点不再做决策，只看到达终点之前的贪心动作，1 表示向右
          print(np.argmax(Q[:-1], axis=1).tolist())
        `),
      },
    ],
    related: ["dqn", "reinforce", "a2c"],
    sources: ["Watkins 与 Dayan, Q-learning, Machine Learning, 1992。"],
  },
  {
    id: "reinforce",
    name: "REINFORCE",
    nameEn: "REINFORCE",
    summary: "用整段回报乘上动作对数概率的梯度，直接提高好动作的概率。",
    family: "强化学习",
    tasks: ["rl"],
    libraries: ["PyTorch"],
    aliases: ["REINFORCE", "策略梯度"],
    principle: [
      {
        title: "回报高的动作概率上升",
        paragraphs: [
          "策略 π_θ(a|s) 是参数化的概率。REINFORCE 的梯度是回报 G_t 乘 ∇ log π_θ(a_t|s_t) 的期望。直观上，导致高回报的动作，其对数概率被推高。这是无偏的策略梯度，方差很大：同一动作在不同回合里回报差很多，梯度方向乱跳。",
          "减去一个只依赖状态的基线不改变期望梯度，但能减方差。最常见的基线是状态价值。减去基线之后的系数叫做优势。REINFORCE 通常仍用整段折扣回报，等回合结束才更新，所以是蒙特卡洛的，不是一步时序差分。",
        ],
        formula: {
          tex: String.raw`\nabla J=\mathbb{E}\big[\sum_t G_t\nabla\log\pi_\theta(a_t\mid s_t)\big]`,
          caption: "G_t 是从 t 开始的折扣回报。减去基线 b(s_t) 后期望不变。",
        },
      },
      {
        title: "整段回报的代价",
        paragraphs: [
          "必须等回合结束才知道 G_t，信用分配拉得很长：开头的动作和结尾的奖励被同一个回报绑在一起。回合一长，方差更大。演员-评论员用自举的价值估计代替整段回报，方差小、有偏。PPO 再在这上面限制更新步长。REINFORCE 是这些方法去掉稳定化之后的核心。",
          "离散动作用 softmax。连续动作用高斯的均值和方差，对数概率要算密度，不是只对均值做回归。忘记熵或探索噪声，策略会过早变成确定性的错误动作。",
        ],
      },
      {
        title: "实现时梯度的符号",
        paragraphs: [
          "框架做的是最小化。损失写成 −log π × 回报，回报要 detach，否则会把回报也当可微路径。回报不 detach 时，优化器会去改写「怎么计算回报」而不是只改策略，数值会怪。规范化一个批内的回报能进一步减方差，但会引入一点偏差。",
        ],
      },
    ],
    pros: ["无偏的策略梯度，推导直接。", "离散和连续动作都能用对数概率表达。", "是演员-评论员和 PPO 的起点。"],
    cons: ["方差大，样本效率差。", "要等回合结束，信用分配长。", "没有步长限制，大学习率会毁掉策略。"],
    pitfalls: [
      { title: "回报没有 detach", detail: "损失里的 G_t 必须是常数。把它留在计算图里，梯度不是策略梯度。" },
      { title: "每步用即时奖励代替回报", detail: "那就不是 REINFORCE，除非你明确在做一步的演员-评论员并另有价值基线。" },
    ],
    knobs: [
      { name: "学习率", hint: "比监督学习更小。策略崩溃后很难恢复。" },
      { name: "基线", hint: "用回报的批均值是最便宜的基线。价值网络是下一步。" },
    ],
    python: [
      {
        filename: "reinforce.py",
        caption: "走廊世界。一个回合的折扣回报乘在每一步的对数概率上。回报已 detach。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          n_states, goal = 7, 6
          policy = nn.Sequential(nn.Linear(n_states, 16), nn.Tanh(), nn.Linear(16, 2))
          opt = torch.optim.Adam(policy.parameters(), lr=0.02)

          def one_hot(s):
              x = torch.zeros(n_states)
              x[s] = 1.0
              return x

          for _ in range(40):
              logps, rewards, s = [], [], 0
              for _step in range(20):
                  logits = policy(one_hot(s))
                  dist = torch.distributions.Categorical(logits=logits)
                  a = dist.sample()
                  logps.append(dist.log_prob(a))
                  s = int(min(goal, max(0, s + (1 if int(a) == 1 else -1))))
                  rewards.append(1.0 if s == goal else 0.0)
                  if s == goal:
                      break
              G = 0.0
              returns = []
              for r in reversed(rewards):
                  G = r + 0.95 * G
                  returns.append(G)
              returns.reverse()
              ret = torch.tensor(returns)
              ret = ret - ret.mean()
              loss = -(torch.stack(logps) * ret.detach()).sum()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["q-learning", "a2c", "ppo"],
    sources: ["Williams, Simple statistical gradient-following algorithms for connectionist reinforcement learning, Machine Learning, 1992。"],
  },
  {
    id: "a2c",
    name: "A2C 与 A3C",
    nameEn: "A2C and A3C",
    summary: "用价值网络做基线的演员-评论员；A3C 用多套环境异步更新，A2C 改成同步批量。",
    family: "强化学习",
    tasks: ["rl"],
    libraries: ["PyTorch"],
    aliases: ["A2C", "A3C", "演员评论员"],
    principle: [
      {
        title: "演员和评论员分工",
        paragraphs: [
          "演员是策略 π(a|s)，评论员是价值 V(s)。优势用多步回报减去 V(s)：回报向前看 n 步，再用 V 自举，不必等整个回合结束。策略损失是 −log π × 优势，价值损失是自举目标和 V 的平方误差。优势要 detach，价值网络自己的损失才更新评论员。",
          "A3C 让多个环境各跑各的，梯度异步写进同一组参数，用环境间的不相关降低方差，也不需要经验回放。异步更新的实现麻烦、有时并不更快。A2C 等待所有环境走完同样的步数，把批量一次更新，方差和速度往往更好，是现在更常用的形式。",
        ],
      },
      {
        title: "熵奖励防止过早确定",
        paragraphs: [
          "策略熵加进损失（用减号，因为我们在最小化）会鼓励分布不要太尖。没有熵项，离散策略可能很快变成永远向左。系数太大则一直在随机游走。",
          "和 PPO 相比，A2C 没有比率裁剪。一次大学习率可以把策略推到远离收集数据的那个分布，后面的优势估计全部失效。学习率要小，或者改用 PPO。",
        ],
      },
      {
        title: "它仍然是同策略",
        paragraphs: [
          "数据必须来自当前策略。不能把很旧的回合放进一个大回放区反复用，那是 DQN 的离策略设定。并行环境是为了同时采集，不是为了复用过期数据。价值网络若偏差很大，优势的符号会错，演员会被推向更差的动作。",
        ],
      },
    ],
    pros: ["比纯 REINFORCE 方差小，不必等回合结束。", "同步的 A2C 比异步实现简单。", "熵项提供明确的探索旋钮。"],
    cons: ["没有 PPO 的步长保护。", "价值网络偏差会带偏策略。", "同策略，样本不能长期复用。"],
    pitfalls: [
      { title: "优势没有停止梯度", detail: "价值网络会通过优势接收策略损失的梯度，评论员的目标乱掉。" },
      { title: "并行环境的回报混在一个自举里", detail: "每个环境自己的 n 步回报分开算，再堆成批。不要把一条轨迹的奖励接到另一条后面。" },
    ],
    knobs: [
      { name: "n 步", hint: "自举之前向前看几步。1 步方差小偏差大，整回合相反。" },
      { name: "熵系数", hint: "从 0.01 量级试。策略熵掉到 0 就加大。" },
    ],
    python: [
      {
        filename: "a2c.py",
        caption: "单环境的 n 步演员-评论员，即 A2C 去掉并行之后的更新。优势已 detach。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          n_states, goal = 7, 6

          class Net(nn.Module):
              def __init__(self):
                  super().__init__()
                  self.body = nn.Sequential(nn.Linear(n_states, 32), nn.Tanh())
                  self.pi = nn.Linear(32, 2)
                  self.v = nn.Linear(32, 1)

              def forward(self, x):
                  h = self.body(x)
                  return self.pi(h), self.v(h).squeeze(-1)

          net = Net()
          opt = torch.optim.Adam(net.parameters(), lr=0.01)

          def oh(s):
              x = torch.zeros(1, n_states)
              x[0, s] = 1.0
              return x

          s = 0
          for _ in range(30):
              logps, rewards, values = [], [], []
              for _step in range(8):
                  logits, v = net(oh(s))
                  dist = torch.distributions.Categorical(logits=logits)
                  a = dist.sample()
                  s2 = int(min(goal, max(0, s + (1 if int(a) == 1 else -1))))
                  r = 1.0 if s2 == goal else 0.0
                  logps.append(dist.log_prob(a))
                  values.append(v)
                  rewards.append(r)
                  s = 0 if s2 == goal else s2
                  if s2 == goal:
                      break
              _, bootstrap = net(oh(s))
              R = bootstrap.detach()
              returns = []
              for r in reversed(rewards):
                  R = r + 0.95 * R
                  returns.append(R)
              returns.reverse()
              ret = torch.stack([x.view(()) for x in returns])
              val = torch.stack(values).view(-1)
              adv = (ret - val).detach()
              loss_pi = -(torch.stack(logps) * adv).sum()
              loss_v = (ret.detach() - val).pow(2).mean()
              loss = loss_pi + 0.5 * loss_v
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["reinforce", "ppo", "dqn"],
    sources: ["Mnih 等, Asynchronous methods for deep reinforcement learning, ICML, 2016。"],
  },
  {
    id: "sac",
    name: "软演员-评论员",
    nameEn: "Soft Actor-Critic",
    summary: "在最大回报的同时最大化策略熵，用重参数化的随机策略和离策略的 Q 函数做连续控制。",
    family: "强化学习",
    tasks: ["rl"],
    libraries: ["PyTorch"],
    aliases: ["SAC", "软演员评论员", "TD3"],
    principle: [
      {
        title: "目标里含有熵",
        paragraphs: [
          "标准目标只最大化回报。SAC 最大化回报加上策略熵，温度 α 决定熵有多重要。熵鼓励随机策略，同一状态下保留多个还不错的动作，探索更稳，也更难坍缩成一个错误的确定性动作。Q 的贝尔曼目标因此多一项：下一状态的价值是 Q 对动作的期望再减去 α log π。",
          "连续动作用高斯，均值和对数标准差由网络输出。采样用重参数化：a = tanh(μ + σ ε)，ε 来自标准正态，tanh 把动作压进有界区间。对数概率要加上 tanh 的雅可比修正，否则熵是错的。策略损失让 Q 变高、同时不要让 log π 太低。",
        ],
        formula: {
          tex: String.raw`J(\pi)=\mathbb{E}\big[Q(s,a)-\alpha\log\pi(a\mid s)\big]`,
          caption: "α 可以固定，也可以自动调节使熵靠近目标熵。",
        },
      },
      {
        title: "离策略与双 Q",
        paragraphs: [
          "因为目标是软贝尔曼方程，可以用回放区里的旧数据，不必像 PPO 那样用完就丢。Q 网络会高估，SAC 训练两个 Q，目标取较小的那个，和 TD3 的裁剪双 Q 同一动机。TD3 用确定性策略加动作噪声；SAC 的探索来自随机策略本身。",
          "下面的例子只在一维点上演示重参数化和熵项，省略第二个 Q 和自动温度，避免把教学代码写成一个完整库。这两个省略会让高估和温度更敏感，正式连续控制不要省。",
        ],
      },
      {
        title: "什么时候用它而不是 PPO",
        paragraphs: [
          "动作连续、模拟器步数昂贵、希望复用旧数据，SAC 通常更合适。动作离散时熵正则的策略梯度也存在，但 PPO 和 DQN 更常见。温度设错时，策略要么过早确定，要么永远太随机、回报上不去。看熵和回报两条曲线，不要只看其中一条。",
        ],
      },
    ],
    pros: ["熵目标使连续控制的探索更稳。", "离策略，可以复用回放数据。", "双 Q 减轻高估。"],
    cons: ["比 PPO 多温度、双 Q 和重参数修正，实现更容易写错。", "温度敏感。", "离散动作不是它的主场。"],
    pitfalls: [
      { title: "tanh 高斯忘记对数雅可比", detail: "log π 偏大或偏小，熵项的方向是错的，温度失去意义。" },
      { title: "只训练一个 Q 还自称 SAC 的稳定性", detail: "单 Q 的高估在连续控制里很常见。完整算法用两个 Q 取最小。" },
    ],
    knobs: [
      { name: "温度 alpha", hint: "固定时从 0.2 试。自动温度要设目标熵，常按动作维数。" },
      { name: "回放与学习率", hint: "演员的学习率通常小于评论员，避免 Q 还没稳就猛改策略。" },
    ],
    python: [
      {
        filename: "sac_step.py",
        caption: "一维有界动作的重参数采样，损失是 −Q + α log π。没有环境循环和双 Q，只核对熵正则的策略更新。",
        requires: "PyTorch",
        code: code(`
          import torch
          from torch import nn

          torch.manual_seed(0)
          actor = nn.Linear(1, 2)
          critic = nn.Linear(2, 1)
          opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=1e-2)
          state = torch.zeros(32, 1)
          alpha = 0.2
          for _ in range(30):
              mu, log_std = actor(state).chunk(2, dim=1)
              log_std = log_std.clamp(-2, 2)
              eps = torch.randn_like(mu)
              raw = mu + log_std.exp() * eps
              action = torch.tanh(raw)
              log_prob = -0.5 * (((raw - mu) / log_std.exp()) ** 2 + 2 * log_std + torch.log(torch.tensor(2 * torch.pi)))
              log_prob = log_prob - torch.log(1 - action.pow(2) + 1e-6)
              q = critic(torch.cat([state, action], dim=1))
              loss = (alpha * log_prob - q).mean()
              opt.zero_grad()
              loss.backward()
              opt.step()
          print(round(float(loss.detach()), 3))
        `),
      },
    ],
    related: ["a2c", "ppo", "dqn"],
    sources: ["Haarnoja 等, Soft actor-critic: off-policy maximum entropy deep reinforcement learning, ICML, 2018。TD3：Fujimoto 等, 2018。"],
  },
];
