"""复算 PCA 图文扩展版。依赖 Python 3.9+ 和 NumPy，绘图另需 Pillow 和中文字体。
直接运行打印结果。可用 --data 指定两个 MNIST CSV 所在目录。
加 --figures 输出目录 可导出报告全部配图，默认不写文件。
"""
from pathlib import Path
import argparse
import numpy as np


def load_data(folder, split):
    a = np.loadtxt(folder / f"mnist_{split}.csv", dtype=np.uint8, delimiter=",")
    if a.shape[1] != 785:
        raise ValueError("每行应为 1 个标签和 784 个像素，无表头。")
    return a[:, 1:] / 255.0, a[:, 0]


def demo():
    # START 1
    import numpy as np
    X = np.array([[2, 2], [-2, -2], [1, -1], [-1, 1]], float)
    X -= X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:1].T
    restored = Z @ Vt[:1]
    loss = np.sum((X - restored) ** 2)
    assert np.isclose(loss, np.sum(s[1:] ** 2))
    print(s, loss)
    # END
    assert np.allclose(s, [4, 2]) and np.isclose(loss, 4)


def fit_pca(train):
    # START 2
    mu = train.mean(axis=0)
    X = train - mu
    S = X.T @ X / (len(X) - 1)
    lam, V = np.linalg.eigh(S)
    lam = lam[::-1].clip(min=0)
    V = V[:, ::-1]
    ratio = np.cumsum(lam) / lam.sum()
    k90 = np.searchsorted(ratio, 0.90) + 1
    W = V[:, :k90]
    assert np.allclose(W.T @ W, np.eye(k90))
    # END
    assert np.allclose((X @ W).var(axis=0, ddof=1), lam[:k90])
    # 固定主轴显示方向，最大绝对值载荷取正。
    V *= np.sign(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])])
    return mu, X, lam, V, ratio


def evaluate(X, test, mu, W, y):
    # START 3
    k = W.shape[1]
    Z = X @ W
    T = (test - mu) @ W
    rebuilt = T @ W.T + mu
    mse = np.mean((rebuilt - test) ** 2)
    Y = np.eye(10)[y]
    b = Y.mean(axis=0)
    A = Z.T @ Z + np.eye(k)
    B = np.linalg.solve(A, Z.T @ (Y - b))
    pred = (T @ B + b).argmax(axis=1)
    # END
    return mse, pred, rebuilt[:10].copy()


def confusion(labels, pred):
    # START 4
    C = np.zeros((10, 10), dtype=int)
    np.add.at(C, (labels, pred), 1)
    recall = C.diagonal() / C.sum(axis=1)
    accuracy = C.trace() / C.sum()
    assert np.isclose(accuracy, np.mean(labels == pred))
    # END
    return C, recall, accuracy


def denoise(test, mu, lam, V, n):
    # START 5
    rng = np.random.default_rng(2026)
    sigma = 0.25
    noisy = test + rng.normal(0, sigma, test.shape)
    k = np.count_nonzero(lam * (n - 1) / n > sigma**2)
    W = V[:, :k]
    clean_hat = (noisy - mu) @ W @ W.T + mu
    err = np.mean((clean_hat - test) ** 2)
    # END
    print("去噪选维", k, "测试误差", err)
    # 在正交坐标系中累加每个方向的误差，得到所有 k 的结果。
    signal = (test - mu) @ V
    noise = (noisy - test) @ V
    residual = np.r_[np.cumsum(np.mean(signal**2, axis=0)[::-1])[::-1], 0.0] / len(lam)
    passed = np.r_[0.0, np.cumsum(np.mean(noise**2, axis=0))] / len(lam)
    err_curve = residual + passed
    assert np.isclose(err_curve[k], err)
    for j in [0, 10, 40, 87, k, 154, 331, 784]:
        print(j, "信号损失/保留噪声/合计", residual[j], passed[j], err_curve[j])
    print('相对降低',1-err/err_curve[-1])
    return dict(noisy=noisy[:10], den=clean_hat[:10], loss=residual, passed=passed, total=err_curve, kd=k)


def compare_lda(X, y, test_centered, labels, V):
    # 类内散布加单位矩阵，再白化。使用十列类均值矩阵的薄 SVD。
    counts = np.bincount(y)
    centers = np.array([X[y == i].mean(axis=0) for i in range(10)])
    M = centers.T * np.sqrt(counts)
    within = X.T @ X - M @ M.T
    L = np.linalg.cholesky(within + np.eye(X.shape[1]))
    R, _, _ = np.linalg.svd(np.linalg.solve(L, M), full_matrices=False)
    lda = np.linalg.solve(L.T, R[:, :9])
    scores = []
    for basis in [V[:, :9], lda]:
        row = []
        for k in range(1, 10):
            # 使两个模型都采用相同的欧氏正交坐标与同一岭惩罚。
            Q = np.linalg.qr(basis[:, :k])[0]
            mse, pred, _ = evaluate(X, test_centered, 0, Q, y)
            row.append([(pred == labels).mean(), mse])
        scores.append(row)
    print("九组 PCA、LDA 准确率与重构均方误差",np.array(scores))
    return np.array(scores)


def compute(folder):
    demo()
    train, y = load_data(folder, "train")
    test, labels = load_data(folder, "test")
    mu, X, lam, V, ratio = fit_pca(train)
    del train
    print('训练图像', X.shape, '测试图像', test.shape)
    print("总方差",lam.sum(),"90%、95%、99% 所需维数",np.searchsorted(ratio,[.9,.95,.99])+1)
    out = dict(mu=mu, axes=V[:,:6], a=lam, c=ratio, h=labels, orig=test[:10],
               pc=(test-mu)@V[:,:2])
    for k in [2, 10, 40, 87, 154, 331, 784]:
        W = V[:, :k] if k < 784 else np.eye(784)
        mse, pred, images = evaluate(X, test, mu, W, y)
        C, recall, acc = confusion(labels, pred)
        print(k, f"{ratio[k-1]:.2%}", f"{mse:.6f}", f"{acc:.2%}")
        out.update({f'p{k}':pred, f'r{k}':images, f'mse{k}':mse,
                    f'conf{k}':C, f'recall{k}':recall})
    print('各类召回率差（百分点）',(out['recall154']-out['recall87'])*100)
    a, b = out['p87'], out['p154']
    print('预测改变、错转对、对转错、两次均错且预测不同',
          (a!=b).sum(), ((a!=labels)&(b==labels)).sum(), ((a==labels)&(b!=labels)).sum(),
          ((a!=b)&(a!=labels)&(b!=labels)).sum())
    print('图 6 前十张标签', labels[:10])
    for k in (10,87,154):
        print(k,out[f'p{k}'][:10])
    print('测试集前两维得分范围', out['pc'].min(0),out['pc'].max(0))
    for j in [0,1,5,8]:
        print(j, '得分均值',out['pc'][labels==j].mean(0))
    out.update(denoise(test, mu, lam, V, len(X)))
    out['bench'] = compare_lda(X,y,test-mu,labels,V)
    return out


def draw(d, folder, font=None):
    folder.mkdir(parents=True, exist_ok=True)
    import os
    from functools import lru_cache
    win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    candidates = [win_fonts / "msyh.ttc", Path("/System/Library/Fonts/PingFang.ttc"),
                  Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]
    regular = font or next((path for path in candidates if path.is_file()), None)
    if regular is None or not regular.is_file():
        raise FileNotFoundError("请用 --font 指定本机中文字体文件。")
    heavy = win_fonts / "msyhbd.ttc"
    if regular != candidates[0] or not heavy.is_file():
        heavy = regular

    @lru_cache(maxsize=64)
    def get_font(size, bold):
        return ImageFont.truetype(str(heavy if bold else regular), size)

    im = g = None
    from PIL import Image,ImageDraw,ImageFont
    import numpy as np

    ink='#172c41';blue='#235983';teal='#007668';grey='#c8d3da'
    def canvas(w,h):
     nonlocal im,g
     im=Image.new('RGB',(w,h),'white');g=ImageDraw.Draw(im)
    def txt(x,y,s,size=32,col=ink,anchor='mm',bold=False):
     f=get_font(size, bold)
     g.text((x,y),str(s),fill=col,font=f,anchor=anchor)
    def line(x,y,u,v,color=grey,w=2):
     g.line((x,y,u,v),fill=color,width=w)
    canvas(1640,550)
    for j,(title,x0,x1,lim,top,ticks,vals,col) in enumerate([('单个主成分的方差贡献率',94,754,40,10,[1,10,20,30,40],100*d['a']/d['a'].sum(),blue),('累计方差贡献率',924,1590,200,100,[1,50,100,150,200],100*d['c'],teal)]):
     txt(x0,29,title,37,col,'lm',True)
     X=lambda i:x0+(i-1)/(lim-1)*(x1-x0)
     Y=lambda v:440-350*v/top
     for v in range(0,top+1,top//5):
      line(x0,Y(v),x1,Y(v));txt(x0-14,Y(v),str(v)+'%',29,ink,'rm')
     for v in ticks:
      line(X(v),440,X(v),449,ink);txt(X(v),470,v,30)
     line(x0,90,x0,440,ink,3);line(x0,440,x1,440,ink,3)
     txt((x0+x1)/2,521,['主成分序号','保留维数'][j],32)
     if not j:
      for i,v in enumerate(vals[:lim],1):line(X(i),Y(v),X(i),439,col,10)
      txt(155,114,'9.70%',32,col,'lm',True)
     else:
      g.line([(X(i),Y(v)) for i,v in enumerate(vals[:lim],1)],fill=col,width=7)
      for i,v in [(87,'87 维 · 90%'),(154,'154 维 · 95%')]:
       x,y=X(i),Y(vals[i-1])
       for p in range(int(y),440,16):line(x,p,x,p+7,col,3)
       g.ellipse((x-10,y-10,x+10,y+10),fill=col)
       yy=235 if i==154 else 327
       g.rectangle((x-106,yy-23,x+106,yy+23),fill='white')
       txt(x,yy,v,31,col,'mm',True)
    im.save(folder / 'scree.png')
    canvas(1640,560)
    for row,(key,label) in enumerate([('orig','原图'),('r10','10 维'),('r87','87 维'),('r154','154 维')]):
     txt(79,70+140*row,label,36,ink,'mm',True)
     for i,x in enumerate(d[key]):
      m=Image.fromarray(np.rint(255*np.clip(x.reshape(28,28),0,1)).astype('uint8'))
      im.paste(m.resize((132,132),Image.Resampling.NEAREST),(163+147*i,4+140*row))
    im.save(folder / 'digits.png')
    from PIL import Image,ImageDraw,ImageFont
    import math
    navy='#163957';teal='#00766b';blue='#245c94';grey='#c3d2dc';orange='#b44a18'
    pale=['#e8f1f8','#e0f3ef','#fcf0e8']
    colors=[blue,teal,orange]
    def arrow(x,y,x1,y1,col=navy):
     a=math.atan2(y1-y,x1-x)
     line(x,y,x1-12*math.cos(a),y1-12*math.sin(a),col,5)
     g.polygon([(x1,y1)]+[(x1-24*math.cos(a+i),y1-24*math.sin(a+i)) for i in [.48,-.48]],fill=col)
    def dot(x,y,col,r=9):
     g.ellipse((x-r,y-r,x+r,y+r),fill=col)
    def label(x,y,s,c=blue):
     txt(x,y,s,37,c,'lm',True)
    def panel(cx,cy,w,title,sub='',j=0,h=130):
     g.rounded_rectangle((cx-w/2,cy-h/2,cx+w/2,cy+h/2),radius=13,fill=pale[j],outline=colors[j],width=3)
     txt(cx,cy-25 if sub else cy,title,37,colors[j],'mm',True)
     if sub:txt(cx,cy+26,sub,32,ink)
    def digit(a,x,y,n):
     m=Image.fromarray(np.rint(255*np.clip(a.reshape(28,28),0,1)).astype('uint8'))
     im.paste(m.resize((n,n),Image.Resampling.NEAREST),(x,y))
    def legend(x,y,c,s):
     line(x,y,x+42,y,c,7);dot(x+21,y,c,9);txt(x+57,y,s,32,ink,'lm')
    def grid(l,r,t,b,xmin,xmax,ymin,ymax,xt,yt,fmt):
     X=lambda z:l+(r-l)*(z-xmin)/(xmax-xmin)
     Y=lambda z:b-(b-t)*(z-ymin)/(ymax-ymin)
     for v in yt:
      line(l,Y(v),r,Y(v));txt(l-17,Y(v),fmt(v),29,ink,'rm')
     for v in xt:
      line(X(v),b,X(v),b+8,ink,3);txt(X(v),b+34,str(v),29)
     line(l,b,r,b,navy,3);line(l,t,l,b,navy,3)
     return X,Y
    def curve(X,Y,xx,yy,col,markers=False):
     pts=[(X(x),Y(y)) for x,y in zip(xx,yy)]
     g.line(pts,fill=col,width=7,joint='curve')
     if markers:
      for x,y in pts:dot(x,y,col,9)
    # 1 投影与残差
    canvas(1640,705)
    for j,title in enumerate(['保留横坐标','投到第一主轴']):
     cx=408+824*j;cy=365;sc=114
     label(cx-330,33,title)
     txt(cx+315,33,['损失 10','损失 4'][j],36,orange,'rm',True)
     for i in range(-2,3):
      line(cx+i*sc,cy-283,cx+i*sc,cy+283)
      line(cx-283,cy+i*sc,cx+283,cy+i*sc)
      if i:txt(cx+i*sc+(26 if not j else 0),cy+33,i,27);txt(cx-24,cy-i*sc,i,27,ink,'rm')
     arrow(cx-310,cy,cx+310,cy);arrow(cx,cy+291,cx,cy-291)
     txt(cx+330,cy,'x',32);txt(cx-22,cy-291,'y',32)
     line(cx-270,cy+270*j,cx+270,cy-270*j,teal,8)
     for x,y in [(2,2),(-2,-2),(1,-1),(-1,1)]:
      px=cx+x*sc;py=cy-y*sc;tx=cx+(x+y)*sc/2 if j else px;ty=cy-(x+y)*sc/2 if j else cy
      if tx!=px or ty!=py:
       line(px,py,tx,ty,orange,6);dot(tx,ty,teal,14);dot(tx,ty,'white',7)
      dot(px,py,blue,15)
    im.save(folder / 'geo.png')
    # 2 数值矩阵
    canvas(1640,580)
    label(30,40,'四个样本的完整分解')
    txt(1610,40,'只保留第一项时，第二项归零',33,teal,'rm')
    for x,name,vals,col in [(60,'X',[[2,2],[-2,-2],[1,-1],[-1,1]],blue),(620,'第一项',[[2,2],[-2,-2],[0,0],[0,0]],teal),(1180,'第二项',[[0,0],[0,0],[1,-1],[-1,1]],orange)]:
     txt(x+198,114,name,37,col,'mm',True)
     for i,row in enumerate(vals):
      for j,v in enumerate(row):
       xx=x+j*201;yy=158+i*84
       g.rectangle((xx,yy,xx+195,yy+78),fill=col if v else '#eff3f6')
       txt(xx+97,yy+38,str(v).replace('-','−'),40,'white' if v else '#687c90','mm',True)
     txt(x+198,535,'平方和 = '+str(np.sum(np.square(vals))),34,col,'mm',True)
    txt(535,320,'=',65,navy);txt(1095,320,'+',65,navy)
    im.save(folder / 'svd.png')
    # 4 训练和测试流程
    canvas(1640,635)
    label(25,44,'拟合阶段',blue)
    txt(255,45,'只读取训练图像',34,ink,'lm')
    for i,(a,b) in enumerate([('训练图像','60 000 × 784'),('逐列中心化','保存均值 μ'),('协方差分解','按方差排序'),('选取前 k 列','保存主轴 W')]):
     panel(193+418*i,176,343,a,b)
     if i<3:arrow(369+418*i,176,431+418*i,176)
    label(25,361,'应用阶段',teal)
    for i,(a,b) in enumerate([('测试图像','10 000 × 784'),('减去 μ','复用训练均值'),('低维得分','10 000 × k'),('重构或分类','评估测试结果')]):
     panel(193+418*i,485,343,a,b,1)
     if i<3:arrow(369+418*i,485,431+418*i,485,teal)
    arrow(611,244,611,416,blue);txt(635,324,'μ',39,blue,'lm',True)
    line(1447,244,1447,325,blue,5);line(1447,325,1029,325,blue,5);arrow(1029,324,1029,416,blue)
    txt(1238,291,'W',37,blue,'mm',True)
    im.save(folder / 'flow.png')
    # 5 双分支
    canvas(1640,620)
    label(22,38,'同一张测试图像的两条计算路径')
    digit(d['orig'][8],20,210,204)
    txt(122,461,'输入 784 维',31)
    arrow(230,310,317,310)
    panel(479,310,312,'线性编码','减均值后乘 W')
    arrow(640,310,722,310)
    panel(855,310,257,'共享得分','87 维',1)
    line(855,243,855,150,teal,5);arrow(853,150,1050,150,teal)
    line(855,377,855,470,orange,5);arrow(853,470,1050,470,orange)
    panel(1201,150,292,'线性解码','乘转置再加 μ',1)
    panel(1201,470,292,'岭回归','比较十类得分',2)
    arrow(1350,150,1420,150,teal);arrow(1350,470,1420,470,orange)
    digit(d['r87'][8],1430,56,184)
    txt(1522,276,'重构结果',32,teal)
    txt(1522,458,'4',97,orange,'mm',True);txt(1522,548,'预测类别',32,orange)
    im.save(folder / 'paths.png')
    # 7 主轴效果
    canvas(1640,655)
    for i,(x,lab) in enumerate(zip([220,505,790,1075,1360],['−2','−1','0','+1','+2'])):
     txt(x+125,39,lab+' σ' if i!=2 else '平均图像',36,teal if i==2 else navy,'mm',True)
     for j in [0,1]:
      digit(d['mu']+(i-2)*np.sqrt(d['a'][j])*d['axes'][:,j],x,84+280*j,252)
    for i in [0,1]:
     txt(103,187+i*280,'主轴 '+str(i+1),37,blue,'mm',True)
     txt(103,246+i*280,f"{d['a'][i]/d['a'].sum():.2%}",33,blue)
    im.save(folder / 'axes.png')
    # 8 二维散点图
    canvas(1640,690)
    for j,pair in enumerate([(0,1),(5,8)]):
     x=100+817*j
     label(x,40,'第二主成分得分')
     X,Y=grid(x,x+662,108,567,-5,10,-6,6,[-4,-2,0,2,4,6,8,10],range(-6,7,2),str)
     line(X(0),108,X(0),567,grey);txt(x+331,655,'第一主成分得分',32)
     for u,c in zip(pair,[blue,orange]):
      legend(x+360+145*pair.index(u),40,c,str(u))
     overlay=Image.new('RGBA',im.size,(255,255,255,0))
     gg=ImageDraw.Draw(overlay)
     for idx in np.random.default_rng(42).permutation(np.flatnonzero(np.isin(d['h'],pair))):
      px,py=d['pc'][idx];cx,cy=X(px),Y(py)
      col=[blue,orange][pair.index(d['h'][idx])]
      gg.ellipse((cx-5,cy-5,cx+5,cy+5),fill=col+'b5')
     im.paste(overlay,(0,0),overlay)
    im.save(folder / 'scatter.png')
    # 9 混淆计数及每类召回率
    canvas(1640,905)
    label(20,43,'87 维分类结果')
    txt(540,45,'列为预测数字',32,navy)
    label(996,43,'召回率变化（百分点）',teal)
    txt(995,102,'154 维减去 87 维',32,ink,'lm')
    for n,t in enumerate('真实数字'):txt(30,380+44*n,t,34,navy)
    for i in range(10):
     txt(170+76*i,119,i,34,navy,'mm',True);txt(101,190+i*69,i,34,navy,'mm',True)
     for j in range(10):
      x=133+76*j;y=157+i*69
      v=d['conf87'][i,j]
      bg=blue if i==j else ['#f2f5f7','#fceadb','#facdad','#f0ab80'][int(v>0)+int(v>=20)+int(v>=50)]
      g.rectangle((x,y,x+73,y+66),fill=bg)
      txt(x+36,y+33,int(v),29,'white' if i==j else navy)
     diff=(d['recall154'][i]-d['recall87'][i])*100
     y=190+i*69
     c=teal if diff>0 else orange
     txt(976,y,i,34,ink,'mm',True)
     g.rectangle((min(1220,1220+diff*103),y-16,max(1220,1220+diff*103),y+16),fill=c)
     txt(1220+diff*103+(13 if diff>0 else -13),y,f'{diff:+.2f}',30,c,'lm' if diff>0 else 'rm',True)
    line(1220,155,1220,846,navy,3)
    txt(505,880,'蓝色为正确预测，橙色越深表示误判越多',30)
    txt(1220,875,'0',30)
    im.save(folder / 'conf.png')
    # 10 加噪对照
    canvas(1640,765)
    label(20,40,'含噪输入与重构结果')
    for j,(key,s) in enumerate([('orig','原图'),('noisy','加噪'),('den','90 维')]):
     txt(97,196+217*j,s,35,ink,'mm',True)
     for i in range(3):digit(d[key][i],183+i*208,97+j*217,196)
    label(979,40,'测试像素均方误差')
    X,Y=grid(975,1590,175,636,0,784,0,.07,[0,200,400,600,784],[0,.02,.04,.06],lambda v:f'{v:.2f}')
    for j,(key,col,name) in enumerate([('loss',blue,'信号损失'),('passed',orange,'保留噪声'),('total',teal,'总误差')]):
     legend(960+220*j,112,col,name)
     curve(X,Y,range(785),d[key],col)
    dot(X(90),Y(d['total'][90]),teal,12)
    line(X(90),Y(d['total'][90])-12,1142,374,teal,3)
    txt(1153,370,'90 维',31,teal,'lm',True)
    txt(1280,728,'保留维数',33)
    im.save(folder / 'noise.png')
    # 11 LDA
    canvas(1640,584)
    for j,title in enumerate(['测试分类准确率','测试像素均方误差']):
     x=102+j*835;label(x,47,title)
     for l,name in enumerate(['PCA','LDA']):legend(x+368+l*151,46,[blue,orange][l],name)
     X,Y=grid(x,x+633,119,470,1,9,[0,.03][j],[1,.07][j],range(1,10),np.linspace(0,1,6) if j==0 else np.linspace(.03,.07,5),lambda v:f'{v:.0%}' if not j else f'{v:.2f}')
     for l,c in enumerate([blue,orange]):curve(X,Y,np.arange(1,10),d['bench'][l,:,j],c,True)
     txt(x+310,552,'保留维数',32)
    im.save(folder / 'lda.png')
    # 12 自编码器结构示意
    canvas(1640,720)
    label(25,46,'PCA 的线性重构',blue)
    label(25,366,'非线性自编码器示例',teal)
    for j,steps in enumerate([[('输入','784'),('正交投影','乘 W'),('得分','87'),('反向映射','乘 W 的转置'),('重构','784')],[('输入','784'),('编码层','256 · ReLU'),('瓶颈层','87'),('解码层','256 · ReLU'),('输出','784')]]):
     y=187+j*320
     for i,(a,b) in enumerate(steps):
      x=150+i*334
      panel(x,y,255,a,b,2 if i==2 else j,146)
      if i!=4:arrow(x+133,y,x+199,y,colors[j])
    line(1486,583,1486,659,teal,4);line(1488,659,1115,659,teal,4)
    txt(820,659,'以输入为目标，计算重构损失',34,teal,'mm',True)
    line(520,659,150,659,teal,4);arrow(150,659,150,585,teal)
    im.save(folder / 'ae.png')


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent / "01-classical-ml")
    ap.add_argument("--figures", type=Path, help="输出 12 幅 PNG 插图的目录")
    ap.add_argument("--font", type=Path, help="绘图时使用的中文字体文件")
    opts = ap.parse_args()
    result = compute(opts.data)
    if opts.figures:
        draw(result, opts.figures, opts.font)
