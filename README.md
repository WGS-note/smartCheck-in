# SmartCheck-In

## Install

```shell
# pwd: /home/wangguisen/projects/smartCheck-in

conda create -n smartCheck-in python=3.10 -y
source activate smartCheck-in
```

```shell
proxychains4 pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

```shell
python -m pip install -r ./requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## Train

```shell
sh ./dk/train.sh
```

## Deploy

`./doc/deploy.md`

```shell
sudo docker-compose up -d --build
```

## TODO

- [x] 人脸、工牌检测
- [x] 检测打包
- [x] 引10%入背景
- [x] 误检工牌垂直校验
- [x] 基于store的高精度人脸识别
- [x] 不同角度、光照等的高精度识别
- [x] 人脸库容灾
- [x] 着装分割
- [ ] 着装颜色识别
- [ ] 半自动标注
- [ ] 隔段时间收集线上数据测指标
