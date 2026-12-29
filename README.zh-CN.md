# TraceVision PCB Inspector

[English](README.md)

基于 YOLO11 的本地 PCB 检测工作台。支持单图和文件夹导入、局部放大、失败重试、JSON 与标注 PNG 导出。

**请自备可信的六类 PCB 检测权重，或按下文训练。** 仓库不含图片、模型权重及私有配置。

## 快速开始

在项目根目录执行，以下两种环境创建方式任选一种。

### Conda

```sh
conda env create -f environment.yml
conda activate lm_4
```

### NVIDIA CUDA 11.8

```sh
conda create -n lm_4 python=3.9 pip -y
conda activate lm_4
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

### 使用自己的权重启动

```sh
python app/web_demo.py --weights runs/detect/p2ema_board/weights/best.pt --port 7860
```

按实际位置修改权重路径。打开 http://127.0.0.1:7860 并选择 JPG、PNG 或 BMP。按 Ctrl+C 停止。外部 AI 默认关闭，启用后可能向服务商发送提问和检测摘要。

## 训练与测试

将获准使用的 COCO 标注 train.json 和 val.json 放入 data/raw/anno/pcb_cocoanno，图片放入 data/raw/images。文件名以板号和下划线开头。默认验证板为 10、11，测试板为 09、12。保持以下类别顺序。

`missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper`

```sh
python -m src.prepare_data
python -m src.train --model configs/yolo11n_p2_ema.yaml --data data/pcb_yolo/board/data.yaml --name p2ema_board --device 0
python -m unittest discover -s tests -v
```

无显卡可用 --device cpu。缺少资源时对应测试跳过。P2 检测头针对小目标，EMA 指 src/custom_modules.py 中的自定义双门控。比较模型时应保持板号划分一致。DeepPCB 跨域测试出现漏检，空结果不能作为放行依据。

## 项目参考

### 运行依赖与工具

[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) · [PyTorch](https://pytorch.org/) · [TorchVision](https://github.com/pytorch/vision) · [THOP](https://github.com/ultralytics/thop) · [OpenCV](https://opencv.org/) · [NumPy](https://numpy.org/) · [Pillow](https://python-pillow.org/) · [SciPy](https://scipy.org/) · [Matplotlib](https://matplotlib.org/) · [PyYAML](https://pyyaml.org/) · [ONNX Runtime](https://onnxruntime.ai/) · [Conda](https://docs.conda.io/) · [DeepSeek](https://api-docs.deepseek.com/)

### 数据来源

[PKU-Market-PCB / HRIPCB](https://robotics.pkusz.edu.cn/resources/dataset/) · [DeepPCB](https://github.com/tangsanli5201/DeepPCB)

### 调研清单与扩展阅读

包括备选数据集、标注工具、对比项目与指南。列入调研清单不代表采用了对应代码或数据。

- <https://modelscope.cn/datasets/OmniData/PKU-Market-PCB>
- <https://huggingface.co/datasets/KeenForgeAI/PKU-Market-PCB-corrected>
- <https://bj.bcebos.com/v1/paddledet/data/PCB_coco.zip>
- <https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.5/configs/ppyoloe/application>
- <https://github.com/Sammy970/PCB-Defect-detection-using-YOLOv8>
- <https://github.com/ChungKein4320/pcb-defect-detection-benchmark>
- <https://github.com/avs-abhishek123/DeepPCB-to-COCO>
- <https://www.mvtec.com/company/research/datasets/mvtec-ad>
- <https://github.com/hevzy86/KolektorSDD2>
- <https://huggingface.co/datasets/merve/dagm>
- <https://github.com/CVHub520/X-AnyLabeling>
- <https://xanylabeling.com>
- <https://github.com/CVHub520/X-AnyLabeling/blob/main/docs/zh_cn/cli.md>
- <https://github.com/autodistill/autodistill>
- <https://docs.autodistill.com>
- <https://github.com/noorkhokhar99/How-to-Auto-Label-your-Custom-Dataset-with-Autodistill-for-YOLOv8>
- <https://github.com/linyewei526/VR-YOLO>
- <https://github.com/wuhan66/YOLO-EMAC>
- <https://github.com/qunshansj/pcb-defect-detection-improved-yolov5-opencv>
- <https://github.com/JiaLim98/YOLO-PCB>
- <https://github.com/Anionex/yolov10-pcb-detect>
- <https://github.com/GOKULPRASANTH-M/PCB-Defect-Detection-using-YOLOv8x>
- <https://docs.ultralytics.com/en/guides/sahi-tiled-inference/>
- <https://docs.ultralytics.com/en/guides/data-collection-and-annotation/>
- <https://docs.ultralytics.com/en/guides/yolo-data-augmentation/>
- <https://docs.ultralytics.com/en/guides/yolo-performance-metrics/>
- <https://docs.ultralytics.com/en/guides/model-deployment-options/>
- <https://docs.ultralytics.com/en/guides/model-training-tips/>
- <https://docs.ultralytics.com/en/integrations/onnx/>
- <https://docs.ultralytics.com/en/integrations/gradio/>
- <https://docs.ultralytics.com/en/guides/streamlit-live-inference/>

## 许可

源码按 [GNU AGPL v3](LICENSE) 发布。第三方软件、数据与权重遵循各自许可。
