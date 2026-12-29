# TraceVision PCB Inspector

[简体中文](README.zh-CN.md)

Local PCB inspection with YOLO11. Import folders or individual images, zoom into detections, retry failed files and export JSON or annotated PNGs. The UI is in Chinese.

**Supply a trusted six-class PCB checkpoint or train one below.** No images, checkpoints or private settings are bundled.

## Quick start

Run in the repository root. Choose one environment option.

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

### Start with your checkpoint

```sh
python app/web_demo.py --weights runs/detect/p2ema_board/weights/best.pt --port 7860
```

Adjust the weights path. Open http://127.0.0.1:7860 and select JPG, PNG or BMP files. Ctrl+C stops the server. Optional AI is disabled by default. Enabling it may send messages and detection summaries to an external provider.

## Training and tests

Put licensed COCO train.json and val.json in data/raw/anno/pcb_cocoanno and images in data/raw/images. Prefix filenames with a board ID and underscore. Validation boards are 10/11 and test boards 09/12. Preserve the following class order.

`missing_hole, mouse_bite, open_circuit, short, spur, spurious_copper`

```sh
python -m src.prepare_data
python -m src.train --model configs/yolo11n_p2_ema.yaml --data data/pcb_yolo/board/data.yaml --name p2ema_board --device 0
python -m unittest discover -s tests -v
```

Use --device cpu without a GPU. Asset-dependent tests skip when files are missing. The P2 head targets small objects. EMA denotes the custom dual gate in src/custom_modules.py. Compare variants on identical splits. Missed defects on DeepPCB mean empty predictions cannot certify boards.

## References

### Runtime and tools

[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) · [PyTorch](https://pytorch.org/) · [TorchVision](https://github.com/pytorch/vision) · [THOP](https://github.com/ultralytics/thop) · [OpenCV](https://opencv.org/) · [NumPy](https://numpy.org/) · [Pillow](https://python-pillow.org/) · [SciPy](https://scipy.org/) · [Matplotlib](https://matplotlib.org/) · [PyYAML](https://pyyaml.org/) · [ONNX Runtime](https://onnxruntime.ai/) · [Conda](https://docs.conda.io/) · [DeepSeek](https://api-docs.deepseek.com/)

### Data sources

[PKU-Market-PCB / HRIPCB](https://robotics.pkusz.edu.cn/resources/dataset/) · [DeepPCB](https://github.com/tangsanli5201/DeepPCB)

### Further reading from the research notes

Includes alternative datasets, annotation tools, comparison projects and guides. A reference does not imply use of its code or data.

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

## License

[GNU AGPL v3](LICENSE). Third-party software, data and models retain their respective terms.
