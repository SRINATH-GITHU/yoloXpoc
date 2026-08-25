# Agent Monitoring

A computer vision-based monitoring system powered by YOLOX object detection to track and analyze agent activity in real time.

## 📌 Features

* **Real-time Detection:** Powered by the lightweight and efficient YOLOX-S ONNX model.
* **Agent Tracking:** Monitor agent presence, movement, or specific behaviors.
* **High Performance:** ONNX Runtime integration for fast inference on CPU/GPU.

---

## 🛠️ Prerequisites

* **OS:** Windows 10/11, Linux, or macOS
* **Python:** 3.8 or higher
* **Git**

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone [https://github.com/your-username/agent-monitoring.git](https://github.com/your-username/agent-monitoring.git)
cd agent-monitoring
```
### 1. download model
Download the pre-trained yolox_s.onnx model directly into your project root directory.

Using Windows Command Prompt (cmd):
```bash
curl -L -o yolox_s.onnx [https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx)
```
